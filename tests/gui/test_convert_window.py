"""음성 변환 창 화면 시험 (FR-49): 가짜 디코더를 주입해 Qt 녹음기·실제 파일 없이 흐름을 확인한다.
가짜 디코더는 파일 내용으로 동작을 고른다: b"FAIL" 실패, b"SLOW" 중지될 때까지 기다림, 그 밖은 2초 44.1kHz 스테레오."""
import threading
import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from tests.conftest import synth_speech
from tests.gui.test_main_window import FakeWorker
from wavepro import config
from wavepro.audio import transcode, wavio
from wavepro.ui import convert_window, dialogs
from wavepro.ui.convert_window import COL_NAME, COL_STATE, COL_STT
from wavepro.ui.main_window import MainWindow

DECODED = []


def fake_decode(path, stop, on_progress):
    DECODED.append(path.name)
    data = path.read_bytes()
    if data.startswith(b"FAIL"):
        raise transcode.ConvertError("지원하지 않는 형식이거나 손상된 파일입니다")
    if data.startswith(b"SLOW"):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if on_progress:
                on_progress(1.0)
            if stop is not None and stop.is_set():
                raise transcode.ConvertStopped("사용자 중지")
            time.sleep(0.02)
        raise transcode.ConvertError("시험 시간 초과")
    if on_progress:
        on_progress(2.0)
    return synth_speech(2.0, 44100, 2), 44100


@pytest.fixture(params=["same"])
def cw(request, qtbot, tmp_path, monkeypatch, speech_wav):
    """원본 폴더: a_0001.wav(16kHz 스테레오, 메인에서 연다), mp3·m4a 몇 개.
    기본(params "same"): 코덱 변환 Wav 칸에 원본 음성 폴더를 지정해 입력 폴더 = 저장 폴더로 동작한다.
    "default": 코덱 변환 Wav 칸을 비워 원본\\codec-wav에 저장한다."""
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "wavepro.json")
    src = tmp_path / "녹취"
    speech_wav("a_0001.wav", dur=3.0, rate=16000, channels=2, folder=src)
    for name, data in (("a_0001.mp3", b"ok"), ("k1_rx.mp3", b"ok"), ("k1_tx.M4A", b"ok"), ("x_bad.mp3", b"FAIL"),
                       ("z_last.m4a", b"ok")):
        (src / name).write_bytes(data)
    DECODED.clear()
    cfg = config.load()
    cfg.update({"stt": {"server": {"scheme": "ws", "host": "127.0.0.1", "port": 1}, "api_key": "KEY12345"},
                "folders": {"src": str(src), "codec_wav": str(src) if request.param == "same" else ""}})
    w = MainWindow(cfg, stt_factory=FakeWorker, media_decode=fake_decode)
    qtbot.addWidget(w)
    w.show()
    qtbot.waitUntil(lambda: w.audio is not None, timeout=3000)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Discard)
    answers = {"yes_no": True, "asked": []}

    def yes_no(parent, title, text, yes_text):
        answers["asked"].append(title)
        return answers["yes_no"]
    monkeypatch.setattr(convert_window, "ask_yes_no", yes_no)
    w.answers = answers
    w.src_dir = src
    yield w
    d = w.convert_dlg
    if d is not None and d.worker is not None:
        d.worker.cancel()
        d.worker.wait(5000)


def open_convert(w, qtbot):
    w.act_convert.trigger()
    d = w.convert_dlg
    qtbot.waitUntil(lambda: d.isVisible(), timeout=2000)
    return d


def names(d):
    return [d.table.item(i, COL_NAME).text() for i in range(d.table.rowCount())]


def state(d, name):
    return d.table.item(names(d).index(name), COL_STATE).text()


def checked(d):
    return [names(d)[i] for i in d.checked_rows()]


def run(d, qtbot, timeout=10000):
    d.btn_run.click()
    qtbot.waitUntil(lambda: d.worker is None, timeout=timeout)


def test_menu_f8_opens_window_with_targets(cw, qtbot):
    assert cw.act_convert.text() == "음성 변환(&C)"
    assert cw.act_convert.shortcut().toString() == "F8"
    keys = [a.shortcut().toString() for a in cw.actions() if not a.shortcut().isEmpty()]
    assert len(keys) == len(set(keys))  # 메인 창 단축키 겹침 없음
    assert ("F8", "음성 변환 창 열기 (mp3·m4a → .wav)") in dialogs.SHORTCUTS
    bar = [a.text() for a in cw.menuBar().actions()]
    assert bar.index("음성 변환(&C)") == bar.index("대화병합(&M)") + 1
    d = open_convert(cw, qtbot)
    assert d.windowTitle() == "음성 변환" and d.isModal()
    assert d.folder == str(cw.src_dir) and d.minimumWidth() <= 1200
    assert names(d) == ["a_0001.mp3", "k1_rx.mp3", "k1_tx.M4A", "x_bad.mp3", "z_last.m4a"]
    assert state(d, "a_0001.mp3") == "✔ 이미 있음"            # 같은 이름 .wav가 있다
    assert checked(d) == ["k1_rx.mp3", "k1_tx.M4A", "x_bad.mp3", "z_last.m4a"]  # 이미 있음은 기본 체크 해제
    assert not (d.table.item(0, COL_NAME).flags() & Qt.ItemFlag.ItemIsUserCheckable)
    assert "선택 4개" in d.lbl_sum.text() and "이미 있음 1개" in d.lbl_sum.text()
    assert d.btn_run.isEnabled() and not d.btn_stop.isEnabled()


def test_convert_selected_and_refresh_main_list(cw, qtbot):
    d = open_convert(cw, qtbot)
    before = (cw.src_dir / "a_0001.wav").read_bytes()
    run(d, qtbot)
    assert state(d, "k1_rx.mp3").startswith("✔ 변환 완료 · ") and state(d, "k1_rx.mp3").endswith("초 걸림 · 음성 길이 00:02.0")
    assert state(d, "x_bad.mp3") == "✕ 실패: 지원하지 않는 형식이거나 손상된 파일입니다"
    assert state(d, "z_last.m4a").startswith("✔ 변환 완료")      # 실패한 파일 다음도 계속
    assert state(d, "a_0001.mp3") == "✔ 이미 있음"
    assert "a_0001.mp3" not in DECODED                              # 이미 있음은 디코딩도 하지 않음
    for n in ("k1_rx", "k1_tx", "z_last"):
        info = wavio.read_info(cw.src_dir / f"{n}.wav")
        assert (info.rate, info.sampwidth, info.channels) == (8000, 2, 1)
    assert (cw.src_dir / "a_0001.wav").read_bytes() == before      # 덮어쓰지 않음
    assert not (cw.src_dir / "x_bad.wav").exists()
    assert not list(cw.src_dir.glob("*.tmp"))
    assert d.prog.value() == 1000 and "완료 3개" in d.lbl_step.text() and "실패 1개" in d.lbl_step.text()
    assert "실패 1개는 상태 칸에서" in d.msg.text() and "파일 목록을 새로 읽었습니다" in d.msg.text()
    assert checked(d) == []                                         # 끝난 줄은 체크가 풀림
    # 메인 파일 목록에 바로 반영, 지금 연 파일은 그대로
    assert [p.name for p in cw.sources] == ["a_0001.wav", "k1_rx.wav", "k1_tx.wav", "z_last.wav"]
    assert cw.file_list.count() == 4 and cw.sources[cw.cur].name == "a_0001.wav" and cw.audio.rate == 16000
    assert "(1 / 4)" in cw.lbl_cur.text()
    assert cw.merge_keys  # 새로 생긴 k1_rx/k1_tx 쌍이 병합 표시 대상
    d.reject()
    cw.open_merge()  # 대화 병합 쌍 목록에도 반영
    m = cw.merge_dlg
    qtbot.waitUntil(lambda: m.isVisible(), timeout=2000)
    assert [e.key for e in m.entries] == ["k1"] and m.entries[0].complete
    m.reject()


def test_overwrite_reconverts_existing_and_reloads_current(cw, qtbot):
    d = open_convert(cw, qtbot)
    d.check_none()
    assert not d.btn_run.isEnabled()
    d.chk_over.setChecked(True)
    assert checked(d) == ["a_0001.mp3"]                             # 덮어쓰기를 켜면 이미 있음 줄을 체크
    cw.answers["yes_no"] = False
    d.btn_run.click()
    assert cw.answers["asked"] == ["덮어쓰기 확인"] and d.worker is None
    assert wavio.read_info(cw.src_dir / "a_0001.wav").rate == 16000  # 취소하면 그대로
    cw.answers["yes_no"] = True
    run(d, qtbot)
    info = wavio.read_info(cw.src_dir / "a_0001.wav")
    assert (info.rate, info.channels) == (8000, 1)
    assert state(d, "a_0001.mp3").startswith("✔ 변환 완료")
    assert cw.audio is not None and cw.audio.rate == 8000            # 메인에서 연 파일을 다시 불러옴
    d.chk_over.setChecked(False)
    assert checked(d) == []


def test_stop_leaves_no_partial_wav(cw, qtbot):
    (cw.src_dir / "k1_rx.mp3").write_bytes(b"SLOW")
    d = open_convert(cw, qtbot)
    d.btn_run.click()
    qtbot.waitUntil(lambda: state(d, "k1_rx.mp3").startswith("● 변환 중"), timeout=3000)
    assert d.btn_stop.isEnabled() and not d.btn_run.isEnabled()
    assert state(d, "z_last.m4a") == "… 대기"
    d.btn_stop.click()
    qtbot.waitUntil(lambda: d.worker is None, timeout=3000)
    assert state(d, "k1_rx.mp3") == "■ 중지됨 · 저장하지 않음"
    assert state(d, "z_last.m4a") == "○ 변환 전"                    # 시작하지 않은 파일은 되돌림
    assert not (cw.src_dir / "k1_rx.wav").exists() and not (cw.src_dir / "z_last.wav").exists()
    assert not list(cw.src_dir.glob("*.tmp"))
    assert "중지했습니다" in d.lbl_step.text()
    assert [p.name for p in cw.sources] == ["a_0001.wav"]            # 새로 쓴 파일이 없으면 목록 그대로


def test_close_while_running_asks_and_stops(cw, qtbot):
    (cw.src_dir / "k1_rx.mp3").write_bytes(b"SLOW")
    d = open_convert(cw, qtbot)
    d.btn_run.click()
    qtbot.waitUntil(lambda: state(d, "k1_rx.mp3").startswith("● 변환 중"), timeout=3000)
    cw.answers["yes_no"] = False
    d.reject()
    assert d.isVisible() and d.worker is not None
    cw.answers["yes_no"] = True
    d.reject()
    assert not d.isVisible()
    qtbot.waitUntil(lambda: d.worker is None, timeout=5000)
    assert not (cw.src_dir / "k1_rx.wav").exists()
    assert not cw._workers


def test_name_clash_only_first_is_converted(cw, qtbot):
    (cw.src_dir / "z_last.mp3").write_bytes(b"ok")                   # z_last.m4a와 같은 z_last.wav
    d = open_convert(cw, qtbot)
    assert state(d, "z_last.mp3").startswith("⚠ 이름 겹침 · z_last.m4a와 같은 z_last.wav")
    assert "z_last.mp3" not in checked(d)
    d.check_all()
    assert "z_last.mp3" not in checked(d)
    run(d, qtbot)
    assert "z_last.mp3" not in DECODED and (cw.src_dir / "z_last.wav").exists()


def test_no_folder_change_button(cw, qtbot):
    """입력 폴더는 언제나 원본 음성 폴더. 저장 폴더 설정과 엇갈리지 않도록 창에서 폴더를 바꾸는 단추가 없다 (FR-49)."""
    d = open_convert(cw, qtbot)
    assert not hasattr(d, "btn_folder") and not hasattr(d, "choose_folder")
    assert "폴더 바꾸기" not in [b.text().rstrip("…") for b in d.findChildren(convert_window.QPushButton)]
    assert d.folder == str(cw.src_dir)


@pytest.mark.parametrize("cw", ["default"], indirect=True)
def test_default_saves_to_codec_wav_subfolder(cw, qtbot):
    """코덱 변환 Wav 칸을 비우면 원본\\codec-wav에 저장한다. 폴더는 변환할 때 만들고, '이미 있음'은 그 폴더 기준."""
    out = cw.src_dir / "codec-wav"
    assert not out.exists()
    d = open_convert(cw, qtbot)
    assert d.out_dir == out and d.lbl_out.text() == f"저장 위치: {out} (기본값)"
    assert state(d, "a_0001.mp3") == "○ 변환 전"                    # 원본 폴더의 a_0001.wav는 '이미 있음'이 아니다
    assert "이미 있음 0개" in d.lbl_sum.text()
    assert not out.exists()                                          # 창을 열기만 하면 만들지 않는다
    before = (cw.src_dir / "a_0001.wav").read_bytes()
    run(d, qtbot)
    for n in ("a_0001", "k1_rx", "k1_tx", "z_last"):
        info = wavio.read_info(out / f"{n}.wav")
        assert (info.rate, info.sampwidth, info.channels) == (8000, 2, 1)
    assert (cw.src_dir / "a_0001.wav").read_bytes() == before      # 원본 폴더의 .wav는 건드리지 않음
    assert not (cw.src_dir / "k1_rx.wav").exists() and not list(out.glob("*.tmp"))
    assert [p.name for p in cw.sources] == ["a_0001.wav"]            # 메인 목록은 그대로
    assert f"변환한 Wav는 {out}에 저장했습니다. 작업하려면 원본 음성 폴더를 이 폴더로 바꾸세요" in d.msg.toolTip()
    d.reject()
    # 다시 열면 저장 폴더 기준으로 이미 있음
    d = open_convert(cw, qtbot)
    assert state(d, "a_0001.mp3") == "✔ 이미 있음" and state(d, "k1_rx.mp3") == "✔ 이미 있음"
    assert checked(d) == ["x_bad.mp3"]                              # 실패했던 파일만 다시 체크
    # 덮어쓰기: 저장 폴더의 .wav를 바꾼다
    (out / "k1_rx.wav").write_bytes(b"old")
    d.chk_over.setChecked(True)
    d.check_none()
    d._filling = True
    d._set_check(names(d).index("k1_rx.mp3"), True)
    d._filling = False
    d._update_controls()
    run(d, qtbot)
    assert cw.answers["asked"] == ["덮어쓰기 확인"]
    assert wavio.read_info(out / "k1_rx.wav").rate == 8000
    d.reject()


@pytest.mark.parametrize("cw", ["default"], indirect=True)
def test_codec_folder_setting_applies_and_persists(cw, qtbot, tmp_path):
    """저장 폴더 설정의 코덱 변환 Wav를 바꾸면 다음에 여는 변환 창 저장 위치에 반영되고 설정 파일에 남는다."""
    from dataclasses import replace
    target = tmp_path / "변환 결과" / "깊은 폴더"
    cw.open_folders(replace(cw.folders, codec_wav=str(target)))
    assert config.load()["folders"]["codec_wav"] == str(target)
    d = open_convert(cw, qtbot)
    assert d.out_dir == target and d.lbl_out.text() == f"저장 위치: {target}"
    d.check_none()
    d._filling = True
    d._set_check(names(d).index("k1_rx.mp3"), True)
    d._filling = False
    d._update_controls()
    run(d, qtbot)
    assert wavio.read_info(target / "k1_rx.wav").channels == 1    # 없는 폴더는 변환할 때 만든다
    d.reject()
    w2 = MainWindow(config.load(), stt_factory=FakeWorker, media_decode=fake_decode)  # 다시 시작해도 복원
    qtbot.addWidget(w2)
    assert w2.folders.codec_wav == str(target) and w2.folders.codec_wav_dir == target


def test_empty_folder_message_and_main_hint(qtbot, tmp_path, monkeypatch):
    """원본 폴더에 .wav 없이 mp3만 있으면 메인 창이 [음성 변환]을 안내하고, 변환하면 첫 파일을 연다."""
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "wavepro.json")
    src = tmp_path / "mp3만"
    src.mkdir()
    (src / "only.mp3").write_bytes(b"ok")
    cfg = config.load()
    cfg.update({"folders": {"src": str(src)}})
    w = MainWindow(cfg, stt_factory=FakeWorker, media_decode=fake_decode)
    qtbot.addWidget(w)
    w.show()
    qtbot.waitUntil(lambda: "[음성 변환](F8)" in w.st_msg.toolTip(), timeout=3000)
    d = open_convert(w, qtbot)
    run(d, qtbot)                                                    # 기본 저장 위치는 원본\\codec-wav
    assert (src / "codec-wav" / "only.wav").is_file() and w.sources == []
    assert "원본 음성 폴더를 이 폴더로 바꾸세요" in d.msg.toolTip()
    d.reject()
    (src / "codec-wav" / "only.wav").unlink()
    from dataclasses import replace
    w.open_folders(replace(w.folders, codec_wav=str(src)))          # 저장 위치 = 원본 음성 폴더
    d = open_convert(w, qtbot)
    run(d, qtbot)
    assert [p.name for p in w.sources] == ["only.wav"] and w.audio is not None and w.audio.rate == 8000
    d.reject()
    (src / "only.mp3").unlink()
    d = open_convert(w, qtbot)
    assert d.rows == [] and "mp3·m4a 파일이 없습니다" in d.msg.text() and not d.btn_run.isEnabled()
    d.reject()


# ================= 변환 후 자동 음성인식 (FR-50) =================
@pytest.fixture
def auto(cw):
    """자동 음성인식을 켠 상태로 시작한다."""
    FakeWorker.reply, FakeWorker.calls = ("인식된 문장입니다", ""), []
    cw.cfg["convert"] = {"auto_stt": True}
    yield cw
    FakeWorker.reply = ("인식된 문장입니다", "")


def stt(d, name):
    return d.table.item(names(d).index(name), COL_STT).text()


def run_all(d, qtbot):
    d.btn_run.click()
    qtbot.waitUntil(lambda: not d.busy, timeout=10000)


def check_only(d, *want):
    d.check_none()
    for n in want:
        d.table.item(names(d).index(n), COL_NAME).setCheckState(Qt.CheckState.Checked)


default_dirs = pytest.mark.parametrize("cw", ["default"], indirect=True)


@default_dirs
def test_auto_stt_off_by_default_and_option_persists(cw, qtbot):
    FakeWorker.calls = []
    d = open_convert(cw, qtbot)
    assert not d.chk_stt.isChecked() and d.table.isColumnHidden(COL_STT)
    run_all(d, qtbot)
    assert not FakeWorker.calls and not (cw.src_dir / "codec-stt").exists()
    d.chk_stt.setChecked(True)
    assert not d.table.isColumnHidden(COL_STT) and config.load()["convert"] == {"auto_stt": True}
    d.reject()


@default_dirs
def test_auto_stt_saves_text_per_file(auto, qtbot):
    out, txt = auto.src_dir / "codec-wav", auto.src_dir / "codec-stt"
    d = open_convert(auto, qtbot)
    assert d.chk_stt.isChecked() and d.lbl_txt.text() == f"Text 저장 위치: {txt} (기본값)"
    run_all(d, qtbot)
    ok = ["a_0001", "k1_rx", "k1_tx", "z_last"]
    assert sorted(p.name for p in txt.iterdir()) == sorted(f"{n}.stt.{e}" for n in ok for e in ("json", "txt"))
    assert (txt / "k1_rx.stt.txt").read_text(encoding="utf-8") == "인식된 문장입니다"
    assert "w11" in (txt / "k1_rx.stt.json").read_text(encoding="utf-8")       # 단어 시간도 저장
    assert len(FakeWorker.calls) == 4 and all(c.cfg["result"]["word_alignment"] for c in FakeWorker.calls)
    assert all(len(c.pcm) == wavio.read_info(out / "k1_rx.wav").frames * 2 for c in FakeWorker.calls)  # 8kHz 16bit 모노
    assert stt(d, "k1_rx.mp3") == "✔ 인식 완료 · 9자" and stt(d, "x_bad.mp3") == "-"                # 변환 실패는 인식 안 함
    assert "음성인식 완료 4개 · 실패 0개" in d.lbl_step.text() and d.prog.value() == 1000
    assert f"인식 Text는 {txt}에 저장했습니다" in d.msg.toolTip()
    assert not auto._workers and d.chk_stt.isEnabled()
    d.reject()


@default_dirs
def test_auto_stt_failure_continues_and_retries_without_converting(auto, qtbot):
    FakeWorker.reply = (None, "연결 실패")
    d = open_convert(auto, qtbot)
    check_only(d, "k1_rx.mp3", "k1_tx.M4A")
    run_all(d, qtbot)
    assert stt(d, "k1_rx.mp3") == "✕ 인식 실패: 연결 실패" and stt(d, "k1_tx.M4A") == "✕ 인식 실패: 연결 실패"
    assert (auto.src_dir / "codec-wav" / "k1_rx.wav").exists() and not (auto.src_dir / "codec-stt").exists()
    assert "음성인식 실패 2개" in d.msg.toolTip()
    FakeWorker.reply = ("인식된 문장입니다", "")
    DECODED.clear()
    check_only(d, "k1_rx.mp3")
    assert checked(d) == ["k1_rx.mp3"]                                  # 이미 있음이지만 Text가 없어 고를 수 있다
    run_all(d, qtbot)
    assert DECODED == [] and stt(d, "k1_rx.mp3").startswith("✔ 인식 완료")
    check_only(d, "k1_rx.mp3")
    assert checked(d) == []                                              # Text까지 있으면 고를 수 없다
    d.reject()


@default_dirs
def test_auto_stt_keeps_existing_text_unless_overwrite(auto, qtbot):
    txt = auto.src_dir / "codec-stt"
    txt.mkdir()
    (txt / "k1_rx.stt.txt").write_text("고친 문장", encoding="utf-8")
    d = open_convert(auto, qtbot)
    assert stt(d, "k1_rx.mp3") == "✔ Text 있음"
    check_only(d, "k1_rx.mp3")
    run_all(d, qtbot)
    assert stt(d, "k1_rx.mp3") == "✔ Text 있음 · 인식 안 함" and not FakeWorker.calls
    assert (txt / "k1_rx.stt.txt").read_text(encoding="utf-8") == "고친 문장"
    # 덮어쓰기를 확인하면 Text도 새로 만든다. 인식이 실패하면 기존 Text를 두고, 다시 하면 인식만 한다
    d.chk_over.setChecked(True)
    check_only(d, "k1_rx.mp3")
    FakeWorker.reply = (None, "연결 실패")
    run_all(d, qtbot)
    assert auto.answers["asked"] == ["덮어쓰기 확인"]
    assert (txt / "k1_rx.stt.txt").read_text(encoding="utf-8") == "고친 문장"
    d.chk_over.setChecked(False)
    FakeWorker.reply = ("새 문장", "")
    check_only(d, "k1_rx.mp3")
    run_all(d, qtbot)
    assert (txt / "k1_rx.stt.txt").read_text(encoding="utf-8") == "새 문장"
    d.reject()


@default_dirs
def test_auto_stt_needs_server_setting(auto, qtbot):
    auto.cfg["stt"]["api_key"] = ""
    d = open_convert(auto, qtbot)
    d.btn_run.click()
    assert not d.busy and DECODED == [] and "API 키가 없습니다" in d.msg.text()
    d.chk_stt.setChecked(False)                                          # 끄면 변환만 할 수 있다
    run_all(d, qtbot)
    assert (auto.src_dir / "codec-wav" / "k1_rx.wav").exists()
    d.reject()


class StuckWorker(FakeWorker):
    """결과가 오지 않는 인식 작업자. 중지하면 늦게 결과를 보낸다."""
    def start(self):
        pass

    def cancel(self):
        from PySide6.QtCore import QTimer
        QTimer.singleShot(50, lambda: self.result.emit(self, {"transcript": "늦은 결과", "words": []}, ""))


@default_dirs
@pytest.mark.parametrize("close", [False, True])
def test_auto_stt_stop_discards_late_result(auto, qtbot, close):
    auto.stt_factory = StuckWorker
    d = open_convert(auto, qtbot)
    check_only(d, "k1_rx.mp3", "k1_tx.M4A")
    d.btn_run.click()
    qtbot.waitUntil(lambda: d.worker is None and stt(d, "k1_rx.mp3").startswith("● 인식 중")
                    and isinstance(d.stt_worker, StuckWorker), timeout=5000)
    assert d.busy and d.btn_stop.isEnabled() and not d.btn_run.isEnabled()   # 변환은 끝났고 인식만 남음
    assert stt(d, "k1_tx.M4A") == "… 인식 대기"
    d.reject() if close else d.btn_stop.click()
    assert not d.busy and d.isVisible() is not close
    assert auto.answers["asked"] == (["변환 중입니다"] if close else [])
    assert stt(d, "k1_rx.mp3") == "■ 인식 중지됨" and "중지 2개" in d.lbl_step.text()
    qtbot.waitUntil(lambda: not auto._workers, timeout=3000)
    assert not (auto.src_dir / "codec-stt").exists()                    # 늦게 온 결과는 저장하지 않는다
    assert (auto.src_dir / "codec-wav" / "k1_rx.wav").exists()          # 끝난 변환은 그대로
    if not close:
        d.reject()


def test_auto_stt_into_source_folders_updates_main(auto, qtbot):
    """코덱 변환 Wav = 원본 음성 폴더, 코덱 변환 Text = 원본 음성인식 Text이면 메인 ②에 바로 보인다."""
    from dataclasses import replace
    auto.open_folders(replace(auto.folders, codec_txt=str(auto.folders.full_dir)))
    d = open_convert(auto, qtbot)
    check_only(d, "a_0001.mp3")                                         # 이미 있는 .wav: 인식만
    run_all(d, qtbot)
    assert DECODED == [] and auto.src_text.toPlainText() == "인식된 문장입니다"
    d.reject()


@default_dirs
def test_recognized_text_is_shown(auto, qtbot):
    """인식이 끝나면 문장을 보인다. 줄을 고르면 그 파일에 머물고, 실패·미인식은 상태를 알린다."""
    d = open_convert(auto, qtbot)
    assert d.txt_pane.isVisible() and d.text.isReadOnly() and d.text.toPlainText() == ""
    check_only(d, "k1_rx.mp3", "k1_tx.M4A")
    run_all(d, qtbot)
    assert d.lbl_text.text() == "인식 내용 · k1_tx.M4A · 9자"           # 마지막에 끝난 파일을 따라감
    assert d.text.toPlainText() == "인식된 문장입니다"
    (auto.src_dir / "codec-stt" / "k1_rx.stt.txt").write_text("첫 파일 문장", encoding="utf-8")
    d.table.setCurrentCell(names(d).index("k1_rx.mp3"), COL_NAME)
    assert d.text.toPlainText() == "첫 파일 문장"
    d.table.setCurrentCell(names(d).index("x_bad.mp3"), COL_NAME)
    assert d.text.toPlainText() == "" and "아직 음성인식한 Text가 없습니다" in d.text.placeholderText()
    d.chk_stt.setChecked(False)
    assert not d.txt_pane.isVisible()
    d.reject()
    d = open_convert(auto, qtbot)                                        # 다시 열면 고른 줄 없이 시작
    d.chk_stt.setChecked(True)
    assert d.lbl_text.text() == "인식 내용" and d.text.toPlainText() == ""
    d.table.setCurrentCell(names(d).index("k1_rx.mp3"), COL_NAME)
    assert stt(d, "k1_rx.mp3") == "✔ Text 있음" and d.text.toPlainText() == "첫 파일 문장"   # 이전에 저장한 Text도 봄
    d.reject()


@default_dirs
def test_picked_row_stays_while_others_finish(auto, qtbot):
    auto.stt_factory = StuckWorker
    d = open_convert(auto, qtbot)
    check_only(d, "k1_rx.mp3", "k1_tx.M4A")
    d.btn_run.click()
    qtbot.waitUntil(lambda: d.worker is None and isinstance(d.stt_worker, StuckWorker), timeout=5000)
    qtbot.mouseClick(d.table.viewport(), Qt.MouseButton.LeftButton,
                     pos=d.table.visualItemRect(d.table.item(names(d).index("k1_tx.M4A"), COL_STATE)).center())
    assert d.text.placeholderText() == "음성인식 차례를 기다리는 중입니다."
    d.stt_worker.result.emit(d.stt_worker, {"transcript": "첫째", "words": []}, "")
    assert stt(d, "k1_rx.mp3").startswith("✔ 인식 완료")
    assert d.lbl_text.text() == "인식 내용 · k1_tx.M4A" and d.text.toPlainText() == ""      # 고른 줄에 머묾
    qtbot.waitUntil(lambda: isinstance(d.stt_worker, StuckWorker), timeout=3000)
    assert d.text.placeholderText() == "음성인식 중입니다…"
    d.stt_worker.result.emit(d.stt_worker, {"transcript": "둘째", "words": []}, "")
    qtbot.waitUntil(lambda: not d.busy, timeout=3000)
    assert d.text.toPlainText() == "둘째"
    d.reject()


@default_dirs
def test_failed_rerecognition_shows_previous_text(auto, qtbot):
    d = open_convert(auto, qtbot)
    check_only(d, "k1_rx.mp3")
    run_all(d, qtbot)
    FakeWorker.reply = (None, "연결 실패")
    d.chk_over.setChecked(True)
    check_only(d, "k1_rx.mp3")
    run_all(d, qtbot)
    assert d.text.toPlainText() == "인식된 문장입니다" and d.lbl_text.text().endswith("이전에 저장한 Text")
    d.reject()
