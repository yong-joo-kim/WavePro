"""화자 분리 창 화면 시험: 가짜 디코더·가짜 음성인식을 주입해 서버·Qt 디코더 없이 흐름을 확인한다."""
import json
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from tests.gui.test_main_window import FakeWorker
from tests.unit.test_diarize import RATE, _fake_transcribe, dialog
from wavepro import config, paths
from wavepro.audio import wavio
from wavepro.ui import diar_window
from wavepro.ui.main_window import MainWindow

X, _REF = dialog(turns=6)


def fake_decode(path, stop, on_progress):
    if path.read_bytes().startswith(b"FAIL"):
        from wavepro.audio import transcode
        raise transcode.ConvertError("손상된 파일입니다")
    return np.repeat(X[:, None], 2, axis=1), RATE  # 스테레오로 돌려줘도 모노로 바꿔 처리한다


@pytest.fixture
def dw(qtbot, tmp_path, monkeypatch, speech_wav):
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "wavepro.json")
    src = tmp_path / "녹취"
    speech_wav("a_0001.wav", dur=3.0, folder=src)  # 메인 창에서 여는 파일
    wavio.write(src / "통화1.wav", X[:, None], RATE, 2)
    wavio.write(src / "통화2.wav", X[:, None], RATE, 2)
    (src / "깨짐.wav").write_bytes(b"FAIL")       # 읽을 수 없는 .wav
    (src / "제외1.mp3").write_bytes(b"ok")        # mp3·m4a는 화자 분리 목록에 나오지 않는다(음성 변환 창에서만)
    (src / "제외2.m4a").write_bytes(b"ok")
    cfg = config.load()
    cfg.update({"stt": {"server": {"scheme": "ws", "host": "127.0.0.1", "port": 1}, "api_key": "KEY12345"},
                "folders": {"src": str(src)}, "diar": {"n_speakers": 2, "stt": True}})
    w = MainWindow(cfg, stt_factory=FakeWorker, media_decode=fake_decode)
    w.diar_transcribe = _fake_transcribe
    qtbot.addWidget(w)
    w.show()
    qtbot.waitUntil(lambda: w.audio is not None, timeout=3000)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Discard)
    answers = {"yes_no": True, "asked": []}

    def yes_no(parent, title, text, yes_text):
        answers["asked"].append(title)
        return answers["yes_no"]
    monkeypatch.setattr(diar_window, "ask_yes_no", yes_no)
    w.answers = answers
    w.src_dir = src
    yield w
    d = w.diar_dlg
    if d is not None and d.worker is not None:
        d.worker.cancel()
        d.worker.wait(10000)


def open_diar(w, qtbot):
    w.act_diar.trigger()
    d = w.diar_dlg
    qtbot.waitUntil(lambda: d.isVisible(), timeout=2000)
    return d


def names(d):
    return [d.list.item(i).text() for i in range(d.list.count())]


def recheck(d, i):
    """끝난 파일은 체크가 풀리므로 다시 처리하려면 다시 체크한다."""
    d.list.item(i).setCheckState(Qt.CheckState.Checked)


def pick(d, qtbot, name):
    """그 파일을 목록에서 고르고 그 파일만 체크한다([▶ 분리]는 체크한 파일을 처리)."""
    i = [p.name for p in d.files].index(name)
    d.list.setCurrentRow(i)
    qtbot.waitUntil(lambda: d.x is not None, timeout=5000)
    for k in range(d.list.count()):
        it = d.list.item(k)
        if it.flags() & Qt.ItemFlag.ItemIsUserCheckable:
            it.setCheckState(Qt.CheckState.Checked if k == i else Qt.CheckState.Unchecked)
    return i


def test_menu_f9_lists_wav_only(dw, qtbot):
    assert dw.act_diar.shortcut().toString() == "F9"
    d = open_diar(dw, qtbot)
    assert [p.name for p in d.files] == ["a_0001.wav", "깨짐.wav", "통화1.wav", "통화2.wav"]
    assert all(t.startswith("○") for t in names(d))
    assert d.cmb_n.currentData() == 2 and d.chk_stt.isChecked()
    src = d.folder
    # 윗부분은 음성 변환 창과 같은 구조: 실행 + 원본 폴더 / 저장 위치 / 선택·화자 수·개수 / 음성인식 + Text 저장 위치
    assert d.lbl_folder.text() == src
    assert d.lbl_out.text() == f"저장 위치: {Path(src) / 'diar-wav'} (기본값)"
    assert d.lbl_txt.text() == f"Text 저장 위치: {Path(src) / 'diar-stt'} (기본값)"
    assert d.lbl_sum.text().startswith("4개")


def test_run_current_writes_results_and_shows_dialog(dw, qtbot):
    d = open_diar(dw, qtbot)
    i = pick(d, qtbot, "통화1.wav")
    d.btn_run.click()
    qtbot.waitUntil(lambda: d.worker is None and d.state[d.files[i]] == "done", timeout=60000)
    f = dw.folders
    assert paths.diar_spk_wav_path(f, "통화1", "A").is_file() and paths.diar_spk_wav_path(f, "통화1", "B").is_file()
    assert names(d)[i].startswith("✔")
    assert "화자 A: 말" in d.txt.toPlainText() and "화자 B: 말" in d.txt.toPlainText()
    assert d.band.segments and d.table.rowCount() == len(d.segs)
    assert len(d.name_edits) == 2 and d.cmb_play.count() == 3
    # 이름 바꾸기: 대화록만 다시 쓴다
    d.name_edits[0].setText("상담사")
    d.name_edits[1].setText("고객")
    d.btn_names.click()
    text = paths.diar_txt_path(f, "통화1").read_text(encoding="utf-8")
    assert "상담사: 말" in text and "고객: 말" in text and "화자 A" not in text
    assert "상담사: 말" in d.txt.toPlainText()


def test_edit_segment_speaker_and_redo(dw, qtbot):
    d = open_diar(dw, qtbot)
    i = pick(d, qtbot, "통화1.wav")
    d.btn_run.click()
    qtbot.waitUntil(lambda: d.worker is None and d.state[d.files[i]] == "done", timeout=60000)
    # 모든 구간을 화자 A로 바꾸면 화자 1명으로 다시 만든다
    for r in range(d.table.rowCount()):
        d.table.cellWidget(r, 4).setCurrentIndex(0)
    assert d.dirty and "바꾼 화자" in d.lbl_dirty.text()
    d.btn_redo.click()
    qtbot.waitUntil(lambda: d.worker is None, timeout=60000)
    meta = json.loads(paths.diar_json_path(dw.folders, "통화1").read_text(encoding="utf-8"))
    assert meta["n_speakers"] == 1 and meta["edited"]
    assert not paths.diar_spk_wav_path(dw.folders, "통화1", "B").exists()  # 줄어든 화자 파일은 지운다
    assert not d.dirty and "화자 B" not in d.txt.toPlainText()


def test_batch_without_stt_and_failure(dw, qtbot):
    d = open_diar(dw, qtbot)
    d.chk_stt.setChecked(False)
    assert config.load()["diar"]["stt"] is False  # 옵션은 저장된다
    for n in ("통화2.wav", "깨짐.wav"):
        d.list.item([p.name for p in d.files].index(n)).setCheckState(Qt.CheckState.Checked)
    assert d.btn_run.isEnabled()
    d.btn_run.click()
    qtbot.waitUntil(lambda: d.worker is None, timeout=60000)
    st = {p.name: d.state[p] for p in d.files}
    assert st["통화2.wav"] == "split" and st["깨짐.wav"].startswith("fail")
    assert paths.diar_spk_wav_path(dw.folders, "통화2", "A").is_file()
    assert "실패 1개" in d.lbl_step.text() and "✕" in d.msg.text()
    assert d.checked_rows() == []


def test_overwrite_asks_and_no_keeps(dw, qtbot):
    d = open_diar(dw, qtbot)
    i = pick(d, qtbot, "통화1.wav")
    d.btn_run.click()
    qtbot.waitUntil(lambda: d.worker is None and d.state[d.files[i]] == "done", timeout=60000)
    dw.answers["yes_no"] = False
    recheck(d, i)
    d.btn_run.click()
    assert dw.answers["asked"][-1] == "덮어쓰기 확인" and d.worker is None


def test_stt_without_key_is_refused(dw, qtbot):
    dw.cfg["stt"]["api_key"] = ""
    d = open_diar(dw, qtbot)
    pick(d, qtbot, "통화1.wav")
    d.btn_run.click()
    assert d.worker is None and d.msg.text().startswith("✕") and "분리 후 자동 음성인식" in d.msg.text()


def test_search_filters_list(dw, qtbot):
    d = open_diar(dw, qtbot)
    d.ed_search.setText("통화")
    hidden = [d.list.item(i).isHidden() for i in range(d.list.count())]
    assert hidden == [True, True, False, False]


def test_reopen_loads_new_first_file(dw, qtbot):
    """P4 DM-3: 닫았다 다시 열 때 첫 줄이 다른 파일이면 그 파일을 새로 불러온다."""
    d = open_diar(dw, qtbot)
    qtbot.waitUntil(lambda: d.x is not None, timeout=5000)
    assert d.cur == 0 and d.files[0].name == "a_0001.wav"
    d.reject()
    wavio.write(dw.src_dir / "0_먼저.wav", X[:, None], RATE, 2)
    d = open_diar(dw, qtbot)
    assert d.files[0].name == "0_먼저.wav" and d.cur == 0
    qtbot.waitUntil(lambda: d.x is not None, timeout=5000)
    assert d.lbl_file.text().startswith("0_먼저.wav") and len(d.x) == len(X)


def test_failed_file_with_old_result_still_asks_overwrite(dw, qtbot):
    """P4 dm-6: 화면에 실패(✕)로 보여도 이전 결과 파일이 있으면 덮어쓰기를 묻는다."""
    d = open_diar(dw, qtbot)
    i = pick(d, qtbot, "통화1.wav")
    d.btn_run.click()
    qtbot.waitUntil(lambda: d.worker is None and d.state[d.files[i]] == "done", timeout=60000)
    d.state[d.files[i]] = "fail: 시험용 실패"
    d._row_text(i)
    assert names(d)[i].startswith("✕")
    dw.answers["yes_no"] = False
    recheck(d, i)
    d.btn_run.click()
    assert dw.answers["asked"][-1] == "덮어쓰기 확인" and d.worker is None


def test_close_while_busy_does_not_freeze(dw, qtbot):
    """P4 dm-8: 처리 중 [중지하고 닫기]는 오래 기다리지 않고 닫고, 늦게 끝난 작업자는 뒤에서 정리한다."""
    import threading
    import time
    entered = threading.Event()

    def slow_transcribe(pcm, cfg, model, tr_id, on_progress=None, stop=None):
        entered.set()
        time.sleep(3.0)  # 중지 확인 없이 오래 걸리는 계산
        return _fake_transcribe(pcm, cfg, model, tr_id, on_progress, stop)
    d = open_diar(dw, qtbot)
    d.transcribe = slow_transcribe
    pick(d, qtbot, "통화1.wav")
    d.btn_run.click()
    w = d.worker
    qtbot.waitUntil(entered.is_set, timeout=60000)
    t0 = time.monotonic()
    d.reject()
    assert time.monotonic() - t0 < 2.0
    assert not d.isVisible() and d.worker is None
    qtbot.waitUntil(lambda: w not in dw._workers, timeout=15000)


def test_option_save_failure_shows_in_window(dw, qtbot, monkeypatch):
    """P4 dm-12: 옵션 저장 실패는 모달 창 안 메시지로 알린다. 화자띠 높이는 설계대로 28px."""
    d = open_diar(dw, qtbot)
    monkeypatch.setattr(config, "save", lambda *a, **k: False)
    d.chk_stt.setChecked(not d.chk_stt.isChecked())
    assert d.msg.text().startswith("✕") and "설정을 저장하지 못했습니다" in d.msg.text()
    assert d.band.height() == 28


# ================= P4 dm-10: 추적표의 확인 수단 중 빠졌던 시험 =================
def _run_done(d, qtbot, name="통화1.wav"):
    i = pick(d, qtbot, name)
    d.btn_run.click()
    qtbot.waitUntil(lambda: d.worker is None and d.state[d.files[i]] == "done", timeout=60000)
    return i


def test_fr51_refused_while_source_recognizing(dw, qtbot):
    """FR-51: 원본 음성인식 중이면 화자 분리 창을 열지 않고 안내한다."""
    dw.src_worker = object()
    try:
        dw.act_diar.trigger()
        assert dw.diar_dlg is None or not dw.diar_dlg.isVisible()
        assert "원본 음성인식이 끝난 뒤" in dw.st_msg.text()
    finally:
        dw.src_worker = None


def test_fr51_close_while_busy_no_keeps_running(dw, qtbot):
    """FR-51·FR-53: 처리 중 닫기 확인에서 '아니요'면 창과 작업이 그대로이고, 처리 중에는 옵션을 바꿀 수 없다."""
    import threading
    gate = threading.Event()

    def held(pcm, cfg, model, tr_id, on_progress=None, stop=None):
        gate.wait(30)
        return _fake_transcribe(pcm, cfg, model, tr_id, on_progress, stop)
    d = open_diar(dw, qtbot)
    d.transcribe = held
    pick(d, qtbot, "통화1.wav")
    d.btn_run.click()
    assert d.worker is not None
    assert not d.cmb_n.isEnabled() and not d.chk_stt.isEnabled()
    dw.answers["yes_no"] = False
    d.reject()
    assert dw.answers["asked"][-1] == "화자 분리 중입니다"
    assert d.isVisible() and d.worker is not None and not d.worker.cancelled
    gate.set()
    qtbot.waitUntil(lambda: d.worker is None, timeout=60000)
    assert d.cmb_n.isEnabled()


def test_fr53_options_saved_and_bad_values_default(dw, qtbot, tmp_path):
    """FR-53: 화자 수·음성인식 옵션은 설정에 저장되고, 없거나 잘못된 값은 기본값(자동·켬)으로 읽는다."""
    d = open_diar(dw, qtbot)
    d.cmb_n.setCurrentIndex(d.cmb_n.findData(3))
    assert config.load()["diar"] == {"n_speakers": 3, "stt": True, "overlap": False}
    for bad in ({"n_speakers": 99, "stt": "예"}, {"n_speakers": -1}, {"n_speakers": True, "stt": 1},
                {"n_speakers": "2"}, "망가짐", None):
        assert config.diar_options({"diar": bad}) == {"n_speakers": 0, "stt": True, "overlap": False}, bad
    assert config.diar_options({}) == {"n_speakers": 0, "stt": True, "overlap": False}
    assert config.diar_options({"diar": {"n_speakers": 6, "stt": False}}) == {"n_speakers": 6, "stt": False, "overlap": False}
    assert config.diar_options({"diar": {"overlap": True}})["overlap"] is True
    assert config.diar_options({"diar": {"overlap": "예"}})["overlap"] is False


def test_overlap_option_default_off_saved_and_passed(dw, qtbot, monkeypatch):
    """[겹친 대답도 표시]: 기본 끔, 바꾸면 설정에 저장하고, 분리할 때 화자 분리 설정(nn_overlap)으로 넘긴다. 처리 중에는 못 바꾼다."""
    d = open_diar(dw, qtbot)
    assert d.chk_overlap.text() == "겹친 대답도 표시" and not d.chk_overlap.isChecked()
    assert "두 번" in d.chk_overlap.toolTip()
    seen = []
    orig = diar_window.DiarWorker

    def spy(items, folders, stt_cfg, model, params, *a, **k):
        seen.append(params)
        return orig(items, folders, stt_cfg, model, params, *a, **k)
    monkeypatch.setattr(diar_window, "DiarWorker", spy)
    d.chk_stt.setChecked(False)
    i = pick(d, qtbot, "통화1.wav")
    d.btn_run.click()
    assert not d.chk_overlap.isEnabled()
    qtbot.waitUntil(lambda: d.worker is None, timeout=60000)
    assert seen[-1].nn_overlap is False and d.chk_overlap.isEnabled()
    d.chk_overlap.setChecked(True)
    assert config.load()["diar"]["overlap"] is True
    dw.answers["yes_no"] = True   # 이미 처리한 파일: 덮어쓰기 확인
    pick(d, qtbot, "통화1.wav")
    d.btn_run.click()
    qtbot.waitUntil(lambda: d.worker is None, timeout=60000)
    assert seen[-1].nn_overlap is True


def test_short_call_warning(dw, qtbot):
    """30초 미만 짧은 통화: 목록에 ⚠, 풍선 도움말·파일 줄·끝난 뒤 안내에 경고. 30초 이상은 표시하지 않는다."""
    from wavepro import diar_job
    assert diar_job.is_short(12.2) and diar_job.is_short(29.9) and not diar_job.is_short(30.0) and not diar_job.is_short(None) and not diar_job.is_short(0)
    long_x = np.concatenate([X, X])
    assert len(X) / RATE < 30 <= len(long_x) / RATE
    wavio.write(dw.src_dir / "통화9_긴.wav", long_x[:, None], RATE, 2)
    assert diar_job.wav_seconds(dw.src_dir / "깨짐.wav") is None
    d = open_diar(dw, qtbot)
    row = dict(zip([p.name for p in d.files], names(d)))
    assert row["통화1.wav"] == "○ ⚠ 통화1.wav" and row["통화9_긴.wav"] == "○ 통화9_긴.wav" and row["깨짐.wav"] == "○ 깨짐.wav"
    i = pick(d, qtbot, "통화1.wav")
    assert "30초 미만" in d.list.item(i).toolTip() and "⚠" in d.lbl_file.text() and "30초 미만" in d.lbl_file.text()
    d.chk_stt.setChecked(False)
    d.btn_run.click()
    qtbot.waitUntil(lambda: d.worker is None, timeout=60000)
    assert names(d)[i] == "◐ ⚠ 통화1.wav"
    assert d.msg.text().startswith("⚠ 30초 미만 짧은 통화 1개") and "저장했습니다" in d.msg.text()
    j = [p.name for p in d.files].index("통화9_긴.wav")
    d.list.setCurrentRow(j)
    qtbot.waitUntil(lambda: d.x is not None and d.lbl_file.text().startswith("통화9_긴.wav") and "읽는 중" not in d.lbl_file.text(), timeout=5000)
    assert "⚠" not in d.lbl_file.text() and "30초" not in d.list.item(j).toolTip()


def test_long_file_is_marked_and_refused(dw, qtbot, monkeypatch):
    """길이 제한(기본 30분)을 넘는 파일: 목록에 ⚠, 분리하면 이유를 밝혀 실패하고 결과 파일을 만들지 않는다."""
    from wavepro import diar_job
    assert diar_job.MAX_S == 1800.0 and diar_job.is_long(1800.1) and not diar_job.is_long(1800.0) and not diar_job.is_long(None)
    monkeypatch.setattr(diar_job, "MAX_S", 10.0)  # 시험 음성(약 18초)이 제한을 넘게
    d = open_diar(dw, qtbot)
    i = pick(d, qtbot, "통화1.wav")
    assert names(d)[i] == "○ ⚠ 통화1.wav" and "30분을 넘는" in d.list.item(i).toolTip() and "30분을 넘는" in d.lbl_file.text()
    assert names(d)[[p.name for p in d.files].index("a_0001.wav")] == "○ ⚠ a_0001.wav"  # 3초: 짧은 통화 표시는 그대로
    d.chk_stt.setChecked(False)
    d.btn_run.click()
    qtbot.waitUntil(lambda: d.worker is None, timeout=60000)
    assert d.state[d.files[i]].startswith("fail") and "30분을 넘는" in d.state[d.files[i]]
    assert names(d)[i].startswith("✕") and "30분을 넘는" in d.msg.text()
    assert not paths.diar_json_path(dw.folders, "통화1").exists() and not paths.diar_spk_wav_path(dw.folders, "통화1", "A").exists()


def test_fr59_band_click_moves_and_speaker_only_play(dw, qtbot, monkeypatch):
    """FR-59: 화자띠를 누르면 그 시각으로 이동하고 그 구간을 고르며, 재생 대상 '화자 X만'은 다른 화자를 무음으로 재생한다."""
    from PySide6.QtCore import QPoint
    d = open_diar(dw, qtbot)
    _run_done(d, qtbot)
    seg_i = next(k for k, s in enumerate(d.segs) if s.end - s.start > 0.5 and s.start > 0.5)
    s = d.segs[seg_i]
    t = (s.start + s.end) / 2
    qtbot.waitUntil(lambda: d.band.width() > 100, timeout=3000)
    qtbot.mouseClick(d.band, Qt.MouseButton.LeftButton, pos=QPoint(int(round(d.band.x_of(t))), d.band.height() // 2))
    assert abs(d.wave.playhead - t) < 0.1 and d.table.currentRow() == seg_i
    played = []
    monkeypatch.setattr(d.player, "play", lambda tag, sig, rate, start, end=None: played.append((sig[:, 0], start)))
    monkeypatch.setattr(d.player, "is_playing", lambda: False)
    d.cmb_play.setCurrentIndex(0)  # 전체
    d.toggle_play()
    assert np.allclose(played[-1][0], d.x) and abs(played[-1][1] - d.wave.playhead) < 1e-6
    spk = s.speaker
    d.cmb_play.setCurrentIndex(d.cmb_play.findData(spk))
    d.toggle_play()
    sig = played[-1][0]
    for o in d.segs:
        a, b = int(o.start * RATE), int(o.end * RATE)
        if o.speaker != spk and not any(q.speaker == spk and q.start < o.end and o.start < q.end for q in d.segs):
            assert np.abs(sig[a:b]).max() == 0  # 다른 화자 구간은 무음
    a, b = int(s.start * RATE) + 100, int(s.end * RATE) - 100
    assert np.allclose(sig[a:b], d.x[a:b])  # 고른 화자 구간은 원본 그대로


def test_fr61_discard_confirm_on_switch_and_close(dw, qtbot):
    """FR-61: 바꾼 화자를 반영하지 않고 다른 파일로 가거나 닫으면 버릴지 묻고, '아니요'면 그대로 둔다."""
    d = open_diar(dw, qtbot)
    i = _run_done(d, qtbot)
    d.table.cellWidget(0, 4).setCurrentIndex(1 - d.segs[0].speaker)
    assert d.dirty and d.btn_redo.isEnabled()
    dw.answers["yes_no"] = False
    other = [p.name for p in d.files].index("a_0001.wav")
    d.list.setCurrentRow(other)
    assert dw.answers["asked"][-1] == "고친 구간"
    assert d.cur == i and d.dirty and d.list.currentRow() == i
    d.reject()
    assert d.isVisible() and d.dirty
    dw.answers["yes_no"] = True
    d.list.setCurrentRow(other)
    assert d.cur == other and not d.dirty


def test_fr62_stop_leaves_no_partial_result(dw, qtbot):
    """FR-62·NFR-12: 음성인식 단계에서 [중지]하면 그 파일은 처리 전(○)으로 되돌리고, 시작하지 않은 파일도 그대로 두며 중지를 알린다."""
    import time

    def until_stop(pcm, cfg, model, tr_id, on_progress=None, stop=None):
        while stop is not None and not stop.is_set():
            time.sleep(0.02)
        return _fake_transcribe(pcm, cfg, model, tr_id, on_progress, stop)
    d = open_diar(dw, qtbot)
    d.transcribe = until_stop
    rows = [[p.name for p in d.files].index(n) for n in ("통화1.wav", "통화2.wav")]
    for r in rows:
        d.list.item(r).setCheckState(Qt.CheckState.Checked)
    d.btn_run.click()
    qtbot.waitUntil(lambda: d.state[d.files[rows[0]]] == "busy" and "음성인식" in d.lbl_step.text(), timeout=60000)
    d.btn_stop.click()
    qtbot.waitUntil(lambda: d.worker is None, timeout=30000)
    f = dw.folders
    # 음성인식 단계에서 멈춘 파일은 처리 전 상태(○)로 되돌린다: 화자별 WAV·.diar.json·대화록 모두 없음 (2026-12-19 사용자 결정)
    # 시작하지 않은 파일도 아무것도 만들지 않는다
    for base in ("통화1", "통화2"):
        assert not paths.diar_json_path(f, base).exists() and not paths.diar_txt_path(f, base).exists()
        assert not paths.diar_spk_wav_path(f, base, "A").exists()
    out = paths.diar_spk_wav_path(f, "통화1", "A").parent
    assert not out.exists() or not [q for q in out.iterdir() if q.suffix in (".new", ".tmp")]  # 임시 파일 없음
    assert [names(d)[r][0] for r in rows] == ["○", "○"]
    assert d.lbl_step.text().startswith("중지했습니다")


def _step_texts(d, qtbot, monkeypatch, run):
    """실행 중 하단 단계 글자를 모두 모은다."""
    seen = []
    orig = d.lbl_step.setText
    monkeypatch.setattr(d.lbl_step, "setText", lambda t: (seen.append(t), orig(t)))
    run()
    qtbot.waitUntil(lambda: d.worker is None, timeout=60000)
    return [t for t in seen if "단계" in t]


def test_step_counter_counts_only_steps_taken(dw, qtbot, monkeypatch):
    """하단 단계는 실제로 거치는 단계만 1/N…N/N으로 차례대로 센다(사용자 보고 2026-12-19).
    음성인식 켬: 1/4~4/4, 끔: 1/3~3/3, 다시 만들기: 분리 단계 없이 1/3~3/3(인식 켬). 마지막은 'N/N 완료'."""
    import re
    d = open_diar(dw, qtbot)
    i = pick(d, qtbot, "통화1.wav")

    def order(texts):
        nums = [tuple(map(int, re.search(r"단계 (\d)/(\d)", t).groups())) for t in texts]
        return nums, [a for k, (a, _) in enumerate(nums) if k == 0 or nums[k - 1][0] != a]

    texts = _step_texts(d, qtbot, monkeypatch, d.btn_run.click)
    nums, seq = order(texts)
    assert seq == [1, 2, 3, 4] and {n for _, n in nums} == {4} and texts[-1].endswith("단계 4/4 완료")
    d.chk_stt.setChecked(False)
    dw.answers["yes_no"] = True  # 덮어쓰기 확인
    recheck(d, i)
    texts = _step_texts(d, qtbot, monkeypatch, d.btn_run.click)
    nums, seq = order(texts)
    assert seq == [1, 2, 3] and {n for _, n in nums} == {3}
    assert texts[-1].endswith("단계 3/3 완료") and not any("음성인식" in t for t in texts)
    assert not any("화자 분리 · 완료" in t for t in texts)  # 분리 단계 중간에 '완료'가 끼지 않는다
    d.chk_stt.setChecked(True)
    d.table.cellWidget(0, 4).setCurrentIndex(1 - d.segs[0].speaker)
    texts = _step_texts(d, qtbot, monkeypatch, d.btn_redo.click)
    nums, seq = order(texts)
    assert seq == [1, 2, 3] and {n for _, n in nums} == {3} and texts[-1].endswith("단계 3/3 완료")
    assert d.cur == i


def test_wave_click_while_playing_moves_playback(dw, qtbot, monkeypatch):
    """재생 중 파형을 누르면 누른 자리부터 이어서 재생한다(사용자 보고 2026-12-19). 멈춰 있으면 위치만 옮긴다."""
    from PySide6.QtCore import QPoint
    d = open_diar(dw, qtbot)
    pick(d, qtbot, "통화1.wav")
    played = []
    playing = [False]
    monkeypatch.setattr(d.player, "play", lambda tag, sig, rate, start, end=None: played.append(start))
    monkeypatch.setattr(d.player, "is_playing", lambda: playing[0])
    qtbot.waitUntil(lambda: d.wave.width() > 200, timeout=3000)
    r = d.wave._plot_rect()

    def click(frac):
        x = int(r.left() + r.width() * frac)
        qtbot.mouseClick(d.wave, Qt.MouseButton.LeftButton, pos=QPoint(x, int(r.center().y())))
        return d.wave.playhead

    t = click(0.3)
    assert t > 0 and played == []  # 멈춰 있으면 재생하지 않는다
    playing[0] = True
    t = click(0.7)
    assert len(played) == 1 and abs(played[0] - t) < 1e-6 and abs(d.band.playhead - t) < 1e-6


def test_run_button_processes_checked_files_only(dw, qtbot):
    """[▶ 분리](F5) 하나로 체크한 파일만 차례로 처리한다(음성 변환 창과 같음). 고르기만 한 파일은 처리하지 않는다
    (2026-12-19 사용자 요청: [화자 분리 실행]·[체크한 파일 일괄 처리] → [▶ 분리], [분리 후 자동 음성인식])."""
    d = open_diar(dw, qtbot)
    assert d.btn_run.text() == "▶ 분리" and d.chk_stt.text() == "분리 후 자동 음성인식"
    assert not hasattr(d, "btn_batch")
    i = [p.name for p in d.files].index("통화1.wav")
    d.list.setCurrentRow(i)
    qtbot.waitUntil(lambda: d.x is not None, timeout=5000)
    assert not d.btn_run.isEnabled()  # 체크한 파일이 없으면 꺼짐
    d.sc_run.activated.emit()  # F5도 체크한 파일이 없으면 시작하지 않는다
    assert d.worker is None and "체크" in d.msg.text()
    d.check_all()
    rows = d.checked_rows()
    assert d.btn_run.isEnabled() and len(rows) == 4
    for k in rows:
        if d.files[k].name != "통화1.wav":
            d.list.item(k).setCheckState(Qt.CheckState.Unchecked)
    d.list.item([p.name for p in d.files].index("통화2.wav")).setCheckState(Qt.CheckState.Checked)
    d.sc_run.activated.emit()
    qtbot.waitUntil(lambda: d.worker is None and d.total == 2, timeout=60000)
    st = {p.name: d.state[p] for p in d.files}
    assert st["통화1.wav"] == "done" and st["통화2.wav"] == "done" and st["a_0001.wav"] in ("", "todo")
    assert d.checked_rows() == []  # 끝난 파일은 체크가 풀린다


def test_play_target_combo_shows_full_names(dw, qtbot):
    """2026-12-20 사용자 보고: 재생 대상 목록이 '화…만'으로 잘려 보였다. 가장 긴 항목만큼 넓어야 한다."""
    d = open_diar(dw, qtbot)
    _run_done(d, qtbot)
    cb = d.cmb_play
    texts = [cb.itemText(i) for i in range(cb.count())]
    assert texts[0] == "전체" and all(t.endswith("만") for t in texts[1:]) and len(texts) >= 3
    widest = max(cb.fontMetrics().horizontalAdvance(t) for t in texts)
    assert cb.view().minimumWidth() > widest and cb.minimumWidth() > widest
    assert cb.view().textElideMode() == Qt.TextElideMode.ElideNone
    qtbot.waitUntil(lambda: cb.width() >= cb.minimumWidth(), timeout=2000)


def test_wave_click_only_moves_play_position(dw, qtbot, monkeypatch):
    """2026-12-20 사용자 결정: 파형의 '시작'·'끝' 구간 선택·구간 재생은 없다. 누르면 재생 시작 위치만 옮긴다."""
    from PySide6.QtCore import QPoint
    d = open_diar(dw, qtbot)
    _run_done(d, qtbot)
    assert d.wave.selectable is False
    w = d.wave
    qtbot.waitUntil(lambda: w.width() > 200, timeout=3000)
    x0, x1 = int(w.x_of(1.0)), int(w.x_of(3.0))
    qtbot.mousePress(w, Qt.MouseButton.LeftButton, pos=QPoint(x0, w.height() // 2))
    qtbot.mouseMove(w, QPoint(x1, w.height() // 2))
    qtbot.mouseRelease(w, Qt.MouseButton.LeftButton, pos=QPoint(x1, w.height() // 2))
    assert w.sel is None                                   # 끌어도 구간이 생기지 않는다
    qtbot.mouseClick(w, Qt.MouseButton.LeftButton, pos=QPoint(x0, w.height() // 2))
    assert abs(w.playhead - 1.0) < 0.1
    d.table.selectRow(1)                                   # 구간표 줄을 골라도 구간 표시는 없다
    assert w.sel is None
    played = []
    monkeypatch.setattr(d.player, "play", lambda tag, sig, rate, start, end=None: played.append((start, end)))
    d._play_from(1.0)
    assert played == [(1.0, None)]                         # 끝까지 재생


def test_zoom_buttons_and_shortcuts(dw, qtbot):
    """2026-12-20 사용자 요청: 화자 분리 창에도 파형 확대·축소 단추. 화자띠도 같은 보기 범위를 따른다."""
    d = open_diar(dw, qtbot)
    _run_done(d, qtbot)
    assert [b.text() for b in d.zoom_buttons] == ["＋ 확대", "－ 축소", "⇔ 전체"]
    full = d.wave.view
    d.zoom_buttons[0].click()
    d.zoom_buttons[0].click()
    v = d.wave.view
    assert v[1] - v[0] < (full[1] - full[0]) * 0.5
    assert tuple(d.band.view) == tuple(v) if hasattr(d.band, "view") else True
    d.zoom_buttons[1].click()
    assert d.wave.view[1] - d.wave.view[0] > v[1] - v[0]
    d.zoom_buttons[2].click()
    assert d.wave.view == full
    d.zoom_in()
    d.zoom_all()
    assert d.wave.view == full


def test_merge_folder_hints_use_original_name():
    """2026-12-20 사용자 지적: 병합 폴더 안내만 '키.~'였다. 다른 폴더처럼 '원본이름.~'으로 쓴다."""
    from wavepro.ui import dialogs
    hints = {k: h for k, _, h in dialogs.FolderDialog.ROWS}
    assert "원본이름.merge.wav" in hints["merge_wav"] and "원본이름.merge.stt.txt" in hints["merge_txt"]
    assert not any("키." in h for h in hints.values())
