"""화자 분리 창 화면 시험: 가짜 디코더·가짜 음성인식을 주입해 서버·Qt 디코더 없이 흐름을 확인한다."""
import json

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
    (src / "통화2.mp3").write_bytes(b"ok")
    (src / "깨짐.m4a").write_bytes(b"FAIL")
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


def pick(d, qtbot, name):
    i = [p.name for p in d.files].index(name)
    d.list.setCurrentRow(i)
    qtbot.waitUntil(lambda: d.x is not None, timeout=5000)
    return i


def test_menu_f9_lists_wav_mp3_m4a(dw, qtbot):
    assert dw.act_diar.shortcut().toString() == "F9"
    d = open_diar(dw, qtbot)
    assert [p.name for p in d.files] == ["a_0001.wav", "깨짐.m4a", "통화1.wav", "통화2.mp3"]
    assert all(t.startswith("○") for t in names(d))
    assert d.cmb_n.currentData() == 2 and d.chk_stt.isChecked()
    assert "diar-wav" in d.lbl_out.text() and "diar-stt" in d.lbl_out.text()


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


def test_batch_mp3_without_stt_and_failure(dw, qtbot):
    d = open_diar(dw, qtbot)
    d.chk_stt.setChecked(False)
    assert config.load()["diar"]["stt"] is False  # 옵션은 저장된다
    for n in ("통화2.mp3", "깨짐.m4a"):
        d.list.item([p.name for p in d.files].index(n)).setCheckState(Qt.CheckState.Checked)
    assert d.btn_batch.isEnabled()
    d.btn_batch.click()
    qtbot.waitUntil(lambda: d.worker is None, timeout=60000)
    st = {p.name: d.state[p] for p in d.files}
    assert st["통화2.mp3"] == "split" and st["깨짐.m4a"].startswith("fail")
    assert paths.diar_spk_wav_path(dw.folders, "통화2.mp3", "A").is_file()
    assert "실패 1개" in d.lbl_step.text() and "손상" in d.msg.text()
    assert d.checked_rows() == []


def test_overwrite_asks_and_no_keeps(dw, qtbot):
    d = open_diar(dw, qtbot)
    i = pick(d, qtbot, "통화1.wav")
    d.btn_run.click()
    qtbot.waitUntil(lambda: d.worker is None and d.state[d.files[i]] == "done", timeout=60000)
    dw.answers["yes_no"] = False
    d.btn_run.click()
    assert dw.answers["asked"][-1] == "덮어쓰기 확인" and d.worker is None


def test_stt_without_key_is_refused(dw, qtbot):
    dw.cfg["stt"]["api_key"] = ""
    d = open_diar(dw, qtbot)
    pick(d, qtbot, "통화1.wav")
    d.btn_run.click()
    assert d.worker is None and d.msg.text().startswith("✕") and "분리 후 음성인식" in d.msg.text()


def test_search_filters_list(dw, qtbot):
    d = open_diar(dw, qtbot)
    d.ed_search.setText("통화")
    hidden = [d.list.item(i).isHidden() for i in range(d.list.count())]
    assert hidden == [True, True, False, False]


def test_real_run_uses_qt_decoder_for_mp3_waveform(dw, qtbot, monkeypatch):
    """P4 DM-1: 실제 실행처럼 decode가 None이어도 mp3·m4a 파형을 Qt 디코더로 읽는다."""
    monkeypatch.setattr(diar_window, "qt_decode", fake_decode)
    d = open_diar(dw, qtbot)
    d.decode = None
    pick(d, qtbot, "통화2.mp3")
    assert d.x is not None and "통화2.mp3 ·" in d.lbl_file.text() and "✕" not in d.lbl_file.text()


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
    d.btn_run.click()
    assert dw.answers["asked"][-1] == "덮어쓰기 확인" and d.worker is None


def test_name_clash_is_marked_and_not_processed(dw, qtbot):
    """P4 dm-7: 결과 이름 바탕이 같은 x.mp3와 x.mp3.wav는 뒤 파일을 ⚠로 표시하고 처리하지 않는다."""
    wavio.write(dw.src_dir / "통화2.mp3.wav", X[:, None], RATE, 2)
    d = open_diar(dw, qtbot)
    assert len(d.conflict) == 1
    p = next(iter(d.conflict))
    i = d.files.index(p)
    it = d.list.item(i)
    assert it.text().startswith("⚠") and "이름 겹침" in it.toolTip()
    assert not it.flags() & Qt.ItemFlag.ItemIsUserCheckable
    d._start([i])
    assert d.worker is None and d.msg.text().startswith("✕") and "이름 겹침" in d.msg.text()
    assert not paths.diar_json_path(dw.folders, paths.diar_base(p)).exists()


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
    assert config.load()["diar"] == {"n_speakers": 3, "stt": True}
    for bad in ({"n_speakers": 99, "stt": "예"}, {"n_speakers": -1}, {"n_speakers": True, "stt": 1},
                {"n_speakers": "2"}, "망가짐", None):
        assert config.diar_options({"diar": bad}) == {"n_speakers": 0, "stt": True}, bad
    assert config.diar_options({}) == {"n_speakers": 0, "stt": True}
    assert config.diar_options({"diar": {"n_speakers": 6, "stt": False}}) == {"n_speakers": 6, "stt": False}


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
    rows = [[p.name for p in d.files].index(n) for n in ("통화1.wav", "통화2.mp3")]
    for r in rows:
        d.list.item(r).setCheckState(Qt.CheckState.Checked)
    d.btn_batch.click()
    qtbot.waitUntil(lambda: d.state[d.files[rows[0]]] == "busy" and "음성인식" in d.lbl_step.text(), timeout=60000)
    d.btn_stop.click()
    qtbot.waitUntil(lambda: d.worker is None, timeout=30000)
    f = dw.folders
    # 음성인식 단계에서 멈춘 파일은 처리 전 상태(○)로 되돌린다: 화자별 WAV·.diar.json·대화록 모두 없음 (2026-12-19 사용자 결정)
    # 시작하지 않은 파일도 아무것도 만들지 않는다
    for base in ("통화1", "통화2.mp3"):
        assert not paths.diar_json_path(f, base).exists() and not paths.diar_txt_path(f, base).exists()
        assert not paths.diar_spk_wav_path(f, base, "A").exists()
    out = paths.diar_spk_wav_path(f, "통화1", "A").parent
    assert not out.exists() or not [q for q in out.iterdir() if q.suffix in (".new", ".tmp")]  # 임시 파일 없음
    assert [names(d)[r][0] for r in rows] == ["○", "○"]
    assert d.lbl_step.text().startswith("중지했습니다")
