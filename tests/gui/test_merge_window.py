"""대화 병합 창 화면 시험 (FR-31~FR-46): 서버 없이 FakeWorker로 인식한다."""
import json
import time

import numpy as np
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox

from tests.gui.test_main_window import FakeWorker
from wavepro import config, paths
from wavepro.audio import wavio
from wavepro.stt import dialog
from wavepro.paths import Folders
from wavepro.ui import dialogs, merge_window
from wavepro.ui.main_window import MainWindow


class SlowWorker(FakeWorker):
    """오래 걸리는 인식. 중지하면 실제 작업자처럼 곧 '사용자 중지'로 끝난다."""

    def start(self):
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._finish)
        self._timer.start(5000)

    def cancel(self):
        self._cancel = True
        self._timer.start(10)


@pytest.fixture
def mw(qtbot, tmp_path, monkeypatch, speech_wav):
    """원본 폴더: 일반 파일 1개, 완전한 쌍 k1·k2, 짝 없는 k3(tx만)."""
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "wavepro.json")
    src = tmp_path / "녹취 폴더"
    speech_wav("a_0001.wav", dur=3.0, folder=src)
    for name in ("k1_rx.wav", "k1_tx.wav", "k2_rx.wav", "k2_tx.wav", "k3_tx.wav"):
        speech_wav(name, dur=6.0, folder=src)
    FakeWorker.reply = ("인식된 문장입니다", "")
    FakeWorker.calls = []
    cfg = config.load()
    cfg.update({"stt": {"server": {"scheme": "ws", "host": "127.0.0.1", "port": 1}, "api_key": "KEY12345"},
                "folders": {"src": str(src)}})
    w = MainWindow(cfg, stt_factory=FakeWorker)
    qtbot.addWidget(w)
    w.show()
    qtbot.waitUntil(lambda: w.audio is not None, timeout=3000)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Discard)
    answers = {"yes_no": True, "save": "discard", "asked": []}

    def yes_no(parent, title, text, yes_text):
        answers["asked"].append(title)
        return answers["yes_no"]

    def save(parent, title, text):
        answers["asked"].append(title)
        return answers["save"]
    monkeypatch.setattr(merge_window, "ask_yes_no", yes_no)
    monkeypatch.setattr(merge_window, "ask_save", save)
    w.answers = answers
    yield w
    d = w.merge_dlg
    if d is not None and d.job is not None:
        d.job.cancel()
    for x in list(w._workers):
        x.wait(3000)


def no_dialog_record(f, key):
    """처리 중 멈춘 쌍: 기록에는 보정값만 있고 단어·발화가 없다 (ND-1). 기록이 아예 없어도 된다."""
    rec = paths.load_merge_record(f, key)
    return rec is None or (not rec.get("utterances") and not rec.get("words"))


def open_merge(w, qtbot):
    w.open_merge()
    d = w.merge_dlg
    qtbot.waitUntil(lambda: d.isVisible(), timeout=2000)
    return d


def pick(d, key):
    i = [e.key for e in d.entries].index(key)
    assert d.select_pair(i)
    return i


def run(d, qtbot, timeout=8000):
    d.run_pair()
    qtbot.waitUntil(lambda: d.job is None, timeout=timeout)


def test_menu_f7_opens_modal_with_pairs(mw, qtbot):
    acts = [a.text() for a in mw.menuBar().actions()]
    assert acts.index("대화병합(&M)") == acts.index("자동분할생성(&A)") + 1     # [자동분할생성] 바로 오른쪽
    assert mw.act_merge.shortcut().toString() == "F7"
    d = open_merge(mw, qtbot)
    assert d.isModal()
    assert [e.key for e in d.entries] == ["k1", "k2", "k3"]
    assert [d.state_of(e) for e in d.entries] == ["todo", "todo", "nopair"]
    assert "짝 없음" in d.pair_list.item(2).text() and "_rx.wav 없음" in d.pair_list.item(2).text()
    pick(d, "k3")
    assert not d.btn_run.isEnabled() and not d.btn_rerec.isEnabled() and not d.offset_edit.isEnabled()
    assert d.wave_stack["cust"].currentIndex() == 1                         # 없는 채널 칸 경고
    pick(d, "k1")
    assert d.btn_run.isEnabled() and not d.btn_rerec.isEnabled()         # 미처리 쌍은 [다시 인식] 끔 (D-02)
    assert d.waves["cust"].duration == pytest.approx(6.0) and d.waves["agent"].duration == pytest.approx(6.0)


def test_requires_source_folder(mw, qtbot):
    mw.folders = Folders()
    mw.open_merge()
    assert mw.merge_dlg is None and "원본 음성 폴더를 먼저 지정" in mw.st_msg.text()


def test_main_src_dirty_asks_and_cancel_keeps_closed(mw, qtbot):
    mw.src_text.setPlainText("고친 글")
    assert mw.src_dirty
    mw.answers["save"] = "cancel"
    mw.open_merge()
    assert mw.merge_dlg is None and mw.answers["asked"] == ["대화 병합 창 열기"]
    mw.answers["save"] = "discard"
    open_merge(mw, qtbot)
    assert not mw.src_dirty


def test_d08_opened_rx_file_selects_its_pair(mw, qtbot):
    mw.load_index([p.name for p in mw.sources].index("k2_tx.wav"), ask=False)
    d = open_merge(mw, qtbot)
    assert d.entries[d.cur].key == "k2"


def test_run_pair_writes_files_and_shows_tabs(mw, qtbot):
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    f = mw.folders
    assert len(FakeWorker.calls) == 2                                      # 고객 → 상담사 차례로 인식
    assert all(c.cfg["result"]["word_alignment"] for c in FakeWorker.calls)
    wav = wavio.read_info(paths.merge_wav_path(f, "k1"))
    assert (wav.channels, wav.rate, wav.sampwidth) == (1, 8000, 2)            # 기본값: 생성·모노 (FR-47, v0.3.0)
    text = paths.merge_txt_path(f, "k1").read_text(encoding="utf-8")
    lines = text.splitlines()
    assert lines[0] == "[00:00.00] 고객: w0" and lines[1] == "[00:00.00] 상담사: w0"   # 같은 시각이면 고객 먼저
    rec = json.loads(paths.merge_json_path(f, "k1").read_text(encoding="utf-8"))
    assert rec["offset_ms"] == 0 and len(rec["words"]) == 24
    assert paths.read_text(paths.full_stt_path(f, "k1_rx")) == "인식된 문장입니다"        # 메인 ②와 같은 파일
    assert d.state_of(d.entries[0]) == "done" and d.pair_list.item(0).text().startswith("✔")
    assert d.tabs.currentIndex() == 0 and d.dialog_text.toPlainText() == text
    assert d.ch_text["cust"].toPlainText() == "인식된 문장입니다" and d.ch_text["cust"].isReadOnly()
    assert "병합 완료" in d.res_badge.text() and d.btn_rerec.isEnabled()
    assert not any(p.name.endswith(".tmp") for p in f.merge_wav_dir.iterdir())
    # 원본 rx/tx는 바뀌지 않는다 (NFR-09)
    assert wavio.read_info(d.entries[0].rx).channels == 1


def test_rerun_reuses_channel_results_no_server(mw, qtbot):
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    n = len(FakeWorker.calls)
    mw.answers["yes_no"] = False                                          # 다시 병합 거절 → 파일 변경 없음
    before = paths.merge_wav_path(mw.folders, "k1").stat().st_mtime_ns
    d.run_pair()
    assert d.job is None and paths.merge_wav_path(mw.folders, "k1").stat().st_mtime_ns == before
    mw.answers["yes_no"] = True
    d.offset_edit.setText("500")
    assert d.offset_badge.isVisibleTo(d)                                  # 보정 변경됨(다시 병합 필요)
    assert d.waves["agent"].duration == pytest.approx(6.5)                   # 상담사 파형이 오른쪽으로 이동
    run(d, qtbot)
    assert len(FakeWorker.calls) == n                                     # 채널 결과 재사용, 서버 요청 0회
    rec = paths.load_merge_record(mw.folders, "k1")
    assert rec["offset_ms"] == 500
    lines = d.dialog_text.toPlainText().splitlines()
    assert lines[0] == "[00:00.00] 고객: w0 w1" and lines[1] == "[00:00.50] 상담사: w0"   # 상담사 w0이 0.50초 뒤로
    assert not d.offset_badge.isVisibleTo(d)


def test_invalid_offset_blocks_run(mw, qtbot):
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    d.offset_edit.setText("6000")
    assert not d.btn_run.isEnabled() and "정수만" in d.lbl_offset_hint.text()
    d.offset_edit.setText("-120")
    assert d.btn_run.isEnabled()


def test_edit_and_ctrl_s_saves_only_txt(mw, qtbot):
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    f = mw.folders
    js = paths.merge_json_path(f, "k1").read_bytes()
    d.dialog_text.setPlainText("[00:00.00] 고객: 고친 문장")
    assert d.dirty and d.btn_save.isEnabled() and "수정됨" in d.res_badge.text()
    d._sc["Ctrl+S"].activated.emit()
    assert not d.dirty and not d.btn_save.isEnabled()
    assert paths.merge_txt_path(f, "k1").read_text(encoding="utf-8") == "[00:00.00] 고객: 고친 문장\n"
    assert paths.merge_json_path(f, "k1").read_bytes() == js
    assert "고쳐 저장함" in d.res_badge.text()


def test_dirty_dialog_asks_before_switching_pair(mw, qtbot):
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    d.dialog_text.setPlainText("고침")
    mw.answers["save"] = "cancel"
    assert not d.select_pair(1) and d.entries[d.cur].key == "k1"
    mw.answers["save"] = "discard"
    assert d.select_pair(1) and d.entries[d.cur].key == "k2"


def test_line_click_moves_playhead(mw, qtbot):
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    k = next(i for i, t in enumerate(d._line_times) if t and t > 2)
    assert d.click_line(k)
    assert d.waves["cust"].playhead == pytest.approx(d._line_times[k]) == d.waves["agent"].playhead
    d.dialog_text.setPlainText("시각 없는 줄\n" + d.dialog_text.toPlainText())
    before = d.waves["cust"].playhead
    assert not d.click_line(0) and d.waves["cust"].playhead == before


def test_waveforms_zoom_in_sync(mw, qtbot):
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    d.waves["cust"].set_view(1.0, 2.0)
    assert d.waves["agent"].view == pytest.approx((1.0, 2.0))
    d.zoom_all()
    assert d.waves["agent"].view == pytest.approx((0.0, 6.0))


def test_target_switch_updates_tags(mw, qtbot):
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    d._sc["Ctrl+2"].activated.emit()
    assert d.target == "cust" and "소리 끔" in d.tags["agent"].text() and "소리 끔" not in d.tags["cust"].text()
    assert d._signal().shape[1] == 1
    d._sc["Ctrl+1"].activated.emit()
    assert d.target == "both" and d._signal().shape[1] == 2


def test_rerecognize_confirms_and_overwrites(mw, qtbot):
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    n = len(FakeWorker.calls)
    mw.answers["yes_no"] = False
    d.rerecognize()
    assert d.job is None and len(FakeWorker.calls) == n
    mw.answers["yes_no"] = True
    FakeWorker.reply = ("새 인식", "")
    d.rerecognize()
    qtbot.waitUntil(lambda: d.job is None, timeout=8000)
    assert len(FakeWorker.calls) == n + 2
    assert paths.read_text(paths.full_stt_path(mw.folders, "k1_tx")) == "새 인식"


def test_rerecognize_failure_keeps_files(mw, qtbot):
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    f = mw.folders
    old = paths.read_text(paths.full_stt_path(f, "k1_rx")), paths.read_text(paths.merge_txt_path(f, "k1"))
    FakeWorker.reply = (None, "서버 오류 500")
    d.rerecognize()
    qtbot.waitUntil(lambda: d.job is None, timeout=8000)
    # [다시 인식]이 실패하면 채널 결과와 대화록을 그대로 두고 ✔ 유지 (FR-37)
    assert (paths.read_text(paths.full_stt_path(f, "k1_rx")), paths.read_text(paths.merge_txt_path(f, "k1"))) == old
    assert paths.merge_done(f, "k1") and d.state_of(d.entries[0]) == "done"
    assert "실패" in d.msg.text() and "서버 오류 500" in d.msg.text()


def test_nowords_channel_single_asks(mw, qtbot):
    f = mw.folders
    paths.write_text(paths.full_stt_path(f, "k1_rx"), "메인에서 고친 문장")
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    mw.answers["yes_no"] = False
    d.run_pair()
    assert d.job is None and "단어 시간 없는 채널 결과" in mw.answers["asked"]
    assert paths.read_text(paths.full_stt_path(f, "k1_rx")) == "메인에서 고친 문장"
    assert not paths.merge_wav_path(f, "k1").exists()
    mw.answers["yes_no"] = True
    run(d, qtbot)
    assert paths.read_text(paths.full_stt_path(f, "k1_rx")) == "인식된 문장입니다" and paths.merge_done(f, "k1")


def test_batch_todo_only_and_failure_continues(mw, qtbot, monkeypatch):
    f = mw.folders
    paths.write_text(paths.full_stt_path(f, "k1_rx"), "단어 시간 없음")      # k1은 실패, k2는 계속
    d = open_merge(mw, qtbot)
    monkeypatch.setattr(d, "choose_batch_mode", lambda *a: "todo")
    d._sc["Ctrl+Shift+F5"].activated.emit()
    assert d.batch_bar.isVisibleTo(d) and not d.btn_run.isEnabled() and not d.pair_list.isEnabled()
    qtbot.waitUntil(lambda: d.job is None, timeout=8000)
    r = d.last_batch_result
    assert r["ok"] == ["k2"] and r["skipped"] == [("k3", "짝 없음")]
    assert r["failed"][0][0] == "k1" and "단어 시간 없음" in r["failed"][0][1]
    assert paths.read_text(paths.full_stt_path(f, "k1_rx")) == "단어 시간 없음"   # 덮어쓰지 않음
    assert not paths.merge_done(f, "k1") and paths.merge_done(f, "k2")
    assert d.result_dialog.isVisible() and "실패 1" in d.result_dialog.badges["failed"].text()
    assert not d.batch_bar.isVisibleTo(d) and d.pair_list.isEnabled()
    # 다시 미처리만: k2는 이미 처리함으로 건너뜀
    d.result_dialog.accept()
    paths.full_stt_path(f, "k1_rx").unlink()
    d.start_batch()
    qtbot.waitUntil(lambda: d.job is None, timeout=8000)
    assert d.last_batch_result["ok"] == ["k1"] and ("k2", "이미 처리함") in d.last_batch_result["skipped"]


def test_batch_all_asks_once(mw, qtbot, monkeypatch):
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    monkeypatch.setattr(d, "choose_batch_mode", lambda *a: "all")
    mw.answers["asked"].clear()
    mw.answers["yes_no"] = False
    d.start_batch()
    assert d.job is None and mw.answers["asked"] == ["처리한 쌍도 다시 처리"]
    mw.answers["yes_no"] = True
    d.start_batch()
    qtbot.waitUntil(lambda: d.job is None, timeout=8000)
    assert d.last_batch_result["ok"] == ["k1", "k2"]
    assert mw.answers["asked"].count("처리한 쌍도 다시 처리") == 2            # 쌍마다 묻지 않음


def test_batch_stop_within_one_second(mw, qtbot, monkeypatch):
    mw.stt_factory = SlowWorker
    d = open_merge(mw, qtbot)
    monkeypatch.setattr(d, "choose_batch_mode", lambda *a: "todo")
    d.start_batch()
    qtbot.waitUntil(lambda: len(FakeWorker.calls) >= 1, timeout=5000)
    t0 = time.monotonic()
    d.btn_stop.click()
    qtbot.waitUntil(lambda: d.job is None, timeout=1000)
    assert time.monotonic() - t0 < 1.0
    r = d.last_batch_result
    assert r["stopped"] and r["ok"] == [] and r["not_done"] == ["k1", "k2"]
    f = mw.folders
    assert not paths.merge_txt_path(f, "k1").exists() and no_dialog_record(f, "k1")
    assert d.state_of(d.entries[0]) == "todo"
    for folder in (f.merge_wav_dir, f.full_dir):
        if folder.is_dir():
            assert not any(p.name.endswith(".tmp") for p in folder.iterdir())
            for p in folder.glob("*.wav"):
                wavio.read_info(p)                                          # 다시 읽을 수 있다
    assert "처리하지 않음 2" in d.result_dialog.badges["not_done"].text()


def test_close_while_busy_asks(mw, qtbot):
    mw.stt_factory = SlowWorker
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    d.run_pair()
    qtbot.waitUntil(lambda: len(FakeWorker.calls) >= 1, timeout=5000)
    assert d.btn_run.text() == "■ 인식 중지"
    mw.answers["yes_no"] = False
    d.reject()
    assert d.isVisible() and d.job is not None                            # 거절하면 계속 처리
    mw.answers["yes_no"] = True
    d.reject()
    assert not d.isVisible() and d.job is None
    assert not paths.merge_txt_path(mw.folders, "k1").exists()


def test_close_refreshes_main_list_and_src(mw, qtbot):
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    d.reject()
    qtbot.waitUntil(lambda: not d.isVisible(), timeout=2000)
    names = [p.name for p in mw.sources]
    assert "k1.merge.wav" not in names
    txt = {n: mw.file_list.item(i).text() for i, n in enumerate(names)}
    assert txt["k1_rx.wav"].endswith("병합 ✔") and txt["k1_tx.wav"].endswith("병합 ✔")
    assert txt["k2_rx.wav"].endswith("병합 ○") and "병합" not in txt["k3_tx.wav"] and "병합" not in txt["a_0001.wav"]
    assert "대화 병합 창을 닫았습니다" in mw.st_msg.text()
    mw.load_index(names.index("k1_rx.wav"), ask=False)                    # 메인 ②에 채널 결과가 그대로 (FR-09)
    assert mw.src_text.toPlainText() == "인식된 문장입니다" and len(mw.meta["words"]) == 12


def test_merge_folder_conflict_blocks(mw, qtbot):
    mw.folders = Folders(src=mw.folders.src, merge_wav=str(mw.folders.wav_dir))
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    d.run_pair()
    assert d.job is None and "병합 폴더는" in d.msg.text()
    assert not paths.merge_wav_path(mw.folders, "k1").exists()


def test_folder_dialog_merge_rows_and_conflict(qtbot, tmp_path):
    dlg = dialogs.FolderDialog(Folders(src=str(tmp_path)), None)
    qtbot.addWidget(dlg)
    assert dlg.edits["merge_wav"].placeholderText() == f"비우면: {tmp_path}\\merge-wav"
    assert dlg.edits["merge_txt"].placeholderText() == f"비우면: {tmp_path}\\merge-stt"
    dlg.edits["merge_wav"].setText(str(tmp_path / "auto-part-wav"))
    dlg.accept()
    assert dlg.result() == 0 and dlg.edits["merge_wav"].property("error") and dlg.edits["auto_wav"].property("error")
    assert paths.MERGE_CONFLICT_MESSAGE == dlg.hints["merge_txt"][0].text()
    dlg.edits["merge_wav"].setText(str(tmp_path / "M"))
    dlg.accept()
    assert dlg.result() == 1 and dlg.folders().merge_wav_dir == tmp_path / "M"


def test_help_lists_f7_and_merge_keys():
    keys = [k for k, _ in dialogs.SHORTCUTS]
    assert "F7" in keys
    mk = [k for k, _ in dialogs.MERGE_SHORTCUTS]
    for k in ("F5", "Ctrl+F5", "Ctrl+Shift+F5", "Ctrl+S", "Space", "Ctrl+1 / 2 / 3", "Esc"):
        assert k in mk


# ================= P4 되돌림 보강 (DM-1, DM-2, dm-1~dm-8) =================
from tests.unit.test_merge import BROKEN_RIFF


def test_dm1_stop_on_remerge_leaves_pair_unprocessed(mw, qtbot):
    """처리한 쌍을 보정을 바꿔 다시 병합하다 중지하면 옛 대화록·기록이 남지 않아 ○ 미처리 (FR-45)."""
    f = mw.folders
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    for side in ("rx", "tx"):                                             # 다시 인식이 필요하게 만든다
        paths.full_stt_path(f, f"k1_{side}").unlink()
        paths.meta_path(f, f"k1_{side}").unlink()
    mw.stt_factory = SlowWorker
    d.offset_edit.setText("500")
    mw.answers["asked"].clear()
    d.run_pair()
    assert mw.answers["asked"] == ["다시 병합"]
    qtbot.waitUntil(lambda: len(FakeWorker.calls) >= 3, timeout=5000)
    d.run_or_stop()                                                       # [■ 인식 중지]
    qtbot.waitUntil(lambda: d.job is None, timeout=1000)
    assert not paths.merge_txt_path(f, "k1").exists() and no_dialog_record(f, "k1")
    assert d.state_of(d.entries[0]) == "todo" and d.pair_list.item(0).text().startswith("○")
    assert "인식을 중지했습니다" in d.msg.text()                            # 보정 변경 안내에 덮이지 않음 (dm-4)
    assert "○ 결과 없음" in d.res_badge.text()


def test_dm1_batch_reprocess_failure_unprocessed(mw, qtbot, monkeypatch):
    f = mw.folders
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    paths.full_stt_path(f, "k1_tx").unlink()
    paths.meta_path(f, "k1_tx").unlink()
    FakeWorker.reply = (None, "서버 오류 500")
    monkeypatch.setattr(d, "choose_batch_mode", lambda *a: "all")
    d.start_batch()
    qtbot.waitUntil(lambda: d.job is None, timeout=8000)
    r = d.last_batch_result
    assert [k for k, _ in r["failed"]] == ["k1", "k2"] and "서버 오류 500" in r["failed"][0][1]
    assert not paths.merge_done(f, "k1") and no_dialog_record(f, "k1")
    assert paths.read_text(paths.full_stt_path(f, "k1_rx")) == "인식된 문장입니다"   # 성공했던 채널 결과는 남김


def test_dm2_text_without_words_fails(mw, qtbot, monkeypatch):
    f = mw.folders
    monkeypatch.setattr(FakeWorker, "words", [])
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    assert not paths.merge_done(f, "k1") and not paths.merge_txt_path(f, "k1").exists()
    assert "단어 시간 없음" in d.msg.text() and d.state_of(d.entries[0]) == "todo"
    assert not paths.full_stt_path(f, "k1_rx").exists()                   # 실패한 채널 결과는 저장하지 않음
    monkeypatch.setattr(d, "choose_batch_mode", lambda *a: "todo")
    d.start_batch()
    qtbot.waitUntil(lambda: d.job is None, timeout=8000)
    r = d.last_batch_result
    assert r["ok"] == [] and all("단어 시간 없음" in why for _, why in r["failed"]) and len(r["failed"]) == 2


def test_dm2_silent_channels_are_ok(mw, qtbot, monkeypatch):
    monkeypatch.setattr(FakeWorker, "words", [])
    FakeWorker.reply = ("", "")
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    assert paths.merge_done(mw.folders, "k1") and d.dialog_text.toPlainText() == ""
    assert "문장 없음" in d.msg.text() and "문장 없음" in d.res_badge.text()


def test_dm2_dm3_note_names_and_todo_readonly(mw, qtbot):
    d = open_merge(mw, qtbot)
    pick(d, "k2")
    assert "k2_rx.wav" in d.ch_note["cust"].text() and "k2_tx.wav" in d.ch_note["agent"].text()
    assert "{키}" not in d.ch_note["cust"].text()
    assert d.dialog_text.isReadOnly()                                      # 미처리 쌍은 대화록 편집 금지
    d.dirty = True
    assert not d.save_dialog() and not paths.merge_txt_path(mw.folders, "k2").exists()
    d.dirty = False
    run(d, qtbot)
    assert not d.dialog_text.isReadOnly()


class FakePlay:
    """재생 장치 없이 Player 동작을 흉내 낸다: play 호출을 기록하고, stop은 stopped 신호를 바로 보낸다."""

    def __init__(self, player):
        self.player, self.playing, self.calls, self.pos = player, False, [], 0.0

    def play(self, tag, samples, rate, start_s=0.0, end_s=None):
        self.calls.append((samples.shape[1], round(start_s, 3)))
        self.playing, self.pos = True, start_s
        return True

    def stop(self):
        if self.playing:
            self.playing = False
            self.player.stopped.emit("merge", self.pos)

    def is_playing(self, tag=None):
        return self.playing

    def current(self):
        return self.pos


@pytest.fixture
def fake_play(monkeypatch):
    def install(d):
        fp = FakePlay(d.player)
        for name in ("play", "stop", "is_playing", "current"):
            monkeypatch.setattr(d.player, name, getattr(fp, name))
        return fp
    return install


def test_fr42_target_switch_continues_at_same_position(mw, qtbot, fake_play):
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    fp = fake_play(d)
    d.toggle_play()
    assert fp.calls == [(2, 0.0)] and d.btn_play.text() == "❚❚ 일시정지"
    fp.pos = 2.5
    d.player.position.emit("merge", 2.5)
    d._sc["Ctrl+3"].activated.emit()                                       # 상담사만으로 바꿔 이어 재생
    assert fp.calls[-1] == (1, 2.5) and fp.playing
    d.toggle_play()                                                        # 일시정지: 위치 유지
    assert not fp.playing and d._playhead() == pytest.approx(2.5)
    d.stop_play()
    assert d._playhead() == 0.0                                            # ■ 정지는 처음으로 (D-05)


def test_fr43_current_line_highlight_while_playing(mw, qtbot, fake_play):
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    fake_play(d)
    d.toggle_play()
    d.player.position.emit("merge", 1.2)
    k = d._cur_line
    assert d._line_times[k] == 1.0 and d._line_times[k - 1] == 1.0 and d._line_times[k + 1] == 1.5  # 시각 ≤ 재생 위치인 마지막 줄
    assert k == max(i for i, t in enumerate(d._line_times) if t is not None and t <= 1.2)
    assert d.dialog_text.extraSelections() and d.dialog_text.cur_line == k
    assert DialogEditSpeaker(d, k) in ("cust", "agent")


def DialogEditSpeaker(d, k):
    return d.dialog_text.speaker_of(d.dialog_text.document().findBlockByNumber(k).text())


def test_nfr04_allowed_and_blocked_during_batch(mw, qtbot, monkeypatch, fake_play):
    mw.stt_factory = SlowWorker
    d = open_merge(mw, qtbot)
    pick(d, "k2")
    fp = fake_play(d)
    monkeypatch.setattr(d, "choose_batch_mode", lambda *a: "todo")
    d.start_batch()
    qtbot.waitUntil(lambda: len(FakeWorker.calls) >= 1, timeout=5000)
    # 허용: 재생·파형 보기·검색·필터·탭 전환 (D-09)
    d.toggle_play()
    assert fp.playing
    d.waves["cust"].set_view(1.0, 2.0)
    assert d.waves["agent"].view == pytest.approx((1.0, 2.0))
    d.search.setText("k3")
    assert [d.pair_list.item(i).isHidden() for i in range(3)] == [True, True, False]
    d.search.setText("")
    d._sc["Ctrl+Tab"].activated.emit()
    assert d.tabs.currentIndex() == 1
    # 금지: 실행·다시 인식·보정·쌍 선택·대화록 편집·저장
    assert not d.btn_run.isEnabled() and not d.btn_rerec.isEnabled() and not d.btn_batch.isEnabled()
    assert not d.offset_edit.isEnabled() and not d.pair_list.isEnabled() and d.dialog_text.isReadOnly()
    assert not d.select_pair(0) and d.entries[d.cur].key == "k2"
    d.next_pair()
    assert d.entries[d.cur].key == "k2"
    d.stop_job()


def test_nfr05_broken_file_single_and_batch(mw, qtbot, monkeypatch):
    src = mw.folders.src
    from pathlib import Path
    (Path(src) / "k2_tx.wav").write_bytes(BROKEN_RIFF)                   # 깨진 RIFF (dm-8)
    mw.open_folders(mw.folders)                                            # 메인 창 폴더 읽기는 그 파일만 건너뛴다
    names = [p.name for p in mw.sources]
    assert "읽기 불가" in mw.file_list.item(names.index("k2_tx.wav")).text()
    d = open_merge(mw, qtbot)
    pick(d, "k2")
    assert "읽을 수 없는 쌍" in d.msg.text() and not d.btn_run.isEnabled()
    monkeypatch.setattr(d, "choose_batch_mode", lambda *a: "todo")
    d.start_batch()
    qtbot.waitUntil(lambda: d.job is None, timeout=8000)
    r = d.last_batch_result
    assert r["ok"] == ["k1"] and r["failed"][0][0] == "k2" and "형식 오류" in r["failed"][0][1]


def test_rerecognize_stop_keeps_files(mw, qtbot):
    """[다시 인식]을 중지해도 채널 결과·대화록·기록은 그대로, ✔ 유지 (FR-37)."""
    f = mw.folders
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    files = [paths.full_stt_path(f, "k1_rx"), paths.meta_path(f, "k1_tx"), paths.merge_txt_path(f, "k1"),
             paths.merge_json_path(f, "k1"), paths.merge_wav_path(f, "k1")]
    before = [p.read_bytes() for p in files]
    mw.stt_factory = SlowWorker
    d.rerecognize()
    qtbot.waitUntil(lambda: len(FakeWorker.calls) >= 3, timeout=5000)
    d.run_or_stop()
    qtbot.waitUntil(lambda: d.job is None, timeout=1000)
    assert [p.read_bytes() for p in files] == before
    assert d.state_of(d.entries[0]) == "done" and "인식을 중지했습니다" in d.msg.text() and "✔" in d.msg.text()


# ================= P4 재검증 되돌림 보강 (ND-1, nd-2, dm-7′) =================
def test_nd1_stop_keeps_offset_and_batch_uses_it(mw, qtbot, monkeypatch):
    """보정 −250 쌍을 다시 처리하다 중지 → ○, 다시 고르면 −250, 다음 일괄 '미처리 쌍만'이 −250으로 병합."""
    f = mw.folders
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    d.offset_edit.setText("-250")
    run(d, qtbot)
    assert paths.merge_offset(f, "k1") == -250 and paths.merge_done(f, "k1")
    for side in ("rx", "tx"):
        paths.full_stt_path(f, f"k1_{side}").unlink()
        paths.meta_path(f, f"k1_{side}").unlink()
    mw.stt_factory = SlowWorker
    d.run_pair()                                                           # 다시 병합(같은 보정) → 인식 중 중지
    qtbot.waitUntil(lambda: len(FakeWorker.calls) >= 3, timeout=5000)
    d.run_or_stop()
    qtbot.waitUntil(lambda: d.job is None, timeout=1000)
    assert d.state_of(d.entries[0]) == "todo" and not paths.merge_txt_path(f, "k1").exists()
    assert "보정 -250ms" in d.pair_list.item(0).text()
    pick(d, "k2")
    pick(d, "k1")
    assert d.offset_edit.text() == "-250" and d.offset_rec == -250
    mw.stt_factory = FakeWorker
    monkeypatch.setattr(d, "choose_batch_mode", lambda *a: "todo")
    d.start_batch()
    qtbot.waitUntil(lambda: d.job is None, timeout=8000)
    assert "k1" in d.last_batch_result["ok"]
    rec = paths.load_merge_record(f, "k1")
    assert rec["offset_ms"] == -250 and rec["utterances"] and "pending" not in rec
    assert wavio.read_info(paths.merge_wav_path(f, "k1")).frames == 6 * 8000   # −는 앞부분 잘라냄, 길이는 긴 쪽(고객)


def test_nd1_failed_remerge_keeps_new_offset(mw, qtbot):
    """한 쌍 보정을 +500으로 바꿔 [다시 병합] 중 실패 → ○, 다시 고르면 +500."""
    f = mw.folders
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    paths.full_stt_path(f, "k1_tx").unlink()
    paths.meta_path(f, "k1_tx").unlink()
    FakeWorker.reply = (None, "서버 오류 500")
    d.offset_edit.setText("500")
    run(d, qtbot)
    assert d.state_of(d.entries[0]) == "todo" and "서버 오류 500" in d.msg.text()
    assert not paths.merge_txt_path(f, "k1").exists()
    pick(d, "k2")
    pick(d, "k1")
    assert d.offset_edit.text() == "500"
    assert "○ 결과 없음" in d.res_badge.text() and d.dialog_text.toPlainText() == ""   # 보정만 있는 기록으로 화면이 깨지지 않음
    d.reject()
    names = [p.name for p in mw.sources]
    assert mw.file_list.item(names.index("k1_rx.wav")).text().endswith("병합 ○")


def test_nd2_nowords_message_once(mw, qtbot, monkeypatch):
    monkeypatch.setattr(FakeWorker, "words", [])
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    assert d.msg.text().count("대화록을 저장하지 않았습니다") == 1


def test_nfr07_minimum_widths(mw, qtbot):
    # 최소 폭은 글꼴에 따라 달라진다. 오프스크린 기본 환경에는 글꼴이 없어 대체 글자(네모)로 재므로 값이 커진다
    # (병합 창 약 1222px). 실제 한글 글꼴(맑은 고딕)이 있을 때만 확인한다. 예: QT_QPA_FONTDIR=C:/Windows/Fonts
    from PySide6.QtGui import QFontDatabase
    if "Malgun Gothic" not in QFontDatabase.families():
        pytest.skip("한글 글꼴이 없는 오프스크린 환경: 대체 글꼴로는 폭을 잴 수 없음")
    d = open_merge(mw, qtbot)
    assert d.minimumSizeHint().width() <= 1200
    assert mw.minimumSizeHint().width() <= 1440


def test_progress_label_shows_step_pair_and_waiting(mw, qtbot, monkeypatch):
    """바닥 진행 글자: '단계 n/4'로 단계임을 밝히고, 일괄 처리면 '[n/N쌍]'을 붙이며, 전송 100% 뒤에는 결과 대기를 보인다.
    새 작업을 시작하면 지난 작업의 완료 메시지를 처리 중 안내로 바꾼다."""
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    assert "대화 병합 완료" in d.msg.text() and d.lbl_step.text() == ""
    mw.stt_factory = SlowWorker
    paths.full_stt_path(mw.folders, "k2_rx").unlink(missing_ok=True)
    monkeypatch.setattr(d, "choose_batch_mode", lambda *a: "todo")
    d.start_batch()
    qtbot.waitUntil(lambda: any(isinstance(w, SlowWorker) for w in FakeWorker.calls), timeout=5000)
    assert "일괄 처리 중" in d.msg.text() and "완료" not in d.msg.text()
    assert d.lbl_step.text() == "[1/1쌍] 단계 2/4 · 고객(rx) 인식 0%"
    w = [w for w in FakeWorker.calls if isinstance(w, SlowWorker)][-1]
    w.progressed.emit(w, 1.0)
    qtbot.waitUntil(lambda: "결과 기다리는 중" in d.lbl_step.text(), timeout=1000)
    assert d.lbl_step.text() == "[1/1쌍] 단계 2/4 · 고객(rx) 인식 · 음성 전송 완료, 결과 기다리는 중"
    d.stop_job()
    qtbot.waitUntil(lambda: d.job is None, timeout=2000)
    assert d.lbl_step.text() == ""


def test_first_stage_label_single_vs_rerecognize(mw, qtbot):
    """1단계 이름: [대화병합 실행]은 '병합 음성 저장', [다시 인식]은 병합 음성을 쓰지 않으므로 '음성 준비'."""
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    seen = []
    d.lbl_step.setText = lambda t, f=d.lbl_step.setText: (seen.append(t), f(t))[1]
    run(d, qtbot)
    assert "단계 1/4 · 병합 음성 저장" in seen
    seen.clear()
    d.rerecognize()
    qtbot.waitUntil(lambda: d.job is None, timeout=8000)
    assert "단계 1/4 · 음성 준비" in seen and not any("병합 음성 저장" in t for t in seen)


# ---------- 병합 Wav 생성 옵션 (FR-47, v0.3.0) ----------
def test_fr47_default_options_make_mono_wav(mw, qtbot):
    """기본값은 생성·모노: 두 채널을 더한 1채널 .merge.wav, 기록에 생성 여부·채널 수."""
    d = open_merge(mw, qtbot)
    assert d.chk_wav.isChecked() and d.wav_ch["mono"].isChecked() and not d.wav_ch["stereo"].isChecked()
    assert d.wav_ch["mono"].isEnabled() and d.wav_options() == {"make_wav": True, "wav_channels": "mono"}
    assert d.merge_options() == {"make_wav": True, "wav_channels": "mono", "agent_side": "tx"}
    pick(d, "k1")
    run(d, qtbot)
    f = mw.folders
    e = d.entries[0]
    m = wavio.read(paths.merge_wav_path(f, "k1"))
    rx, tx = wavio.read(e.rx).samples[:, 0], wavio.read(e.tx).samples[:, 0]
    assert m.info.channels == 1 and m.info.sampwidth == 2 and m.rate == 8000
    expect = np.clip(rx.astype(np.float64) + tx, -1, 1)
    assert np.max(np.abs(m.samples[:, 0] - expect)) <= 1.5 / 32768          # 더하기(평균 아님) 후 16비트 양자화
    rec = paths.load_merge_record(f, "k1")
    assert rec["wav"] == {"made": True, "channels": 1}
    assert ".merge.wav · .merge.stt.txt · .merge.stt.json 저장" in d.msg.text()


def test_fr47_stereo_saved_restored_and_used(mw, qtbot, tmp_path):
    d = open_merge(mw, qtbot)
    d.wav_ch["stereo"].click()
    assert mw.cfg["merge"] == {"make_wav": True, "wav_channels": "stereo", "agent_side": "tx"}
    assert config.load()["merge"] == {"make_wav": True, "wav_channels": "stereo", "agent_side": "tx"}   # config.local.json에 저장
    pick(d, "k1")
    run(d, qtbot)
    assert wavio.read_info(paths.merge_wav_path(mw.folders, "k1")).channels == 2   # L 고객, R 상담사
    assert paths.load_merge_record(mw.folders, "k1")["wav"] == {"made": True, "channels": 2}
    d.reject()
    # 다음 실행: 저장한 값으로 창을 연다
    w2 = MainWindow(config.load(), stt_factory=FakeWorker)
    qtbot.addWidget(w2)
    d2 = merge_window.MergeWindow(w2)
    assert d2.chk_wav.isChecked() and d2.wav_ch["stereo"].isChecked() and d2.wav_channels() == 2


def test_fr47_no_wav_keeps_existing_and_is_done(mw, qtbot, monkeypatch):
    """생성 끔: .merge.wav를 만들지 않고(있던 것은 그대로) 대화록 두 파일만으로 ✔, 1단계는 '음성 준비'."""
    f = mw.folders
    d = open_merge(mw, qtbot)
    d.chk_wav.click()
    assert not d.chk_wav.isChecked() and not d.wav_ch["mono"].isEnabled() and not d.wav_ch["stereo"].isEnabled()
    assert config.load()["merge"] == {"make_wav": False, "wav_channels": "mono", "agent_side": "tx"}
    assert d.wav_channels() == 0
    pick(d, "k2")
    seen = []
    d.lbl_step.setText = lambda t, fn=d.lbl_step.setText: (seen.append(t), fn(t))[1]
    run(d, qtbot)
    assert not paths.merge_wav_path(f, "k2").exists()
    assert paths.merge_txt_path(f, "k2").is_file() and paths.merge_json_path(f, "k2").is_file()
    assert paths.merge_done(f, "k2") and d.state_of(d.entries[1]) == "done" and d.pair_list.item(1).text().startswith("✔")
    assert "단계 1/4 · 음성 준비" in seen and not any("병합 음성 저장" in t for t in seen)
    assert paths.load_merge_record(f, "k2")["wav"] == {"made": False, "channels": None}
    assert "대화 병합 완료 · .merge.stt.txt · .merge.stt.json 저장" in d.msg.text() and ".merge.wav" not in d.msg.text()
    # 이미 있는 .merge.wav는 지우거나 바꾸지 않는다
    old = paths.merge_wav_path(f, "k1")
    wavio.write(old, np.zeros((800, 2), np.float32), 8000, 2)
    before = old.read_bytes()
    pick(d, "k1")
    run(d, qtbot)
    assert old.read_bytes() == before and paths.merge_done(f, "k1")
    # 다시 병합 확인: 완료 상태 기준, 병합 음성을 덮어쓴다는 말 없음
    texts = []
    monkeypatch.setattr(merge_window, "ask_yes_no", lambda parent, title, text, yes: (texts.append((title, text)), False)[1])
    d.run_pair()
    assert texts[0][0] == "다시 병합" and "병합 음성(" not in texts[0][1] and "그대로 둡니다" in texts[0][1]
    assert old.read_bytes() == before
    d.reject()
    qtbot.waitUntil(lambda: not d.isVisible(), timeout=2000)
    names = [p.name for p in mw.sources]
    txt = {n: mw.file_list.item(i).text() for i, n in enumerate(names)}
    assert txt["k2_rx.wav"].endswith("병합 ✔") and txt["k2_tx.wav"].endswith("병합 ✔")   # Wav 없어도 ✔ (FR-46)


def test_fr47_remerge_confirm_uses_done_state(mw, qtbot, monkeypatch):
    """.merge.wav만 있고 대화록이 없으면(미처리) 묻지 않고, 완료 쌍은 채널 이름을 넣어 묻는다."""
    f = mw.folders
    wavio.write(paths.merge_wav_path(f, "k1"), np.zeros((800, 2), np.float32), 8000, 2)
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    mw.answers["asked"].clear()
    run(d, qtbot)
    assert mw.answers["asked"] == [] and paths.merge_done(f, "k1")
    texts = []
    monkeypatch.setattr(merge_window, "ask_yes_no", lambda parent, title, text, yes: (texts.append(text), False)[1])
    d.run_pair()
    assert "병합 음성(모노)과 대화록을 새로 만들어 덮어씁니다" in texts[0]


def test_fr47_options_disabled_while_busy(mw, qtbot):
    mw.stt_factory = SlowWorker
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    d.run_pair()
    qtbot.waitUntil(lambda: d.job is not None and d.busy_key == "k1", timeout=2000)
    assert not d.chk_wav.isEnabled() and not d.wav_ch["mono"].isEnabled() and not d.wav_ch["stereo"].isEnabled()
    d.stop_job()
    qtbot.waitUntil(lambda: d.job is None, timeout=2000)
    assert d.chk_wav.isEnabled() and d.wav_ch["mono"].isEnabled()


def test_fr47_batch_without_wav(mw, qtbot, monkeypatch):
    """일괄 처리도 같은 옵션을 쓴다: 생성 끔이면 .merge.wav 없이 대화록만, 모두 ✔."""
    d = open_merge(mw, qtbot)
    d.chk_wav.click()
    monkeypatch.setattr(d, "choose_batch_mode", lambda *a: "todo")
    d.start_batch()
    qtbot.waitUntil(lambda: d.job is None, timeout=8000)
    f = mw.folders
    assert d.last_batch_result["ok"] == ["k1", "k2"]
    assert not f.merge_wav_dir.exists() or not any(f.merge_wav_dir.iterdir())
    assert paths.merge_done_keys(f) == {"k1", "k2"}
    # 처리한 쌍도 다시 처리: 확인 문구에 Wav를 만들지 않는다고 적는다
    texts = []
    monkeypatch.setattr(merge_window, "ask_yes_no", lambda parent, title, text, yes: (texts.append(text), False)[1])
    monkeypatch.setattr(d, "choose_batch_mode", lambda *a: "all")
    d.start_batch()
    assert "병합 Wav는 만들지 않으며" in texts[0] and "병합 음성(" not in texts[0]


# ---------- 화자 지정: 상담사 파일 tx | rx (FR-48, v0.3.0) ----------
def _half_tx(mw, key="k1"):
    """tx 파일을 rx의 절반 크기로 바꿔 두 채널을 구별할 수 있게 한다. (rx, tx) 표본을 돌려준다."""
    src = mw.folders.src
    from pathlib import Path
    rx = wavio.read(Path(src) / f"{key}_rx.wav")
    tx = (rx.samples * 0.5).astype(np.float32)
    wavio.write(Path(src) / f"{key}_tx.wav", tx, rx.rate, 2, replace=True)
    return rx.samples[:, 0], wavio.read(Path(src) / f"{key}_tx.wav").samples[:, 0]


def _words(prefix, n=3, t0=0.0):
    return [{"word": f"{prefix}{i}", "start": t0 + i * 0.5, "end": t0 + i * 0.5 + 0.3} for i in range(n)]


def test_fr48_default_tx_is_agent_and_record(mw, qtbot):
    """기본값 tx = 상담사: 예전과 같은 대화록(rx = 고객), 기록에 agent_side 'tx'."""
    f = mw.folders
    d = open_merge(mw, qtbot)
    assert d.agent_btn["tx"].isChecked() and not d.agent_btn["rx"].isChecked() and d.agent_side() == "tx"
    assert d.sides() == {"cust": "rx", "agent": "tx"}
    paths.save_channel_result(f, "k1_rx", "고객 문장", _words("r", t0=1.0))
    paths.save_channel_result(f, "k1_tx", "상담사 문장", _words("t"))
    pick(d, "k1")
    assert "① 고객</b> rx · L" in d.tags["cust"].text() and "② 상담사</b> tx · R" in d.tags["agent"].text()
    run(d, qtbot)
    assert FakeWorker.calls == []                                         # 채널 결과 재사용 · 서버 요청 없음
    expect = dialog.build(_words("r", t0=1.0), _words("t"), 0)[1]       # 예전 규칙: 첫 인자 rx = 고객
    assert paths.read_text(paths.merge_txt_path(f, "k1")) == expect
    assert expect.startswith("[00:00.00] 상담사: t0") and "고객: r0" in expect
    rec = paths.load_merge_record(f, "k1")
    assert rec["agent_side"] == "tx" and {w["speaker"] for w in rec["words"]} == {"rx", "tx"}
    assert paths.merge_agent_side(f, "k1") == "tx" and not d.side_badge.isVisibleTo(d)


def test_fr48_rx_agent_roles_offset_stereo_dialog_tabs(mw, qtbot):
    """rx = 상담사: 보정은 rx에, 스테레오 L = 고객(tx)·R = 상담사(rx), 대화록 화자·결과 탭·파형 라벨이 역할 기준."""
    f = mw.folders
    rx, tx = _half_tx(mw)
    paths.save_channel_result(f, "k1_rx", "알엑스 문장", _words("r", t0=1.0))
    paths.save_channel_result(f, "k1_tx", "티엑스 문장", _words("t"))
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    d.set_agent_side("rx")
    assert d.agent_side() == "rx" and d.sides() == {"cust": "tx", "agent": "rx"}
    assert "① 고객</b> tx · L" in d.tags["cust"].text() and "② 상담사</b> rx · R" in d.tags["agent"].text()
    assert d.ch_text["cust"].toPlainText() == "티엑스 문장" and d.ch_text["agent"].toPlainText() == "알엑스 문장"
    assert "k1_tx.wav" in d.ch_note["cust"].text() and "k1_rx.wav" in d.ch_note["agent"].text()
    assert d.tabs.tabText(1) == "고객 인식" and d.tabs.tabText(2) == "상담사 인식"
    d.offset_edit.setText("500")                                           # 상담사(rx) 앞에 0.5초 무음
    assert d.waves["agent"].duration == pytest.approx(6.5) and "보정 +500ms" in d.tags["agent"].text()
    assert np.allclose(d.sig["cust"][:len(tx)], tx) and np.allclose(d.sig["agent"][4000:4000 + len(rx)], rx)
    d.wav_ch["stereo"].click()
    run(d, qtbot)
    assert FakeWorker.calls == []                                         # 채널 결과는 파일 이름 기준이라 그대로 재사용
    m = wavio.read(paths.merge_wav_path(f, "k1"))
    assert m.info.channels == 2
    assert np.max(np.abs(m.samples[:len(tx), 0] - tx)) <= 1.5 / 32768     # L = 고객 = tx 파일
    assert np.max(np.abs(m.samples[:4000, 1])) == 0                        # R = 상담사 = rx 파일, 보정 무음
    assert np.max(np.abs(m.samples[4000:4000 + len(rx), 1] - rx)) <= 1.5 / 32768
    text = paths.read_text(paths.merge_txt_path(f, "k1"))
    assert text.startswith("[00:00.00] 고객: t0 t1 t2\n") and "[00:01.50] 상담사: r0 r1 r2" in text   # 1.0 + 0.5초 보정
    rec = paths.load_merge_record(f, "k1")
    assert rec["agent_side"] == "rx" and rec["offset_ms"] == 500
    names = {u["speaker"]: u["name"] for u in rec["utterances"]}
    assert names == {"tx": "고객", "rx": "상담사"}                          # speaker는 파일 쪽, name은 역할
    assert not d.side_badge.isVisibleTo(d)                                 # 기록과 같다


def test_fr48_mono_sum_same_regardless_of_side_but_offset_follows_agent(mw, qtbot):
    f = mw.folders
    rx, tx = _half_tx(mw)
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    d.set_agent_side("rx")
    d.offset_edit.setText("-250")                                          # 상담사(rx) 앞 0.25초 잘라냄
    run(d, qtbot)
    m = wavio.read(paths.merge_wav_path(f, "k1"))
    n = len(rx) - 2000
    expect = np.clip(tx[:n].astype(np.float64) + rx[2000:], -1, 1)
    assert m.info.channels == 1 and np.max(np.abs(m.samples[:n, 0] - expect)) <= 1.5 / 32768


def test_fr48_progress_steps_and_recognition_order(mw, qtbot):
    """단계 번호는 역할 기준(2/4 고객, 3/4 상담사), 글자에 파일 쪽. 인식 차례도 고객 → 상담사."""
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    d.set_agent_side("rx")
    seen = []
    d.lbl_step.setText = lambda t, fn=d.lbl_step.setText: (seen.append(t), fn(t))[1]
    run(d, qtbot)
    assert [w.tag for w in FakeWorker.calls] == ["tx", "rx"]              # 고객(tx) 먼저
    assert any(t.startswith("단계 2/4 · 고객(tx) 인식") for t in seen)
    assert any(t.startswith("단계 3/4 · 상담사(rx) 인식") for t in seen)
    assert not any("고객(rx)" in t or "상담사(tx)" in t for t in seen)


def test_fr48_play_targets_follow_roles(mw, qtbot):
    rx, tx = _half_tx(mw)
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    d.set_agent_side("rx")
    d._sc["Ctrl+2"].activated.emit()                                       # 고객만 = tx 파일
    assert d.target == "cust" and np.allclose(d._signal()[:, 0], tx)
    assert "소리 끔" in d.tags["agent"].text() and "소리 끔" not in d.tags["cust"].text()
    d._sc["Ctrl+3"].activated.emit()                                       # 상담사만 = rx 파일
    assert d.target == "agent" and np.allclose(d._signal()[:, 0], rx)
    d._sc["Ctrl+1"].activated.emit()
    s = d._signal()
    assert s.shape[1] == 2 and np.allclose(s[:, 0], tx) and np.allclose(s[:, 1], rx)   # L 고객, R 상담사


def test_fr48_switch_while_playing_continues_at_same_position(mw, qtbot, fake_play):
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    fp = fake_play(d)
    d.toggle_play()
    fp.pos = 2.0
    d.player.position.emit("merge", 2.0)
    d.set_agent_side("rx")
    assert fp.playing and fp.calls[-1] == (2, 2.0)


def test_fr48_saved_restored_and_normalized(mw, qtbot):
    d = open_merge(mw, qtbot)
    d.set_agent_side("rx")
    assert mw.cfg["merge"]["agent_side"] == "rx" and config.load()["merge"]["agent_side"] == "rx"
    d.wav_ch["stereo"].click()                                             # 다른 옵션을 바꿔도 화자 지정은 유지
    assert config.load()["merge"] == {"make_wav": True, "wav_channels": "stereo", "agent_side": "rx"}
    d.reject()
    w2 = MainWindow(config.load(), stt_factory=FakeWorker)
    qtbot.addWidget(w2)
    d2 = merge_window.MergeWindow(w2)
    assert d2.agent_side() == "rx" and d2.agent_btn["rx"].isChecked()
    cfg = config.load()
    cfg["merge"]["agent_side"] = "고객"                                     # 잘못된 값 → tx
    assert config.save(cfg) and config.load()["merge"]["agent_side"] == "tx"
    w3 = MainWindow(cfg, stt_factory=FakeWorker)                           # 정리 안 된 설정을 받아도 창이 정리한다
    qtbot.addWidget(w3)
    assert merge_window.MergeWindow(w3).agent_side() == "tx"


def test_fr48_badge_when_record_differs_keeps_done(mw, qtbot):
    f = mw.folders
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    assert d.state_of(d.entries[0]) == "done" and not d.side_badge.isVisibleTo(d)
    d.set_agent_side("rx")
    assert d.side_badge.isVisibleTo(d) and "화자 지정 변경됨" in d.side_badge.text()
    assert "화자 지정 변경됨" in d.msg.text() and "tx → 현재 상담사 rx" in d.msg.text()
    assert d.state_of(d.entries[0]) == "done" and d.pair_list.item(0).text().startswith("✔")   # ✔ 유지(파일 기준)
    assert paths.merge_agent_side(f, "k1") == "tx"                        # 파일은 바꾸지 않음
    d.offset_edit.setText("100")                                           # 보정도 바뀌면 배지 하나로 합친다
    assert d.offset_badge.isVisibleTo(d) and not d.side_badge.isVisibleTo(d)
    assert d.offset_badge.text() == "⚠ 보정·화자 지정 변경됨(다시 병합 필요)"
    d.offset_edit.setText("0")
    assert d.side_badge.isVisibleTo(d) and not d.offset_badge.isVisibleTo(d)
    d.set_agent_side("tx")
    assert not d.side_badge.isVisibleTo(d) and not d.offset_badge.isVisibleTo(d)
    d.set_agent_side("rx")
    pick(d, "k2")                                                          # 미처리 쌍에는 배지 없음
    assert not d.side_badge.isVisibleTo(d)


def test_fr48_old_record_without_agent_side_is_tx(mw, qtbot):
    f = mw.folders
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    p = paths.merge_json_path(f, "k1")
    rec = json.loads(p.read_text(encoding="utf-8"))
    del rec["agent_side"]                                                   # v0.3.0 이전 기록
    p.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    d.reject()
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    assert d.agent_rec == "tx" and not d.side_badge.isVisibleTo(d)
    d.set_agent_side("rx")
    assert d.side_badge.isVisibleTo(d)


def test_fr48_disabled_while_busy(mw, qtbot):
    mw.stt_factory = SlowWorker
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    d.run_pair()
    assert d.job is not None
    assert not d.agent_btn["tx"].isEnabled() and not d.agent_btn["rx"].isEnabled()
    d.set_agent_side("rx")                                                 # 처리 중에는 바뀌지 않는다
    assert d.agent_side() == "tx" and d.job.tasks[0].agent_side == "tx"
    d.run_or_stop()
    qtbot.waitUntil(lambda: d.job is None, timeout=3000)
    assert d.agent_btn["tx"].isEnabled() and d.agent_btn["rx"].isEnabled()


def test_fr48_switch_reuses_channel_results_and_remerges(mw, qtbot):
    """처리한 쌍에서 화자 지정을 바꿔 다시 병합: 채널 결과를 다시 쓰므로 서버 요청 없음, 대화록 화자가 바뀐다."""
    f = mw.folders
    d = open_merge(mw, qtbot)
    pick(d, "k1")
    run(d, qtbot)
    assert len(FakeWorker.calls) == 2
    first = paths.load_merge_record(f, "k1")["utterances"][0]
    assert (first["speaker"], first["name"]) == ("rx", "고객")
    d.set_agent_side("rx")
    mw.answers["asked"].clear()
    run(d, qtbot)
    assert mw.answers["asked"] == ["다시 병합"] and len(FakeWorker.calls) == 2   # 서버 요청 없음
    assert paths.merge_agent_side(f, "k1") == "rx" and not d.side_badge.isVisibleTo(d)
    rec = paths.load_merge_record(f, "k1")
    first = rec["utterances"][0]
    assert (first["speaker"], first["name"]) == ("tx", "고객")             # 같은 시각이면 고객(이제 tx) 먼저
    assert all(u["name"] == ("상담사" if u["speaker"] == "rx" else "고객") for u in rec["utterances"])


def test_fr48_batch_and_rerec_use_current_side(mw, qtbot, monkeypatch):
    f = mw.folders
    d = open_merge(mw, qtbot)
    d.set_agent_side("rx")
    monkeypatch.setattr(d, "choose_batch_mode", lambda *a: "todo")
    d.start_batch()
    assert all(t.agent_side == "rx" for t in d.job.tasks)
    qtbot.waitUntil(lambda: d.job is None, timeout=8000)
    if d.result_dialog is not None:
        d.result_dialog.close()
    assert paths.merge_agent_side(f, "k1") == "rx" and paths.merge_agent_side(f, "k2") == "rx"
    pick(d, "k1")
    d.set_agent_side("tx")
    d.rerecognize()
    assert d.job.tasks[0].agent_side == "tx"
    qtbot.waitUntil(lambda: d.job is None, timeout=8000)
    assert paths.merge_agent_side(f, "k1") == "tx"
