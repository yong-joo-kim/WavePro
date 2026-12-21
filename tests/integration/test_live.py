"""실서버 연동 시험 (-m live). WavePro 음성인식 서버 설정(API 키 포함)과 data/sample/*.wav가 있어야 한다.

실행: .venv/Scripts/python -m pytest -m live -s
"""
import shutil
from pathlib import Path

import pytest

from wavepro import config, paths
from wavepro.audio import convert, segment, wavio
from wavepro.stt import client

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = sorted((ROOT / "data" / "sample").glob("*.wav"))
pytestmark = [pytest.mark.live, pytest.mark.skipif(not SAMPLES, reason="data/sample/*.wav 없음")]


@pytest.fixture(scope="module")
def stt():
    try:
        s = config.load_stt(config.load())
    except config.SttConfigError as e:
        pytest.skip(str(e))
    ok, msg = client.health(s["server"])
    if not ok:
        pytest.skip(f"서버 응답 없음: {msg}")
    return s


def test_live_transcribe_segment(stt):
    a = wavio.read(SAMPLES[0])
    x = segment.cut(a.samples, a.rate, 0.0, min(8.0, a.duration))
    model = (stt.get("models") or ["model_v2"])[0]
    r = client.transcribe_with_retry(convert.to_stt_pcm(x, a.rate), stt, model, "wavepro-live")
    print("\n인식 결과:", r["transcript"])
    assert r["transcript"].strip()


def test_live_window_flow(qtbot, tmp_path, monkeypatch):
    """실제 화면·실서버로 생성 흐름 전체를 돌리고 화면을 tests/_out에 저장한다."""
    from wavepro.ui import theme
    from wavepro.ui.main_window import MainWindow
    from PySide6.QtWidgets import QApplication

    try:
        config.load_stt(config.load(ROOT / "config.local.json"))
    except config.SttConfigError as e:
        pytest.skip(f"음성인식 서버 설정 필요: {e}")
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "wavepro.json")
    src = tmp_path / "녹취"
    src.mkdir()
    shutil.copy(SAMPLES[0], src / SAMPLES[0].name)
    base_cfg = config.load(ROOT / "config.local.json")
    cfg = config.load()
    cfg.update({"stt": base_cfg["stt"], "model": base_cfg["model"], "folders": {"src": str(src), "full": "", "wav": "", "part_txt": ""}})
    ui_font, mono = theme.load_fonts()
    QApplication.instance().setStyleSheet(theme.stylesheet(ui_font, mono))
    win = MainWindow(cfg, ui_font, mono)
    qtbot.addWidget(win)
    win.resize(1600, 960)
    win.show()
    qtbot.waitUntil(lambda: win.audio is not None, timeout=5000)
    win.run_src_stt(False)                                   # 1. 원본 음성인식 (단어 시간 포함)
    qtbot.waitUntil(lambda: win.src_worker is None, timeout=120000)
    assert win.src_text.toPlainText().strip(), win.st_msg.text()
    words = win.meta["words"]
    assert words and all(w["end"] >= w["start"] for w in words)
    assert paths.load_meta(win.folders, src.joinpath(SAMPLES[0].name).stem)["words"] == words
    win.wave.set_selection((1.0, min(7.0, win.audio.duration)))  # 2. 구간 선택 → 생성
    win.create_pair()
    qtbot.waitUntil(lambda: bool(win.pairs) and not win._creating, timeout=30000)
    pair = win.pairs[-1]
    expect = client.words_in(words, 1.0, min(7.0, win.audio.duration))
    assert pair.state == "ok" and pair.text == expect and expect   # 3. 선택 구간 문장 자동 출력·저장
    assert pair.txt.read_text(encoding="utf-8") == expect
    out = ROOT / "tests" / "_out"
    out.mkdir(exist_ok=True)
    qtbot.wait(300)
    win.grab().save(str(out / "live_window.png"))            # 3단계 화면
    win.run_out_stt()                                         # 4. 필요 시 분할 음성 다시 인식 → 덮어써 저장
    qtbot.waitUntil(lambda: pair.state != "recognizing", timeout=120000)
    assert pair.state == "ok" and pair.txt.read_text(encoding="utf-8").strip() == pair.text
    print("\n원본 인식:", win.src_text.toPlainText())
    print("선택 구간 문장(생성 시):", expect)
    print("분할 다시 인식:", pair.text)
    print("저장:", pair.wav, pair.txt)


# ================= v0.2.0 대화 병합 실서버 시험 (P5) =================
# 샘플 쌍 1005(70.5초)를 임시 폴더로 복사해 처리한다. data/sample 안에는 산출물을 남기지 않는다.
# 서버 주소·API 키는 출력하지 않는다.
import json
import threading
import time
import uuid

import numpy as np

PAIR_KEY = "20241119164649_1005"
PAIR = [ROOT / "data" / "sample" / f"{PAIR_KEY}_{s}.wav" for s in ("rx", "tx")]
need_pair = pytest.mark.skipif(not all(p.is_file() for p in PAIR), reason="1005 rx/tx 샘플 쌍 없음")


def _stt_or_skip():
    try:
        s = config.load_stt(config.load(ROOT / "config.local.json"))
    except config.SttConfigError as e:
        pytest.skip(f"음성인식 서버 설정 필요: {e}")
    s["result"] = dict(s.get("result") or {}, word_alignment=True)   # 대화 병합과 같은 요청 (단어 시간)
    return s


def _pcm(side):
    a = wavio.read(PAIR[0 if side == "rx" else 1])
    return convert.to_stt_pcm(a.samples, a.rate)


def _levels(pcm):
    x = np.frombuffer(pcm, np.int16).astype(np.float64) / 32768
    db = lambda v: round(20 * np.log10(max(v, 1e-12)), 1)
    return db(np.abs(x).max()), db(np.sqrt((x ** 2).mean()))


def _normalize(pcm, target_db=-20.0, peak_db=-1.0, limit_peak=True):
    """인식용 PCM만 RMS 정규화. limit_peak면 피크가 peak_db를 넘지 않게 이득을 줄이고, 아니면 넘는 표본을 자른다."""
    x = np.frombuffer(pcm, np.int16).astype(np.float64) / 32768
    gain = 10 ** (target_db / 20) / max(np.sqrt((x ** 2).mean()), 1e-12)
    if limit_peak:
        gain = min(gain, 10 ** (peak_db / 20) / max(np.abs(x).max(), 1e-12))
    y = x * gain
    clipped = int((np.abs(y) > 32767 / 32768).sum())
    y = np.clip(np.round(y * 32768), -32768, 32767).astype(np.int16)
    return y.tobytes(), round(20 * np.log10(gain), 2), clipped


def _recognize(pcm, s, tag):
    t0 = time.perf_counter()
    r = client.transcribe_with_retry(pcm, s, (s.get("models") or ["model_v2"])[0], f"wavepro-p5-{tag}-{uuid.uuid4().hex[:6]}")
    return r, time.perf_counter() - t0


@need_pair
def test_live_merge_window_1005(qtbot, tmp_path, monkeypatch):
    """대화 병합 창(실서버)으로 1005 쌍을 처리: 두 채널 단어 시간, .merge.wav L/R, 대화록 시간순·화자, 처리 시간, 화면 저장."""
    from PySide6.QtWidgets import QApplication

    from wavepro.audio import merge
    from wavepro.stt import dialog
    from wavepro.ui import merge_window, theme
    from wavepro.ui.main_window import MainWindow

    base_cfg = config.load(ROOT / "config.local.json")
    _stt_or_skip()
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "wavepro.json")
    src = tmp_path / "녹취"
    src.mkdir()
    for p in PAIR:
        shutil.copy(p, src / p.name)
    out_dirs = {k: str(tmp_path / v) for k, v in (("full", "full-stt"), ("merge_wav", "merge-wav"), ("merge_txt", "merge-stt"))}
    cfg = config.load()
    cfg.update({"stt": base_cfg["stt"], "model": base_cfg["model"], "folders": {"src": str(src), **out_dirs}})
    cfg["merge"] = {"make_wav": True, "wav_channels": "stereo"}   # L/R 채널을 확인하려고 스테레오로 (기본값은 모노, FR-47)
    ui_font, mono = theme.load_fonts()
    QApplication.instance().setStyleSheet(theme.stylesheet(ui_font, mono))
    win = MainWindow(cfg, ui_font, mono)
    qtbot.addWidget(win)
    win.resize(1600, 960)
    win.show()
    qtbot.waitUntil(lambda: win.audio is not None, timeout=5000)
    monkeypatch.setattr(merge_window, "ask_yes_no", lambda *a, **k: True)
    win.open_merge()
    d = win.merge_dlg
    qtbot.waitUntil(lambda: d.isVisible(), timeout=3000)
    assert [e.key for e in d.entries] == [PAIR_KEY]
    sample_merge = ROOT / "data" / "sample" / "merge-wav"   # 사용자가 프로그램으로 만들어 둔 것이 있을 수 있다 — 시험이 건드리지 않는지만 본다

    def snapshot():
        return sorted((p.name, p.stat().st_mtime_ns) for p in sample_merge.iterdir()) if sample_merge.exists() else None
    before = snapshot()
    t0 = time.perf_counter()
    d.run_pair()
    qtbot.waitUntil(lambda: d.job is None, timeout=600000)
    elapsed = time.perf_counter() - t0
    f = win.folders
    assert paths.merge_done(f, PAIR_KEY), d.msg.text()
    # 1) 두 채널 단어 시간 수신·저장 (채널 결과는 임시 폴더의 full-stt)
    ch = {s: paths.channel_result(f, f"{PAIR_KEY}_{s}") for s in ("rx", "tx")}
    assert all(st == "words" and w for st, w in ch.values()), {s: (st, len(w or [])) for s, (st, w) in ch.items()}
    for st, w in ch.values():
        assert all(x["end"] >= x["start"] for x in w)
    assert Path(out_dirs["full"]).is_dir() and snapshot() == before
    # 2) .merge.wav: 스테레오 L = rx, R = tx (보정 0), 길이 = 긴 쪽
    m = wavio.read(paths.merge_wav_path(f, PAIR_KEY))
    rx_a, tx_a = wavio.read(PAIR[0]), wavio.read(PAIR[1])
    assert m.samples.ndim == 2 and m.samples.shape[1] == 2 and m.rate == max(rx_a.rate, tx_a.rate)
    n = min(len(rx_a.samples), len(m.samples))
    tol = 2.0 / (2 ** (8 * m.info.sampwidth - 1))
    assert np.max(np.abs(m.samples[:n, 0] - merge.to_mono(rx_a.samples)[:n])) <= tol
    assert np.max(np.abs(m.samples[:n, 1] - merge.to_mono(tx_a.samples)[:n])) <= tol
    # 3) 대화록: 시간순, 화자 표시, 두 화자 모두 등장
    text = paths.merge_txt_path(f, PAIR_KEY).read_text(encoding="utf-8")
    lines = [x for x in text.splitlines() if x.strip()]
    times = [dialog.line_time(x) for x in lines]
    assert lines and None not in times and times == sorted(times)
    assert all(("] 고객: " in x) or ("] 상담사: " in x) for x in lines)
    assert any("] 고객: " in x for x in lines) and any("] 상담사: " in x for x in lines)
    rec = json.loads(paths.merge_json_path(f, PAIR_KEY).read_text(encoding="utf-8"))
    assert rec["offset_ms"] == 0 and len(rec["words"]) == len(ch["rx"][1]) + len(ch["tx"][1])
    assert d.dialog_text.toPlainText() == text
    # 4) 화면 저장 (서버 정보는 대화 병합 창에 표시되지 않는다)
    out = ROOT / "tests" / "_out"
    out.mkdir(exist_ok=True)
    d.setMinimumSize(0, 0)
    d.resize(1392, 852)   # 1440×900 화면의 창 크기 (오프스크린 기본 화면은 800×800이라 직접 맞춘다)
    qtbot.wait(500)
    d.grab().save(str(out / "live_merge_window.png"))
    print(f"\n[P5] 처리 시간 {elapsed:.1f}초 (음성 {m.duration:.1f}초, 고객→상담사 차례 인식)")
    print(f"[P5] 단어 수 고객(rx) {len(ch['rx'][1])} · 상담사(tx) {len(ch['tx'][1])} · 발화 {len(lines)}줄")
    print(f"[P5] merge.wav {m.rate}Hz {m.info.sampwidth * 8}bit {m.samples.shape[1]}ch {m.duration:.2f}s")
    print("[P5] 대화록:\n" + text)


@need_pair
def test_live_oi05_rx_normalize():
    """OI-05 판단 자료: 고객(rx) 원래 PCM / 피크 제한 RMS 정규화 / -20 dBFS RMS(잘림 허용) 인식 결과를 상담사(tx)와 비교."""
    s = _stt_or_skip()
    rx, tx = _pcm("rx"), _pcm("tx")
    rows = []
    for tag, pcm, gain, clip in (("rx 원래", rx, 0.0, 0), ("tx 원래", tx, 0.0, 0),
                                 ("rx 정규화(피크 -1dBFS 제한)", *_normalize(rx, limit_peak=True)),
                                 ("rx 정규화(-20dBFS RMS, 잘림 허용)", *_normalize(rx, limit_peak=False))):
        r, sec = _recognize(pcm, s, "oi05")
        pk, rms = _levels(pcm)
        rows.append((tag, gain, clip, pk, rms, len(r["words"]), len(r["transcript"].replace(" ", "")), sec, r["transcript"]))
    print("\n[OI-05] 구분 | 이득dB | 잘린표본 | 피크dBFS | RMSdBFS | 단어수 | 글자수 | 시간s")
    for row in rows:
        print("[OI-05] " + " | ".join(str(x) for x in row[:7]) + f" | {row[7]:.1f}")
    for row in rows:
        print(f"[OI-05] {row[0]} 문장: {row[8]}")
    assert rows[0][5] > 0 and rows[1][5] > 0


@need_pair
def test_live_oi06_concurrent():
    """OI-06: 두 채널을 동시에 접속해 인식이 되는지 1회 확인 (결과를 그대로 기록)."""
    s = _stt_or_skip()
    pcm = {side: _pcm(side) for side in ("rx", "tx")}
    res = {}

    def run(side):
        try:
            r, sec = _recognize(pcm[side], s, f"oi06-{side}")
            res[side] = ("ok", len(r["words"]), sec, time.perf_counter())
        except Exception as e:
            res[side] = ("fail", f"{type(e).__name__}: {e}", 0.0, time.perf_counter())

    t0 = time.perf_counter()
    ths = [threading.Thread(target=run, args=(side,)) for side in ("rx", "tx")]
    for t in ths:
        t.start()
    for t in ths:
        t.join(600)
    total = time.perf_counter() - t0
    print(f"\n[OI-06] 동시 2접속 전체 {total:.1f}초")
    for side in ("rx", "tx"):
        st, info, sec, _ = res.get(side, ("timeout", "", 0.0, 0.0))
        print(f"[OI-06] {side}: {st} · {'단어 ' + str(info) if st == 'ok' else info} · {sec:.1f}초")
    assert set(res) == {"rx", "tx"}


# ================= 화자 분리 실서버 (P5, 개발계획서_화자분리 3.2 인식 품질) =================
# 실제 한 채널 통화 녹음(m4a 변환) 1건. 파일 이름에 사람 이름이 있어 저장소에는 적지 않고 "통화 "로 시작하는 첫 파일을 쓴다
CALL_WAV = next(iter(sorted((ROOT / "data" / "sample" / "codec-wav").glob("통화 *.wav"))), ROOT / "data" / "sample" / "codec-wav" / "없음.wav")


def _diar_stt_or_skip():
    s = _stt_or_skip()
    ok, msg = client.health(s["server"])
    if not ok:
        pytest.skip(f"음성인식 서버 응답 없음: {msg}")
    return s


def _chars(text):
    return "".join(ch for ch in (text or "") if not ch.isspace())


@need_pair
def test_live_diarize_1005_mix_vs_channels(tmp_path):
    """1005 rx+tx를 모노로 섞어 화자 분리(2명) 후 화자별 인식 → 채널을 따로 인식한 글자 수와 비교한다."""
    import difflib
    from wavepro import diar_job
    from wavepro.audio import diarize, features as F
    s = _diar_stt_or_skip()
    a_rx, a_tx = wavio.read(PAIR[0]), wavio.read(PAIR[1])
    rx, tx = F.prepare(a_rx.samples, a_rx.rate), F.prepare(a_tx.samples, a_tx.rate)
    n = min(len(rx), len(tx))
    src = tmp_path / "1005_mix.wav"
    wavio.write(src, (rx[:n] + tx[:n])[:, None], F.STT_RATE, 2)
    f = paths.Folders(src=str(tmp_path))
    t0 = time.perf_counter()
    out = diar_job.run(src, f, stt_cfg=s, params=diarize.Params(n_speakers=2))
    el = time.perf_counter() - t0
    rec = json.loads(paths.diar_stt_json_path(f, "1005_mix").read_text(encoding="utf-8"))
    by_spk = {}
    for w in rec["words"]:
        by_spk.setdefault(w["speaker"], []).append(w["word"])
    ch = {side: (_recognize(_pcm(side), s, side)[0].get("transcript") or "") for side in ("rx", "tx")}
    # 화자 ↔ 채널 대응: 글자 유사도가 큰 쪽
    sim = lambda a, b: difflib.SequenceMatcher(None, _chars(a), _chars(b)).ratio()
    spk = {k: " ".join(v) for k, v in by_spk.items()}
    best = max(((0, 1), (1, 0)), key=lambda m: sim(spk.get(m[0], ""), ch["rx"]) + sim(spk.get(m[1], ""), ch["tx"]))
    ratios = {side: sim(spk.get(best[i], ""), ch[side]) for i, side in enumerate(("rx", "tx"))}
    n_diar, n_ch = len(_chars("".join(spk.values()))), len(_chars(ch["rx"] + ch["tx"]))
    print(f"\n[화자 분리 1005] {n / F.STT_RATE:.1f}초, 화자 {out['n_speakers']}명, 처리+인식 {el:.1f}초")
    print(f"  글자 수: 화자별 {n_diar} / 채널별 {n_ch} ({n_diar / max(n_ch, 1) * 100:.0f}%), 유사도 rx {ratios['rx']:.2f} · tx {ratios['tx']:.2f}")
    print(out["text"][:600])
    assert out["n_speakers"] == 2
    assert n_diar >= 0.8 * n_ch            # 화자별 인식 글자가 채널별 인식의 80% 이상
    assert min(ratios.values()) >= 0.6      # 화자마다 같은 채널 인식과 60% 이상 같음


@pytest.mark.skipif(not CALL_WAV.is_file(), reason="실제 모노 통화 샘플 없음")
def test_live_diarize_real_mono_call(tmp_path):
    """실제 모노 통화(m4a를 변환한 wav)를 화자 수 자동으로 분리·인식해 대화록을 만든다(사람이 듣고 확인)."""
    from wavepro import diar_job
    s = _diar_stt_or_skip()
    src = tmp_path / CALL_WAV.name
    shutil.copy(CALL_WAV, src)
    f = paths.Folders(src=str(tmp_path))
    t0 = time.perf_counter()
    out = diar_job.run(src, f, stt_cfg=s)
    el = time.perf_counter() - t0
    text = paths.diar_txt_path(f, out["base"]).read_text(encoding="utf-8")
    print(f"\n[화자 분리 실제 통화] {out['duration']:.1f}초, 화자 {out['n_speakers']}명, 말한 시간 "
          f"{[round(t, 1) for t in out['speaker_time']]}, 처리+인식 {el:.1f}초")
    print(text[:1200])
    assert out["n_speakers"] >= 1 and text.strip()
    assert paths.diar_done(f, out["base"])
