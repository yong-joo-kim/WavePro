"""화자 분리 순수 로직 시험: 특징, VAD, DER, 화자 분리, 화자별 신호, 대화록, 경로, 작업 흐름."""
import json

import numpy as np
import pytest
from scipy.signal import lfilter

from wavepro import diar_job, paths
from wavepro.audio import der, diarize, features as F, vad, wavio
from wavepro.stt import diar_dialog

RATE = 8000


def voice(dur, f0, formants, rate=RATE, seed=0):
    """성대 펄스열을 포먼트 공진기에 통과시킨 모음 비슷한 소리 (음높이를 조금씩 흔든다)."""
    rng = np.random.default_rng(seed)
    n = int(dur * rate)
    t = np.arange(n) / rate
    f = f0 * (1 + 0.05 * np.sin(2 * np.pi * 3 * t) + 0.01 * rng.standard_normal(n).cumsum() / np.sqrt(n))
    phase = np.cumsum(f / rate)
    src = (np.diff(np.floor(phase), prepend=0) > 0).astype(np.float64)
    y = src
    for fc, bw in formants:
        r = np.exp(-np.pi * bw / rate)
        y = lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * fc / rate), r * r], y)
    env = np.ones(n)
    k = int(0.02 * rate)
    env[:k] = np.linspace(0, 1, k)
    env[-k:] = np.linspace(1, 0, k)
    y = y * env
    return (0.1 * y / (np.abs(y).max() + 1e-9)).astype(np.float32)


VOICE_A = (110.0, [(600, 80), (1100, 100), (2500, 150)])
VOICE_B = (230.0, [(850, 90), (1900, 120), (3100, 160)])


def dialog(turns=8, seed=1):
    """A·B가 번갈아 2~3초씩 말하는 대화와 정답 구간."""
    rng = np.random.default_rng(seed)
    parts, ref, t = [], {"A": [], "B": []}, 0.5
    parts.append(np.zeros(int(0.5 * RATE), np.float32))
    for i in range(turns):
        who = "A" if i % 2 == 0 else "B"
        f0, fm = VOICE_A if who == "A" else VOICE_B
        d = rng.uniform(2.0, 3.0)
        parts.append(voice(d, f0, fm, seed=seed * 100 + i))
        ref[who].append((round(t, 2), round(t + d, 2)))
        t += d
        gap = rng.uniform(0.3, 0.6)
        parts.append(np.zeros(int(gap * RATE), np.float32))
        t += gap
    x = np.concatenate(parts)
    x = x + 0.001 * np.random.default_rng(seed).standard_normal(len(x)).astype(np.float32)
    return x, ref


def test_pitch_finds_f0():
    x = voice(1.0, 140.0, VOICE_A[1])
    f0, _ = F.pitch(x)
    assert abs(np.median(f0[f0 > 0]) - 140) < 8


def test_feature_shapes():
    x = voice(1.0, 140.0, VOICE_A[1])
    n = F.n_frames(len(x))
    assert F.mfcc(x).shape == (n, F.N_CEPS)
    assert F.log_mel(x).shape == (n, F.N_MELS)
    assert F.speaker_features(x).shape == (n, 2 * F.N_CEPS)


def test_vad_finds_speech_between_silence():
    x = np.concatenate([np.zeros(RATE), voice(1.5, 150, VOICE_A[1]), np.zeros(RATE)]).astype(np.float32)
    x += 0.0005 * np.random.default_rng(0).standard_normal(len(x)).astype(np.float32)
    segs = vad.to_segments(vad.detect(x))
    assert len(segs) == 1
    s, e = segs[0]
    assert abs(s - 1.0) < 0.15 and abs(e - 2.5) < 0.15


def test_der_perfect_swapped_and_missed():
    n = 1000
    ref = {"a": [(0.0, 4.0)], "b": [(5.0, 9.0)]}
    R, _ = der.ref_matrix(ref, n)
    perfect = np.full(n, -1)
    perfect[0:400], perfect[500:900] = 0, 1
    assert der.score(R, perfect).der == pytest.approx(0.0)
    swapped = np.where(perfect >= 0, 1 - perfect, -1)
    assert der.score(R, swapped).der == pytest.approx(0.0)
    r = der.score(R, np.full(n, -1))
    assert r.miss == pytest.approx(1.0) and r.der == pytest.approx(1.0)


@pytest.mark.parametrize("spk_model", [False, True])
def test_diarize_two_voices(spk_model):
    x, ref = dialog()
    # 합성음(펄스열 + 포먼트)은 사람 목소리가 아니라 신경망 화자 지문이 두 소리를 가르지 못한다 → 기존 방식만 시험한다
    res = diarize.diarize(x, RATE, diarize.Params(n_speakers=2, use_model=False, use_spk_model=spk_model, engine="classic"))
    R, _ = der.ref_matrix(ref, len(res.labels))
    r = der.score(R, res.labels)
    assert res.n_speakers == 2
    assert r.der < 0.15, r.row()
    # A가 먼저 말했으므로 화자 0 = A
    assert res.segments[0].speaker == 0


def test_diarize_reports_progress_and_stops():
    x, _ = dialog(turns=4)
    seen = []
    diarize.diarize(x, RATE, diarize.Params(n_speakers=2, use_model=False), progress=lambda v, m: seen.append(v))
    assert seen[0] == 0.0 and seen[-1] == 1.0
    with pytest.raises(diarize.DiarizeStopped):
        diarize.diarize(x, RATE, diarize.Params(n_speakers=2, use_model=False), stop=lambda: True)


def test_diarize_silence_has_no_speakers():
    res = diarize.diarize(np.zeros(RATE * 3, np.float32), RATE, diarize.Params(use_model=False))
    assert res.n_speakers == 0 and res.segments == []


def test_speaker_signal_masks_other_speaker():
    x = np.ones(RATE * 4, np.float32)
    segs = [diarize.Segment(0.0, 1.0, 0), diarize.Segment(1.0, 3.0, 1)]
    a = diarize.speaker_signal(x, RATE, segs, 0)
    b = diarize.speaker_signal(x, RATE, segs, 1)
    assert len(a) == len(x)
    assert a[int(0.5 * RATE)] == 1.0 and a[int(2 * RATE)] == 0.0 and a[int(3.5 * RATE)] == 0.0
    assert b[int(2 * RATE)] == 1.0 and b[int(0.5 * RATE)] == 0.0
    assert a[0] == 0.0  # 경계 페이드


def test_dialog_merge_dedup_and_text():
    words = {0: [{"word": "안녕하세요", "start": 0.5, "end": 1.2}, {"word": "네", "start": 3.0, "end": 3.3}],
             1: [{"word": "네", "start": 3.02, "end": 3.31}, {"word": "문의", "start": 4.0, "end": 4.5}]}
    segs = [{"start": 0.0, "end": 2.0, "speaker": 0}, {"start": 2.9, "end": 3.4, "speaker": 1},
            {"start": 3.9, "end": 5.0, "speaker": 1}]
    rec, text = diar_dialog.build(words, {0: "상담사", 1: "고객"}, segs)
    assert [w["speaker"] for w in rec["words"]] == [0, 1, 1]  # 3.0초의 "네"는 그 시각의 화자(1)만 남는다
    assert text.splitlines() == ["[00:00.50 ~ 00:01.20] 상담사: 안녕하세요", "[00:03.02 ~ 00:04.50] 고객: 네 문의"]
    rec2, text2 = diar_dialog.rename(rec, {0: "A씨", 1: "B씨"})
    assert text2.splitlines()[0].endswith("A씨: 안녕하세요")
    assert rec2["names"] == {"0": "A씨", "1": "B씨"}
    assert diar_dialog.line_time(text.splitlines()[1]) == pytest.approx(3.02)


def test_paths_diar_sources_and_names(tmp_path):
    for n in ("a.wav", "b.mp3", "c.m4a", "a.spk-A.wav", "a.part-1.wav", "k.merge.wav", "d.txt"):
        (tmp_path / n).write_bytes(b"")
    names = [p.name for p in paths.list_diar_sources(tmp_path)]
    assert names == ["a.wav", "k.merge.wav"]  # 메인 목록과 같은 .wav만(mp3·m4a 제외, 원본 없는 병합 파일은 보임)
    assert "a.spk-A.wav" not in [p.name for p in paths.list_sources(tmp_path)]
    assert paths.diar_base(tmp_path / "a.wav") == "a"
    assert paths.diar_base(tmp_path / "b.MP3") == "b.mp3"
    f = paths.Folders(src=str(tmp_path))
    assert paths.diar_spk_wav_path(f, "a", "B") == tmp_path / "diar-wav" / "a.spk-B.wav"
    assert paths.diar_txt_path(f, "a") == tmp_path / "diar-stt" / "a.diar.stt.txt"
    assert not paths.diar_done(f, "a")


def _fake_transcribe(pcm, cfg, model, tr_id, on_progress=None, stop=None):
    """소리가 있는 구간마다 '말'이라는 단어를 돌려준다."""
    x = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
    segs = vad.to_segments(vad.detect(x)) if np.abs(x).max() > 0 else []
    if on_progress:
        on_progress(1.0)
    return {"transcript": "말 " * len(segs), "words": [{"word": "말", "start": s, "end": e} for s, e in segs]}


def test_job_run_writes_outputs_and_renames(tmp_path):
    x, _ = dialog(turns=6)
    src = tmp_path / "통화.wav"
    wavio.write(src, x[:, None], RATE, 2)
    f = paths.Folders(src=str(tmp_path))
    steps = []
    out = diar_job.run(src, f, stt_cfg={"models": ["m"]}, transcribe=_fake_transcribe,
                       params=diarize.Params(n_speakers=2, use_model=False),
                       progress=lambda s, v, m: steps.append(s))
    assert out["n_speakers"] == 2 and steps[0] == 1 and steps[-1] == 5
    for L in "AB":
        p = paths.diar_spk_wav_path(f, "통화", L)
        assert p.is_file() and wavio.read_info(p).frames == len(x)
    assert paths.diar_done(f, "통화")
    meta = json.loads(paths.diar_json_path(f, "통화").read_text(encoding="utf-8"))
    assert meta["n_speakers"] == 2 and meta["segments"]
    text = paths.diar_txt_path(f, "통화").read_text(encoding="utf-8")
    assert "화자 A: 말" in text and "화자 B: 말" in text
    new = diar_job.rename_speakers(f, "통화", {0: "상담사", 1: "고객"})
    assert "상담사: 말" in new and "화자 A" not in new
    assert json.loads(paths.diar_json_path(f, "통화").read_text(encoding="utf-8"))["names"]["1"] == "고객"


def test_job_mp3_uses_decoder_and_stop(tmp_path):
    x, _ = dialog(turns=4)
    src = tmp_path / "녹음.mp3"
    src.write_bytes(b"mp3")
    f = paths.Folders(src=str(tmp_path))
    out = diar_job.run(src, f, decode=lambda p, s, cb: (x, RATE), do_stt=False,
                       params=diarize.Params(n_speakers=2, use_model=False))
    assert out["base"] == "녹음.mp3"
    assert paths.diar_spk_wav_path(f, "녹음.mp3", "A").is_file()
    assert not paths.diar_done(f, "녹음.mp3")  # 인식하지 않으면 대화록이 없다
    import threading
    ev = threading.Event()
    ev.set()
    with pytest.raises(diarize.DiarizeStopped):
        diar_job.run(src, f, decode=lambda p, s, cb: (x, RATE), do_stt=False, stop=ev)
    with pytest.raises(diar_job.DiarError):
        diar_job.run(tmp_path / "x.m4a", f, do_stt=False)


def test_vad_drops_faint_far_sound():
    """주된 말소리보다 30dB 넘게 작은 소리는 음성으로 보지 않는다 (2026-12-18 사용자 확인)."""
    loud = voice(2.0, *VOICE_A, seed=3)
    faint = voice(2.0, *VOICE_B, seed=4) * 10 ** (-40 / 20)
    gap = np.zeros(int(0.5 * RATE), np.float32)
    x = np.concatenate([gap, loud, gap, faint, gap]) + 1e-5 * np.random.default_rng(0).standard_normal(int(7.0 * RATE)).astype(np.float32)[:len(gap) * 3 + len(loud) + len(faint)]
    segs = vad.to_segments(vad.detect(x))
    assert segs and all(e <= 2.6 for s, e in segs)  # 큰 소리(0.5~2.5초)만
    assert len(vad.to_segments(vad.detect(x, faint_db=0))) > len(segs)  # 규칙을 끄면 작은 소리도 잡힌다


def test_count_model_roundtrip(tmp_path):
    m = diarize.CountModel(np.zeros(3), np.ones(3), np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]), np.zeros(3), [1, 2, 3])
    m.save(tmp_path / "c.npz")
    m2 = diarize.CountModel.load(tmp_path / "c.npz")
    k, prob = m2.predict(np.array([0.0, 5.0, 0.0]))
    assert k == 2 and abs(sum(prob) - 1) < 0.01  # 확률은 소수 셋째 자리로 반올림


def test_job_rerun_clears_old_dialog(tmp_path):
    """FR-58: 다시 처리하면 이전 대화록을 지운다(음성인식을 끄면 예전 대화록이 ✔로 남지 않게). 중지하면 처리 전 상태 그대로다."""
    x, _ = dialog(turns=6)
    src = tmp_path / "통화.wav"
    wavio.write(src, x[:, None], RATE, 2)
    f = paths.Folders(src=str(tmp_path))
    prm = diarize.Params(n_speakers=2, use_model=False)
    diar_job.run(src, f, stt_cfg={"models": ["m"]}, transcribe=_fake_transcribe, params=prm)
    assert paths.diar_done(f, "통화")
    diar_job.run(src, f, do_stt=False, params=prm)
    assert not paths.diar_txt_path(f, "통화").exists() and not paths.diar_stt_json_path(f, "통화").exists()
    assert paths.diar_json_path(f, "통화").is_file()
    # 음성인식 중 중지: 처리 전 상태로 되돌린다 — 이전 결과(대화록 포함)는 그대로 남는다 (2026-12-19 사용자 결정)
    diar_job.run(src, f, stt_cfg={"models": ["m"]}, transcribe=_fake_transcribe, params=prm)
    done_before = paths.diar_txt_path(f, "통화").read_bytes()
    import threading
    ev = threading.Event()

    def stop_in_stt(pcm, cfg, model, tr_id, on_progress=None, stop=None):
        ev.set()
        raise diarize.DiarizeStopped()
    with pytest.raises(diarize.DiarizeStopped):
        diar_job.run(src, f, stt_cfg={"models": ["m"]}, transcribe=stop_in_stt, params=prm, stop=ev)
    assert paths.diar_done(f, "통화") and paths.diar_txt_path(f, "통화").read_bytes() == done_before
    # 음성을 읽기 전에 멈추면 이전 결과를 건드리지 않는다
    diar_job.run(src, f, stt_cfg={"models": ["m"]}, transcribe=_fake_transcribe, params=prm)
    ev2 = threading.Event()
    ev2.set()
    with pytest.raises(diarize.DiarizeStopped):
        diar_job.run(src, f, do_stt=False, params=prm, stop=ev2)
    assert paths.diar_done(f, "통화")


def test_absorb_fragments_merges_attached_slivers_only():
    """음성 덩어리 끝에 붙은 0.25초 미만 조각은 이웃 화자로 합치고, 쉼으로 떨어진 짧은 발화는 둔다."""
    m = 25
    lab = np.array([0] * 100 + [1] * 2 + [-1] * 40 + [1] * 100 + [-1] * 30 + [0] * 10 + [-1] * 30 + [1] * 50)
    out = diarize._absorb_fragments(lab, m)
    assert (out[100:102] == 0).all()          # A 끝에 붙은 B 2프레임 → A
    assert (out[272:282] == 0).all()          # 쉼으로 떨어진 짧은 A("네")는 그대로
    assert (out[142:242] == 1).all() and (out[-50:] == 1).all()
    # 가운데 낀 조각은 더 긴 이웃으로
    lab2 = np.array([0] * 30 + [2] * 5 + [1] * 80)
    assert (diarize._absorb_fragments(lab2, m)[30:35] == 1).all()
    segs = diarize.build_segments(out, np.full(len(out), -1), 2)
    assert min(s.duration for s in segs) > 0.09  # 남은 가장 짧은 것은 쉼으로 떨어진 0.1초 발화


def test_job_stop_while_writing_wavs_keeps_previous_result(tmp_path):
    """P4 DM-2: 화자별 음성 저장 중에 멈추거나 실패하면 이전 결과(3명)를 그대로 두고 새 결과와 섞지 않는다."""
    import threading
    x, _ = dialog(turns=6)
    src = tmp_path / "통화.wav"
    wavio.write(src, x[:, None], RATE, 2)
    f = paths.Folders(src=str(tmp_path))
    diar_job.run(src, f, stt_cfg={"models": ["m"]}, transcribe=_fake_transcribe,
                 params=diarize.Params(n_speakers=3, use_model=False))
    before = {L: paths.diar_spk_wav_path(f, "통화", L).read_bytes() for L in "ABC"}
    meta = paths.diar_json_path(f, "통화").read_bytes()
    ev = threading.Event()
    real_write = wavio.write
    calls = []

    def write_then_stop(path, *a, **k):
        calls.append(path)
        real_write(path, *a, **k)
        ev.set()  # 첫 화자 파일을 쓴 직후 중지
    import unittest.mock as um
    with um.patch.object(diar_job.wavio, "write", write_then_stop), pytest.raises(diarize.DiarizeStopped):
        diar_job.run(src, f, do_stt=False, params=diarize.Params(n_speakers=2, use_model=False), stop=ev)
    assert calls
    assert {L: paths.diar_spk_wav_path(f, "통화", L).read_bytes() for L in "ABC"} == before
    assert paths.diar_json_path(f, "통화").read_bytes() == meta and paths.diar_done(f, "통화")
    assert not [p for p in f.diar_wav_dir.iterdir() if not p.name.endswith(".wav")]  # 임시 파일 없음

    def write_fail(path, *a, **k):
        if len(calls) > 1:
            raise OSError("디스크 가득 참")
        calls.append(path)
        real_write(path, *a, **k)
    with um.patch.object(diar_job.wavio, "write", write_fail), pytest.raises(OSError):
        diar_job.run(src, f, do_stt=False, params=diarize.Params(n_speakers=2, use_model=False))
    assert {L: paths.diar_spk_wav_path(f, "통화", L).read_bytes() for L in "ABC"} == before
    assert not [p for p in f.diar_wav_dir.iterdir() if not p.name.endswith(".wav")]
    # 끝까지 쓰면 화자 수가 줄어든 만큼 이전 파일을 지운다
    diar_job.run(src, f, do_stt=False, params=diarize.Params(n_speakers=2, use_model=False))
    assert not paths.diar_spk_wav_path(f, "통화", "C").exists()
    assert json.loads(paths.diar_json_path(f, "통화").read_text(encoding="utf-8"))["n_speakers"] == 2



def _files(f, base):
    """결과 파일 이름 → 내용 (화자별 WAV·.diar.json·대화록)."""
    out = {}
    for d in (f.diar_wav_dir, f.diar_txt_dir):
        if d.is_dir():
            out.update({q.name: q.read_bytes() for q in d.iterdir() if q.name.startswith(base)})
    return out


def test_job_stop_during_stt_restores_state_before_processing(tmp_path):
    """음성인식 단계에서 멈추면 처리 전 상태로 되돌린다(2026-12-19 사용자 결정):
    처음 처리하던 파일은 아무것도 남기지 않고(○), 이전 결과가 있던 파일은 이전 결과를 그대로 둔다. run·redo 모두."""
    import threading
    x, _ = dialog(turns=6)
    src = tmp_path / "통화.wav"
    wavio.write(src, x[:, None], RATE, 2)
    f = paths.Folders(src=str(tmp_path))
    ev = threading.Event()

    def stop_in_stt(pcm, cfg, model, tr_id, on_progress=None, stop=None):
        ev.set()  # 첫 화자 인식 중에 중지
        return _fake_transcribe(pcm, cfg, model, tr_id, on_progress, stop)
    # 1) 처음 처리: 아무것도 남지 않는다
    with pytest.raises(diarize.DiarizeStopped):
        diar_job.run(src, f, stt_cfg={"models": ["m"]}, transcribe=stop_in_stt,
                     params=diarize.Params(n_speakers=2, use_model=False), stop=ev)
    assert _files(f, "통화") == {}
    assert not paths.diar_done(f, "통화") and not paths.diar_json_path(f, "통화").exists()
    # 2) 이전 결과(3명, 대화록까지)가 있으면 그대로 둔다
    diar_job.run(src, f, stt_cfg={"models": ["m"]}, transcribe=_fake_transcribe,
                 params=diarize.Params(n_speakers=3, use_model=False))
    before = _files(f, "통화")
    assert paths.diar_done(f, "통화") and len([n for n in before if n.endswith(".wav")]) == 3
    ev.clear()
    with pytest.raises(diarize.DiarizeStopped):
        diar_job.run(src, f, stt_cfg={"models": ["m"]}, transcribe=stop_in_stt,
                     params=diarize.Params(n_speakers=2, use_model=False), stop=ev)
    assert _files(f, "통화") == before
    # 3) 구간을 고쳐 다시 만들기(redo)도 같다
    meta, _ = diar_job.load_result(f, "통화")
    segs = [diarize.Segment(s["start"], s["end"], 0) for s in meta["segments"]]
    ev.clear()
    with pytest.raises(diarize.DiarizeStopped):
        diar_job.redo(src, f, segs, {0: "상담사"}, stt_cfg={"models": ["m"]}, transcribe=stop_in_stt, stop=ev)
    assert _files(f, "통화") == before


def test_job_stt_failure_keeps_split_result(tmp_path):
    """음성인식이 실패(서버 오류 등)하면 화자 분리 결과(화자별 WAV·.diar.json)는 저장하고 대화록은 없다(◐)."""
    from wavepro.stt import client
    x, _ = dialog(turns=6)
    src = tmp_path / "통화.wav"
    wavio.write(src, x[:, None], RATE, 2)
    f = paths.Folders(src=str(tmp_path))

    def fail(pcm, cfg, model, tr_id, on_progress=None, stop=None):
        raise client.SttError("서버 거부(401)", retry=False)
    with pytest.raises(client.SttError):
        diar_job.run(src, f, stt_cfg={"models": ["m"]}, transcribe=fail, params=diarize.Params(n_speakers=2, use_model=False))
    assert paths.diar_json_path(f, "통화").is_file() and not paths.diar_done(f, "통화")
    assert paths.diar_spk_wav_path(f, "통화", "A").is_file() and paths.diar_spk_wav_path(f, "통화", "B").is_file()
    assert not [q for q in f.diar_wav_dir.iterdir() if not q.name.endswith(".wav")]


def test_model_path_also_drops_faint_far_sound(monkeypatch):
    """P4 dm-9: 프레임 판정 모델 경로도 30dB 먼 소리를 음성에서 뺀다."""
    from wavepro.audio import features as F

    class SoundIsSpeech:  # 큰 소리(0.5~2.5초)와 작은 소리(3.0~5.0초)를 크기와 상관없이 모두 음성이라고 보는 모델
        def predict(self, x):
            p = np.zeros((len(F.log_energy(x)), 3), np.float32)
            p[50:250, 1] = p[300:500, 1] = 1.0
            p[:, 0] = 1.0 - p[:, 1]
            return p
    monkeypatch.setattr(diarize, "_model", lambda: SoundIsSpeech())
    loud = voice(2.0, *VOICE_A, seed=3)
    faint = voice(2.0, *VOICE_B, seed=4) * 10 ** (-40 / 20)
    gap = np.zeros(int(0.5 * RATE), np.float32)
    x = np.concatenate([gap, loud, gap, faint, gap])
    x = x + 1e-5 * np.random.default_rng(0).standard_normal(len(x)).astype(np.float32)
    probs = SoundIsSpeech().predict(F.prepare(x, RATE))
    assert len(vad.to_segments(probs[:, 1] > 0.5)) >= 2  # 모델은 작은 소리도 음성으로 본다
    res = diarize.diarize(x, RATE, diarize.Params(n_speakers=1, use_model=True))
    assert res.segments and all(s.end <= 2.7 for s in res.segments)



class _SignSpk:
    """가짜 화자 지문 모델: 특징 0번 값의 부호가 화자(+1 = A, -1 = B). 지문 = 창 평균, 점수 = 10 × 곱."""
    threshold = 0.0

    def embed_windows(self, feat, wins):
        return np.array([[feat[s:e, 0].mean()] for s, e in wins])

    class back:
        @staticmethod
        def score_matrix(y):
            return 10.0 * (y @ y.T)


def test_recheck_fixes_short_turn_swallowed_by_neighbor():
    """짧은 말 다시 확인(2026-12-19 사용자 보고: 쉼 없이 주고받는 통화에서 0.6초 '알겠습니다'가 앞뒤 화자에 묻힘).
    20초 내내 말하는 녹음에서 A가 말하던 중 B가 0.6초 끼어든 구간을 A로 잘못 붙인 결과를 주면,
    재확인이 그 구간만 B로 되돌리고 나머지는 건드리지 않는다. 기준이 모자라거나 차이가 작으면 바꾸지 않는다."""
    hop = diarize.HOP_S
    n = 2000
    truth = np.zeros(n, int)
    truth[1000:] = 1
    truth[600:660] = 1          # 6.0~6.6초 B의 짧은 말
    feat = np.where(truth == 0, 1.0, -1.0)[:, None] + 0.05 * np.random.default_rng(0).standard_normal((n, 1))
    labels = np.where(np.arange(n) < 1000, 0, 1)   # 재분할이 짧은 말을 A에 붙인 결과
    # 음량: 말 사이 경계(6.0초·6.6초)에서 잠깐 작아진다
    x = 0.1 * np.sin(np.arange(n * 80) * 0.3).astype(np.float32)
    for t in (6.0, 6.6):
        x[int(t * 8000) - 120:int(t * 8000) + 120] *= 0.01
    sp_idx = np.arange(n)
    wins = [(s, s + 150) for s in range(0, n - 150 + 1, 75)]
    spk = _SignSpk()
    Y = spk.embed_windows(feat, wins)
    p = diarize.Params()
    out, changed = diarize.recheck_short(labels, x, sp_idx, feat, wins, Y, spk, p)
    assert changed == 1
    assert (out[610:650] == 1).all()                          # 짧은 말이 B로 돌아온다
    assert (out[:590] == 0).all() and (out[670:1000] == 0).all() and (out[1000:] == 1).all()  # 나머지 그대로
    # 차이가 기준(recheck_margin)보다 작으면 바꾸지 않는다
    same, changed = diarize.recheck_short(labels, x, sp_idx, 0.1 * feat, wins, spk.embed_windows(0.1 * feat, wins),
                                          spk, p)
    assert changed == 0 and (same == labels).all()
    # 끄면 그대로
    res = diarize.Result([], 2, n * hop, labels >= 0, labels, {}, np.full(n, -1))
    assert diarize._recheck(res, x, sp_idx, feat, wins, Y, spk, diarize.Params(recheck=False)) is res
