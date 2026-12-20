"""대화 병합 순수 로직 시험 (FR-32, FR-34, FR-35, FR-38, FR-39, FR-02, FR-03, NFR-08, NFR-09)."""
import json

import numpy as np
import pytest

from tests.conftest import synth_speech
from wavepro import config, paths
from wavepro.audio import merge, wavio
from wavepro.paths import Folders
from wavepro.stt import dialog


def touch(folder, *names):
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        (folder / n).write_bytes(b"")


# ---------- 짝 찾기 (FR-32) ----------
def test_find_pairs_sample_names_and_case(tmp_path):
    touch(tmp_path, "20241119164515_1028_rx.wav", "20241119164515_1028_tx.wav",
          "20241119164649_1005_RX.WAV", "20241119164649_1005_Tx.wav", "20241119170140_1033_tx.wav",
          "other.wav", "20241119164515_1028.merge.wav", "20241119164515_1028_rx.part-1.wav", "x_rx.txt", "a-rx.wav")
    pairs = merge.find_pairs(tmp_path)
    assert [p.key for p in pairs] == ["20241119164515_1028", "20241119164649_1005", "20241119170140_1033"]
    assert pairs[0].complete and pairs[1].complete
    assert pairs[1].rx.name == "20241119164649_1005_RX.WAV"
    assert not pairs[2].complete and pairs[2].missing == "rx"


def test_side_of_excludes_merge_and_part():
    assert merge.side_of("k_rx.wav") == ("k", "rx")
    assert merge.side_of("K_TX.WAV") == ("K", "tx")
    assert merge.side_of("k.merge.wav") is None
    assert merge.side_of("k_rx.part-3.wav") is None
    assert merge.side_of("k_rx2.wav") is None


def test_partner_keys_only_complete(tmp_path):
    touch(tmp_path, "a_rx.wav", "a_tx.wav", "b_tx.wav")
    files = sorted(tmp_path.iterdir())
    keys = merge.partner_keys(files)
    assert keys == {str(tmp_path / "a_rx.wav").lower(): "a", str(tmp_path / "a_tx.wav").lower(): "a"}


def test_valid_offset_range():
    assert merge.valid_offset("0") == 0 and merge.valid_offset("+180") == 180 and merge.valid_offset("−120") == -120
    assert merge.valid_offset("5000") == 5000 and merge.valid_offset("-5000") == -5000
    assert merge.valid_offset("5001") is None and merge.valid_offset("1.5") is None and merge.valid_offset("") is None


# ---------- 맞춤·보정 (FR-34) ----------
def audio(x, rate, sampwidth=2):
    x = np.asarray(x, np.float32)
    if x.ndim == 1:
        x = x[:, None]
    return wavio.Audio(x, wavio.WavInfo(rate, x.shape[1], sampwidth, len(x)))


def test_prepare_resamples_to_higher_rate_and_mono():
    rx = audio(synth_speech(2.0, 8000)[:, 0], 8000)
    tx = audio(synth_speech(1.0, 16000, channels=2), 16000, 3)
    prep = merge.prepare(rx, tx)
    assert prep.rate == 16000 and prep.sampwidth == 3
    assert prep.rx.ndim == 1 and len(prep.rx) == 32000 and len(prep.tx) == 16000
    r, t = merge.apply_offset(prep, 0)
    assert len(r) == len(t) == 32000 and not t[16000:].any()     # 짧은 쪽 끝 무음


def test_stereo_source_is_averaged():
    x = np.stack([np.full(100, 0.5), np.full(100, -0.1)], axis=1)
    assert np.allclose(merge.to_mono(x), 0.2)


def test_offset_positive_and_negative():
    rx = audio(np.ones(8000) * 0.1, 8000)
    tx = audio(np.arange(8000) / 8000 * 0.5, 8000)
    prep = merge.prepare(rx, tx)
    r, t = merge.apply_offset(prep, 500)          # + : 상담사 앞에 0.5초 무음
    assert len(r) == len(t) == 12000
    assert not t[:4000].any() and np.allclose(t[4000:], prep.tx)
    assert not r[8000:].any()
    r, t = merge.apply_offset(prep, -250)         # − : 상담사 앞부분 0.25초 잘라냄
    assert len(r) == len(t) == 8000
    assert np.allclose(t[:6000], prep.tx[2000:]) and not t[6000:].any()


def test_write_merge_lr_samples_and_bits(tmp_path):
    rx = audio(synth_speech(1.5, 8000, seed=1)[:, 0], 8000, 2)
    tx = audio(synth_speech(1.0, 8000, seed=2)[:, 0] * 0.5, 8000, 3)
    prep = merge.prepare(rx, tx)
    out = tmp_path / "병합" / "k.merge.wav"
    frames, rate, bits = merge.write_merge(out, prep, 200)
    back = wavio.read(out)
    assert (back.info.channels, back.info.rate, back.info.sampwidth) == (2, 8000, 3) and bits == 24
    r, t = merge.apply_offset(prep, 200)
    q = lambda x: np.clip(np.round(x.astype(np.float64) * 8388608.0), -8388608, 8388607) / 8388608.0  # 24비트 양자화
    assert np.array_equal(back.samples[:, 0].astype(np.float64), q(r).astype(np.float32).astype(np.float64))
    assert np.array_equal(back.samples[:, 1].astype(np.float64), q(t).astype(np.float32).astype(np.float64))
    assert [p.name for p in out.parent.iterdir()] == ["k.merge.wav"]      # 임시 파일 없음 (NFR-09)
    merge.write_merge(out, prep, 0)                                        # 덮어쓰기(다시 병합)
    assert wavio.read_info(out).frames == len(prep.rx)


def test_play_signal_targets():
    rx, tx = np.ones(10, np.float32), np.zeros(10, np.float32)
    assert merge.play_signal(rx, tx, "both").shape == (10, 2)
    assert np.all(merge.play_signal(rx, tx, "cust") == 1) and merge.play_signal(rx, tx, "cust").shape == (10, 1)
    assert np.all(merge.play_signal(rx, tx, "agent") == 0)


# ---------- 대화록 (FR-38) ----------
def W(word, s, e):
    return {"word": word, "start": s, "end": e}


def test_dialog_order_speaker_change_and_format():
    tx = [W("네", 0.42, 0.6), W("고객님", 0.65, 1.0), W("무엇을", 1.1, 1.4), W("도와드릴까요", 1.5, 2.0)]
    rx = [W("요금", 3.1, 3.4), W("문의", 3.5, 3.8), W("좀", 3.85, 3.9), W("하려고요", 4.0, 4.5)]
    rec, text = dialog.build(rx, tx, 0)
    assert text == "[00:00.42] 상담사: 네 고객님 무엇을 도와드릴까요\n[00:03.10] 고객: 요금 문의 좀 하려고요\n"
    assert rec["offset_ms"] == 0 and len(rec["utterances"]) == 2 and len(rec["words"]) == 8
    assert {w["speaker"] for w in rec["words"]} == {"rx", "tx"}


def test_dialog_same_time_customer_first_and_gap():
    rx = [W("a", 1.0, 1.2)]
    tx = [W("b", 1.0, 1.1)]
    assert dialog.build(rx, tx)[1] == "[00:01.00] 고객: a\n[00:01.00] 상담사: b\n"
    near = [W("x", 0.0, 1.0), W("y", 1.79, 2.0)]            # 쉼 0.79초 → 이어짐
    far = [W("x", 0.0, 1.0), W("y", 1.8, 2.0)]              # 쉼 0.8초 → 새 발화
    assert dialog.build(near, [])[1] == "[00:00.00] 고객: x y\n"
    assert dialog.build(far, [])[1] == "[00:00.00] 고객: x\n[00:01.80] 고객: y\n"


def test_dialog_offset_shifts_counselor():
    tx = [W("네", 0.42, 0.6)]
    rec, text = dialog.build([], tx, 500)
    assert text == "[00:00.92] 상담사: 네\n"
    assert rec["words"][0]["start"] == 0.42 and rec["words"][0]["merged_start"] == pytest.approx(0.92)
    rec, text = dialog.build([], [W("a", 0.1, 0.2), W("b", 1.0, 1.2)], -500)   # 잘려 나간 단어는 뺀다
    assert text == "[00:00.50] 상담사: b\n"


def test_fmt_ts_floor_and_hours():
    assert dialog.fmt_ts(0.299) == "00:00.29" and dialog.fmt_ts(0.29) == "00:00.29"
    assert dialog.fmt_ts(59.999) == "00:59.99" and dialog.fmt_ts(3725.129) == "62:05.12"


def test_empty_dialog():
    rec, text = dialog.build([], [], 0)
    assert text == "" and rec["utterances"] == []


def test_line_time_and_current_line():
    assert dialog.line_time("[01:02.50] 고객: 네") == 62.5
    assert dialog.line_time("고객: 네") is None and dialog.line_time("[1:2.5] x") is None
    times = [0.0, None, 3.0, 5.0]
    assert dialog.current_line(times, 4.0) == 2 and dialog.current_line(times, 0.0) == 0


# ---------- 저장 폴더·파일 규칙 (FR-02, FR-03, FR-39) ----------
def test_default_merge_folders(tmp_path):
    f = Folders(src=str(tmp_path))
    assert f.merge_wav_dir == tmp_path / "merge-wav" and f.merge_txt_dir == tmp_path / "merge-stt"
    assert paths.FOLDER_LABELS["merge_wav"] == "병합 음성 Wav" and paths.FOLDER_LABELS["merge_txt"] == "병합 음성인식 Text"
    assert paths.merge_wav_path(f, "k").name == "k.merge.wav"
    assert paths.merge_txt_path(f, "k").name == "k.merge.stt.txt" and paths.merge_json_path(f, "k").name == "k.merge.stt.json"


def test_merge_folder_conflicts(tmp_path):
    assert paths.merge_folder_conflicts(Folders(src=str(tmp_path))) == []
    f = Folders(src=str(tmp_path), merge_wav=str(tmp_path / "MANUAL-PART-WAV"))     # 기본 폴더와 대소문자만 다름
    assert paths.merge_folder_conflicts(f) == [("merge_wav", "wav")]
    assert paths.MERGE_CONFLICT_MESSAGE in paths.merge_conflict_message(f)
    g = Folders(src=str(tmp_path), auto_txt=str(tmp_path / "X"), merge_txt=str(tmp_path / "X"))
    assert paths.merge_folder_conflicts(g) == [("merge_txt", "auto_txt")]
    assert paths.folder_conflict(g) is None          # 사용자·자동 분할 겹침 검사는 그대로


def test_merge_done_needs_two_dialog_files(tmp_path):
    """v0.3.0(FR-39·FR-47): 대화록 두 파일(.merge.stt.txt·.merge.stt.json)만 있으면 완료. .merge.wav는 보지 않는다."""
    f = Folders(src=str(tmp_path))
    touch(f.merge_wav_dir, "k.merge.wav", "j.merge.wav")
    touch(f.merge_txt_dir, "k.merge.stt.txt", "k.merge.stt.json", "j.merge.stt.txt", "n.merge.stt.txt", "N.merge.stt.json")
    assert paths.merge_done(f, "k") and not paths.merge_done(f, "j") and not paths.merge_done(f, "z")
    assert paths.merge_done(f, "n")                                   # 병합 Wav 없이도 완료(생성 끔)
    assert paths.merge_done_keys(f) == {"k", "n"}
    assert paths.merge_done_keys(Folders()) == set()                  # 원본 폴더 없음


# ---------- 병합 Wav 생성 옵션 (FR-47, v0.3.0) ----------
def test_mono_adds_and_clips_only_overflow():
    rx = np.array([0.2, 0.7, -0.8, 0.5, 0.0], np.float32)
    tx = np.array([0.3, 0.6, -0.5, -0.5, 0.0], np.float32)
    m = merge.mono(rx, tx)
    assert m.shape == (5, 1) and m.dtype == np.float32
    assert np.allclose(m[:, 0], [0.5, 1.0, -1.0, 0.0, 0.0])          # 평균이 아닌 합, 넘친 표본만 자름
    assert merge.merge_signal(rx, tx, 2).shape == (5, 2) and np.array_equal(merge.merge_signal(rx, tx, 2), merge.stereo(rx, tx))
    with pytest.raises(ValueError):
        merge.merge_signal(rx, tx, 3)


def test_write_merge_mono_keeps_bits_and_rate(tmp_path):
    rx = audio(synth_speech(1.5, 16000, seed=1)[:, 0], 16000, 2)
    tx = audio(synth_speech(1.0, 8000, seed=2)[:, 0] * 0.5, 8000, 3)
    prep = merge.prepare(rx, tx)
    out = tmp_path / "k.merge.wav"
    frames, rate, bits = merge.write_merge(out, prep, -100, channels=1)
    back = wavio.read(out)
    assert (back.info.channels, back.info.rate, back.info.sampwidth) == (1, 16000, 3) and (rate, bits) == (16000, 24)
    r, t = merge.apply_offset(prep, -100)
    assert frames == len(r) == back.info.frames
    q = lambda x: np.clip(np.round(x.astype(np.float64) * 8388608.0), -8388608, 8388607) / 8388608.0
    expect = q(np.clip(r + t, -1, 1).astype(np.float32)).astype(np.float32)
    assert np.array_equal(back.samples[:, 0], expect)
    assert [p.name for p in tmp_path.iterdir()] == ["k.merge.wav"]   # 임시 파일 없음 (NFR-09)
    merge.write_merge(out, prep, 0, channels=2)                        # 스테레오로 덮어쓰기
    assert wavio.read_info(out).channels == 2


def test_merge_options_config(tmp_path):
    T = {"agent_side": "tx"}  # 화자 지정 기본값 (FR-48)
    assert config.load(tmp_path / "없음.json")["merge"] == {"make_wav": True, "wav_channels": "mono", **T}   # 기본값: 생성·모노
    p = tmp_path / "c.json"
    for raw, expect in (({"make_wav": False, "wav_channels": "stereo"}, {"make_wav": False, "wav_channels": "stereo", **T}),
                        ({"make_wav": "no", "wav_channels": "5.1"}, {"make_wav": True, "wav_channels": "mono", **T}),
                        ({"wav_channels": "stereo"}, {"make_wav": True, "wav_channels": "stereo", **T}),
                        (7, {"make_wav": True, "wav_channels": "mono", **T})):
        p.write_text(json.dumps({"merge": raw}), encoding="utf-8")
        assert config.load(p)["merge"] == expect
    cfg = config.load(p)
    cfg["merge"] = {"make_wav": False, "wav_channels": "stereo"}
    assert config.save(cfg, p) and config.load(p)["merge"] == {"make_wav": False, "wav_channels": "stereo", **T}
    assert config.DEFAULT["merge"] == {"make_wav": True, "wav_channels": "mono", **T}


def test_list_sources_shows_merge_wav_when_pair_is_elsewhere(tmp_path):
    """사용자 결정(2026-12-20): 병합 저장 폴더를 원본 음성 폴더로 열면 병합 파일도 작업할 음성으로 보여 준다."""
    touch(tmp_path, "k.merge.wav", "j.merge.wav", "j_tx.wav")
    assert [p.name for p in paths.list_sources(tmp_path)] == ["j_tx.wav", "k.merge.wav"]


def test_list_sources_excludes_merge_wav(tmp_path):
    touch(tmp_path, "k_rx.wav", "k_tx.wav", "k.merge.wav", "K.MERGE.WAV2", "a.wav", "a.part-1.wav")
    assert [p.name for p in paths.list_sources(tmp_path)] == ["a.wav", "k_rx.wav", "k_tx.wav"]


def test_old_config_without_merge_folders(tmp_path):
    p = tmp_path / "old.json"
    p.write_text(json.dumps({"folders": {"src": "D:/x", "full": "", "wav": "W", "part_txt": "", "auto_wav": "", "auto_txt": ""}}),
                 encoding="utf-8")
    cfg = config.load(p)
    f = Folders.from_dict(cfg["folders"])
    assert f.merge_wav == "" and f.merge_txt == "" and f.wav == "W"
    assert Folders.from_dict({"src": "x"}).merge_wav == ""


def test_write_text_atomic_no_bom_korean_path(tmp_path):
    path = tmp_path / "한글 폴더" / "k.merge.stt.txt"
    paths.write_text_atomic(path, "[00:00.42] 상담사: 네\n")
    assert path.read_bytes() == "[00:00.42] 상담사: 네\n".encode("utf-8")
    assert [x.name for x in path.parent.iterdir()] == ["k.merge.stt.txt"]


def test_channel_result_states_and_save_keeps_parts(tmp_path):
    f = Folders(src=str(tmp_path))
    assert paths.channel_result(f, "k_rx") == ("none", None)
    paths.write_text(paths.full_stt_path(f, "k_rx"), "문장만 있음")
    assert paths.channel_result(f, "k_rx")[0] == "nowords"
    paths.save_meta(f, "k_rx", {"words": [], "parts": {"1": [0.0, 1.0]}})
    assert paths.channel_result(f, "k_rx")[0] == "nowords"       # 문장은 있는데 단어 시간 없음
    paths.save_channel_result(f, "k_rx", "새 문장", [W("새", 0.1, 0.2)])
    assert paths.channel_result(f, "k_rx") == ("words", [W("새", 0.1, 0.2)])
    assert paths.load_meta(f, "k_rx")["parts"] == {"1": [0.0, 1.0]}  # 분할 구간 기록 유지
    assert paths.read_text(paths.full_stt_path(f, "k_rx")) == "새 문장"
    paths.save_channel_result(f, "k_tx", "", [])                    # 무음 채널: 다시 인식하지 않는다
    assert paths.channel_result(f, "k_tx") == ("words", [])


# ---------- P4 되돌림 보강 (dm-5, dm-8) ----------
BROKEN_RIFF = b"RIFF\x24\x00\x00\x00WAVEjunk\xff\xff\xff\xffabcdefgh"   # 청크 크기가 깨져 wave가 RuntimeError를 낸다


def test_broken_riff_is_unsupported(tmp_path):
    p = tmp_path / "깨진_rx.wav"
    p.write_bytes(BROKEN_RIFF)
    with pytest.raises(wavio.UnsupportedWav):
        wavio.read_info(p)
    with pytest.raises(wavio.UnsupportedWav):
        wavio.read(p)


def test_write_abort_keeps_existing_file(tmp_path):
    out = tmp_path / "k.merge.wav"
    wavio.write(out, np.zeros((80, 2), np.float32), 8000, 2)
    before = out.read_bytes()
    with pytest.raises(wavio.WriteAborted):
        wavio.write(out, np.ones((160, 2), np.float32) * 0.5, 8000, 2, replace=True, abort=lambda: True)
    assert out.read_bytes() == before and [x.name for x in tmp_path.iterdir()] == ["k.merge.wav"]


def test_clear_merge_result_leaves_wav(tmp_path):
    f = Folders(src=str(tmp_path))
    touch(f.merge_wav_dir, "k.merge.wav")
    touch(f.merge_txt_dir, "k.merge.stt.txt", "k.merge.stt.json")
    paths.clear_merge_result(f, "k", -250)
    assert not paths.merge_done(f, "k") and paths.merge_wav_path(f, "k").exists()
    assert not paths.merge_txt_path(f, "k").exists() and paths.merge_offset(f, "k") == -250   # 보정값은 남는다 (ND-1)
    rec = paths.load_merge_record(f, "k")
    assert rec["words"] == [] and rec["utterances"] == [] and rec["pending"] is True
    assert paths.merge_done_keys(f) == set()
    paths.clear_merge_result(f, "없음", 0)   # 없어도 오류 아님


# ---------- 화자 지정 (FR-48, v0.3.0) ----------
def test_role_mapping_single_source():
    assert merge.role_sides() == merge.role_sides("tx") == {"cust": "rx", "agent": "tx"}
    assert merge.role_sides("rx") == {"cust": "tx", "agent": "rx"}
    assert merge.side_role("rx") == "cust" and merge.side_role("tx") == "agent"
    assert merge.side_role("rx", "rx") == "agent" and merge.side_role("tx", "rx") == "cust"
    assert merge.speaker_name("tx", "rx") == "고객" and merge.side_label("rx", "rx") == "상담사(rx)"
    for bad in ("", "TX", "고객", None, 3):
        assert merge.norm_agent_side(bad) == "tx"
    assert merge.norm_agent_side("rx") == "rx"


def _prep_distinct():
    rx = np.linspace(-0.5, 0.5, 800).astype(np.float32)
    tx = np.full(600, 0.25, np.float32)
    return merge.Prepared(8000, 2, rx, tx), rx, tx


def test_apply_offset_follows_agent_side():
    prep, rx, tx = _prep_distinct()
    c, a = merge.apply_offset(prep, 50, "rx")                             # 상담사 rx 앞에 50ms(400표본) 무음
    assert len(c) == len(a) == 1200
    assert np.array_equal(c[:600], tx) and np.all(c[600:] == 0)
    assert np.all(a[:400] == 0) and np.array_equal(a[400:], rx)
    c, a = merge.apply_offset(prep, -25, "rx")                            # 상담사 rx 앞 200표본 잘라냄
    assert np.array_equal(a[:600], rx[200:]) and np.array_equal(c, tx)
    r0, t0 = merge.apply_offset(prep, 50)                                 # 기본은 tx에 적용 (예전과 같음)
    r1, t1 = merge.apply_offset(prep, 50, "tx")
    assert np.array_equal(r0, r1) and np.array_equal(t0, t1) and np.all(t0[:400] == 0) and np.array_equal(r0[:800], rx)


def test_write_merge_default_bytes_unchanged_and_rx_agent_lr(tmp_path):
    prep, rx, tx = _prep_distinct()
    for ch in (1, 2):
        a, b = tmp_path / f"a{ch}.wav", tmp_path / f"b{ch}.wav"
        merge.write_merge(a, prep, 30, channels=ch)
        merge.write_merge(b, prep, 30, channels=ch, agent_side="tx")
        assert a.read_bytes() == b.read_bytes()                            # 기본값은 바이트 단위로 같다
    out = tmp_path / "rx.wav"
    merge.write_merge(out, prep, 0, channels=2, agent_side="rx")
    m = wavio.read(out)
    assert np.allclose(m.samples[:600, 0], tx, atol=1 / 32768)            # L = 고객 = tx
    assert np.allclose(m.samples[:, 1], rx, atol=1 / 32768)               # R = 상담사 = rx


def test_dialog_build_with_rx_agent():
    cust = [W("t", 1.0, 1.2)]                                              # 고객 = tx 파일
    agent = [W("r", 1.0, 1.1), W("s", 3.0, 3.1)]                           # 상담사 = rx 파일
    rec, text = dialog.build(cust, agent, 500, "rx")
    assert text == "[00:01.00] 고객: t\n[00:01.50] 상담사: r\n[00:03.50] 상담사: s\n"
    assert [w["speaker"] for w in rec["words"]] == ["tx", "rx", "rx"]
    assert [u["name"] for u in rec["utterances"]] == ["고객", "상담사", "상담사"]
    assert dialog.build(cust, agent, 0, "rx")[1].splitlines()[0] == "[00:01.00] 고객: t"   # 같은 시각이면 고객 먼저
    assert dialog.build([W("a", 0, 1)], [W("b", 2, 3)])[0] == dialog.build([W("a", 0, 1)], [W("b", 2, 3)], 0, "tx")[0]


def test_merge_agent_side_record(tmp_path):
    from wavepro.paths import Folders
    f = Folders(src=str(tmp_path))
    assert paths.merge_agent_side(f, "k") == "tx"                         # 기록 없음
    p = paths.merge_json_path(f, "k")
    p.parent.mkdir(parents=True, exist_ok=True)
    for rec, expect in (({"offset_ms": 0}, "tx"), ({"agent_side": "rx"}, "rx"), ({"agent_side": "x"}, "tx")):
        p.write_text(json.dumps(rec), encoding="utf-8")
        assert paths.merge_agent_side(f, "k") == expect


def test_merge_options_agent_side(tmp_path):
    p = tmp_path / "c.json"
    for raw, expect in (({"agent_side": "rx"}, "rx"), ({"agent_side": "RX"}, "tx"), ({"agent_side": None}, "tx"), ({}, "tx")):
        p.write_text(json.dumps({"merge": raw}), encoding="utf-8")
        assert config.load(p)["merge"]["agent_side"] == expect
