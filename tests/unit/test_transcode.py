"""음성 변환 순수 로직 시험 (FR-49): 대상 판단·저장 경로(코덱 변환 Wav 폴더)·이미 있음·PCM 합치기·8kHz·16bit·모노 저장. Qt 없이 돈다."""
import threading

import numpy as np
import pytest

from tests.conftest import synth_speech
from wavepro.audio import transcode, wavio


def fake_decode(samples, rate):
    def decode(path, stop, on_progress):
        if on_progress:
            on_progress(len(samples) / rate)
        return samples, rate
    return decode


def touch(p, data=b"x"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def no_tmp(folder):
    return not [p for p in folder.iterdir() if p.suffix == ".tmp"]


def test_clock_format():
    """변환 창 상태의 음성 길이 표시(걸린 시간과 구분)."""
    assert transcode.clock(332.46) == "05:32.5"
    assert transcode.clock(2.0) == "00:02.0"
    assert transcode.clock(3723.4) == "1:02:03.4"
    assert transcode.clock(-1) == "00:00.0"


def test_is_target_ignores_case():
    for name in ("a.mp3", "b.MP3", "c.m4a", "d.M4A", "e.Mp3"):
        assert transcode.is_target(name)
    for name in ("a.wav", "a.mp4", "a.aac", "a", "a.mp3.txt"):
        assert not transcode.is_target(name)


def test_wav_path_same_folder_same_name(tmp_path):
    assert transcode.wav_path_for(tmp_path / "a_rx.mp3") == tmp_path / "a_rx.wav"
    assert transcode.wav_path_for(tmp_path / "x.y.M4A") == tmp_path / "x.y.wav"


def test_wav_path_in_out_dir(tmp_path):
    """저장 폴더(코덱 변환 Wav)를 주면 그 폴더에 같은 이름 .wav (FR-49)."""
    out = tmp_path / "codec-wav"
    assert transcode.wav_path_for(tmp_path / "a_rx.mp3", out) == out / "a_rx.wav"
    assert transcode.wav_path_for(tmp_path / "x.y.M4A", str(out)) == out / "x.y.wav"
    assert transcode.wav_path_for(tmp_path / "a.mp3", tmp_path) == tmp_path / "a.wav"  # 입력 = 저장 폴더


def test_list_targets_exists_judged_in_out_dir(tmp_path):
    """'이미 있음'·이름 겹침은 저장 폴더 기준: 원본 폴더의 같은 이름 .wav는 세지 않는다."""
    src, out = tmp_path / "src", tmp_path / "out"
    touch(src / "a.mp3")
    touch(src / "a.wav")               # 원본 폴더에만 있음 → 이미 있음 아님
    touch(src / "b.m4a")
    touch(src / "b.mp3")               # 같은 out\\b.wav → 겹침
    touch(out / "b.wav")               # 저장 폴더에 있음 → 이미 있음
    ts = transcode.list_targets(src, out)
    assert [t.src.name for t in ts] == ["a.mp3", "b.m4a", "b.mp3"]
    assert [t.dst for t in ts] == [out / "a.wav", out / "b.wav", out / "b.wav"]
    assert [t.exists for t in ts] == [False, True, True]
    assert ts[2].clash == src / "b.m4a"
    assert [t.exists for t in transcode.list_targets(src, tmp_path / "없는 폴더")] == [False, False, False]


def test_convert_file_creates_out_dir_and_respects_exists(tmp_path):
    """저장 폴더가 없으면 만든다. 저장 폴더에 있으면 건너뛰고, 덮어쓰기면 바꾼다."""
    src = touch(tmp_path / "a.mp3")
    dst = tmp_path / "codec-wav" / "깊은" / "a.wav"
    decode = fake_decode(synth_speech(1.0, 22050, 1), 22050)
    info = transcode.convert_file(src, decode, dst=dst)
    assert dst.is_file() and (info.rate, info.channels) == (8000, 1)
    assert not (tmp_path / "a.wav").exists()
    dst.write_bytes(b"old")
    with pytest.raises(transcode.AlreadyExists):
        transcode.convert_file(src, decode, dst=dst)
    assert dst.read_bytes() == b"old"
    transcode.convert_file(src, decode, overwrite=True, dst=dst)
    assert wavio.read_info(dst).rate == 8000 and no_tmp(dst.parent)


def test_list_targets_sorted_exists_and_clash(tmp_path):
    touch(tmp_path / "b.MP3", b"12345")
    touch(tmp_path / "a.m4a")
    touch(tmp_path / "a.mp3")          # a.m4a와 같은 a.wav → 겹침
    touch(tmp_path / "c.mp3")
    touch(tmp_path / "c.wav")          # 이미 있음
    touch(tmp_path / "note.txt")
    touch(tmp_path / "sub" / "d.mp3")  # 하위 폴더는 보지 않는다
    ts = transcode.list_targets(tmp_path)
    assert [t.src.name for t in ts] == ["a.m4a", "a.mp3", "b.MP3", "c.mp3"]
    assert [t.exists for t in ts] == [False, False, False, True]
    assert ts[0].clash is None and ts[1].clash == tmp_path / "a.m4a"
    assert ts[2].size == 5 and ts[2].kind == "MP3" and ts[2].dst == tmp_path / "b.wav"
    assert transcode.list_targets(tmp_path / "없음") == []


def test_pcm_to_float_kinds():
    i16 = np.array([0, 16384, -32768, 32767], "<i2").tobytes()
    assert np.allclose(transcode.pcm_to_float(i16, "i16", 1)[:, 0], [0, 0.5, -1, 32767 / 32768])
    u8 = np.array([128, 192, 0], np.uint8).tobytes()
    assert np.allclose(transcode.pcm_to_float(u8, "u8", 1)[:, 0], [0, 0.5, -1])
    f32 = np.array([0.1, -0.2, 0.3, -0.4], "<f4").tobytes()
    st = transcode.pcm_to_float(f32, "f32", 2)
    assert st.shape == (2, 2) and np.allclose(st[1], [0.3, -0.4])
    i32 = np.array([1 << 30], "<i4").tobytes()
    assert np.allclose(transcode.pcm_to_float(i32, "i32", 1)[:, 0], [0.5])
    with pytest.raises(transcode.ConvertError):
        transcode.pcm_to_float(i16, "f64", 1)


def test_collector_mixes_stereo_and_rejects_rate_change():
    c = transcode.PcmCollector()
    st = np.array([[0.5, -0.5], [0.2, 0.4]], "<f4").tobytes()
    c.add(st, "f32", 2, 8000)
    c.add(np.array([16384], "<i2").tobytes(), "i16", 1, 8000)
    x, rate = c.result()
    assert rate == 8000 and np.allclose(x, [0.0, 0.3, 0.5])
    assert c.seconds == pytest.approx(3 / 8000)
    with pytest.raises(transcode.ConvertError):
        c.add(st, "f32", 2, 16000)
    empty, r = transcode.PcmCollector().result()
    assert len(empty) == 0 and r == 8000


def test_to_target_resamples_and_mixes():
    x = synth_speech(2.0, 44100, channels=2)
    y = transcode.to_target(x, 44100)
    assert y.ndim == 1 and abs(len(y) - 16000) <= 1
    z = transcode.to_target(np.zeros(800, np.float32), 8000)
    assert len(z) == 800


@pytest.mark.parametrize("rate,channels", [(44100, 2), (48000, 1), (16000, 2), (8000, 1)])
def test_convert_file_writes_8k_16bit_mono(tmp_path, rate, channels):
    src = touch(tmp_path / "a_rx.mp3")
    seen = []
    info = transcode.convert_file(src, fake_decode(synth_speech(3.0, rate, channels), rate), on_progress=seen.append)
    dst = tmp_path / "a_rx.wav"
    assert dst.exists() and seen
    got = wavio.read_info(dst)
    assert (got.rate, got.sampwidth, got.channels) == (8000, 2, 1) == (info.rate, info.sampwidth, info.channels)
    assert got.duration == pytest.approx(3.0, abs=0.01)
    assert wavio.describe(got).endswith("Wave PCM signed 16 bit, 8000 Hz, 128 kbps, mono")
    assert no_tmp(tmp_path)


def test_existing_wav_skipped_unless_overwrite(tmp_path):
    src = touch(tmp_path / "a.m4a")
    dst = tmp_path / "a.wav"
    wavio.write(dst, synth_speech(1.0, 16000, 2), 16000, 2)
    before = dst.read_bytes()
    calls = []

    def decode(path, stop, on_progress):
        calls.append(path)
        return synth_speech(2.0, 44100, 2), 44100
    with pytest.raises(transcode.AlreadyExists):
        transcode.convert_file(src, decode)
    assert dst.read_bytes() == before and not calls  # 디코딩도 하지 않는다
    info = transcode.convert_file(src, decode, overwrite=True)
    assert (info.rate, info.channels) == (8000, 1) and info.duration == pytest.approx(2.0, abs=0.01)
    assert no_tmp(tmp_path)


def test_decode_error_and_empty_leave_no_file(tmp_path):
    src = touch(tmp_path / "bad.mp3")

    def broken(path, stop, on_progress):
        raise transcode.ConvertError("손상된 파일")
    with pytest.raises(transcode.ConvertError, match="손상"):
        transcode.convert_file(src, broken)
    with pytest.raises(transcode.ConvertError, match="소리 자료가 없습니다"):
        transcode.convert_file(src, fake_decode(np.zeros(0, np.float32), 8000))
    assert not (tmp_path / "bad.wav").exists() and no_tmp(tmp_path)


def test_stop_before_replace_keeps_old_file(tmp_path):
    """디코딩이 끝난 뒤 중지되면 저장하지 않고, 덮어쓰기 중이어도 기존 .wav는 그대로다."""
    src = touch(tmp_path / "a.mp3")
    stop = threading.Event()

    def decode(path, s, on_progress):
        stop.set()
        return synth_speech(1.0, 8000), 8000
    with pytest.raises(transcode.ConvertStopped):
        transcode.convert_file(src, decode, stop=stop)
    assert not (tmp_path / "a.wav").exists()
    dst = tmp_path / "a.wav"
    wavio.write(dst, synth_speech(1.0, 16000), 16000, 2)
    before = dst.read_bytes()
    stop.clear()
    with pytest.raises(transcode.ConvertStopped):
        transcode.convert_file(src, decode, overwrite=True, stop=stop)
    assert dst.read_bytes() == before and no_tmp(tmp_path)


def test_save_wav_abort_and_exists(tmp_path):
    dst = tmp_path / "x.wav"
    with pytest.raises(transcode.ConvertStopped):
        transcode.save_wav(dst, np.zeros(80, np.float32), abort=lambda: True)
    assert not dst.exists() and no_tmp(tmp_path)
    transcode.save_wav(dst, np.zeros(80, np.float32))
    with pytest.raises(transcode.AlreadyExists):
        transcode.save_wav(dst, np.zeros(80, np.float32))


def test_not_target_rejected(tmp_path):
    with pytest.raises(transcode.ConvertError):
        transcode.convert_file(touch(tmp_path / "a.wma"), fake_decode(np.zeros(10, np.float32), 8000))


def test_fmt_size():
    assert transcode.fmt_size(512) == "512 B"
    assert transcode.fmt_size(2048) == "2 KB"
    assert transcode.fmt_size(3 * 1024 * 1024) == "3.0 MB"
