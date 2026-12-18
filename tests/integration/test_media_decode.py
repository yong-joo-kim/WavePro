"""실제 mp3·m4a 디코딩 시험 (FR-49): QAudioDecoder(FFmpeg)로 디코딩해 8000 Hz·16 bit·모노 .wav를 만든다.
시험용 압축 파일은 시험 중에 Qt 녹음기로 만든다(tests/media.py). 인코더가 없는 PC면 건너뛴다.
data/sample에 mp3·m4a가 있으면 그 파일도 (임시 폴더에 복사해) 변환해 본다. 없으면 건너뛴다."""
import shutil
import threading
from pathlib import Path

import pytest
from PySide6.QtCore import QObject

from tests.conftest import synth_speech
from tests.media import encode_media
from wavepro.audio import transcode, wavio
from wavepro.ui.decoder import qt_decode, target_format
from wavepro.ui.workers import ConvertWorker

SAMPLE = Path(__file__).resolve().parents[2] / "data" / "sample"


@pytest.fixture
def media(qapp, tmp_path):
    def make(name, dur=3.0, rate=44100, channels=2):
        p = encode_media(tmp_path / name, synth_speech(dur, rate, channels), rate, Path(name).suffix[1:].lower())
        if p is None:
            pytest.skip(f"이 PC에서 시험용 {Path(name).suffix} 파일을 만들 수 없음")
        return p
    return make



def test_mp3_converts_and_falls_back_when_no_data(media, tmp_path, monkeypatch):
    """실제 녹취 mp3(22050 Hz)는 디코더에 8000 Hz를 바로 요청하면 버퍼가 하나도 나오지 않고 멈췄다
    ("30초 동안 디코딩 응답이 없습니다"). 이제 16000 Hz를 요청하고, 그래도 첫 자료가 없으면 원본 형식으로
    다시 디코딩한다. 시험용 녹음기는 22050 Hz mp3를 만들지 못하므로(머리만 있는 파일) 실제 22050 Hz는
    data/sample 시험이 확인하고, 여기서는 다시 시도하는 경로를 확인한다."""
    from wavepro.ui import decoder
    src = media("통화_0003_rx.mp3", dur=2.0, rate=44100, channels=1)
    info = transcode.convert_file(src, qt_decode)
    assert (info.rate, info.sampwidth, info.channels) == (8000, 2, 1)
    assert target_format().sampleRate() == 16000
    calls = []
    real = decoder._run_once

    def first_gives_nothing(path, stop, on_progress, stall, fmt, first):
        calls.append(fmt)
        if len(calls) == 1:
            raise decoder._NoData(decoder._NO_DATA)
        return real(path, stop, on_progress, stall, fmt, first)

    monkeypatch.setattr(decoder, "_run_once", first_gives_nothing)
    samples, rate = qt_decode(src)
    assert calls[0] is not None and calls[1] is None  # 요청 형식 → 원본 형식
    assert rate == 44100 and len(samples) > 0  # 시험용 mp3는 처음부터 짧게 저장돼 길이는 보지 않는다


def test_decode_m4a_to_8k_mono_wav(media, tmp_path):
    src = media("통화_0001_rx.m4a", dur=3.0)
    info = transcode.convert_file(src, qt_decode)
    dst = tmp_path / "통화_0001_rx.wav"
    got = wavio.read_info(dst)
    assert (got.rate, got.sampwidth, got.channels) == (8000, 2, 1) == (info.rate, info.sampwidth, info.channels)
    assert got.duration == pytest.approx(3.0, abs=0.15)
    a = wavio.read(dst)
    assert float(abs(a.samples).max()) > 0.05  # 소리가 들어 있다
    assert wavio.describe(got).endswith("Wave PCM signed 16 bit, 8000 Hz, 128 kbps, mono")


def test_decode_mp3_to_8k_mono_wav(media, tmp_path):
    src = media("b.MP3", dur=3.0)
    transcode.convert_file(src, qt_decode)
    got = wavio.read_info(tmp_path / "b.wav")
    assert (got.rate, got.sampwidth, got.channels) == (8000, 2, 1) and got.duration > 0.2


def test_broken_and_missing_files_fail_without_wav(qapp, tmp_path):
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"not an mp3 file at all" * 10)
    with pytest.raises(transcode.ConvertError):
        transcode.convert_file(bad, qt_decode)
    with pytest.raises(transcode.ConvertError):
        transcode.convert_file(tmp_path / "없음.m4a", qt_decode)  # start() 안에서 바로 오류가 나도 멈추지 않는다
    assert not list(tmp_path.glob("*.wav")) and not list(tmp_path.glob("*.tmp"))


def test_stop_event_stops_decoding(media):
    src = media("long.m4a", dur=4.0)
    stop = threading.Event()
    stop.set()
    with pytest.raises(transcode.ConvertStopped):
        qt_decode(src, stop)
    stop.clear()
    with pytest.raises(transcode.ConvertStopped):  # 디코딩 도중(첫 조각을 받은 뒤) 중지
        qt_decode(src, stop, lambda sec: stop.set())
    with pytest.raises(transcode.ConvertStopped):
        transcode.convert_file(src, qt_decode, stop=stop)
    assert not src.with_suffix(".wav").exists()


class _Sink(QObject):
    def __init__(self):
        super().__init__()
        self.done = []
        self.res = None

    def on_done(self, w, idx, state, msg):
        self.done.append((idx, state, msg))

    def on_all(self, w, res):
        self.res = res


def test_worker_thread_decodes_and_continues_after_failure(media, tmp_path, qtbot):
    """작업 스레드 안에서 디코딩(지역 이벤트 루프)하고, 실패한 파일 다음도 계속 변환한다."""
    a = media("a.m4a", dur=2.0)
    bad = tmp_path / "b.mp3"
    bad.write_bytes(b"\x00" * 300)
    c = media("c.mp3", dur=2.0, rate=48000, channels=1)
    sink = _Sink()
    w = ConvertWorker([(0, a), (1, bad), (2, c)])
    w.fileDone.connect(sink.on_done)
    w.allDone.connect(sink.on_all)
    w.start()
    qtbot.waitUntil(lambda: sink.res is not None, timeout=20000)
    w.wait(3000)
    assert sink.res["ok"] == [0, 2] and [i for i, _ in sink.res["failed"]] == [1]
    assert [s for _, s, _ in sink.done] == ["ok", "fail", "ok"]
    for name in ("a.wav", "c.wav"):
        got = wavio.read_info(tmp_path / name)
        assert (got.rate, got.sampwidth, got.channels) == (8000, 2, 1)
    assert not (tmp_path / "b.wav").exists() and not list(tmp_path.glob("*.tmp"))


def _sample_media():
    if not SAMPLE.is_dir():
        return []
    return sorted(p for p in SAMPLE.iterdir() if p.is_file() and transcode.is_target(p))


_SAMPLES = _sample_media()


@pytest.mark.parametrize("src", _SAMPLES or [None], ids=[f"sample{i}" for i in range(len(_SAMPLES))] or ["없음"])  # 파일 이름은 시험 ID에 넣지 않는다
def test_sample_folder_media(qapp, tmp_path, src):
    """data/sample의 실제 mp3·m4a(있을 때만). 원본 폴더를 건드리지 않도록 임시 폴더에 복사해 변환한다."""
    if src is None:
        pytest.skip("data/sample에 mp3·m4a 없음")
    copy = tmp_path / src.name
    shutil.copy(src, copy)
    info = transcode.convert_file(copy, qt_decode)
    assert (info.rate, info.sampwidth, info.channels) == (8000, 2, 1) and info.duration > 0
