"""음성 변환 (FR-49): mp3·m4a 원본을 음성인식용 Wave PCM 16 bit, 8000 Hz, mono(128 kbps)로 바꿔
저장 폴더(화면에서는 저장 폴더 설정의 '코덱 변환 Wav', 비우면 원본\\codec-wav)에 같은 이름 .wav로 저장한다.
저장 폴더를 주지 않으면 원본과 같은 폴더에 저장한다. Qt에 의존하지 않는 순수 로직이다.

디코딩(압축 해제)은 바깥에서 주입한다: decode(원본 경로, stop, on_progress) → (샘플, 샘플레이트).
샘플은 float32 (프레임,) 또는 (프레임, 채널) 배열, 범위 [-1, 1). 화면에서는 ui.decoder.qt_decode를 쓰고,
시험에서는 가짜 디코더를 넣는다.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wavepro.audio import convert, wavio

TARGET_EXTS = (".mp3", ".m4a")   # 변환 대상 확장자 (대소문자 무관)
OUT_RATE = convert.STT_RATE      # 8000 Hz
OUT_SAMPWIDTH = 2                # 16 bit
OUT_CHANNELS = 1                 # mono
OUT_DESC = "Wave PCM 16 bit, 8000 Hz, 128 kbps, mono"

# 디코더가 넘겨주는 샘플 형식 이름 (Qt의 QAudioFormat.SampleFormat에 대응, Qt 비의존)
SAMPLE_KINDS = ("u8", "i16", "i32", "f32")


class ConvertError(Exception):
    """그 파일만 실패로 표시하고 다음 파일을 계속한다. 메시지는 화면에 '실패: 이유'로 보인다."""


class ConvertStopped(Exception):
    """사용자 중지. 쓰다 만 .wav는 남기지 않는다."""


class AlreadyExists(Exception):
    """같은 이름 .wav가 이미 있어 건너뛰었다(덮어쓰기 꺼짐)."""


def is_target(path):
    p = Path(path)
    return p.suffix.lower() in TARGET_EXTS


def wav_path_for(src, out_dir=None):
    """원본\\a_rx.mp3 → 저장폴더\\a_rx.wav (같은 이름, 확장자만 .wav). out_dir가 없으면 원본과 같은 폴더."""
    src = Path(src)
    return (Path(out_dir) if out_dir else src.parent) / (src.stem + ".wav")


@dataclass(frozen=True)
class Target:
    """변환 창 목록의 한 줄."""
    src: Path
    size: int                  # 바이트
    dst: Path
    exists: bool               # 저장 폴더에 같은 이름 .wav가 이미 있음
    clash: Path | None = None  # 같은 .wav로 저장될 앞 파일(예: a.mp3와 a.m4a). 있으면 이 파일은 변환하지 않는다

    @property
    def kind(self):
        return self.src.suffix[1:].upper()


def list_targets(folder, out_dir=None):
    """폴더 안 mp3·m4a(하위 폴더 제외), 이름순. 같은 이름(.wav)으로 겹치는 파일은 앞 파일만 변환 대상이다.
    저장 경로·'이미 있음'은 저장 폴더 out_dir 기준(없으면 원본과 같은 폴더)."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    files = sorted((p for p in folder.iterdir() if p.is_file() and is_target(p)), key=lambda p: p.name.lower())
    first = {}
    out = []
    for p in files:
        dst = wav_path_for(p, out_dir)
        key = dst.name.lower()
        try:
            size = p.stat().st_size
        except OSError:
            size = 0
        out.append(Target(p, size, dst, dst.exists(), first.get(key)))
        first.setdefault(key, p)
    return out


def fmt_size(n):
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n} B"


def pcm_to_float(raw, kind, channels):
    """디코더 버퍼(인터리브 바이트) → float32 (프레임, 채널)."""
    if kind not in SAMPLE_KINDS:
        raise ConvertError(f"지원하지 않는 디코딩 샘플 형식: {kind}")
    if channels < 1:
        raise ConvertError("채널 정보가 없습니다")
    if kind == "u8":
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    elif kind == "i16":
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif kind == "i32":
        x = (np.frombuffer(raw, "<i4").astype(np.float64) / 2147483648.0).astype(np.float32)
    else:
        x = np.frombuffer(raw, "<f4").astype(np.float32)
    frames = len(x) // channels
    return x[: frames * channels].reshape(frames, channels)


def clock(seconds):
    """음성 길이 표시: 05:32.5, 1시간 이상이면 1:02:03.4."""
    t = max(0.0, float(seconds))
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:04.1f}" if h >= 1 else f"{int(m):02d}:{s:04.1f}"


class PcmCollector:
    """디코더가 조각으로 넘기는 PCM을 모노로 합쳐 모은다(스테레오는 두 채널 평균, convert.to_stt_pcm과 같은 방식).
    디코더에 8000 Hz·모노·16 bit 출력을 요청하므로 보통은 그대로 쌓이고, 다른 형식이 오면 여기서 맞춘다."""

    def __init__(self):
        self.rate = 0
        self.frames = 0
        self._chunks = []

    def add(self, raw, kind, channels, rate):
        if not raw:
            return
        if rate <= 0:
            raise ConvertError("샘플레이트 정보가 없습니다")
        if self.rate and rate != self.rate:
            raise ConvertError(f"디코딩 중 샘플레이트가 바뀌었습니다 ({self.rate} → {rate} Hz)")
        self.rate = rate
        x = pcm_to_float(raw, kind, channels)
        mono = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
        self._chunks.append(np.ascontiguousarray(mono, dtype=np.float32))
        self.frames += len(mono)

    @property
    def seconds(self):
        return self.frames / self.rate if self.rate else 0.0

    def result(self):
        """(모노 float32, 샘플레이트)."""
        if not self._chunks:
            return np.zeros(0, np.float32), self.rate or OUT_RATE
        return np.concatenate(self._chunks), self.rate


def to_target(samples, rate):
    """float32 샘플(모노 또는 (프레임, 채널)) → 8000 Hz 모노 float32. 채널은 평균으로 합친다."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
    if rate <= 0:
        raise ConvertError("샘플레이트 정보가 없습니다")
    return convert.resample(x.astype(np.float32), int(rate), OUT_RATE)


def save_wav(dst, mono8k, overwrite=False, abort=None):
    """8000 Hz 모노 float32 → 16 bit PCM .wav. 임시 파일에 다 쓴 뒤 바꾸므로 쓰다 만 .wav가 남지 않는다 (NFR-09).
    overwrite=False면 같은 이름이 있을 때 AlreadyExists. abort가 참이면 ConvertStopped(기존 파일 유지)."""
    try:
        wavio.write(dst, mono8k, OUT_RATE, OUT_SAMPWIDTH, replace=overwrite, abort=abort)
    except FileExistsError as e:
        raise AlreadyExists(str(dst)) from e
    except wavio.WriteAborted as e:
        raise ConvertStopped(str(dst)) from e
    return wavio.read_info(dst)


def convert_file(src, decode, overwrite=False, stop=None, on_progress=None, dst=None):
    """원본 하나를 변환해 WavInfo를 돌려준다. dst를 주면 그 경로에 저장한다(폴더가 없으면 만든다).
    AlreadyExists(건너뜀) · ConvertStopped(중지) · ConvertError(실패) · OSError(저장 실패)를 낸다."""
    src = Path(src)
    dst = Path(dst) if dst is not None else wav_path_for(src)
    if not is_target(src):
        raise ConvertError(f"변환 대상이 아닙니다 ({src.suffix or '확장자 없음'})")
    if dst.exists() and not overwrite:
        raise AlreadyExists(str(dst))
    stopped = stop.is_set if stop is not None else (lambda: False)
    samples, rate = decode(src, stop, on_progress)
    if stopped():
        raise ConvertStopped(str(src))
    samples = np.asarray(samples)
    if samples.size == 0:
        raise ConvertError("소리 자료가 없습니다 (빈 파일이거나 음성 트랙이 없음)")
    y = to_target(samples, rate)
    if stopped():
        raise ConvertStopped(str(src))
    return save_wav(dst, y, overwrite=overwrite, abort=stopped)
