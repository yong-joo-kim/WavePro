"""mp3·m4a 디코딩 (FR-49): PySide6 QtMultimedia의 QAudioDecoder(FFmpeg 백엔드)를 쓴다. 새 의존성 없음.

qt_decode는 부르는 스레드(변환 작업 스레드)에서 QAudioDecoder를 만들고, 그 스레드의 지역 QEventLoop로
끝날 때까지 기다린다. 디코더 신호는 같은 스레드의 _DecodeRun 바운드 메서드로 받는다(직접 연결, 람다 없음).
디코더에는 16000 Hz·모노·16 bit 출력을 요청하고(백엔드가 swresample로 변환) convert.resample로 8000 Hz에 맞춘다.
8000 Hz를 바로 요청하면 22050 Hz mp3에서 Qt FFmpeg 백엔드가 버퍼를 하나도 내지 않고 멈춘다(실제 녹취 mp3로 확인).
요청 형식으로 처음 FIRST_SEC 동안 자료가 하나도 오지 않으면 원본 형식 그대로 한 번 더 디코딩한다.
다른 형식이 와도 audio.transcode.PcmCollector가 모노로 합치고 convert.resample로 8000 Hz에 맞춘다.
"""
import time

from PySide6.QtCore import QEventLoop, QObject, QTimer, QUrl
from PySide6.QtMultimedia import QAudioDecoder, QAudioFormat

from wavepro.audio import transcode

STALL_SEC = 30.0   # 이 시간 동안 새 자료도 끝 신호도 없으면 실패로 본다
FIRST_SEC = 10.0   # 요청 형식으로 이 시간 안에 첫 자료가 없으면 원본 형식으로 다시 시도한다
DECODE_RATE = 16000  # 디코더에 요청하는 샘플레이트(8000 Hz의 정수배). 8000 Hz 직접 요청은 22050 Hz mp3에서 멈춘다
TICK_MS = 100      # 중지·응답 없음 확인 주기 (중지는 0.1초 안에 반영)

_KIND = {QAudioFormat.SampleFormat.UInt8: "u8", QAudioFormat.SampleFormat.Int16: "i16",
         QAudioFormat.SampleFormat.Int32: "i32", QAudioFormat.SampleFormat.Float: "f32"}

_ERRORS = {QAudioDecoder.Error.ResourceError: "파일을 열 수 없습니다",
           QAudioDecoder.Error.FormatError: "지원하지 않는 형식이거나 손상된 파일입니다",
           QAudioDecoder.Error.AccessDeniedError: "파일에 접근할 권한이 없습니다",
           QAudioDecoder.Error.NotSupportedError: "이 PC에서 음성 디코딩을 지원하지 않습니다"}


class _NoData(transcode.ConvertError):
    """요청한 출력 형식으로 자료가 하나도 나오지 않음 → 원본 형식으로 다시 시도한다."""


def target_format(rate=DECODE_RATE):
    f = QAudioFormat()
    f.setSampleRate(rate)
    f.setChannelCount(transcode.OUT_CHANNELS)
    f.setSampleFormat(QAudioFormat.SampleFormat.Int16)
    return f


class _DecodeRun(QObject):
    """디코더 한 번 실행의 상태. 같은 스레드에서 만들고 받는다."""

    def __init__(self, path, stop, on_progress, stall, fmt=None, first=None):
        super().__init__()
        self.first = first        # 첫 자료 기다리는 한도(초). None이면 stall만 본다
        self.got = False          # 자료를 한 번이라도 받았는가
        self.stop = stop
        self.on_progress = on_progress
        self.stall = stall
        self.collector = transcode.PcmCollector()
        self.ended = False
        self.error = None
        self.stopped = False
        self.failure = None       # 버퍼 처리 중 난 ConvertError
        self.last = time.monotonic()
        self.loop = QEventLoop()
        self.dec = QAudioDecoder()
        if fmt is not None:
            self.dec.setAudioFormat(fmt)
        self.dec.setSource(QUrl.fromLocalFile(str(path)))
        self.dec.bufferReady.connect(self._on_ready)
        self.dec.finished.connect(self._on_finished)
        self.dec.error.connect(self._on_error)
        self.timer = QTimer()
        self.timer.setInterval(TICK_MS)
        self.timer.timeout.connect(self._on_tick)

    def run(self):
        if not self.dec.isSupported():
            raise transcode.ConvertError("이 PC에서 음성 디코딩을 지원하지 않습니다 (멀티미디어 구성 요소 없음)")
        if self._stop_requested():
            raise transcode.ConvertStopped("사용자 중지")
        self.timer.start()
        self.dec.start()
        if not self._done():  # 없는 파일 등은 start() 안에서 바로 오류가 난다. 이때 exec하면 영영 기다린다
            self.loop.exec()
        self.timer.stop()
        self.dec.stop()
        if self.stopped:
            raise transcode.ConvertStopped("사용자 중지")
        if self.failure is not None:
            raise self.failure
        if self.error is not None:
            raise (_NoData if self.error is _NO_DATA else transcode.ConvertError)(self.error)
        return self.collector.result()

    def _done(self):
        return self.ended or self.error is not None or self.stopped or self.failure is not None

    def _quit(self):
        self.loop.quit()

    def _stop_requested(self):
        if self.stop is not None and self.stop.is_set():
            self.stopped = True
        return self.stopped

    def _on_ready(self):
        if self._stop_requested():
            self._quit()
            return
        while self.dec.bufferAvailable():
            b = self.dec.read()
            if not b.isValid() or self.failure is not None:
                continue
            self.got = True
            f = b.format()
            kind = _KIND.get(f.sampleFormat())
            try:
                if kind is None:
                    raise transcode.ConvertError(f"지원하지 않는 디코딩 샘플 형식: {f.sampleFormat().name}")
                self.collector.add(bytes(b.constData()), kind, f.channelCount(), f.sampleRate())
            except transcode.ConvertError as e:
                self.failure = e
                self._quit()
                return
        self.last = time.monotonic()
        if self.on_progress is not None:
            self.on_progress(self.collector.seconds)

    def _on_finished(self):
        self._stop_requested()  # 끝 신호와 중지가 겹치면 저장하지 않는다
        self.ended = True
        self._quit()

    def _on_error(self, err):
        if self.error is None:
            detail = self.dec.errorString()
            base = _ERRORS.get(err, "디코딩 오류")
            self.error = f"{base}" + (f" ({detail})" if detail and detail not in base else "")
        self._quit()

    def _on_tick(self):
        if self._stop_requested():
            self._quit()
        elif self.first is not None and not self.got and not self.ended and time.monotonic() - self.last > self.first:
            self.error = _NO_DATA
            self._quit()
        elif time.monotonic() - self.last > self.stall:
            self.error = f"{self.stall:.0f}초 동안 디코딩 응답이 없습니다"
            self._quit()


_NO_DATA = "요청한 형식으로 디코딩 결과가 나오지 않습니다"


def _run_once(path, stop, on_progress, stall, fmt, first):
    r = _DecodeRun(path, stop, on_progress, stall, fmt, first)
    try:
        return r.run()
    finally:
        r.dec.bufferReady.disconnect(r._on_ready)
        r.dec.finished.disconnect(r._on_finished)
        r.dec.error.disconnect(r._on_error)


def qt_decode(path, stop=None, on_progress=None, stall=STALL_SEC, first=FIRST_SEC, fmt=None):
    """원본을 디코딩해 (모노 float32, 샘플레이트)를 돌려준다. 실패하면 ConvertError, 중지하면 ConvertStopped.
    부르는 스레드에 이벤트 루프가 없어도 된다(지역 QEventLoop를 돌린다). QCoreApplication은 있어야 한다.
    먼저 fmt(기본 16000 Hz·모노·16 bit)로 디코딩하고, 첫 자료가 first초 안에 없으면 원본 형식으로 다시 디코딩한다."""
    try:
        return _run_once(path, stop, on_progress, stall, fmt or target_format(), first)
    except _NoData:
        return _run_once(path, stop, on_progress, stall, None, None)
