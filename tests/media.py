"""시험용 mp3·m4a 만들기 (FR-49 시험). 저장소에 압축 음성 파일을 넣지 않으려고, 시험 중에 Qt 녹음기
(QMediaRecorder + QAudioBufferInput, Qt 6.8 이상)로 합성 PCM을 인코딩한다. Windows에서는 운영체제의
AAC·MP3 인코더를 쓴다. 인코더가 없거나 실패하면 None을 돌려주고, 시험은 건너뛴다.

참고: Windows MP3 인코더는 이 방식으로 만들면 길이가 원래보다 짧게 저장된다(FFmpeg 컨테이너 정보에서도 짧음).
그래서 mp3는 형식·디코딩 성공만, m4a는 길이까지 확인한다.
"""
import time

import numpy as np
from PySide6.QtCore import QEventLoop, QObject, QTimer, QUrl


class _Encoder(QObject):
    def __init__(self, path, samples, rate, kind):
        from PySide6.QtMultimedia import (QAudioBuffer, QAudioBufferInput, QAudioFormat, QMediaCaptureSession,
                                          QMediaFormat, QMediaRecorder)
        super().__init__()
        self.QAudioBuffer, self.QMediaRecorder = QAudioBuffer, QMediaRecorder
        x = np.asarray(samples, np.float32)
        if x.ndim == 1:
            x = x[:, None]
        self.pcm = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
        self.rate = rate
        self.fmt = QAudioFormat()
        self.fmt.setSampleRate(rate)
        self.fmt.setChannelCount(x.shape[1])
        self.fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        self.session = QMediaCaptureSession()
        self.inp = QAudioBufferInput(self.fmt)
        self.session.setAudioBufferInput(self.inp)
        self.rec = QMediaRecorder()
        self.session.setRecorder(self.rec)
        mf = QMediaFormat()
        if kind == "mp3":
            mf.setFileFormat(QMediaFormat.FileFormat.MP3)
            mf.setAudioCodec(QMediaFormat.AudioCodec.MP3)
        else:
            mf.setFileFormat(QMediaFormat.FileFormat.Mpeg4Audio)
            mf.setAudioCodec(QMediaFormat.AudioCodec.AAC)
        self.rec.setMediaFormat(mf)
        self.rec.setAutoStop(True)
        self.rec.setOutputLocation(QUrl.fromLocalFile(str(path)))
        self.pos = 0
        self.sent_end = False
        self.failed = False
        self.loop = QEventLoop()
        self.inp.readyToSendAudioBuffer.connect(self._send)
        self.rec.recorderStateChanged.connect(self._state)
        self.rec.errorOccurred.connect(self._error)

    def _send(self):
        chunk = 4096
        while self.pos < len(self.pcm):
            b = self.pcm[self.pos:self.pos + chunk]
            if not self.inp.sendAudioBuffer(self.QAudioBuffer(b.tobytes(), self.fmt, int(self.pos * 1_000_000 / self.rate))):
                return
            self.pos += chunk
        if not self.sent_end:
            self.sent_end = True
            self.inp.sendAudioBuffer(self.QAudioBuffer())  # 빈 버퍼 = 입력 끝 → autoStop

    def _state(self, s):
        if s == self.QMediaRecorder.RecorderState.StoppedState:
            self.loop.quit()

    def _error(self, *_):
        self.failed = True
        self.loop.quit()

    def run(self, timeout=15.0):
        QTimer.singleShot(int(timeout * 1000), self.loop.quit)
        self.rec.record()
        self.loop.exec()
        self.rec.stop()
        return not self.failed


def encode_media(path, samples, rate, kind):
    """samples(float32)를 kind('m4a'|'mp3')로 저장. 성공하면 경로, 못 만들면 None."""
    try:
        enc = _Encoder(path, samples, rate, kind)
    except (ImportError, AttributeError):
        return None  # Qt 6.8 미만 (QAudioBufferInput 없음)
    ok = enc.run()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and not (path.exists() and path.stat().st_size > 0):
        time.sleep(0.05)
    return path if ok and path.exists() and path.stat().st_size > 0 else None
