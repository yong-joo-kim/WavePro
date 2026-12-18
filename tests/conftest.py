"""시험용 음성은 코드로 합성한다 (현장 녹취는 저장소에 넣지 않음)."""
import os
from pathlib import Path

import numpy as np
import pytest

from wavepro.audio import wavio

# 화면 시험도 실제 화면과 같은 맑은 고딕으로 잰다(OI-03). 오프스크린 플랫폼은 기본으로 글꼴을 찾지 못하므로
# QApplication이 만들어지기 전에 윈도우 글꼴 폴더를 지정한다. 이미 지정했으면 그 값을 따른다.
_WIN_FONTS = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
if (_WIN_FONTS / "malgun.ttf").is_file():
    os.environ.setdefault("QT_QPA_FONTDIR", str(_WIN_FONTS))


def synth_speech(dur=6.0, rate=8000, channels=1, noise=0.01, seed=0):
    """음절처럼 끊어지는 톤 + 배경 잡음. 앞 1초는 잡음만 있다."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * rate)) / rate
    env = np.zeros_like(t)
    s = 1.0
    while s < dur - 0.3:
        ln = 0.25
        m = (t >= s) & (t < s + ln)
        env[m] = np.sin(np.pi * (t[m] - s) / ln)
        s += ln + 0.15
    tone = 0.4 * env * (np.sin(2 * np.pi * 220 * t) + 0.5 * np.sin(2 * np.pi * 660 * t))
    x = tone + noise * rng.standard_normal(len(t))
    x = np.repeat(x[:, None], channels, axis=1).astype(np.float32)
    return x


@pytest.fixture
def speech_wav(tmp_path):
    def make(name="원본_0001.wav", dur=6.0, rate=8000, channels=1, sampwidth=2, folder=None):
        folder = folder or (tmp_path / "녹취")
        folder.mkdir(parents=True, exist_ok=True)
        p = folder / name
        wavio.write(p, synth_speech(dur, rate, channels), rate, sampwidth)
        return p
    return make
