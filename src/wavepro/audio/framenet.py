"""프레임 판정 신경망: 10ms 프레임마다 무음 / 한 사람 / 동시 발화(2명 이상) 확률.

외부 모델을 쓰지 않고, 자체 rx/tx 녹음으로 만든 합성 대화(`tools/diar_synth.py`)로 학습한
작은 다층 퍼셉트론(MLP)이다. 실행은 numpy만 쓴다. 가중치: `wavepro/models/framenet.npz`.
학습: `tools/train_framenet.py`.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import features as F
from . import vad as V

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "framenet.npz"
CONTEXT = tuple(range(-20, 21, 4))  # 앞뒤 0.2초, 40ms 간격 11프레임
CLASSES = ("무음", "한 사람", "동시 발화")


def frame_features(x, rate=F.STT_RATE):
    """프레임별 기본 특징 (n, d). 파일 안에서 음량·채널 차이를 정규화한다."""
    x = F.prepare(x, rate) if rate != F.STT_RATE or np.ndim(x) == 2 else np.asarray(x, np.float32)
    mel = F.log_mel(x)
    n = len(mel)
    if n == 0:
        return np.zeros((0, 0), np.float32)
    e = F.log_energy(x)[:n]
    f0, voicing = F.pitch(x)
    f0, voicing = f0[:n], voicing[:n]
    flat = V.spectral_flatness(x)[:n]
    p10, p50, p97 = np.percentile(e, [10, 50, 97])
    span = max(p97 - p10, 1.0)
    mel_n = (mel - mel.mean(0)) / (mel.std(0) + 1e-3)
    rel = np.stack([(e - p10) / span, (e - p97) / 20.0, (e - p50) / 20.0], 1)
    lf0 = np.where(f0 > 0, (np.log(np.maximum(f0, 1.0)) - np.log(150.0)) / 0.4, 0.0)
    extra = np.stack([flat, voicing, (f0 > 0).astype(np.float32), lf0], 1)
    return np.hstack([mel_n, rel, extra]).astype(np.float32)


def stack_context(base, context=CONTEXT):
    n = len(base)
    idx = np.clip(np.arange(n)[:, None] + np.array(context)[None, :], 0, n - 1)
    return base[idx].reshape(n, -1)


class FrameNet:
    def __init__(self, params):
        self.p = {k: np.asarray(v, np.float32) for k, v in params.items()}

    @classmethod
    def load(cls, path=MODEL_PATH):
        with np.load(path) as z:
            return cls(dict(z))

    def save(self, path=MODEL_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.p)

    def logits(self, feats):
        p = self.p
        h = (feats - p["mu"]) / p["sd"]
        i = 0
        while f"W{i}" in p:
            h = h @ p[f"W{i}"] + p[f"b{i}"]
            if f"W{i + 1}" in p:
                h = np.maximum(h, 0.0)
            i += 1
        return h

    def predict(self, x, rate=F.STT_RATE, batch=20000):
        """(n, 3) 확률."""
        base = frame_features(x, rate)
        if len(base) == 0:
            return np.zeros((0, len(CLASSES)), np.float32)
        out = []
        for s in range(0, len(base), batch):
            ctx = stack_context(base[max(0, s - 32):s + batch + 32])
            lo = s - max(0, s - 32)
            z = self.logits(ctx[lo:lo + min(batch, len(base) - s)])
            z = z - z.max(1, keepdims=True)
            e = np.exp(z)
            out.append(e / e.sum(1, keepdims=True))
        return np.vstack(out).astype(np.float32)


@lru_cache(maxsize=1)
def default_model():
    return FrameNet.load() if MODEL_PATH.exists() else None
