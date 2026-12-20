"""신경망 화자 지문(공개 사전학습 모델, ONNX). 16kHz 80차 필터뱅크 → 지문 → 코사인 점수.

`ivector.SpeakerModel`과 같은 모양(embed_windows·embed_groups·back.score_matrix)으로 쓰도록
파일 하나에 묶는다(`bind`). 실행기 onnxruntime이 없거나 모델 파일이 없으면 쓰지 않는다.
"""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .convert import STT_RATE

RATE = 16000
WIN, HOP, NFFT, NMEL = 400, 160, 512, 80


@lru_cache(maxsize=1)
def _mel_bank():
    def mel(f):
        return 1127.0 * np.log(1.0 + f / 700.0)
    lo, hi = mel(20.0), mel(RATE / 2)
    pts = np.linspace(lo, hi, NMEL + 2)
    fm = mel(np.arange(NFFT // 2 + 1) * RATE / NFFT)
    bank = np.zeros((NMEL, NFFT // 2 + 1))
    for i in range(NMEL):
        l, c, r = pts[i], pts[i + 1], pts[i + 2]
        up, dn = (fm - l) / (c - l), (r - fm) / (r - c)
        bank[i] = np.maximum(0.0, np.minimum(up, dn))
    return bank.T.astype(np.float32)


def fbank(x16, scale=1.0):
    """칼디 방식 로그 멜 필터뱅크 (프레임, 80). 프레임 i는 i*10ms에서 시작한다."""
    x = np.asarray(x16, np.float32) * scale
    n = 0 if len(x) < WIN else 1 + (len(x) - WIN) // HOP
    if n == 0:
        return np.zeros((0, NMEL), np.float32)
    out = np.empty((n, NMEL), np.float32)
    w = np.power(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / (WIN - 1)), 0.85).astype(np.float32)
    bank = _mel_bank()
    for a in range(0, n, 4000):
        idx = np.arange(WIN)[None, :] + HOP * np.arange(a, min(n, a + 4000))[:, None]
        f = x[idx]
        f = f - f.mean(1, keepdims=True)
        f = np.concatenate([f[:, :1] * (1 - 0.97), f[:, 1:] - 0.97 * f[:, :-1]], 1) * w
        pw = np.abs(np.fft.rfft(f, NFFT, axis=1)) ** 2
        out[a:a + len(f)] = np.log(np.maximum(pw.astype(np.float32) @ bank, 1.1920929e-07))
    return out


class _Cosine:
    """코사인 점수를 기존 PLDA 점수와 비슷한 크기로 맞춘다: scale * (cos - offset)."""

    def __init__(self, scale=20.0, offset=0.3):
        self.scale, self.offset = scale, offset

    def score_matrix(self, y):
        return self.scale * (y @ y.T - self.offset)


class Bound:
    """한 파일에 묶인 지문 모델. 창·묶음은 음성 프레임만 이어 붙인 번호 공간으로 받는다."""

    Sb = Sw = None
    threshold = 0.0
    check = None  # 묶음을 돌릴 때마다 부른다(중지 확인용, 예외를 던져 멈춘다)

    def __init__(self, model, fb, scale, offset, min_frames=40, max_frames=600):
        self.model, self.fb = model, fb
        self.back = _Cosine(scale, offset)
        self.min_frames, self.max_frames = min_frames, max_frames

    def _run(self, chunks):
        """길이가 같은 것끼리 묶어 한 번에 돌린다. 짧은 조각은 되풀이해 min_frames로 늘린다."""
        prep = []
        for c in chunks:
            if len(c) == 0:
                c = np.zeros((self.min_frames, NMEL), np.float32)
            if len(c) < self.min_frames:
                c = np.tile(c, (int(np.ceil(self.min_frames / len(c))), 1))[:self.min_frames]
            prep.append(c - c.mean(0, keepdims=True))
        out = np.empty((len(prep), self.model.dim))
        by = {}
        for i, c in enumerate(prep):
            by.setdefault(len(c), []).append(i)
        for n, ids in by.items():
            for a in range(0, len(ids), 32):
                if self.check is not None:
                    self.check()
                part = ids[a:a + 32]
                out[part] = self.model.run(np.stack([prep[i] for i in part]))
        return out

    @staticmethod
    def _norm(e):
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-10)

    def embed_windows(self, feat, wins):
        return self._norm(self._run([self.fb[s:e] for s, e in wins]))

    def embed_groups(self, feat, masks):
        out = []
        for g in masks:
            f = self.fb[:len(g)][np.asarray(g, bool)[:len(self.fb)]]
            m = self.max_frames
            parts = [f[a:a + m] for a in range(0, max(len(f), 1), m)]
            if len(parts) > 1 and len(parts[-1]) < self.min_frames:
                parts = parts[:-1]
            e = self._norm(self._run(parts))
            wts = np.array([max(len(q), 1) for q in parts], float)
            out.append((e * wts[:, None]).sum(0) / wts.sum())
        return self._norm(np.array(out))


def threads():
    """실행기 스레드 수. 평가 도구처럼 여러 프로세스를 함께 돌릴 때는 OMP_NUM_THREADS=1로 맞춘다."""
    v = os.environ.get("OMP_NUM_THREADS")
    return int(v) if v else max(1, min(4, (os.cpu_count() or 2) // 2))


class NeuralSpeakerModel:
    def __init__(self, path):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads()
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False  # 길이가 제각각인 입력에서 메모리가 계속 불어나지 않게
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.dim = int(meta.get("output_dim", self.sess.get_outputs()[0].shape[-1]))
        # normalize_samples=0: 16비트 정수 크기의 파형으로 학습한 모델
        self.wave_scale = 1.0 if meta.get("normalize_samples", "1") == "1" else 32768.0

    def run(self, feats):
        return self.sess.run(None, {self.inp: np.ascontiguousarray(feats, np.float32)})[0]

    def bind(self, x, sp_idx, scale=20.0, offset=0.3):
        """x: 8kHz 음성, sp_idx: 음성 프레임 번호."""
        fb = fbank(resample_poly(np.asarray(x, np.float64), RATE // STT_RATE, 1), self.wave_scale)
        idx = np.asarray(sp_idx)
        return Bound(self, fb[idx[idx < len(fb)]], scale, offset)


@lru_cache(maxsize=2)
def load(path):
    p = Path(path)
    if not p.exists():
        return None
    try:
        return NeuralSpeakerModel(p)
    except Exception:  # 실행기 없음·손상된 모델 파일: 쓰지 않는다(기존 방식으로 동작)
        return None
