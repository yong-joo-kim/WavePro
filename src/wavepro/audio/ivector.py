"""화자 음색 지문: i-vector + LDA + 길이 정규화 + PLDA(두 공분산) 점수.

모델은 자체 상담 음성 자료(화자 ID가 붙은 발화)로 `tools/train_spk.py`가 학습해
`wavepro/models/spk.npz`에 저장한다. 실행은 numpy만 쓴다.

- 배경 GMM(UBM)으로 구간의 0차·1차 통계를 모으고, 전체 변이 행렬 T로 i-vector를 구한다.
- LDA로 화자 사이 차이가 큰 방향만 남기고 길이를 정규화한다.
- PLDA 점수 = "같은 사람" 대 "다른 사람" 로그 우도비(0 근처가 경계).
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "spk.npz"


def stats(post, x, mu):
    """0차 N (C,), 1차 중심화 F (C, D)."""
    n = post.sum(0)
    f = post.T @ x - n[:, None] * mu
    return n, f


class IvectorExtractor:
    """T: (C, D, R) — 성분별로 UBM 표준편차로 나눈(백색화한) 전체 변이 행렬."""

    def __init__(self, w, mu, var, T):
        self.w, self.mu, self.var, self.T = w, mu, var, T
        c, d, r = T.shape
        self.r = r
        self.TT = np.matmul(T.transpose(0, 2, 1), T).reshape(c, r * r)  # 성분별 T_cᵀT_c

    def ubm_posteriors(self, x):
        iv = 1.0 / self.var
        const = np.log(self.w) - 0.5 * (np.log(self.var).sum(1) + self.mu.shape[1] * np.log(2 * np.pi)) \
            - 0.5 * (self.mu ** 2 * iv).sum(1)
        ll = const[None, :] - 0.5 * ((x ** 2) @ iv.T) + x @ (self.mu * iv).T
        m = ll.max(1, keepdims=True)
        p = np.exp(ll - m)
        return p / p.sum(1, keepdims=True)

    def extract(self, N, Fc):
        """N: (U, C), Fc: (U, C, D) 중심화 1차 통계 → (U, R) i-vector."""
        Fw = Fc / np.sqrt(self.var)[None]
        c, d, r = self.T.shape
        b = Fw.reshape(len(Fw), c * d) @ self.T.reshape(c * d, r)
        L = (N @ self.TT).reshape(len(N), self.r, self.r) + np.eye(self.r)[None]
        return np.linalg.solve(L, b[:, :, None])[:, :, 0]


class Backend:
    """LDA + 길이 정규화 + PLDA 점수."""

    def __init__(self, mean, lda, plda_mean, Q, P, const):
        self.mean, self.lda, self.plda_mean = mean, lda, plda_mean
        self.Q, self.P, self.const = Q, P, const

    def project(self, iv):
        y = (iv - self.mean) @ self.lda
        y /= np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-10)
        y *= np.sqrt(y.shape[1])
        return y - self.plda_mean

    def score_matrix(self, y):
        """모든 쌍의 PLDA 로그 우도비 (n, n)."""
        q = ((y @ self.Q) * y).sum(1)
        return q[:, None] + q[None, :] + 2.0 * (y @ self.P @ y.T) + self.const


def plda_params(Sb, Sw):
    """두 공분산 PLDA 점수 행렬 (Q, P, 상수)."""
    St = Sb + Sw
    iSt = np.linalg.inv(St)
    A = np.linalg.inv(St - Sb @ iSt @ Sb)
    Q = 0.5 * (iSt - A)
    P = 0.5 * (iSt @ Sb @ A)
    big = np.block([[St, Sb], [Sb, St]])
    const = -0.5 * np.linalg.slogdet(big)[1] + np.linalg.slogdet(St)[1]
    return Q, P, const


class SpeakerModel:
    def __init__(self, z):
        self.ext = IvectorExtractor(z["w"], z["mu"], z["var"], z["T"])
        self.back = Backend(z["iv_mean"], z["lda"], z["plda_mean"], z["Q"], z["P"], float(z["const"]))
        self.threshold = float(z["threshold"]) if "threshold" in z else 0.0
        # 화자 사이·화자 안 공분산(지문 공간). 있으면 VB-HMM 재분할(diarize.vbx)에 쓴다
        self.Sb = z["Sb"] if "Sb" in z else None
        self.Sw = z["Sw"] if "Sw" in z else None

    @classmethod
    def load(cls, path=MODEL_PATH):
        with np.load(path) as z:
            return cls({k: z[k].astype(np.float64) for k in z.files})

    def embed_windows(self, feat, wins):
        """feat: (프레임, D) 특징, wins: [(시작, 끝)] → PLDA 공간 지문 (창 수, d)."""
        post = self.ext.ubm_posteriors(feat)
        c, d = self.ext.mu.shape
        cn = np.vstack([np.zeros((1, c)), np.cumsum(post, 0)])
        N = np.array([cn[e] - cn[s] for s, e in wins])
        Fc = np.empty((len(wins), c, d))
        for i, (s, e) in enumerate(wins):
            Fc[i] = post[s:e].T @ feat[s:e] - N[i][:, None] * self.ext.mu
        iv = self.ext.extract(N, Fc)
        return self.back.project(iv)


    def embed_groups(self, feat, masks):
        """프레임 묶음(불리언 마스크)마다 하나의 지문 (묶음 수, d). 화자 군집 전체를 비교할 때 쓴다."""
        post = self.ext.ubm_posteriors(feat)
        N = np.array([post[g].sum(0) for g in masks])
        Fc = np.array([post[g].T @ feat[g] - N[i][:, None] * self.ext.mu for i, g in enumerate(masks)])
        return self.back.project(self.ext.extract(N, Fc))


@lru_cache(maxsize=1)
def default_model():
    return SpeakerModel.load() if MODEL_PATH.exists() else None
