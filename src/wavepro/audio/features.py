"""화자 분리용 음향 특징: 프레임, 멜 필터뱅크, MFCC·델타, 이동창 정규화, 피치.

학습된 모델 없이 numpy·scipy만 쓴다. 입력은 8kHz 모노 float32를 기준으로 한다
(다른 샘플레이트는 `prepare`가 8kHz로 바꾼다). 프레임 길이 25ms, 이동 10ms.
"""
import numpy as np
from scipy.fft import dct, rfft, irfft

from .convert import STT_RATE, resample

WIN_S = 0.025
HOP_S = 0.010
N_MELS = 24
N_CEPS = 19  # c1..c19 (c0 대신 로그 에너지를 따로 둔다)
FMIN, FMAX = 200.0, 3700.0  # 전화 대역


def prepare(samples, rate):
    """모노·8kHz float32로 맞추고 직류 성분을 뺀다."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    x = resample(x, rate, STT_RATE)
    return (x - x.mean()).astype(np.float32) if len(x) else x


def n_frames(n_samples, rate=STT_RATE):
    win, hop = int(WIN_S * rate), int(HOP_S * rate)
    return 0 if n_samples < win else 1 + (n_samples - win) // hop


def frames(x, rate=STT_RATE, win_s=WIN_S):
    """(프레임 수, 창 길이) 보기. 프레임 i는 i*10ms에서 시작한다."""
    win, hop = int(win_s * rate), int(HOP_S * rate)
    n = 0 if len(x) < win else 1 + (len(x) - win) // hop
    if n == 0:
        return np.zeros((0, win), np.float32)
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def log_energy(x, rate=STT_RATE):
    f = frames(x, rate)
    return 10.0 * np.log10((f.astype(np.float64) ** 2).mean(axis=1) + 1e-10)


def _mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _imel(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(n_fft, rate=STT_RATE, n_mels=N_MELS, fmin=FMIN, fmax=FMAX):
    fmax = min(fmax, rate / 2.0)
    pts = _imel(np.linspace(_mel(fmin), _mel(fmax), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1.0 / rate)
    fb = np.zeros((n_mels, len(bins)), np.float32)
    for i in range(n_mels):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        up = (bins - lo) / (c - lo)
        down = (hi - bins) / (hi - c)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb


def deltas(feat, k=2):
    """회귀식 델타 (프레임 축)."""
    if len(feat) == 0:
        return feat.copy()
    pad = np.pad(feat, ((k, k), (0, 0)), mode="edge")
    num = sum(i * (pad[k + i:len(feat) + k + i] - pad[k - i:len(feat) + k - i]) for i in range(1, k + 1))
    return (num / (2.0 * sum(i * i for i in range(1, k + 1)))).astype(np.float32)


def sliding_cmvn(feat, win=300, var=True):
    """프레임마다 앞뒤 win/2 프레임의 평균(·표준편차)으로 정규화한다 (채널·잡음 영향 감소)."""
    n = len(feat)
    if n == 0:
        return feat.copy()
    h = win // 2
    c1 = np.vstack([np.zeros((1, feat.shape[1])), np.cumsum(feat, axis=0, dtype=np.float64)])
    lo = np.clip(np.arange(n) - h, 0, n)
    hi = np.clip(np.arange(n) + h + 1, 0, n)
    cnt = (hi - lo)[:, None]
    mean = (c1[hi] - c1[lo]) / cnt
    out = feat - mean
    if var:
        c2 = np.vstack([np.zeros((1, feat.shape[1])), np.cumsum(feat.astype(np.float64) ** 2, axis=0)])
        sd = np.sqrt(np.maximum((c2[hi] - c2[lo]) / cnt - mean ** 2, 1e-6))
        out = out / sd
    return out.astype(np.float32)


def log_mel(x, rate=STT_RATE, n_mels=N_MELS):
    """(프레임 수, n_mels) 로그 멜 에너지 (프리엠퍼시스·해밍 창)."""
    f = frames(x, rate)
    if len(f) == 0:
        return np.zeros((0, n_mels), np.float32)
    f = np.append(f[:, :1], f[:, 1:] - 0.97 * f[:, :-1], axis=1)  # 프리엠퍼시스
    f = f * np.hamming(f.shape[1]).astype(np.float32)
    n_fft = 1 << int(np.ceil(np.log2(f.shape[1])))
    pw = np.abs(rfft(f, n=n_fft, axis=1)) ** 2 / n_fft
    return np.log(pw @ mel_filterbank(n_fft, rate, n_mels).T + 1e-8).astype(np.float32)


def mfcc(x, rate=STT_RATE, n_ceps=N_CEPS, mel=None):
    """(프레임 수, n_ceps) MFCC c1..c{n_ceps}. 정규화하지 않은 값."""
    mel = log_mel(x, rate) if mel is None else mel
    if len(mel) == 0:
        return np.zeros((0, n_ceps), np.float32)
    return dct(mel, type=2, axis=1, norm="ortho")[:, 1:n_ceps + 1].astype(np.float32)


def pitch(x, rate=STT_RATE, fmin=60.0, fmax=400.0, threshold=0.15):
    """프레임별 기본 주파수(Hz, 무성음 0)와 유성 정도(0~1). YIN 방식.

    누적 평균 정규화 차분 함수(CMNDF)가 문턱 아래로 처음 내려가는 골을 주기로 잡아
    한 옥타브 위아래로 잘못 잡는 오류를 줄이고, 포물선 보간으로 주기를 다듬는다.
    끝으로 5프레임 중앙값으로 튀는 값을 정리한다.
    """
    max_lag = int(rate / fmin) + 1
    min_lag = max(2, int(rate / fmax))
    win = max_lag + int(0.025 * rate)  # 적분 길이 W = 25ms, 프레임 = W + 최대 지연
    f = frames(x, rate, win_s=win / rate).astype(np.float64)
    n = len(f)
    m = n_frames(len(x), rate)
    if n == 0:
        return np.zeros(m, np.float32), np.zeros(m, np.float32)
    f = f - f.mean(axis=1, keepdims=True)
    w = win - max_lag
    n_fft = 1 << int(np.ceil(np.log2(win + w)))
    # r(τ) = Σ_{j<W} x_j x_{j+τ}
    r = irfft(rfft(f, n=n_fft, axis=1) * np.conj(rfft(f[:, :w], n=n_fft, axis=1)), n=n_fft, axis=1)[:, :max_lag + 1]
    sq = np.concatenate([np.zeros((n, 1)), np.cumsum(f ** 2, axis=1)], axis=1)
    e0 = sq[:, w:w + 1]
    taus = np.arange(max_lag + 1)
    et = sq[:, taus + w] - sq[:, taus]
    d = np.maximum(e0 + et - 2 * r, 0.0)
    d[:, 0] = 0.0
    cum = np.cumsum(d[:, 1:], axis=1) / np.arange(1, max_lag + 1)
    cm = np.ones_like(d)
    cm[:, 1:] = d[:, 1:] / np.maximum(cum, 1e-12)
    band = cm[:, min_lag:max_lag]
    below = band < threshold
    first = np.where(below.any(axis=1), below.argmax(axis=1), band.argmin(axis=1))
    # 문턱 아래로 내려간 뒤 골의 바닥까지 따라간다
    k = first.copy()
    for _ in range(band.shape[1]):
        nxt = np.minimum(k + 1, band.shape[1] - 1)
        go = band[np.arange(n), nxt] < band[np.arange(n), k]
        if not go.any():
            break
        k = np.where(go, nxt, k)
    kk = np.clip(k + min_lag, 1, max_lag - 1)
    a, b, c = cm[np.arange(n), kk - 1], cm[np.arange(n), kk], cm[np.arange(n), kk + 1]
    den = a - 2 * b + c
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = np.where(np.abs(den) > 1e-9, 0.5 * (a - c) / den, 0.0)
    period = kk + np.clip(np.nan_to_num(shift), -1, 1)
    aper = cm[np.arange(n), kk]
    voiced = np.clip(1.0 - aper, 0, 1)
    energy = sq[:, -1] / win
    ok = (aper < 0.35) & (energy > 1e-7)
    f0 = np.where(ok, rate / period, 0.0)
    # 중앙값 정리(유성 프레임끼리)
    from scipy.ndimage import median_filter
    sm = median_filter(f0, size=5, mode="nearest")
    f0 = np.where(ok & (sm > 0), sm, f0)
    if n < m:
        f0 = np.pad(f0, (0, m - n))
        voiced = np.pad(voiced, (0, m - n))
    return f0[:m].astype(np.float32), voiced[:m].astype(np.float32)


def speaker_features(x, rate=STT_RATE, cmvn_win=0, mask=None):
    """화자 모델링용 특징: 평균 정규화한 MFCC + 델타 (프레임 수, 2*N_CEPS).

    cmvn_win=0이면 파일 전체 평균을 뺀다(mask가 있으면 음성 프레임 평균). 화자 고유 음색을 지우지 않는다.
    """
    c = mfcc(x, rate)
    if cmvn_win:
        c = sliding_cmvn(c, cmvn_win, var=False)
    else:
        m = None if mask is None else np.asarray(mask[:len(c)], bool)
        c = c - (c[m].mean(axis=0) if m is not None and m.sum() > 10 else c.mean(axis=0))
    return np.hstack([c, deltas(c)]).astype(np.float32)
