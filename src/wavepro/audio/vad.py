"""음성 구간 검출(VAD): 로그 에너지 + 스펙트럼 평탄도, 파일마다 문턱 자동 결정.

결과는 10ms 프레임 단위 불리언 배열과 (시작, 끝) 초 구간 목록이다.
"""
import numpy as np
from scipy.fft import rfft
from scipy.ndimage import uniform_filter1d

from . import features as F

HOP_S = F.HOP_S


def spectral_flatness(x, rate=F.STT_RATE):
    """프레임별 스펙트럼 평탄도(0~1). 잡음은 1에 가깝고 유성음은 작다."""
    f = F.frames(x, rate)
    if len(f) == 0:
        return np.zeros(0, np.float32)
    pw = np.abs(rfft(f * np.hamming(f.shape[1]), axis=1)) ** 2 + 1e-12
    band = pw[:, 2:-2]  # 직류·나이퀴스트 근처 제외
    return (np.exp(np.log(band).mean(axis=1)) / band.mean(axis=1)).astype(np.float32)


def thresholds(energy):
    """(높은 문턱, 낮은 문턱) dB. 잡음 바닥과 음성 상단 사이의 비율로 정한다."""
    floor = np.percentile(energy, 10)
    peak = np.percentile(energy, 97)
    span = max(peak - floor, 1e-6)
    # 문턱을 잡음 바닥 가까이 낮추지 않는다: 아주 작게 들어온 먼 소리(배경 대화 등)는 음성으로 보지 않는다
    # (2026-12-18 사용자 확인: 1005 통화 rx 17.5~31.6초의 -59dB 소리는 무시할 내용)
    hi = floor + max(0.30 * span, min(9.0, 0.5 * span))
    lo = floor + max(0.20 * span, min(6.0, 0.35 * span))
    return hi, lo


def _hysteresis(score_hi, score_lo):
    """높은 문턱을 넘은 프레임에서 시작해 낮은 문턱 위로 이어지는 구간을 음성으로 본다."""
    out = score_lo.copy()
    n = len(out)
    if n == 0:
        return out
    # 낮은 문턱 구간 중 높은 문턱 프레임을 하나도 포함하지 않는 구간은 버린다
    d = np.diff(np.concatenate([[0], score_lo.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    c = np.concatenate([[0], np.cumsum(score_hi)])
    for s, e in zip(starts, ends):
        if c[e] - c[s] == 0:
            out[s:e] = False
    return out


def to_segments(mask, hop=HOP_S):
    d = np.diff(np.concatenate([[0], np.asarray(mask, np.int8), [0]]))
    return [(s * hop, e * hop) for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def from_segments(segs, n, hop=HOP_S):
    m = np.zeros(n, bool)
    for s, e in segs:
        m[max(0, int(round(s / hop))):min(n, int(round(e / hop)))] = True
    return m


def clean(mask, min_speech=0.25, min_gap=0.20, hangover=0.08, hop=HOP_S):
    """짧은 쉼을 메우고 짧은 음성을 지우고 앞뒤 여유를 준다."""
    m = np.asarray(mask, bool).copy()
    n = len(m)
    g = int(round(min_gap / hop))
    segs = [(int(round(s / hop)), int(round(e / hop))) for s, e in to_segments(m, hop)]
    merged = []
    for s, e in segs:
        if merged and s - merged[-1][1] < g:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    ms, ho = int(round(min_speech / hop)), int(round(hangover / hop))
    out = np.zeros(n, bool)
    for s, e in merged:
        if e - s >= ms:
            out[max(0, s - ho):min(n, e + ho)] = True
    return out


def drop_faint(mask, energy, faint_db=30.0, hop=HOP_S):
    """주된 말소리(음성 프레임 크기의 90 백분위)보다 faint_db 넘게 작은 구간을 지운다.
    멀리서 작게 들어온 배경 대화·소리는 화자로 보지 않는다(2026-12-18 사용자 확인)."""
    m = np.asarray(mask, bool).copy()
    n = min(len(m), len(energy))
    if not m[:n].any() or faint_db <= 0:
        return m
    ref = np.percentile(energy[:n][m[:n]], 90)
    for s, e in to_segments(m[:n], hop):
        a, b = int(round(s / hop)), int(round(e / hop))
        if np.median(energy[a:b]) < ref - faint_db:
            m[a:b] = False
    return m


def detect(x, rate=F.STT_RATE, energy=None, faint_db=30.0, **kw):
    """10ms 프레임별 음성 여부. 주된 말소리보다 faint_db 넘게 작은 구간은 음성으로 보지 않는다."""
    e = F.log_energy(x, rate) if energy is None else energy
    if len(e) == 0:
        return np.zeros(0, bool)
    es = uniform_filter1d(e, 5)
    hi, lo = thresholds(es)
    sf = uniform_filter1d(spectral_flatness(x, rate), 5)
    tonal = sf < 0.35  # 음성은 스펙트럼이 고르지 않다 (넓은 대역 잡음 거르기)
    raw = _hysteresis((es > hi) & tonal, es > lo)
    return drop_faint(clean(raw, **kw), es, faint_db)
