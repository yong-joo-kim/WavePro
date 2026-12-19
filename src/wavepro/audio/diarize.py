"""모노 음성 화자 분리 (신호처리·통계 기법 + 자체 자료로 학습한 작은 모델, 모델이 없으면 신호처리만).

처리 순서
1. 8kHz 모노로 맞추고 음성 구간 검출(VAD)
2. 특징: 이동창 정규화 MFCC + 델타
3. 배경 GMM: 이 파일의 음성 프레임으로 학습(대각 공분산)
4. 1.5초 창(0.75초 이동)마다 배경 GMM을 MAP 적응한 평균 이동(슈퍼벡터) → PCA·길이 정규화
5. 코사인 유사도 + 자동 조정 스펙트럴 군집화(NME-SC)로 화자 수와 화자 결정
6. 재분할: 화자별 GMM(MAP) + 비터비, 2~3회 반복해 10ms 단위 경계를 다듬음
"""
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import uniform_filter1d

from . import features as F
from . import vad as V

HOP_S = F.HOP_S
SPEAKER_NAMES = "ABCDEFGHIJ"


class DiarizeStopped(Exception):
    """사용자가 중지했다."""


@dataclass
class Segment:
    start: float
    end: float
    speaker: int

    @property
    def duration(self):
        return self.end - self.start


@dataclass
class Params:
    n_speakers: int = 0  # 0 = 자동
    max_speakers: int = 6
    ubm_components: int = 16  # 파일 하나로 학습하므로 작게 (64는 짧은 파일에서 불안정)
    win_s: float = 1.5
    shift_s: float = 0.75
    relevance: float = 4.0
    pca_dim: int = 30
    occ_weight: float = 1.0  # 성분 사용 비율(0차 통계)의 비중. 파일 하나로 학습한 GMM은 성분이 화자별로 나뉘어 화자 정보가 여기에 담긴다
    reseg_iters: int = 3
    switch_penalty: float = 30.0  # 비터비 화자 전환 비용(로그 우도)
    smooth_frames: int = 15  # 재분할 전 프레임 우도 이동 평균(프레임)
    min_segment_s: float = 0.25
    pitch_weight: float = 1.0  # 재분할에서 화자별 음높이 분포 점수를 음색 점수에 더하는 비중
    level_weight: float = 0.0  # 재분할에서 화자별 목소리 크기(dB) 분포 점수의 비중 (합성 통화는 채널마다 크기가 다르다)
    single_speaker_sim: float = 0.80  # 두 화자 중심의 코사인 유사도가 이보다 크면 1명으로 본다
    use_model: bool = True  # 프레임 판정 신경망(있으면)으로 음성·동시 발화 판정
    speech_threshold: float = 0.5  # 음성 확률(1 - 무음 확률) 문턱
    overlap_threshold: float = 0.5  # 동시 발화 확률 문턱
    cluster: str = "spectral"  # spectral | ahc | kmeans (학습한 화자 지문 모델이 없을 때)
    use_spk_model: bool = True  # 학습한 화자 지문 모델(i-vector + PLDA)이 있으면 쓴다
    plda_threshold: float = None  # PLDA 점수 병합 문턱 (None = 모델에 저장된 값)
    min_cluster_s: float = 2.0  # 이보다 적게 말한 군집은 가장 가까운 화자에 합친다
    cmvn_win: int = 0  # MFCC 평균 정규화 창(프레임). 0 = 파일 전체 (화자 고유 음색을 지우지 않게)
    seed: int = 0
    spk_cluster: str = "kmeans"  # 화자 수가 정해졌을 때 지문 군집 방식: kmeans | spectral | ahc (실제 통화 시험 31쌍 DER: kmeans 9.9%, ahc 30.7%)
    collect_count: bool = False  # 화자 수 판정 단서를 info['count_vec']에 남긴다(판정기 학습용)
    # 짧은 말 다시 확인 (2026-12-19 사용자 보고: 쉼 없이 주고받는 통화에서 0.5초 안팎의 짧은 말이 앞뒤 화자에 묻힘)
    recheck: bool = True
    recheck_margin: float = 3.0  # 다른 화자 점수가 지금 화자보다 이만큼(PLDA) 높을 때만 바꾼다
    recheck_min_s: float = 0.4   # 지문을 잴 수 있는 가장 짧은 조각
    recheck_max_s: float = 2.5   # 이보다 긴 조각은 군집·재분할 결과를 믿는다
    recheck_dip_db: float = 8.0  # 앞뒤보다 이만큼 작아지는 순간을 말 사이 경계 후보로 본다


@dataclass
class Result:
    segments: list  # [Segment] 시간순
    n_speakers: int
    duration: float
    speech: np.ndarray = field(repr=False)  # 프레임별 음성 여부
    labels: np.ndarray = field(repr=False)  # 프레임별 주 화자(-1 = 음성 아님)
    info: dict = field(default_factory=dict)
    labels2: np.ndarray = field(default=None, repr=False)  # 동시 발화 프레임의 두 번째 화자(-1 = 없음)

    def speaker_time(self):
        t = [0.0] * self.n_speakers
        for s in self.segments:
            t[s.speaker] += s.duration
        return t


def speaker_name(i):
    return f"화자 {SPEAKER_NAMES[i]}" if i < len(SPEAKER_NAMES) else f"화자 {i + 1}"


# ---------------------------------------------------------------- GMM (대각 공분산)

@dataclass
class Gmm:
    w: np.ndarray  # (C,)
    mu: np.ndarray  # (C, D)
    var: np.ndarray  # (C, D)

    def _parts(self):
        iv = 1.0 / self.var
        const = np.log(self.w) - 0.5 * (np.log(self.var).sum(1) + self.mu.shape[1] * np.log(2 * np.pi)) \
            - 0.5 * (self.mu ** 2 * iv).sum(1)
        return iv, const

    def comp_loglik(self, x):
        iv, const = self._parts()
        return const[None, :] - 0.5 * ((x ** 2) @ iv.T) + x @ (self.mu * iv).T

    def posteriors(self, x):
        ll = self.comp_loglik(x)
        m = ll.max(1, keepdims=True)
        p = np.exp(ll - m)
        s = p.sum(1, keepdims=True)
        return p / s, (m + np.log(s))[:, 0]

    def loglik(self, x):
        return self.posteriors(x)[1]


def _kmeans_pp(x, k, rng):
    idx = [rng.integers(len(x))]
    d = ((x - x[idx[0]]) ** 2).sum(1)
    for _ in range(1, k):
        p = d / d.sum() if d.sum() > 0 else None
        i = rng.choice(len(x), p=p)
        idx.append(i)
        d = np.minimum(d, ((x - x[i]) ** 2).sum(1))
    return x[idx].copy()


def train_gmm(x, k, iters=12, rng=None, var_floor=1e-3):
    rng = rng or np.random.default_rng(0)
    x = x.astype(np.float64)
    k = max(1, min(k, len(x) // 20 or 1))
    gvar = x.var(0) + 1e-6
    mu = _kmeans_pp(x, k, rng)
    for _ in range(4):  # 짧은 k-평균으로 시작점을 다듬는다
        d = (x ** 2).sum(1)[:, None] - 2 * x @ mu.T + (mu ** 2).sum(1)[None, :]
        a = d.argmin(1)
        for c in range(k):
            sel = x[a == c]
            if len(sel):
                mu[c] = sel.mean(0)
    g = Gmm(np.full(k, 1.0 / k), mu, np.tile(gvar, (k, 1)))
    floor = var_floor * gvar
    for _ in range(iters):
        p, _ = g.posteriors(x)
        n = p.sum(0) + 1e-10
        mu = (p.T @ x) / n[:, None]
        var = (p.T @ (x ** 2)) / n[:, None] - mu ** 2
        g = Gmm(n / n.sum(), mu, np.maximum(var, floor))
    return g


def map_adapt(ubm, x, relevance=16.0, post=None):
    """평균만 MAP 적응한 GMM."""
    p = ubm.posteriors(x)[0] if post is None else post
    n = p.sum(0)
    f = p.T @ x
    alpha = (n / (n + relevance))[:, None]
    mean = np.where(n[:, None] > 0, f / np.maximum(n[:, None], 1e-10), ubm.mu)
    return Gmm(ubm.w, alpha * mean + (1 - alpha) * ubm.mu, ubm.var)


# ---------------------------------------------------------------- 군집화

def _cosine(e):
    e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-10)
    return np.clip(e @ e.T, -1.0, 1.0)


def _laplacian_eigs(a):
    a = a.copy()
    np.fill_diagonal(a, 0)
    d = a.sum(1)
    lap = np.diag(d) - a
    vals, vecs = eigh(lap)
    return vals, vecs


def _kmeans(x, k, rng, n_init=10, iters=50):
    best, best_cost = None, np.inf
    for _ in range(n_init):
        mu = _kmeans_pp(x, k, rng)
        for _ in range(iters):
            d = ((x[:, None, :] - mu[None]) ** 2).sum(2)
            a = d.argmin(1)
            new = np.array([x[a == c].mean(0) if (a == c).any() else mu[c] for c in range(k)])
            if np.allclose(new, mu):
                break
            mu = new
        cost = d[np.arange(len(x)), a].sum()
        if cost < best_cost:
            best, best_cost = a, cost
    return best


def nme_spectral(sim, n_speakers=0, max_speakers=6, rng=None):
    """자동 조정 스펙트럴 군집화 (Park et al. 2019, NME-SC).

    행마다 유사도 상위 p개만 남기는 이진화 정도 p를, 정규화 최대 고유값 간격이 가장 커지도록 고른다.
    반환: (라벨, 화자 수, 정보)
    """
    rng = rng or np.random.default_rng(0)
    n = len(sim)
    if n <= 2:
        return np.zeros(n, int), 1, {}
    max_k = min(max_speakers, n - 1)
    best = None
    p_list = sorted({max(2, int(round(n * r))) for r in np.linspace(0.02, 0.25, 24)})
    for p in p_list:
        a = np.zeros_like(sim)
        top = np.argsort(-sim, axis=1)[:, :p]
        a[np.arange(n)[:, None], top] = 1.0
        a = 0.5 * (a + a.T)
        vals, _ = _laplacian_eigs(a)
        gaps = np.diff(vals[:max_k + 1])
        g = gaps.max() / max(vals[-1], 1e-10)
        ratio = p / max(g, 1e-10)
        if best is None or ratio < best[0]:
            best = (ratio, p, a)
    _, p, a = best
    vals, vecs = _laplacian_eigs(a)

    def split(k):
        emb = vecs[:, :k]
        emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-10)
        return _kmeans(emb, k, rng)

    info = {"p": int(p), "eigvals": vals[:max_k + 2].round(4).tolist()}
    if n_speakers:
        k = max(1, min(n_speakers, n - 1))
        return split(k), k, info
    # 화자 수: 2명~최대 인원으로 나눠 보고 원래 유사도 기준 실루엣 점수가 가장 높은 인원 (1명 여부는 따로 판단)
    dist = 1.0 - sim
    scores = {}
    cands = {}
    for k in range(2, max_k + 1):
        lab = split(k)
        if len(np.unique(lab)) < k:
            continue
        scores[k] = silhouette(dist, lab)
        cands[k] = lab
    if not scores:
        return np.zeros(n, int), 1, info
    k = max(scores, key=scores.get)
    info["silhouette"] = {kk: round(v, 3) for kk, v in scores.items()}
    return cands[k], k, info


def silhouette(dist, labels):
    """평균 실루엣 점수 (-1~1)."""
    ks = np.unique(labels)
    n = len(labels)
    mean_d = np.zeros((n, len(ks)))
    for j, c in enumerate(ks):
        m = labels == c
        cnt = m.sum()
        sd = dist[:, m].sum(1)
        own = labels == c
        mean_d[:, j] = np.where(own, sd / max(cnt - 1, 1), sd / max(cnt, 1))
    own_idx = np.searchsorted(ks, labels)
    a = mean_d[np.arange(n), own_idx]
    other = mean_d.copy()
    other[np.arange(n), own_idx] = np.inf
    b = other.min(1)
    return float(np.mean((b - a) / np.maximum(np.maximum(a, b), 1e-10)))


# ---------------------------------------------------------------- 재분할

def viterbi(ll, penalty):
    """ll: (T, K) 프레임 로그 우도. 화자를 바꿀 때마다 penalty를 뺀다."""
    t_len, k = ll.shape
    score = ll[0].copy()
    back = np.zeros((t_len, k), np.int32)
    for t in range(1, t_len):
        best_prev = score.argmax()
        stay = score
        switch = score[best_prev] - penalty
        use_switch = switch > stay
        back[t] = np.where(use_switch, best_prev, np.arange(k))
        score = np.where(use_switch, switch, stay) + ll[t]
    path = np.empty(t_len, int)
    path[-1] = score.argmax()
    for t in range(t_len - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def _drop_short(labels, speech, min_frames):
    """음성 안의 짧은 화자 조각을 앞(없으면 뒤) 화자로 붙인다."""
    lab = labels.copy()
    idx = np.flatnonzero(speech)
    if len(idx) == 0:
        return lab
    seq = lab[idx]
    changed = True
    while changed:
        changed = False
        d = np.flatnonzero(np.diff(seq) != 0) + 1
        bounds = np.concatenate([[0], d, [len(seq)]])
        runs = list(zip(bounds[:-1], bounds[1:]))
        if len(runs) <= 1:
            break
        lengths = [e - s for s, e in runs]
        i = int(np.argmin(lengths))
        if lengths[i] >= min_frames:
            break
        s, e = runs[i]
        if i == 0:
            seq[s:e] = seq[e]
        elif i == len(runs) - 1:
            seq[s:e] = seq[s - 1]
        else:  # 더 긴 이웃 쪽으로
            seq[s:e] = seq[s - 1] if lengths[i - 1] >= lengths[i + 1] else seq[e]
        changed = True
    lab[idx] = seq
    return lab


def _absorb_fragments(labels, min_frames):
    """쉼 없이 다른 화자와 붙어 있는 짧은 조각(min_frames 미만)을 붙은 이웃 화자로 합친다.
    _drop_short는 쉼을 건너뛰어 이어 붙인 음성에서 조각을 보므로, 음성 덩어리 끝에 걸친 짧은 조각이 남을 수 있다.
    쉼으로 떨어진 짧은 발화("네" 같은 맞장구)는 그대로 둔다."""
    lab = labels.copy()
    for _ in range(len(lab)):
        d = np.flatnonzero(np.diff(lab) != 0) + 1
        bounds = np.concatenate([[0], d, [len(lab)]])
        best = None
        for s, e in zip(bounds[:-1], bounds[1:]):
            if lab[s] < 0 or e - s >= min_frames:
                continue
            left = lab[s - 1] if s > 0 and lab[s - 1] >= 0 else None
            right = lab[e] if e < len(lab) and lab[e] >= 0 else None
            if left is None and right is None:
                continue
            if best is None or e - s < best[1] - best[0]:
                best = (s, e, left, right)
        if best is None:
            break
        s, e, left, right = best
        if left is None:
            lab[s:e] = right
        elif right is None:
            lab[s:e] = left
        else:  # 더 긴 이웃 쪽으로
            ls = s
            while ls > 0 and lab[ls - 1] == left:
                ls -= 1
            re_ = e
            while re_ < len(lab) and lab[re_] == right:
                re_ += 1
            lab[s:e] = left if s - ls >= re_ - e else right
    return lab


# ---------------------------------------------------------------- 본체

def _check(stop):
    if stop is not None and stop():
        raise DiarizeStopped()


def _windows(speech, win, shift):
    """음성 프레임 번호 공간에서 창 (시작, 끝) 목록. 음성 구간마다 따로 자른다."""
    out = []
    for s, e in V.to_segments(speech, 1):
        s, e = int(s), int(e)
        if e - s <= win:
            out.append((s, e))
            continue
        starts = list(range(s, e - win + 1, shift))
        if starts[-1] + win < e:
            starts.append(e - win)
        out.extend((t, t + win) for t in starts)
    return out


def pitch_loglik(lf0, labels, k, min_voiced=50):
    """프레임별 화자 음높이 로그 우도 (T, k). 무성음 프레임은 0(화자 사이 차이 없음).

    화자마다 로그 F0의 중앙값·MAD로 정규분포를 잡는다(옥타브 오류 같은 튀는 값에 강하게).
    """
    out = np.zeros((len(lf0), k))
    voiced = ~np.isnan(lf0)
    if voiced.sum() < min_voiced:
        return out
    allv = lf0[voiced]
    g_mu, g_sd = np.median(allv), 1.4826 * np.median(np.abs(allv - np.median(allv))) + 1e-3
    for c in range(k):
        v = lf0[voiced & (labels == c)]
        if len(v) >= min_voiced:
            mu = np.median(v)
            sd = max(1.4826 * np.median(np.abs(v - mu)), 0.03)
        else:
            mu, sd = g_mu, g_sd
        z = (lf0[voiced] - mu) / sd
        out[voiced, c] = -0.5 * np.minimum(z * z, 16.0) - np.log(sd)
    out[voiced] -= out[voiced].max(1, keepdims=True)
    return out


def level_loglik(level, labels, k, min_frames=100, min_sd=2.0):
    """프레임별 화자 목소리 크기 로그 우도 (T, k). level: 음성 프레임의 매끄럽게 한 로그 에너지(dB).
    화자마다 중앙값·MAD로 정규분포를 잡는다. 크기가 비슷한 화자끼리는 차이가 거의 없다."""
    out = np.zeros((len(level), k))
    if len(level) < min_frames:
        return out
    for c in range(k):
        v = level[labels == c]
        if len(v) < min_frames:
            return np.zeros((len(level), k))
        mu = np.median(v)
        sd = max(1.4826 * np.median(np.abs(v - mu)), min_sd)
        z = (level - mu) / sd
        out[:, c] = -0.5 * np.minimum(z * z, 16.0) - np.log(sd)
    return out - out.max(1, keepdims=True)


def _cut_points(e, speech, labels, dip_db, hop=HOP_S):
    """말 사이 경계 후보(프레임 번호): 음량이 앞뒤(±0.5초)보다 dip_db 이상 잠깐 내려가는 곳 + 화자가 바뀌는 곳 + 음성 시작·끝."""
    n = min(len(e), len(speech), len(labels))
    es = uniform_filter1d(e[:n], 5)
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    around = maximum_filter1d(es, 101)
    low = (es == minimum_filter1d(es, 31)) & (es < around - dip_db)
    cuts = set(np.flatnonzero(low).tolist())
    lab = np.where(speech[:n], labels[:n], -2)
    cuts |= set((np.flatnonzero(np.diff(lab) != 0) + 1).tolist())
    cuts |= {0, n}
    return sorted(cuts)


def recheck_short(labels, x, sp_idx, xs, wins, Y, spk, p, hop=HOP_S):
    """짧은 말 다시 확인: 경계 후보로 자른 짧은 조각(recheck_min_s~recheck_max_s)마다 지문을 재서,
    다른 화자의 '깨끗한 창'(한 화자가 90% 이상인 창)들과의 평균 PLDA 점수가 지금 화자보다 recheck_margin 넘게 높으면
    그 화자로 바꾼다. 돌려줌: (새 프레임 라벨, 바꾼 조각 수)."""
    labels = labels.copy()
    k = int(labels.max()) + 1 if labels.size and labels.max() >= 0 else 0
    if k < 2 or spk is None or len(wins) < 2:
        return labels, 0
    n = len(labels)
    speech = labels >= 0
    # 창(음성 프레임 번호 공간)의 화자: 한 화자가 90% 이상인 창만 기준으로 쓴다
    win_spk = []
    for s, e in wins:
        lab = labels[sp_idx[s:e][sp_idx[s:e] < n]]
        lab = lab[lab >= 0]
        if len(lab) == 0:
            win_spk.append(-1)
            continue
        c = np.bincount(lab, minlength=k)
        win_spk.append(int(c.argmax()) if c.max() >= 0.9 * len(lab) else -1)
    win_spk = np.array(win_spk)
    if any((win_spk == c).sum() == 0 for c in range(k)):
        return labels, 0
    pos = np.full(n + 1, -1, int)  # 프레임 → 음성 프레임 번호
    pos[sp_idx[sp_idx < n]] = np.arange(int((sp_idx < n).sum()))
    cuts = _cut_points(F.log_energy(x), speech, labels, p.recheck_dip_db, hop)
    lo, hi = int(p.recheck_min_s / hop), int(p.recheck_max_s / hop)
    cand = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        fr = np.arange(a, b)
        fr = fr[speech[a:b]]
        if not lo <= len(fr) <= hi:
            continue
        cur = np.bincount(labels[fr], minlength=k).argmax()
        si = pos[fr]
        cand.append((fr, int(cur), int(si.min()), int(si.max()) + 1))
    if not cand:
        return labels, 0
    # 1차: 조각 전체 지문으로 거른다. 다른 화자 쪽으로 기우는 조각만 촘촘히 훑는다(처리 시간 절약)
    far_of = [np.array([we <= s0 - 20 or ws >= e0 + 20 for ws, we in wins]) for _, _, s0, e0 in cand]
    yw = spk.embed_windows(xs, [(s0, e0) for _, _, s0, e0 in cand])
    sw = spk.back.score_matrix(np.vstack([yw, Y]))[:len(cand), len(cand):]
    keep = []
    for i, (fr, cur, s0, e0) in enumerate(cand):
        far = far_of[i]
        if not all(((win_spk == c) & far).any() for c in range(k)):
            continue
        m = [sw[i, (win_spk == c) & far].mean() for c in range(k)]
        if max(m) - m[cur] > 0.5 * p.recheck_margin:
            keep.append(i)
    cand = [cand[i] for i in keep]
    far_of = [far_of[i] for i in keep]
    if not cand:
        return labels, 0
    # 2차: 조각 안을 0.5초 창·0.1초 간격으로 훑어(조각이 짧으면 조각 하나) 프레임마다 '다른 화자 - 지금 화자' 점수 차를 구한다
    sub_len, step = int(0.5 / hop), int(0.1 / hop)
    subs, owner = [], []
    for i, (fr, cur, s0, e0) in enumerate(cand):
        if e0 - s0 <= sub_len:
            subs.append((s0, e0)); owner.append(i)
            continue
        for st in range(s0, e0 - sub_len + 1, step):
            subs.append((st, st + sub_len)); owner.append(i)
        if subs[-1][1] < e0:
            subs.append((e0 - sub_len, e0)); owner.append(i)
    yc = spk.embed_windows(xs, subs)
    sc = spk.back.score_matrix(np.vstack([yc, Y]))[:len(subs), len(subs):]
    changed = 0
    min_run = int(0.3 / hop)
    for i, (fr, cur, s0, e0) in enumerate(cand):
        far = far_of[i]  # 조각과 겹치지 않는 창만
        cnt = np.zeros(e0 - s0)
        acc = np.zeros((e0 - s0, k))
        for j in np.flatnonzero(np.array(owner) == i):
            m = np.array([sc[j, (win_spk == c) & far].mean() for c in range(k)])
            a0, b0 = subs[j][0] - s0, subs[j][1] - s0
            acc[a0:b0] += m
            cnt[a0:b0] += 1
        acc /= np.maximum(cnt, 1)[:, None]
        best_c = acc.argmax(1)
        gain = acc.max(1) - acc[:, cur]
        flip = (best_c != cur) & (gain > p.recheck_margin)
        # 0.3초 미만으로 뒤집힌 조각은 버린다
        for ra, rb in V.to_segments(flip, 1.0):
            ra, rb = int(ra), int(rb)
            if rb - ra < min_run:
                continue
            c = int(np.bincount(best_c[ra:rb], minlength=k).argmax())
            si = np.arange(s0 + ra, s0 + rb)
            labels[sp_idx[si]] = c
            changed += 1
    return labels, changed


def _spk_model():
    from . import ivector
    return ivector.default_model()


def plda_ahc(S, wins, n_speakers, max_speakers, threshold, min_frames):
    """PLDA 점수 행렬로 평균 연결 계층 군집화. 화자 수 지정이 없으면 점수 문턱에서 멈춘다."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    n = len(S)
    top = float(S.max())
    d = top - S
    d = 0.5 * (d + d.T)
    np.fill_diagonal(d, 0)
    z = linkage(squareform(np.maximum(d, 0), checks=False), "average")
    if n_speakers:
        lab = fcluster(z, n_speakers, "maxclust") - 1
    else:
        lab = fcluster(z, top - threshold, "distance") - 1
        if len(np.unique(lab)) > max_speakers:
            lab = fcluster(z, max_speakers, "maxclust") - 1
    # 말한 시간이 짧은 군집은 평균 점수가 가장 높은 다른 군집에 합친다 (화자 수 지정 시 제외)
    lens = np.array([e - s for s, e in wins])
    while not n_speakers:
        ks = np.unique(lab)
        if len(ks) <= 1:
            break
        tot = {c: lens[lab == c].sum() for c in ks}
        small = min(ks, key=lambda c: tot[c])
        if tot[small] >= min_frames:
            break
        others = [c for c in ks if c != small]
        best = max(others, key=lambda c: S[np.ix_(lab == small, lab == c)].mean())
        lab[lab == small] = best
    _, lab = np.unique(lab, return_inverse=True)
    k = int(lab.max()) + 1
    info = {"clusters": k}
    if k == 2:
        info["between"] = round(float(S[np.ix_(lab == 0, lab == 1)].mean()), 2)
    return lab, k, info


def _model():
    from . import framenet
    return framenet.default_model()


# ---------------------------------------------------------------- 화자 수 판정

COUNT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "count.npz"
COUNT_FEATURES = ["k2_ok", "k2_plda", "k2_dbic", "k2_de", "k2_dp", "k2_minfrac",
                  "k3_ok", "k3_plda", "k3_dbic", "k3_de", "k3_dp", "k3_minfrac", "h1", "h2", "h3"]


def merge_heights(S):
    """창 점수 평균 연결 군집화에서 1·2·3개 군집으로 합칠 때의 병합 점수(클수록 비슷함)."""
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform
    top = float(S.max())
    d = top - S
    d = 0.5 * (d + d.T)
    np.fill_diagonal(d, 0)
    if len(S) < 4:
        return [top] * 3
    z = linkage(squareform(np.maximum(d, 0), checks=False), "average")
    return [top - float(h) for h in z[-3:, 2][::-1]]


def spk_cluster(p, S, Y, wins, k, thr, minf, rng):
    """지문 군집. 화자 수(k)가 정해졌으면 p.spk_cluster 방식, 아니면 점수 문턱 AHC."""
    if not k or p.spk_cluster == "ahc" or len(Y) <= k:
        return plda_ahc(S, wins, k, p.max_speakers, thr, minf)
    yn = Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-10)
    if p.spk_cluster == "kmeans":
        lab = _kmeans(yn, k, rng)
    else:
        lab, _, _ = nme_spectral(yn @ yn.T, k, p.max_speakers, rng)
    _, lab = np.unique(lab, return_inverse=True)
    return lab, int(lab.max()) + 1, {"clusters": int(lab.max()) + 1, "method": p.spk_cluster}


def _logdet(a):
    c = np.cov(a.T) + 1e-6 * np.eye(a.shape[1])
    return np.linalg.slogdet(c)[1]


def pair_features(res, sp_idx, xs, energy, f0, spk, k):
    """k명으로 나눈 결과에서 가장 비슷한 두 화자의 단서:
    [k명 유지 여부, 군집 지문 PLDA 점수, 프레임당 ΔBIC, 크기 차이(dB), 로그 음높이 차이, 가장 짧은 화자 비율]."""
    m = min(len(sp_idx), len(xs))
    lab = res.labels[sp_idx[:m]]
    ks = [c for c in range(res.n_speakers) if (lab == c).sum() >= 100]
    if len(ks) < 2:
        return [0.0, 10.0, 0.0, 0.0, 0.0, 0.0]
    f = xs[:m, :19]
    tot = max(1, int((lab >= 0).sum()))
    minfrac = min((lab == c).sum() for c in ks) / tot
    sc = spk.back.score_matrix(spk.embed_groups(xs[:m], [lab == c for c in ks])) if spk is not None else None
    best = None
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            a, b = lab == ks[i], lab == ks[j]
            A, B = f[a], f[b]
            ab = np.vstack([A, B])
            dbic = (0.5 * len(ab) * _logdet(ab) - 0.5 * len(A) * _logdet(A) - 0.5 * len(B) * _logdet(B)) / len(ab)
            ia, ib = sp_idx[:m][a], sp_idx[:m][b]
            ia, ib = ia[ia < len(energy)], ib[ib < len(energy)]
            de = abs(float(np.median(energy[ia]) - np.median(energy[ib]))) if len(ia) and len(ib) else 0.0
            pa, pb = f0[ia[ia < len(f0)]], f0[ib[ib < len(f0)]]
            pa, pb = pa[pa > 0], pb[pb > 0]
            dp = abs(float(np.log(np.median(pa)) - np.log(np.median(pb)))) if len(pa) > 50 and len(pb) > 50 else 0.0
            plda = float(sc[i, j]) if sc is not None else 0.0
            v = [1.0 if res.n_speakers == k else 0.0, plda, float(dbic), de, dp, float(minfrac)]
            key = -plda if sc is not None else dbic  # 가장 비슷한 쌍
            if best is None or key < best[0]:
                best = (key, v)
    return best[1]


def count_vector(res2, res3, heights, sp_idx, xs, x, f0, spk):
    energy = F.log_energy(x)
    return np.array(pair_features(res2, sp_idx, xs, energy, f0, spk, 2) + pair_features(res3, sp_idx, xs, energy, f0, spk, 3)
                    + list(heights), np.float64)


class CountModel:
    """화자 수 판정기: 표준화한 단서의 다항 로지스틱 회귀. classes = [1, 2, 3]."""

    def __init__(self, mean, scale, W, b, classes):
        self.mean, self.scale, self.W, self.b, self.classes = mean, scale, W, b, [int(c) for c in classes]

    @classmethod
    def load(cls, path=COUNT_MODEL_PATH):
        with np.load(path) as z:
            return cls(z["mean"], z["scale"], z["W"], z["b"], z["classes"])

    def save(self, path=COUNT_MODEL_PATH):
        np.savez(path, mean=self.mean, scale=self.scale, W=self.W, b=self.b, classes=np.array(self.classes))

    def proba(self, vecs):
        z = (np.atleast_2d(vecs) - self.mean) / self.scale
        s = z @ self.W.T + self.b
        s -= s.max(1, keepdims=True)
        e = np.exp(s)
        return e / e.sum(1, keepdims=True)

    def predict(self, vec):
        p = self.proba(vec)[0]
        i = int(p.argmax())
        return self.classes[i], [round(float(v), 3) for v in p]


@lru_cache(maxsize=1)
def _count_model():
    return CountModel.load() if COUNT_MODEL_PATH.exists() else None


def _recheck(res, x, sp_idx, xs, wins, Y, spk, p):
    """recheck_short를 결과에 적용하고 구간을 다시 만든다(동시 발화의 두 번째 화자가 주 화자와 같아지면 지운다)."""
    if not p.recheck or res.n_speakers < 2:
        return res
    labels, changed = recheck_short(res.labels, x, sp_idx, xs, wins, Y, spk, p)
    res.info["recheck_changed"] = changed
    if not changed:
        return res
    labels2 = res.labels2.copy() if res.labels2 is not None else np.full(len(labels), -1, int)
    labels2[labels2 == labels] = -1
    return Result(build_segments(labels, labels2, res.n_speakers), res.n_speakers, res.duration, res.speech, labels,
                  res.info, labels2)


def single_speaker(res):
    """모든 음성을 한 화자로 본 결과."""
    labels = np.where(res.labels >= 0, 0, -1)
    labels2 = np.full(len(labels), -1, int)
    info = dict(res.info, clusters=1)
    return Result(build_segments(labels, labels2, 1), 1, res.duration, res.speech, labels, info, labels2)


def build_segments(labels, labels2, k, hop=HOP_S):
    """화자마다 (주 화자이거나 동시 발화의 두 번째 화자인) 구간. 시작 시각 순."""
    segs = []
    for c in range(k):
        m = (labels == c) | (labels2 == c)
        segs += [Segment(round(s, 2), round(e, 2), c) for s, e in V.to_segments(m, hop)]
    return sorted(segs, key=lambda g: (g.start, g.speaker))


def labels_to_segments(labels, hop=HOP_S):
    segs = []
    d = np.flatnonzero(np.diff(labels) != 0) + 1
    bounds = np.concatenate([[0], d, [len(labels)]])
    for s, e in zip(bounds[:-1], bounds[1:]):
        if labels[s] >= 0:
            segs.append(Segment(round(s * hop, 2), round(e * hop, 2), int(labels[s])))
    return segs


def diarize(samples, rate, params=None, progress=None, stop=None, speech=None):
    """화자 분리. samples: 모노 또는 (프레임, 채널) float. progress(0~1, 글자)."""
    p = params or Params()
    rng = np.random.default_rng(p.seed)

    def report(v, msg):
        if progress is not None:
            progress(v, msg)
        _check(stop)

    report(0.0, "음성 준비")
    x = F.prepare(samples, rate)
    duration = len(x) / F.STT_RATE
    report(0.05, "음성 구간 검출")
    probs = None
    if p.use_model and (model := _model()) is not None:
        probs = model.predict(x)
    if speech is None:
        if probs is not None:
            sp = uniform_filter1d(1.0 - probs[:, 0], 5) > p.speech_threshold
            speech = V.clean(sp, min_speech=0.2, min_gap=0.15, hangover=0.03)
            speech = V.drop_faint(speech, F.log_energy(x, F.STT_RATE))  # 모델 경로에도 30 dB 먼 소리 제외 (P4 dm-9)
        else:
            speech = V.detect(x)
    feat = F.speaker_features(x, cmvn_win=p.cmvn_win, mask=speech)
    f0 = F.pitch(x)[0] if p.pitch_weight > 0 else np.zeros(len(feat), np.float32)
    n = min(len(feat), len(speech), len(f0))
    feat, speech, f0 = feat[:n], speech[:n], f0[:n]
    labels = np.full(n, -1, int)
    if speech.sum() < 50:  # 0.5초 미만
        return Result([], 0, duration, speech, labels, {"reason": "음성 없음"})

    report(0.15, "배경 모델 학습")
    sp_idx = np.flatnonzero(speech)
    xs = feat[sp_idx].astype(np.float64)
    sub = xs if len(xs) <= 60000 else xs[rng.choice(len(xs), 60000, replace=False)]
    ubm = train_gmm(sub, p.ubm_components, rng=rng)
    _check(stop)

    report(0.35, "화자 특징 추출")
    post = ubm.posteriors(xs)[0]  # (음성 프레임, C)
    win, shift = int(p.win_s / HOP_S), int(p.shift_s / HOP_S)
    # 음성 프레임만 이어 붙인 번호 공간에서 창을 만든다(쉼을 건너뛰어 창이 음성으로 차게)
    wins = _windows(np.ones(len(sp_idx), bool), win, shift)
    # 음성 구간 경계(긴 쉼)를 넘는 창은 쓰되, 0.5초 미만 창은 버린다
    wins = [w for w in wins if w[1] - w[0] >= 50] or wins
    spk = _spk_model() if p.use_spk_model else None
    if spk is not None and len(wins) >= 2:
        report(0.45, "화자 특징 추출")
        Y = spk.embed_windows(xs, wins)
        S = spk.back.score_matrix(Y)
        thr = spk.threshold if p.plda_threshold is None else p.plda_threshold
        minf = int(p.min_cluster_s / HOP_S)
        cm = None if p.n_speakers else _count_model()
        if p.n_speakers or (cm is None and not p.collect_count):
            wl, k, cinfo = spk_cluster(p, S, Y, wins, p.n_speakers, thr, minf, rng)
            out = _finish(p, x, duration, n, speech, sp_idx, xs, f0, wins, wl, k, cinfo, ubm, post, probs, report, stop)
            return _recheck(out, x, sp_idx, xs, wins, Y, spk, p)
        # 화자 수 자동: 2명·3명으로 각각 나눈 뒤 판정기로 1·2·3명 중 고른다
        heights = merge_heights(S)
        res = {}
        for kk, lo in ((2, 0.6), (3, 0.78)):
            # 2명·3명 후보를 차례로 다듬는다: 진행값이 0.6~0.78, 0.78~0.96으로 이어지고 '완료'는 마지막에 한 번만 알린다
            def sub(v, msg, lo=lo, kk=kk):
                report(lo + 0.18 * (min(max(v, 0.6), 1.0) - 0.6) / 0.4, f"경계 다듬기 ({kk}명 후보)")
            wl, k, cinfo = spk_cluster(p, S, Y, wins, kk, thr, minf, rng)
            res[kk] = _finish(p, x, duration, n, speech, sp_idx, xs, f0, wins, wl, k, cinfo, ubm, post, probs, sub, stop)
        report(0.97, "화자 수 판정")
        vec = count_vector(res[2], res[3], heights, sp_idx, xs, x, f0, spk)
        if cm is not None:
            choice, prob = cm.predict(vec)
        else:  # 판정기 학습용: 예전 방식(점수 문턱)으로 고른다
            wl, k, cinfo = plda_ahc(S, wins, 0, p.max_speakers, thr, minf)
            choice, prob = min(max(k, 1), 3), None
        out = single_speaker(res[2]) if choice == 1 else res[choice]
        out.info["count_vec"] = vec
        out.info["count_prob"] = prob
        out = _recheck(out, x, sp_idx, xs, wins, Y, spk, p)
        report(1.0, "완료")
        return out
    cn = np.vstack([np.zeros((1, post.shape[1])), np.cumsum(post, 0)])
    cf = np.concatenate([np.zeros((1, post.shape[1], xs.shape[1])),
                         np.cumsum(post[:, :, None] * xs[:, None, :], 0)]) if len(xs) * post.shape[1] * xs.shape[1] < 2.5e8 else None
    emb, occ = [], []
    sq_w = np.sqrt(ubm.w)[:, None]
    sd = np.sqrt(ubm.var)
    for s, e in wins:
        nc = cn[e] - cn[s]
        if cf is not None:
            fc = cf[e] - cf[s]
        else:
            fc = post[s:e].T @ xs[s:e]
        off = (fc - nc[:, None] * ubm.mu) / (nc[:, None] + p.relevance)
        emb.append((sq_w * off / sd).ravel())
        occ.append(np.sqrt(nc / max(nc.sum(), 1e-10)))
    emb = np.array(emb)
    emb -= emb.mean(0)
    if p.occ_weight > 0:  # 두 묶음의 전체 분산을 맞춘 뒤 잇는다
        occ = np.array(occ)
        occ -= occ.mean(0)
        emb = np.hstack([emb / max(np.sqrt((emb ** 2).sum(1).mean()), 1e-10),
                         p.occ_weight * occ / max(np.sqrt((occ ** 2).sum(1).mean()), 1e-10)])
    # PCA (창 수가 적으면 차원도 줄인다)
    dim = max(2, min(p.pca_dim, len(emb) - 1))
    u, sv, vt = np.linalg.svd(emb, full_matrices=False)
    emb_r = u[:, :dim] * sv[:dim]
    emb_r /= np.maximum(np.linalg.norm(emb_r, axis=1, keepdims=True), 1e-10)
    _check(stop)

    report(0.5, "화자 군집화")
    sim = _cosine(emb_r)
    if p.cluster == "ahc" and p.n_speakers:
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform
        d = np.clip(1.0 - sim, 0, 2)
        np.fill_diagonal(d, 0)
        z = linkage(squareform(d, checks=False), "average")
        wl = fcluster(z, p.n_speakers, "maxclust") - 1
        k, cinfo = len(np.unique(wl)), {}
    elif p.cluster == "kmeans" and p.n_speakers:
        wl = _kmeans(emb_r, p.n_speakers, rng)
        k, cinfo = p.n_speakers, {}
    else:
        wl, k, cinfo = nme_spectral(sim, p.n_speakers, p.max_speakers, rng)
    if not p.n_speakers and k == 2:
        c0, c1 = emb_r[wl == 0].mean(0), emb_r[wl == 1].mean(0)
        cs = float(c0 @ c1 / max(np.linalg.norm(c0) * np.linalg.norm(c1), 1e-10))
        cinfo["centroid_sim"] = round(cs, 3)
        if cs > p.single_speaker_sim:
            wl, k = np.zeros_like(wl), 1

    return _finish(p, x, duration, n, speech, sp_idx, xs, f0, wins, wl, k, cinfo, ubm, post, probs, report, stop)


def _finish(p, x, duration, n, speech, sp_idx, xs, f0, wins, wl, k, cinfo, ubm, post, probs, report, stop):
    """창 라벨 → 프레임 라벨 → 재분할(화자별 GMM + 음높이 + 비터비) → 동시 발화 → 결과."""
    labels = np.full(n, -1, int)
    # 창 라벨 → 음성 프레임 라벨 (겹친 창의 다수결)
    votes = np.zeros((len(sp_idx), k))
    for (s, e), lab in zip(wins, wl):
        votes[s:e, lab] += 1
    flab = votes.argmax(1)
    init = np.full(n, -1, int)
    init[sp_idx] = flab
    lf0 = np.where(f0[sp_idx] > 0, np.log(np.maximum(f0[sp_idx], 1.0)), np.nan)
    level = None
    if p.level_weight > 0:
        e = F.log_energy(x)
        level = uniform_filter1d(e[sp_idx[sp_idx < len(e)]], 15)
        level = level if len(level) == len(sp_idx) else None

    report(0.6, "경계 다듬기")
    last_ll = None
    if k > 1:
        for it in range(p.reseg_iters):
            models = []
            for c in range(k):
                sel = flab == c
                models.append(map_adapt(ubm, xs[sel], p.relevance, post[sel]) if sel.any() else ubm)
            ll = np.stack([m.loglik(xs) for m in models], 1)
            last_ll = ll
            if p.pitch_weight > 0:
                ll += p.pitch_weight * pitch_loglik(lf0, flab, k)
            if level is not None:
                ll += p.level_weight * level_loglik(level, flab, k)
            if p.smooth_frames > 1:
                ll = uniform_filter1d(ll, p.smooth_frames, axis=0)
            new = viterbi(ll, p.switch_penalty)
            # 사라진 화자 정리
            used = np.unique(new)
            if len(used) < k:
                remap = {o: i for i, o in enumerate(used)}
                new = np.array([remap[v] for v in new])
                k = len(used)
            if np.array_equal(new, flab):
                break
            flab = new
            report(0.6 + 0.3 * (it + 1) / p.reseg_iters, "경계 다듬기")
    labels[sp_idx] = flab
    labels = _drop_short(labels, speech, int(p.min_segment_s / HOP_S))
    labels = _absorb_fragments(labels, int(p.min_segment_s / HOP_S))
    # 동시 발화: 주 화자 다음으로 그럴듯한 화자를 두 번째 화자로 넣는다
    labels2 = np.full(n, -1, int)
    if probs is not None and k > 1 and last_ll is not None:
        ov = uniform_filter1d(probs[:n, 2], 9) > p.overlap_threshold
        ov = V.clean(ov, min_speech=0.15, min_gap=0.1, hangover=0.0) & (labels >= 0)
        sm = np.full((n, k), -np.inf)
        sm[sp_idx] = uniform_filter1d(last_ll, 25, axis=0)
        for t in np.flatnonzero(ov):
            order_ = np.argsort(-sm[t])
            labels2[t] = order_[0] if order_[0] != labels[t] else order_[1]

    # 화자 번호를 처음 말한 순서로 다시 매김 (A = 먼저 말한 사람)
    order = []
    for v in labels[labels >= 0]:
        if v not in order:
            order.append(int(v))
            if len(order) == k:
                break
    lut = np.full(max(k, 1) + 1, -1, int)  # 인덱스 -1은 마지막 칸(= -1)
    for o, i in {o: i for i, o in enumerate(order)}.items():
        lut[o] = i
    labels, labels2 = lut[labels], lut[labels2]
    k = len(order)
    report(1.0, "완료")
    info = {"windows": len(wins), "init_labels": init, "model": probs is not None,
            "overlap_s": round(float((labels2 >= 0).sum() * HOP_S), 2), **cinfo}
    return Result(build_segments(labels, labels2, k), k, duration, speech, labels, info, labels2)


def speaker_signal(x, rate, segments, speaker, fade_s=0.01):
    """원본과 길이가 같고 다른 화자·쉼은 무음인 신호 (경계 페이드)."""
    x = np.asarray(x, np.float32)
    out = np.zeros_like(x)
    fade = max(1, int(fade_s * rate))
    for s in segments:
        if s.speaker != speaker:
            continue
        a, b = max(0, int(round(s.start * rate))), min(len(x), int(round(s.end * rate)))
        if b <= a:
            continue
        seg = x[a:b].copy()
        f = min(fade, (b - a) // 2)
        if f > 0:
            ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
            seg[:f] *= ramp
            seg[-f:] *= ramp[::-1]
        out[a:b] = seg
    return out
