"""모노 음성 화자 분리 (신호처리·통계 기법 + 자체 자료로 학습한 작은 모델, 모델이 없으면 신호처리만).

처리 순서
1. 8kHz 모노로 맞추고 음성 구간 검출(VAD)
2. 특징: 이동창 정규화 MFCC + 델타
3. 배경 GMM: 이 파일의 음성 프레임으로 학습(대각 공분산)
4. 1.5초 창(0.75초 이동)마다 배경 GMM을 MAP 적응한 평균 이동(슈퍼벡터) → PCA·길이 정규화
5. 코사인 유사도 + 자동 조정 스펙트럴 군집화(NME-SC)로 화자 수와 화자 결정
6. 재분할: 화자별 GMM(MAP) + 비터비, 2~3회 반복해 10ms 단위 경계를 다듬음
7. 짧은 대답 다시 판정(engine="nn", v0.3.0): 신경망 구간 모델 + 화자 지문(nndiar)이 1초 이하로 다른 화자라고
   확신하는 조각만 바꾼다. 긴 말·화자 수는 1~6의 결과를 그대로 쓴다. 모델 파일이나 onnxruntime이 없으면 건너뛴다
"""
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import uniform_filter1d
from scipy.special import logsumexp

from . import features as F
from . import vad as V

HOP_S = F.HOP_S
NN_DIR = Path(__file__).resolve().parents[1] / "models"  # 신경망 모델(seg.onnx, spk_nn.onnx)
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
    # VB-HMM 재분할 (v0.3.0 후보 A): 군집 결과에서 시작해 화자 모델과 시간 순서(화자는 이어 말한다)로 다시 나눈다.
    # 묶음 크기를 맞추려 하지 않아, 한 사람이 대부분 말할 때 그 사람을 둘로 쪼개는 k-평균의 약점을 고친다
    vb: bool = False
    vb_fa: float = 0.3  # 관측 비중(작을수록 창 하나하나를 덜 믿는다)
    vb_fb: float = 17.0  # 화자 모델 사전 비중
    vb_loop: float = 0.95  # 같은 화자가 다음 창(0.75초 뒤)에도 이어 말할 확률
    vb_iters: int = 10
    vb_init_smooth: float = 5.0
    win_runs: bool = False  # 창이 쉼(win_gap_s 이상)을 넘지 않게 말 덩어리 안에서만 자른다(짧은 대답도 자기 창을 갖게)
    win_gap_s: float = 0.1
    win_min_s: float = 0.3  # win_runs일 때 이보다 짧은 덩어리는 창을 만들지 않는다
    merge_over: int = 0  # >0이면 k-평균으로 이만큼 잘게 나눈 뒤, 묶음 전체 지문의 PLDA 점수로 같은 사람끼리 합쳐 k명으로 줄인다
    merge_same: float = 10.0  # k-평균 두 묶음의 묶음 지문 PLDA 점수가 이 이상(= 한 사람을 반으로 나눈 것)일 때만 합친 결과를 쓴다
    switch_penalty_gap: float = None  # 쉼(gap_switch_s 이상) 바로 뒤에서 화자를 바꿀 때의 비용. None = switch_penalty와 같음
    gap_switch_s: float = 0.1
    switch_dip_db: float = 0.0  # >0이면 음량이 앞뒤보다 이만큼 잠깐 내려가는 곳도 화자를 쉽게 바꾼다
    switch_penalty_dip: float = None  # 그곳의 전환 비용(None = switch_penalty_gap)
    engine: str = "nn"  # nn(신경망 구간 모델 + 화자 지문으로 짧은 대답을 다시 판정. 모델·실행기가 없으면 classic) | classic
    nn_seg: str = ""  # 신경망 구간 모델(ONNX) 경로. 비우면 models/seg.onnx
    nn_emb: str = ""  # 신경망 화자 지문 모델(ONNX) 경로. 비우면 models/spk_nn.onnx
    nn_step_s: float = 2.0  # 10초 조각을 옮기는 간격
    nn_init: bool = True  # 기존 방식의 결과로 화자 중심을 잡는다(긴 말은 기존 방식이 잘 맞는다)
    nn_windows: bool = True  # 화자 수를 정한 뒤, 창 지문을 신경망 지문으로 바꿔 화자를 다시 묶는다(실제 통화 시험 31쌍 DER 9.9 → 8.3%)
    nn_short_conf: float = 0.6  # 그 조각의 신경망 확신(1등 - 2등 화자 발화 비율 평균)이 이 이상일 때만 바꾼다
    nn_short_edge: bool = False  # 쉼에 닿은 조각만 바꾼다
    # (v0.3.2) 확신이 nn_short_conf에 못 미치는 조각도, 그 조각의 목소리 지문이 바꿀 화자 쪽에 nn_short_margin(코사인 차) 넘게
    # 가까우면 바꾼다. 확신이 nn_short_conf_lo 미만이면 보지 않는다. 구간 모델이 맞게 봤는데 확신 기준에 걸려 버려지던
    # 짧은 대답을 살린다(실제 통화 시험 31쌍 0.3~1초 74.9 → 79.0%, DER 6.8 → 6.9%, 시험결과 15절)
    nn_short_verify: bool = True
    nn_short_conf_lo: float = 0.0
    nn_short_margin: float = 0.0
    # (v0.3.3) 위 단계 뒤에 음성 전체를 nn_scan_win_s 창(nn_scan_hop_s 간격)으로 훑어, 창의 목소리 지문이 가리키는 화자로
    # 프레임별 화자를 다시 정한다. 지금 결과에 nn_scan_prior(코사인)만큼 점수를 얹고 화자가 바뀔 때 nn_scan_pen을 뺀다.
    # 구간 모델이 화자 바뀜을 못 본 짧은 대답(상대 말에 붙거나 겹친 "네")을 찾는다.
    nn_scan: bool = True
    nn_scan_win_s: float = 0.5
    nn_scan_hop_s: float = 0.1
    nn_scan_prior: float = 0.05
    nn_scan_pen: float = 1.0
    # 계산을 줄이려고 0.4초 간격으로 먼저 훑고, 양옆 창의 지문이 지금 화자를 이 값 미만으로만 편드는 곳만 0.2초(fine1)·0.1초(fine2)
    # 간격으로 더 잰다(모두 재는 것의 약 43%, 결과는 같은 수준).
    nn_scan_fine1: float = 0.15
    nn_scan_fine2: float = 0.05
    # (v0.3.4) 구간 모델이 두 사람이 함께 말한다고 본 프레임(둘째 화자 발화 비율 > nn_overlap_thr)을 동시 발화로 결과에 싣는다:
    # 그 프레임의 두 화자 중 주 화자가 아닌 쪽이 '두 번째 화자'가 되어 그 사람의 구간·음성에도 들어간다. 상대 말에 완전히 겹친
    # 짧은 대답("네")이 결과에서 통째로 빠지던 것을 살린다. nn_overlap_min_s보다 짧은 표시는 버린다.
    # 겹친 곳이 두 화자 음성에 모두 들어가 대화록에 상대 말 조각이 섞일 수 있어 기본은 끔(화자 분리 창 [겹친 대답도 표시]).
    nn_overlap: bool = False
    nn_overlap_thr: float = 0.5
    nn_overlap_min_s: float = 0.2
    nn_short_s: float = 1.0  # >0이면 기존 방식 결과를 바탕으로, 신경망 방식이 이 길이 이하로 다른 화자로 본 조각만 바꾼다
    nn_prior: float = 0.0  # 조각 안 화자를 전체 화자에 맞출 때 기존 방식 판정에 주는 비중(길게 말한 화자일수록 크게)
    nn_refine: int = 10  # 그 중심을 지문 k-평균으로 다듬는 횟수(0 = 다듬지 않음)
    nn_constrain: bool = True  # 한 조각 안의 서로 다른 화자는 서로 다른 사람으로 맞춘다
    # 2명일 때 k-평균 두 묶음의 중심 코사인이 이보다 크면(= 한 사람을 반으로 쪼갬. 한쪽이 아주 적게 말한 통화에서 생긴다)
    # 대화 구조로 중심을 다시 잡는다(nndiar.pair_centers). 0이면 끔. 실제 통화 조정 76쌍에서는 0.8을 넘는 일이 없었다
    nn_split_sim: float = 0.8
    # 화자 수 자동에서 2명으로 판정된 뒤 제3의 화자 확인: 신경망 지문을 셋으로 나눠 세 묶음이 서로 닮지 않고
    # (중심 코사인 최댓값 < nn_third_sim) 모두 nn_third_min 창 이상이면 3명으로 본다. 0이면 끔.
    # 근거: 실제 통화 조정 76쌍 중 14쌍은 한 채널에 두 사람이 있었다(전화 돌려주기 등). 2명 통화는 셋으로 나누면
    # 한 사람이 반으로 갈려 그 두 묶음이 닮는다(중앙값 0.83). 개인 통화 43건의 최솟값은 0.64(8창 이상 기준)
    nn_third_sim: float = 0.6
    nn_third_min: int = 8
    # 그리고 세 묶음 중 한 쌍은 서로 거의 맞닿지 않아야 한다(이웃한 창에서 두 묶음이 바뀌는 횟수 / 작은 묶음 창 수 < 이 값).
    # 돌려받은 사람과 처음 건 사람은 서로 말을 주고받지 않는다. 겹친 말·잡음이 따로 묶인 가짜 셋째 묶음은 두 화자 사이에 끼어 있다
    nn_third_tr: float = 0.08
    nn_auto: bool = False  # (내부) 화자 수 자동으로 2명이 나온 뒤의 신경망 묶기 단계에서만 켠다
    spk_nn: str = ""  # (실험) 기존 방식의 창 지문을 신경망 지문으로 바꾼다. 비우면 i-vector 지문
    # (v0.3.1) 신경망 지문으로 다시 묶는 단계에서만: 창을 쉼으로 나뉜 말 덩어리 안에서 1.2초/0.6초로 자르고(두 사람 말이 한 창에
    # 섞이지 않게) 프레임 재분할(비터비)을 하지 않는다. 화자 수 판정(첫 단계)은 그대로 둔다.
    # 실제 통화 시험 31쌍 DER 8.3 → 6.8%, 갈라짐 5.1 → 3.6%(2명·자동), 합성 300건 DER 12.0 → 10.4%(시험결과 14절)
    nn_win: bool = True
    nn_scale: float = 20.0  # 코사인 점수를 PLDA 점수 크기로 맞추는 배율
    nn_offset: float = 0.3
    vb_over: int = 0  # >0이면 군집 대신 PLDA 평균 연결로 이만큼 잘게 나눈 데서 시작한다(적게 말한 사람의 작은 묶음을 살린다)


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
    """ll: (T, K) 프레임 로그 우도. 화자를 바꿀 때마다 penalty를 뺀다(수 하나 또는 프레임마다 (T,) 배열)."""
    t_len, k = ll.shape
    pen = np.broadcast_to(np.asarray(penalty, float), (t_len,))
    score = ll[0].copy()
    back = np.zeros((t_len, k), np.int32)
    for t in range(1, t_len):
        best_prev = score.argmax()
        stay = score
        switch = score[best_prev] - pen[t]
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


def _run_windows(sp_idx, win, shift, gap):
    """음성 프레임 번호 공간의 창. 원래 시각으로 gap 프레임 넘게 쉬는 곳에서 끊긴 덩어리마다 따로 자른다."""
    br = np.flatnonzero(np.diff(sp_idx) > gap) + 1
    bounds = np.concatenate([[0], br, [len(sp_idx)]])
    out = []
    for s, e in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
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


def _forward_backward(lls, ltr, lip):
    """로그 영역 전후향. lls (T, S), ltr (S, S) 로그 전이, lip (S,) 로그 시작 확률.
    반환: 사후 확률 (T, S), 전체 로그 우도, 전향·후향 로그 값."""
    T, S = lls.shape
    lfw = np.empty((T, S))
    lbw = np.zeros((T, S))
    lfw[0] = lls[0] + lip
    for t in range(1, T):
        lfw[t] = lls[t] + logsumexp(lfw[t - 1][:, None] + ltr, axis=0)
    for t in range(T - 2, -1, -1):
        lbw[t] = logsumexp(ltr + lls[t + 1] + lbw[t + 1], axis=1)
    tll = logsumexp(lfw[-1])
    return np.exp(lfw + lbw - tll), tll, lfw, lbw


def vbx(Y, init, Sb, Sw, fa=0.3, fb=17.0, loop=0.95, iters=10, init_smooth=5.0, eps=1e-4):
    """VB-HMM 화자 재분할(VBx 방식). Y: (창, d) PLDA 공간 지문(시간 순), init: 창 라벨(시작점).

    지문을 화자 안 분산 = 단위, 화자 사이 분산 = 대각(Phi)이 되게 바꾼 뒤, 화자마다 잠재 변수를 둔
    은닉 마르코프 모델(같은 화자 유지 확률 loop)을 변분 베이즈로 푼다. 쓰이지 않는 화자는 비중(pi)이 0으로 줄어 사라진다.
    반환: (창별 화자 사후 확률 (창, S), 화자 비중 pi (S,), 반복 수)."""
    vals, vecs = eigh(Sb, Sw)
    order = np.argsort(vals)[::-1]
    phi = np.maximum(vals[order], 1e-6)
    X = Y @ vecs[:, order]
    T, D = X.shape
    S = int(init.max()) + 1
    q = np.zeros((T, S))
    q[np.arange(T), init] = 1.0
    q = np.exp(q * init_smooth)
    q /= q.sum(1, keepdims=True)
    pi = np.full(S, 1.0 / S)
    G = -0.5 * ((X ** 2).sum(1, keepdims=True) + D * np.log(2 * np.pi))
    rho = X * np.sqrt(phi)
    prev = None
    it = 0
    for it in range(1, iters + 1):
        inv_l = 1.0 / (1.0 + fa / fb * q.sum(0)[:, None] * phi)  # (S, D)
        alpha = fa / fb * inv_l * (q.T @ rho)  # (S, D)
        lp = fa * (rho @ alpha.T - 0.5 * (inv_l + alpha ** 2) @ phi + G)  # (T, S)
        tr = np.eye(S) * loop + (1.0 - loop) * pi[None, :]
        with np.errstate(divide="ignore"):
            ltr, lpi = np.log(tr), np.log(np.maximum(pi, 1e-300))
        q, tll, lfw, lbw = _forward_backward(lp, ltr, lpi)
        elbo = tll + fb * 0.5 * np.sum(np.log(inv_l) - inv_l - alpha ** 2 + 1)
        # 화자 비중: 시작 + 다른 화자에서 넘어온 기대 횟수
        trans_in = np.exp(logsumexp(lfw[:-1], axis=1, keepdims=True) + lp[1:] + lbw[1:] - tll).sum(0)
        pi = q[0] + (1.0 - loop) * pi * trans_in
        pi /= pi.sum()
        if prev is not None and elbo - prev < eps:
            break
        prev = elbo
    return q, pi, it


def _vb_refine(p, Y, lab, k, spk, fixed):
    """군집 라벨을 VB-HMM으로 다시 나눈다. fixed면 화자 수가 줄어든 결과는 버리고 원래 라벨을 쓴다."""
    if not p.vb or spk is None or spk.Sb is None or k < 2 or len(Y) < 4:
        return lab, k, {}
    q, pi, it = vbx(Y, lab, spk.Sb, spk.Sw, p.vb_fa, p.vb_fb, p.vb_loop, p.vb_iters, p.vb_init_smooth)
    new = q.argmax(1)
    used = np.unique(new)
    info = {"vb_iters": it, "vb_pi": [round(float(v), 3) for v in pi], "vb_changed": round(float((new != lab).mean()), 3)}
    if len(used) < 2 or (fixed and len(used) < k):
        info["vb_kept"] = True
        return lab, k, info
    _, new = np.unique(new, return_inverse=True)
    return new, int(new.max()) + 1, info


def _merge_to(Y, lab, k, spk):
    """화자 수가 k보다 많으면 묶음 평균 지문의 PLDA 점수가 가장 높은(가장 비슷한) 두 묶음을 차례로 합친다."""
    lab = lab.copy()
    while len(np.unique(lab)) > k:
        ks = np.unique(lab)
        mus = np.array([Y[lab == c].mean(0) for c in ks])
        sc = spk.back.score_matrix(mus)
        np.fill_diagonal(sc, -np.inf)
        i, j = np.unravel_index(int(np.argmax(sc)), sc.shape)
        lab[lab == ks[j]] = ks[i]
    _, lab = np.unique(lab, return_inverse=True)
    return lab


def _group_merge(Y, lab, k, spk, xs, wins):
    """묶음마다 (창이 덮는) 음성 프레임 전체로 지문을 다시 재고, 가장 비슷한 두 묶음을 합치기를 k명이 될 때까지."""
    lab = lab.copy()
    cover = [np.zeros(len(xs), bool) for _ in range(int(lab.max()) + 1)]
    for (s, e), c in zip(wins, lab):
        cover[c][s:e] = True
    groups = {c: cover[c] for c in np.unique(lab)}
    merges = []
    while len(groups) > k:
        ks = sorted(groups)
        sc = spk.back.score_matrix(spk.embed_groups(xs, [groups[c] for c in ks]))
        np.fill_diagonal(sc, -np.inf)
        i, j = np.unravel_index(int(np.argmax(sc)), sc.shape)
        a, b = ks[i], ks[j]
        merges.append(round(float(sc[i, j]), 1))
        groups[a] = groups[a] | groups.pop(b)
        lab[lab == b] = a
    _, lab = np.unique(lab, return_inverse=True)
    return lab, merges


def _between_score(lab, spk, xs, wins):
    """묶음마다 창이 덮는 음성 프레임 전체 지문의 PLDA 점수 중 가장 높은(가장 닮은) 두 묶음의 점수."""
    k = int(lab.max()) + 1
    cover = [np.zeros(len(xs), bool) for _ in range(k)]
    for (s, e), c in zip(wins, lab):
        cover[c][s:e] = True
    sc = spk.back.score_matrix(spk.embed_groups(xs, cover))
    np.fill_diagonal(sc, -np.inf)
    return float(sc.max())


def _vb_over(p, S, Y, wins, k, thr, minf, rng, spk):
    """잘게 나눈 데서 VB-HMM으로 같은 사람을 합친다. k가 정해졌으면 k명으로 맞춘다(모자라면 None)."""
    n0 = min(p.vb_over, len(Y) - 1)
    lab0, k0, _ = plda_ahc(S, wins, n0, p.max_speakers, thr, minf)
    q, pi, it = vbx(Y, lab0, spk.Sb, spk.Sw, p.vb_fa, p.vb_fb, p.vb_loop, p.vb_iters, p.vb_init_smooth)
    _, lab = np.unique(q.argmax(1), return_inverse=True)
    kv = int(lab.max()) + 1
    info = {"vb_iters": it, "vb_over": n0, "vb_k": kv}
    if k:
        if kv < k:
            return None, info
        lab = _merge_to(Y, lab, k, spk)
    return lab, info


def spk_cluster(p, S, Y, wins, k, thr, minf, rng, spk=None, xs=None):
    """지문 군집. 화자 수(k)가 정해졌으면 p.spk_cluster 방식, 아니면 점수 문턱 AHC. p.vb면 VB-HMM으로 다시 나눈다."""
    if k and p.merge_over > k and spk is not None and xs is not None and len(Y) > p.merge_over * 2:
        # k-평균 결과의 두 화자가 같은 사람처럼 보이면(한 사람을 반으로 나눔) 잘게 나눈 뒤 같은 사람끼리 합친다
        yn = Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-10)
        km = _kmeans(yn, k, rng)
        _, km = np.unique(km, return_inverse=True)
        s_k = _between_score(km, spk, xs, wins)
        if s_k < p.merge_same:
            return km, int(km.max()) + 1, {"clusters": int(km.max()) + 1, "method": p.spk_cluster, "between": round(s_k, 1)}
        lab = _kmeans(yn, p.merge_over, rng)
        _, lab = np.unique(lab, return_inverse=True)
        lab, merges = _group_merge(Y, lab, k, spk, xs, wins)
        return lab, int(lab.max()) + 1, {"clusters": int(lab.max()) + 1, "method": "merge_over", "merges": merges,
                                          "between": round(s_k, 1)}
    if p.vb and p.vb_over and spk is not None and spk.Sb is not None and len(Y) > max(k, 2) + 2:
        lab, vi = _vb_over(p, S, Y, wins, k, thr, minf, rng, spk)
        if lab is not None:
            return lab, int(lab.max()) + 1, {"clusters": int(lab.max()) + 1, "method": "vb_over", **vi}
    if not k or p.spk_cluster == "ahc" or len(Y) <= k:
        lab, kk, info = plda_ahc(S, wins, k, p.max_speakers, thr, minf)
        lab, kk, vi = _vb_refine(p, Y, lab, kk, spk, fixed=bool(k))
        return lab, kk, {**info, **vi, "clusters": kk}
    yn = Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-10)
    if p.spk_cluster == "kmeans":
        lab = _kmeans(yn, k, rng)
        ctx = getattr(spk, "ctx", None)
        if k == 2 and ctx is not None and p.nn_auto and p.nn_third_sim > 0 and len(yn) >= 3 * p.nn_third_min:
            l3 = _kmeans(yn, 3, rng)
            _, l3 = np.unique(l3, return_inverse=True)
            if l3.max() == 2 and np.bincount(l3).min() >= p.nn_third_min:
                c3 = np.array([yn[l3 == g].mean(0) for g in range(3)])
                c3 /= np.maximum(np.linalg.norm(c3, axis=1, keepdims=True), 1e-10)
                s3 = c3 @ c3.T
                top = float(max(s3[0, 1], s3[0, 2], s3[1, 2]))
                n3 = np.bincount(l3)
                a3, b3 = l3[:-1], l3[1:]
                tr = min((((a3 == i) & (b3 == j)) | ((a3 == j) & (b3 == i))).sum() / min(n3[i], n3[j])
                         for i, j in ((0, 1), (0, 2), (1, 2)))
                if top < p.nn_third_sim and tr < p.nn_third_tr:
                    return l3, 3, {"clusters": 3, "method": "third", "third_sim": round(top, 3)}
        if k == 2 and ctx is not None and p.nn_split_sim > 0 and len(np.unique(lab)) == 2:
            c = np.array([yn[lab == g].mean(0) for g in (0, 1)])
            c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-10)
            sim = float(c[0] @ c[1])
            if sim > p.nn_split_sim:
                from . import nndiar
                try:
                    cen = nndiar.pair_centers(*ctx, stop=getattr(spk, "stop", None))
                except Exception:  # 구간 모델 실패: 보정 없이 k-평균 결과를 쓴다
                    cen = None
                _check(getattr(spk, "stop", None))
                if cen is not None:
                    new = (yn @ cen.T).argmax(1)
                    if len(np.unique(new)) == 2:
                        _, new = np.unique(new, return_inverse=True)
                        lab, kk, vi = _vb_refine(p, Y, new, 2, spk, fixed=True)
                        return lab, kk, {"clusters": kk, "method": "pair_centers", "split_sim": round(sim, 3), **vi}
    else:
        lab, _, _ = nme_spectral(yn @ yn.T, k, p.max_speakers, rng)
    _, lab = np.unique(lab, return_inverse=True)
    lab, kk, vi = _vb_refine(p, Y, lab, int(lab.max()) + 1, spk, fixed=True)
    return lab, kk, {"clusters": kk, "method": p.spk_cluster, **vi}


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
    """화자 분리. samples: 모노 또는 (프레임, 채널) float. progress(0~1, 글자).

    engine="nn"이고 신경망 모델이 있으면: 기존 방식으로 음성 구간·화자 수를 정한 뒤, 누가 언제 말했는지는 신경망 방식(nndiar)으로 다시 정한다."""
    p = params or Params()
    seg_path = emb_path = None
    if p.engine == "nn":
        from . import nndiar
        seg_path, emb_path = p.nn_seg or str(NN_DIR / "seg.onnx"), p.nn_emb or str(NN_DIR / "spk_nn.onnx")
        if not nndiar.available(seg_path, emb_path):
            seg_path = None
    if seg_path is None:
        return _diarize_classic(samples, rate, p, progress, stop, speech)

    def first(v, msg):  # 기존 방식이 0~50%, 신경망 지문으로 다시 묶기 50~85%, 짧은 대답 확인 85~100%
        if progress is not None:
            progress(0.50 * v, "경계 다듬기" if v >= 1.0 else msg)

    def second(v, msg):
        if progress is not None:
            progress(0.50 + 0.35 * v, "화자 다시 묶기")

    res = _diarize_classic(samples, rate, p, first, stop, speech)
    if res.n_speakers < 2:
        if progress is not None:
            progress(1.0, "완료")
        return res
    if p.nn_windows and not p.spk_nn and p.use_spk_model:
        # 화자 수는 위(i-vector 지문 + 판정기)에서 정한 대로 두고, 누가 말했는지는 신경망 지문으로 다시 묶는다
        from dataclasses import replace
        p2 = replace(p, n_speakers=res.n_speakers, spk_nn=emb_path, nn_auto=p.n_speakers == 0 and res.n_speakers == 2)
        if p.nn_win:
            p2 = replace(p2, win_runs=True, win_s=1.2, shift_s=0.6, win_min_s=0.4, reseg_iters=0)
        try:
            r2 = _diarize_classic(samples, rate, p2, second, stop, res.speech)
        except DiarizeStopped:
            raise
        except Exception as e:  # 신경망 지문 단계가 실패하면 기존 방식 결과를 그대로 쓴다
            res.info["nn_error"] = f"{type(e).__name__}: {e}"
            r2 = None
        if r2 is not None and (r2.n_speakers == res.n_speakers or (p2.nn_auto and r2.n_speakers == 3 and r2.info.get("method") == "third")):
            r2.info.update({k: v for k, v in res.info.items() if k in ("count_vec", "count_prob")})
            res = r2
    if progress is not None:
        progress(0.86, "짧은 대답 확인")
    x = F.prepare(samples, rate)
    try:
        out = _nn_relabel(nndiar, x, res, p, seg_path, emb_path, stop)
    except DiarizeStopped:
        raise
    except Exception as e:  # 신경망 단계가 실패해도 기존 방식 결과는 돌려준다
        res.info["nn_error"] = f"{type(e).__name__}: {e}"
        out = res
    if progress is not None:
        progress(1.0, "완료")
    return out


def _nn_relabel(nndiar, x, res, p, seg_path, emb_path, stop):
    out = nndiar.relabel(x, res.speech, res.n_speakers, seg_path, emb_path, p.nn_step_s, constrain=p.nn_constrain,
                         stop=stop, init=res.labels if p.nn_init else None, refine=p.nn_refine,
                         prior=p.nn_prior, overlap_thr=p.nn_overlap_thr)
    _check(stop)
    if out is None:
        return res
    labels, labels2, info = out
    k = res.n_speakers
    nn1, nn2 = labels, labels2  # 구간 모델이 본 주 화자·동시 발화의 둘째 화자
    if p.nn_short_s > 0:
        ctx = _spk_centers(x, res, emb_path, stop) if p.nn_short_verify or p.nn_scan else None
        verify = _short_verifier(x, res, emb_path, p.nn_short_margin, stop, ctx) if p.nn_short_verify else None
        labels, labels2, info["nn_changed"] = _fuse_short(res, labels, labels2, p.nn_short_s, conf=info.get("conf"),
                                                          min_conf=p.nn_short_conf, edge=p.nn_short_edge,
                                                          verify=verify, lo_conf=p.nn_short_conf_lo)
        if p.nn_scan and ctx is not None:
            labels, info["nn_scanned"] = _scan_voice(labels, ctx, k, p.nn_scan_win_s, p.nn_scan_hop_s, p.nn_scan_prior,
                                                     p.nn_scan_pen, (p.nn_scan_fine1, p.nn_scan_fine2))
            labels2[labels2 == labels] = -1
    info.pop("conf", None)
    labels = _drop_short(labels, res.speech, int(p.min_segment_s / HOP_S))
    labels = _absorb_fragments(labels, int(p.min_segment_s / HOP_S))
    if p.nn_overlap:
        labels2 = _add_overlap(labels, labels2, nn1, nn2, int(round(p.nn_overlap_min_s / HOP_S)))
    order = []
    for v in labels[labels >= 0]:
        if v not in order:
            order.append(int(v))
            if len(order) == k:
                break
    lut = np.full(k + 1, -1, int)
    for i, o in enumerate(order):
        lut[o] = i
    labels, labels2 = lut[labels], lut[labels2]
    labels2[labels2 == labels] = -1
    info = dict(res.info, **info, overlap_s=round(float((labels2 >= 0).sum() * HOP_S), 2))
    return Result(build_segments(labels, labels2, len(order)), len(order), res.duration, res.speech, labels, info, labels2)


def _spk_centers(x, res, emb_path, stop=None, win=150, max_wins=40):
    """화자마다 목소리 지문 중심을 잡는다: 기존 결과에서 한 화자가 1.5초 이상 이어 말한 곳의 지문 평균.
    반환 (파일에 묶인 지문 모델, {화자: 중심}, 프레임 → 음성 프레임 번호, 음성 프레임 번호들). 모델이 없으면 None."""
    from . import nnspk
    nn = nnspk.load(emb_path)
    n = len(res.labels)
    sp_idx = np.flatnonzero(res.speech[:n])
    if nn is None or len(sp_idx) < win:
        return None
    b = nn.bind(x, sp_idx)
    b.check = lambda: _check(stop)
    lab = res.labels[sp_idx]
    d = np.flatnonzero(np.diff(lab) != 0) + 1
    bounds = np.concatenate([[0], d, [len(lab)]])
    wins = {}
    for s, e in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
        if lab[s] >= 0:
            wins.setdefault(int(lab[s]), []).extend((t, t + win) for t in range(s, e - win + 1, win))
    cen = {}
    for c, ws in wins.items():
        if not ws:  # 이 화자가 길게 이어 말한 곳이 없다: 중심을 잡지 않는다(그 화자가 얽힌 조각은 바꾸지 않음)
            continue
        if len(ws) > max_wins:
            ws = [ws[i] for i in np.linspace(0, len(ws) - 1, max_wins).astype(int)]
        m = b.embed_windows(None, ws).mean(0)
        cen[c] = m / max(np.linalg.norm(m), 1e-10)
    pos = np.full(n, -1, int)
    pos[sp_idx] = np.arange(len(sp_idx))
    return b, cen, pos, sp_idx


def _short_verifier(x, res, emb_path, margin, stop=None, ctx=None):
    """확신이 낮은 짧은 조각을 목소리 지문으로 확인하는 함수를 만든다. verify(프레임들, 바꿀 화자, 지금 화자) → 바꿔도 되는지.
    화자 중심은 _spk_centers(ctx로 받으면 다시 재지 않는다). 모델이 없거나 중심을 못 잡으면 None."""
    if ctx is None:
        ctx = _spk_centers(x, res, emb_path, stop)
    if ctx is None or len(ctx[1]) < 2:
        return None
    b, cen, pos, _ = ctx
    n = len(pos)

    def verify(fr, target, cur):
        si = pos[fr[fr < n]]
        si = si[si >= 0]
        if len(si) < 20 or target not in cen or cur not in cen:
            return False
        e = b.embed_windows(None, [(int(si.min()), int(si.max()) + 1)])[0]
        return float(e @ cen[target] - e @ cen[cur]) > margin
    return verify


def _scan_voice(labels, ctx, k, win_s, hop_s, prior, penalty, fine=(), gap_s=0.2):
    """음성 전체를 짧은 창(win_s)으로 훑어 창마다 목소리 지문이 어느 화자 중심에 가까운지 재고, 지금 결과(labels)에
    prior만큼 점수를 얹어 프레임별 화자를 다시 정한다(화자가 바뀔 때 penalty, gap_s 넘는 쉼에서는 벌점 없음).
    구간 모델이 화자 바뀜을 못 본 대답(상대 말에 붙거나 겹친 짧은 대답)을 지문으로 찾는다. 반환 (주 화자, 바뀐 프레임 수)."""
    b, cen, pos, sp_idx = ctx
    if any(c not in cen for c in range(k)):  # 중심을 못 잡은 화자가 있으면 손대지 않는다
        return labels, 0
    w, hop = int(round(win_s / HOP_S)), max(1, int(round(hop_s / HOP_S)))
    ns = len(sp_idx)
    nw = (ns - w) // hop + 1 if ns >= w else 0
    if nw < 1:
        return labels, 0
    cur = labels[sp_idx]
    known = cur >= 0
    C = np.array([cen[c] for c in range(k)]).T
    S = np.full((nw, k), np.nan)  # (창, 화자) 코사인

    def run(ids):
        if len(ids):
            S[ids] = b.embed_windows(None, [(int(j) * hop, int(j) * hop + w) for j in ids]) @ C

    # 성기게 훑고, 양옆 창의 지문이 지금 화자를 fine 미만으로만 편드는(어긋나 보이는) 곳만 촘촘히 잰다. 나머지는 양옆의 평균.
    wc = cur[np.clip(np.arange(nw) * hop + w // 2, 0, ns - 1)]  # 창 가운데 프레임의 지금 화자
    step = 2 ** len(fine)
    run(np.arange(0, nw, step))
    for tau in fine:
        step //= 2
        mid = np.arange(step, nw, 2 * step)
        lo = mid - step
        hi = np.minimum(mid + step, nw - 1)
        hi = np.where(np.isnan(S[hi, 0]), lo, hi)

        def favor(i):  # 창 i의 지문이 지금 화자를 다른 화자보다 얼마나 편드는가
            s = S[i].copy()
            own = np.where(wc[i] >= 0, s[np.arange(len(i)), np.maximum(wc[i], 0)], -np.inf)
            s[np.arange(len(i)), np.maximum(wc[i], 0)] = -np.inf
            return own - s.max(1)
        need = np.minimum(favor(lo), favor(hi)) < tau
        run(mid[need])
        S[mid[~need]] = (S[lo[~need]] + S[hi[~need]]) / 2
    em = S[np.clip(np.round((np.arange(ns) - w / 2) / hop).astype(int), 0, nw - 1)]  # 프레임을 가운데에 둔 창의 점수
    em[np.flatnonzero(known), cur[known]] += prior
    pen = np.full(ns, float(penalty))
    pen[1:][np.diff(sp_idx) > int(gap_s / HOP_S)] = 0.0
    score = np.zeros(k)
    back = np.zeros((ns, k), np.int8)
    for t in range(ns):
        best = int(score.argmax())
        stay = score >= score[best] - pen[t]
        back[t] = np.where(stay, np.arange(k), best)
        score = np.where(stay, score, score[best] - pen[t]) + em[t]
    path = np.empty(ns, int)
    c = int(score.argmax())
    for t in range(ns - 1, -1, -1):
        path[t] = c
        c = back[t, c]
    out = labels.copy()
    out[sp_idx[known]] = path[known]
    return out, int((out != labels).sum())


def _add_overlap(labels, labels2, nn1, nn2, min_frames):
    """구간 모델이 동시 발화로 본 프레임(nn2 >= 0)에서, 두 화자(nn1·nn2) 중 최종 주 화자가 아닌 쪽을 두 번째 화자로 싣는다.
    이미 두 번째 화자가 있는 프레임은 그대로 둔다. 새로 실은 표시 중 min_frames보다 짧은 것은 버린다."""
    n = min(len(labels), len(nn1))
    out = labels2.copy()
    m, a, b = labels[:n], nn1[:n], nn2[:n]
    other = np.where(m == a, b, np.where(m == b, a, -1))
    add = (out[:n] < 0) & (b >= 0) & (m >= 0) & (other >= 0)
    new = np.full(n, -1, int)
    new[add] = other[add]
    d = np.flatnonzero(np.diff(new) != 0) + 1
    for s, e in zip(np.concatenate([[0], d]), np.concatenate([d, [n]])):
        if new[s] >= 0 and e - s >= min_frames:
            out[s:e] = new[s]
    return out


def _fuse_short(res, nn, nn2, short_s, gap_s=0.2, conf=None, min_conf=0.0, edge=False, verify=None, lo_conf=0.0):
    """기존 방식 결과를 바탕으로, 신경망 방식이 짧게(short_s 이하) 다른 화자로 본 말 조각만 바꾼다.
    긴 말은 기존 방식이, 짧은 대답은 신경망 방식이 더 잘 맞기 때문이다. 반환 (주 화자, 두 번째 화자, 바꾼 조각 수)."""
    base = res.labels.copy()
    n = min(len(base), len(nn))
    sp = np.flatnonzero((nn[:n] >= 0) & (base[:n] >= 0))
    changed = 0
    if len(sp):
        cut = np.flatnonzero((np.diff(nn[sp]) != 0) | (np.diff(sp) > int(gap_s / HOP_S))) + 1
        for a, b in zip(np.concatenate([[0], cut]), np.concatenate([cut, [len(sp)]])):
            fr = sp[a:b]
            if len(fr) > int(short_s / HOP_S):
                continue
            check = False
            if conf is not None and min_conf > 0 and conf[fr].mean() < min_conf:
                if verify is None or conf[fr].mean() < lo_conf:
                    continue
                check = True  # 확신이 낮다: 목소리 지문이 같은 쪽을 가리킬 때만 바꾼다
            if edge:  # 쉼에 닿은 조각만(말 한가운데의 짧은 뒤바뀜은 믿지 않는다)
                g = int(0.1 / HOP_S)
                before = fr[0] - g < 0 or (res.labels[fr[0] - g:fr[0]] < 0).any()
                after = fr[-1] + 1 + g > n or (res.labels[fr[-1] + 1:fr[-1] + 1 + g] < 0).any()
                if not (before or after):
                    continue
            diff = base[fr] != nn[fr[0]]
            if diff.mean() > 0.5:
                if check and not verify(fr, int(nn[fr[0]]), int(np.bincount(base[fr]).argmax())):
                    continue
                base[fr] = nn[fr[0]]
                changed += 1
    l2 = nn2.copy() if res.labels2 is None else res.labels2.copy()
    l2[l2 == base] = -1
    return base, l2, changed


def _diarize_classic(samples, rate, params=None, progress=None, stop=None, speech=None):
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
    if p.win_runs:
        # 쉼으로 나뉜 말 덩어리마다 따로 자른다(덩어리 경계 = 음성 프레임 번호가 win_gap_s 넘게 건너뛰는 곳)
        wins = _run_windows(sp_idx, win, shift, max(1, int(p.win_gap_s / HOP_S)))
        wins = [w for w in wins if w[1] - w[0] >= int(p.win_min_s / HOP_S)] or wins
    else:
        wins = _windows(np.ones(len(sp_idx), bool), win, shift)
        # 음성 구간 경계(긴 쉼)를 넘는 창은 쓰되, 0.5초 미만 창은 버린다
        wins = [w for w in wins if w[1] - w[0] >= 50] or wins
    spk = _spk_model() if p.use_spk_model else None
    if p.use_spk_model and p.spk_nn:
        from . import nnspk
        nn = nnspk.load(p.spk_nn)
        if nn is not None:
            spk = nn.bind(x, sp_idx, p.nn_scale, p.nn_offset)
            spk.ctx = (x, speech, p.nn_seg or str(NN_DIR / "seg.onnx"), p.spk_nn)  # 대화 구조로 중심 다시 잡기용(spk_cluster)
            spk.check = lambda: _check(stop)  # 지문을 재는 동안에도 [중지]를 듣는다
            spk.stop = stop
    if spk is not None and len(wins) >= 2:
        report(0.45, "화자 특징 추출")
        Y = spk.embed_windows(xs, wins)
        S = spk.back.score_matrix(Y)
        thr = spk.threshold if p.plda_threshold is None else p.plda_threshold
        minf = int(p.min_cluster_s / HOP_S)
        cm = None if p.n_speakers else _count_model()
        if p.n_speakers or (cm is None and not p.collect_count):
            wl, k, cinfo = spk_cluster(p, S, Y, wins, p.n_speakers, thr, minf, rng, spk, xs)
            out = _finish(p, x, duration, n, speech, sp_idx, xs, f0, wins, wl, k, cinfo, ubm, post, probs, report, stop)
            return _recheck(out, x, sp_idx, xs, wins, Y, spk, p)
        # 화자 수 자동: 2명·3명으로 각각 나눈 뒤 판정기로 1·2·3명 중 고른다
        heights = merge_heights(S)
        res = {}
        for kk, lo in ((2, 0.6), (3, 0.78)):
            # 2명·3명 후보를 차례로 다듬는다: 진행값이 0.6~0.78, 0.78~0.96으로 이어지고 '완료'는 마지막에 한 번만 알린다
            def sub(v, msg, lo=lo, kk=kk):
                report(lo + 0.18 * (min(max(v, 0.6), 1.0) - 0.6) / 0.4, f"경계 다듬기 ({kk}명 후보)")
            wl, k, cinfo = spk_cluster(p, S, Y, wins, kk, thr, minf, rng, spk, xs)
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
    pen = p.switch_penalty
    if p.switch_penalty_gap is not None and len(sp_idx) > 1:
        # 쉼 뒤(말 덩어리 첫 프레임)에서는 화자를 쉽게 바꾸고, 이어지는 말 중간에서는 그대로 어렵게
        pen = np.full(len(sp_idx), float(p.switch_penalty))
        pen[1:][np.diff(sp_idx) > max(1, int(p.gap_switch_s / HOP_S))] = p.switch_penalty_gap
        if p.switch_dip_db > 0:
            from scipy.ndimage import maximum_filter1d, minimum_filter1d
            es = uniform_filter1d(F.log_energy(x), 5)
            low = (es == minimum_filter1d(es, 31)) & (es < maximum_filter1d(es, 101) - p.switch_dip_db)
            dip = low[np.minimum(sp_idx, len(low) - 1)]
            pen[dip] = np.minimum(pen[dip], p.switch_penalty_gap if p.switch_penalty_dip is None else p.switch_penalty_dip)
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
            new = viterbi(ll, pen)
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
