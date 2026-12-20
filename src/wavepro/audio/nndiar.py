"""신경망 화자 분리: 구간 모델(10초 조각 안에서 누가 언제 말하는지) + 화자 지문 모델(조각 사이를 잇는다).

공개 사전학습 모델(ONNX)을 onnxruntime으로 돌린다. 흐름:
1. 16kHz로 올린 음성을 10초 조각으로 겹쳐 자르고, 구간 모델이 조각마다 최대 3명의 프레임별 발화 여부를 낸다.
2. 조각 안의 화자마다 그 사람이 혼자 말한 프레임으로 지문을 잰다.
3. 모든 (조각, 화자) 지문을 k명으로 묶는다. 한 조각 안의 서로 다른 화자는 서로 다른 사람으로 맞춘다
   (짧은 대답은 지문이 약해도 '같은 조각의 상대와 다른 사람'으로 정해진다).
4. 겹친 조각의 결과를 프레임마다 모아 주 화자와 동시 발화의 두 번째 화자를 정한다.
"""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import resample_poly

from . import nnspk
from .convert import STT_RATE

RATE = 16000
CHUNK = 160000  # 10초
POWERSET = ((), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2))


_threads = nnspk.threads


class SegModel:
    def __init__(self, path):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = _threads()
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.field = int(meta.get("receptive_field_size", 991))
        self.shift = int(meta.get("receptive_field_shift", 270))
        self.table = np.zeros((len(POWERSET), 3), bool)
        for i, c in enumerate(POWERSET):
            self.table[i, list(c)] = True

    def run(self, chunks, stop=None):
        """chunks (N, CHUNK) → (N, 프레임, 3) 화자별 발화 여부. 중지되면 None."""
        out = []
        for a in range(0, len(chunks), 8):
            if stop is not None and stop():
                return None
            y = self.sess.run(None, {self.inp: np.ascontiguousarray(chunks[a:a + 8, None, :], np.float32)})[0]
            out.append(self.table[y.argmax(-1)])
        return np.concatenate(out)


@lru_cache(maxsize=2)
def load_seg(path):
    p = Path(path)
    if not p.exists():
        return None
    try:
        return SegModel(p)
    except Exception:  # 실행기 없음·손상된 모델 파일: 쓰지 않는다(기존 방식으로 동작)
        return None


def available(seg_path, emb_path):
    return bool(seg_path and emb_path) and load_seg(seg_path) is not None and nnspk.load(emb_path) is not None


def _norm(e):
    return e / np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), 1e-10)


def cluster(E, wts, k, min_w):
    """지문 E(행마다 길이 1)를 k명으로: 충분히 긴 지문만 평균 연결로 묶어 중심을 잡고 코사인 k-평균으로 다듬는다. 반환 중심 (k, d)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    good = np.flatnonzero(wts >= min_w)
    if len(good) < max(k, 2):
        good = np.argsort(-wts)[:max(k, min(len(wts), 2 * k))]
    G = E[good]
    if len(G) <= k:
        return _norm(np.vstack([G, np.repeat(G[:1], k - len(G), 0)]))
    lab = fcluster(linkage(G, "average", metric="cosine"), k, "maxclust") - 1
    cen = _norm(np.array([G[lab == c].mean(0) if (lab == c).any() else G[c % len(G)] for c in range(k)]))
    w = wts[good]
    for _ in range(10):
        new = (G @ cen.T).argmax(1)
        if np.array_equal(new, lab):
            break
        lab = new
        cen = _norm(np.array([(G[lab == c] * w[lab == c][:, None]).sum(0) if (lab == c).any() else cen[c] for c in range(k)]))
    return cen


def _init_centers(E, wts, pure, k, min_w):
    pure = np.asarray(pure)
    cen = []
    for g in range(k):
        m = (pure == g) & (wts >= min_w)
        if not m.any():
            m = pure == g
        if not m.any():
            return None
        cen.append((E[m] * wts[m][:, None]).sum(0))
    return _norm(np.array(cen))


def _refine(E, wts, cen, iters, min_w):
    good = wts >= min_w
    if good.sum() < 2 * len(cen):
        return cen
    G, w = E[good], wts[good]
    lab = None
    for _ in range(iters):
        new = (G @ cen.T).argmax(1)
        if lab is not None and np.array_equal(new, lab):
            break
        lab = new
        if any(not (lab == c).any() for c in range(len(cen))):
            break
        cen = _norm(np.array([(G[lab == c] * w[lab == c][:, None]).sum(0) for c in range(len(cen))]))
    return cen


class _Stop(Exception):
    pass


def _raise_if(stop):
    def check():
        if stop is not None and stop():
            raise _Stop
    return check


def pair_centers(x, speech, seg_path, emb_path, step_s=2.0, min_s=0.5, min_pairs=3, stop=None):
    """두 화자의 지문 중심을 대화 구조로 잡는다 (2명 전용). 반환 (2, d) 또는 None.

    구간 모델이 한 10초 조각 안에서 따로 본 두 목소리는 서로 다른 사람이다. 그런 쌍의 지문 차이를 모으면
    '두 사람을 가르는 방향'이 나오고(차이 행렬의 첫 주성분), 쌍마다 그 방향의 위쪽·아래쪽 지문을 모아 중심으로 삼는다.
    말한 양이 크게 달라도(한쪽이 5% 미만) 치우치지 않는다 — 묶음 크기를 맞추려는 k-평균이 많이 말한 사람을
    반으로 쪼개는 경우(diarize.spk_cluster)에 쓴다."""
    seg, emb = load_seg(seg_path), nnspk.load(emb_path)
    if seg is None or emb is None:
        return None
    n = len(speech)
    x16 = resample_poly(np.asarray(x, np.float64), RATE // STT_RATE, 1).astype(np.float32)
    peak = float(np.abs(x16).max()) if len(x16) else 0.0
    xin = x16 / peak * 0.5 if peak > 0 else x16
    step = int(step_s * RATE)
    starts = list(range(0, max(len(x16) - CHUNK, 0) + 1, step))
    if not starts or starts[-1] + CHUNK < len(x16):
        starts.append(starts[-1] + step if starts else 0)
    chunks = np.zeros((len(starts), CHUNK), np.float32)
    for i, s in enumerate(starts):
        part = xin[s:s + CHUNK]
        chunks[i, :len(part)] = part
    act = seg.run(chunks, stop)
    if act is None:
        return None
    nfr = act.shape[1]
    fb = nnspk.fbank(x16, emb.wave_scale)
    T = min(n, len(fb))
    min_w = int(min_s * 100)
    feats, pairs, wts = [], [], []
    for ci, s in enumerate(starts):
        t0 = int(np.ceil(s / 160))
        t1 = max(min(T, (s + CHUNK) // 160), t0)
        tt = np.arange(t0, t1)
        f = np.clip(np.round(((tt * 160 + 200) - s - seg.field / 2) / seg.shift).astype(int), 0, nfr - 1)
        a = act[ci][f] & speech[t0:t1, None]
        solo = a.sum(1) == 1
        ids = []
        for sp in range(3):
            m = a[:, sp] & solo
            if m.sum() < min_w:
                continue
            ids.append(len(feats))
            feats.append(fb[t0:t1][m][:600])
            wts.append(int(m.sum()))
        pairs += [(ids[i], ids[j]) for i in range(len(ids)) for j in range(i + 1, len(ids))]
    if len(pairs) < min_pairs:
        return None
    bound = nnspk.Bound(emb, fb, 1.0, 0.0)
    bound.check = _raise_if(stop)
    try:
        E = _norm(bound._run(feats))
    except _Stop:
        return None
    w = np.array([min(wts[a], wts[b]) for a, b in pairs], float)
    D = np.array([E[a] - E[b] for a, b in pairs])
    v = np.linalg.eigh((D * w[:, None]).T @ D / w.sum())[1][:, -1]
    hi = np.zeros(E.shape[1])
    lo = np.zeros(E.shape[1])
    for (a, b), ww in zip(pairs, w):
        if E[a] @ v < E[b] @ v:
            a, b = b, a
        hi += ww * E[a]
        lo += ww * E[b]
    return _norm(np.array([hi, lo]))


def relabel(x, speech, k, seg_path, emb_path, step_s=2.0, min_clean_s=0.3, min_emb_s=0.2, good_s=1.5,
            constrain=True, overlap_thr=0.5, stop=None, report=None, init=None, refine=10, prior=0.0,
            prior_full_s=2.0):
    """x: 8kHz 음성, speech: 10ms 프레임별 음성 여부, k: 화자 수(>=2).
    반환 (프레임별 주 화자, 두 번째 화자, 정보). 음성 아닌 프레임은 -1."""
    seg, emb = load_seg(seg_path), nnspk.load(emb_path)
    n = len(speech)
    x16 = resample_poly(np.asarray(x, np.float64), RATE // STT_RATE, 1).astype(np.float32)
    peak = float(np.abs(x16).max()) if len(x16) else 0.0
    xin = x16 / peak * 0.5 if peak > 0 else x16  # 구간 모델은 음량에 민감하지 않게 크기를 맞춘다
    step = int(step_s * RATE)
    starts = list(range(0, max(len(x16) - CHUNK, 0) + 1, step))
    if not starts or starts[-1] + CHUNK < len(x16):
        starts.append(starts[-1] + step if starts else 0)
    chunks = np.zeros((len(starts), CHUNK), np.float32)
    for i, s in enumerate(starts):
        part = xin[s:s + CHUNK]
        chunks[i, :len(part)] = part
    act = seg.run(chunks, stop)  # (조각, 프레임, 3)
    if act is None or (stop is not None and stop()):
        return None
    nfr = act.shape[1]
    fb = nnspk.fbank(x16, emb.wave_scale)
    T = min(n, len(fb))
    # 10ms 프레임 t(중심 t*10ms+12.5ms) → 조각 안 구간 모델 프레임 번호
    per = []  # (t0, t1, 조각 프레임 번호 배열)
    for s in starts:
        t0 = int(np.ceil(s / 160))
        t1 = min(T, (s + CHUNK) // 160)
        tt = np.arange(t0, max(t1, t0))
        f = np.clip(np.round(((tt * 160 + 200) - s - seg.field / 2) / seg.shift).astype(int), 0, nfr - 1)
        per.append((t0, max(t1, t0), f))
    min_clean, min_emb = int(min_clean_s * 100), int(min_emb_s * 100)
    feats, owner, wts, pure = [], [], [], []
    frac = {}  # (조각, 화자) → 기존 방식 결과에서 그 사람 프레임이 화자별로 간 비율 × 길이 비중
    present = []  # 조각마다 말한 화자(조각 안 번호)
    for ci, (t0, t1, f) in enumerate(per):
        a = act[ci][f] & speech[t0:t1, None]  # (10ms 프레임, 3)
        solo = a.sum(1) == 1
        loc = []
        for s in range(3):
            if a[:, s].sum() < 5:
                continue
            loc.append(s)
            if init is not None and prior > 0:
                il = init[t0:t1][a[:, s]]
                il = il[il >= 0]
                if len(il):
                    frac[(ci, s)] = np.bincount(il, minlength=k)[:k] / len(il) * min(1.0, len(il) / (prior_full_s * 100))
            m = a[:, s] & solo
            if m.sum() < min_clean:
                m = a[:, s]
            if m.sum() < min_emb:
                continue
            feats.append(fb[t0:t1][m][:600])
            if init is not None:
                il = init[t0:t1][m]
                il = il[il >= 0]
                c = np.bincount(il, minlength=k) if len(il) else np.zeros(k)
                pure.append(int(c.argmax()) if len(il) and c.max() >= 0.9 * len(il) else -1)
            owner.append((ci, s))
            wts.append(int(m.sum()))
        present.append(loc)
    info = {"engine": "nn", "chunks": len(starts), "embeddings": len(feats)}
    if len(feats) < 2:
        return None
    bound = nnspk.Bound(emb, fb, 1.0, 0.0)
    bound.check = _raise_if(stop)
    try:
        E = _norm(bound._run(feats))
    except _Stop:
        return None
    wts = np.array(wts, float)
    cen = None
    if init is not None:
        # 기존 방식의 결과(긴 말은 잘 맞는다)로 화자 중심을 잡는다: 지문을 잰 프레임의 90% 이상이 한 화자인 지문만 쓴다
        cen = _init_centers(E, wts, pure, k, good_s * 100)
        if cen is not None and refine:
            cen = _refine(E, wts, cen, refine, good_s * 100)
    if cen is None:
        cen = cluster(E, wts, k, good_s * 100)
    sim = E @ cen.T
    if frac:  # 길게 말한 화자일수록 기존 방식의 판정을 따른다(짧은 말은 지문과 조각 안 구분을 따른다)
        for i, key in enumerate(owner):
            if key in frac:
                sim[i] += prior * frac[key]
    # 조각 안 화자 → 전체 화자. 한 조각의 서로 다른 화자는 서로 다른 사람으로(constrain)
    amap = {}
    by_chunk = {}
    for i, (ci, s) in enumerate(owner):
        by_chunk.setdefault(ci, []).append(i)
    for ci, loc in enumerate(present):
        ids = by_chunk.get(ci, [])
        if constrain and len(ids) >= 2:
            r, c = linear_sum_assignment(-sim[ids] * np.sqrt(wts[ids])[:, None])
            done = set()
            for a_, b_ in zip(r, c):
                amap[owner[ids[a_]]] = int(b_)
                done.add(a_)
            for j, i in enumerate(ids):
                if j not in done:
                    amap[owner[i]] = int(sim[i].argmax())
        else:
            for i in ids:
                amap[owner[i]] = int(sim[i].argmax())
        # 지문을 못 잰 짧은 화자: 같은 조각에서 쓰이지 않은 화자가 하나뿐이면 그 사람
        if constrain:
            used = {amap[(ci, s)] for s in loc if (ci, s) in amap}
            rest = [s for s in loc if (ci, s) not in amap]
            free = [g for g in range(k) if g not in used]
            if len(rest) == 1 and len(free) == 1 and used:
                amap[(ci, rest[0])] = free[0]
    # 겹친 조각 모으기(조각 가장자리는 덜 믿는다)
    A = np.zeros((n, k))
    W = np.zeros(n)
    for ci, (t0, t1, f) in enumerate(per):
        if t1 <= t0:
            continue
        w = 0.54 - 0.46 * np.cos(2 * np.pi * (f + 0.5) / nfr)
        a = act[ci][f]
        for s in present[ci]:
            g = amap.get((ci, s))
            if g is not None:
                A[t0:t1, g] += w * a[:, s]
        W[t0:t1] += w
    A /= np.maximum(W, 1e-10)[:, None]
    labels = np.full(n, -1, int)
    labels2 = np.full(n, -1, int)
    sp = np.flatnonzero(speech[:n])
    if not len(sp):
        return None
    has = A[sp].max(1) > 0.05
    if not has.any():
        return None
    lab = A[sp].argmax(1)
    known = np.flatnonzero(has)
    if not has.all():  # 구간 모델이 말로 보지 않은 음성 프레임은 가까운 프레임의 화자를 따른다
        pos = np.searchsorted(known, np.arange(len(sp))).clip(0, len(known) - 1)
        left = known[np.maximum(pos - 1, 0)]
        right = known[pos]
        near = np.where(np.abs(sp[left] - sp) <= np.abs(sp[right] - sp), left, right)
        lab = lab[near]
    labels[sp] = lab
    if k > 1:
        order = np.argsort(-A[sp], axis=1)
        second = A[sp, order[:, 1]]
        ov = has & (second > overlap_thr)
        labels2[sp[ov]] = order[ov, 1]
    info["unassigned"] = int((~has).sum())
    srt = np.sort(A, axis=1)
    info["conf"] = srt[:, -1] - (srt[:, -2] if k > 1 else 0.0)  # 프레임별 확신(1등 - 2등)
    return labels, labels2, info
