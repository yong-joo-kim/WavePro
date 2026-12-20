"""화자 분리 오류율(DER) 계산.

DER = (놓친 음성 + 잘못 잡은 음성 + 화자 혼동) / 정답 음성 시간.
- 정답 경계 앞뒤 `collar`초는 채점하지 않는다(국제 평가 관례 0.25초).
- 정답에서 두 화자 이상이 동시에 말한 구간은 기본으로 채점하지 않는다.
- 결과 화자와 정답 화자는 겹친 시간이 최대가 되도록 일대일 대응한다(헝가리안 방법).
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

HOP_S = 0.01


@dataclass
class DerResult:
    der: float
    miss: float
    false_alarm: float
    confusion: float
    scored: float  # 채점한 정답 음성 시간(초)
    mapping: dict  # 결과 화자 → 정답 화자

    def row(self):
        return (f"DER {self.der * 100:5.1f}% (놓침 {self.miss * 100:4.1f} / 오탐 {self.false_alarm * 100:4.1f} / "
                f"혼동 {self.confusion * 100:4.1f}), 채점 {self.scored:.1f}초")


def ref_matrix(ref_segs, n, hop=HOP_S):
    """ref_segs: {화자: [(시작, 끝), ...]} → (n, 화자 수) 불리언, 화자 이름 목록."""
    names = sorted(ref_segs)
    m = np.zeros((n, len(names)), bool)
    for j, name in enumerate(names):
        for s, e in ref_segs[name]:
            m[max(0, int(round(s / hop))):min(n, int(round(e / hop))), j] = True
    return m, names


def labels_from_segments(segs, n, hop=HOP_S):
    """[(시작, 끝, 화자), ...] → 프레임별 화자 번호(-1 = 음성 아님)와 화자 이름 목록."""
    names = sorted({s[2] for s in segs}, key=str)
    idx = {k: i for i, k in enumerate(names)}
    lab = np.full(n, -1, int)
    for s, e, k in segs:
        lab[max(0, int(round(s / hop))):min(n, int(round(e / hop)))] = idx[k]
    return lab, names


def score(ref, hyp_labels, collar=0.25, skip_overlap=True, hop=HOP_S):
    """ref: (n, R) 불리언 정답, hyp_labels: (n,) 화자 번호(-1 = 음성 아님)."""
    n = min(len(ref), len(hyp_labels))
    ref, hyp = ref[:n], np.asarray(hyp_labels[:n])
    nref = ref.sum(axis=1)
    keep = np.ones(n, bool)
    if collar > 0:
        c = int(round(collar / hop))
        for j in range(ref.shape[1]):
            d = np.flatnonzero(np.diff(ref[:, j].astype(np.int8)) != 0) + 1
            for b in d:
                keep[max(0, b - c):min(n, b + c)] = False
    if skip_overlap:
        keep &= nref <= 1
    ref, hyp, nref = ref[keep], hyp[keep], nref[keep]
    total = nref.sum()
    if total == 0:
        return DerResult(0.0, 0.0, 0.0, 0.0, 0.0, {})
    nh = int(hyp.max()) + 1 if len(hyp) and hyp.max() >= 0 else 0
    # 겹친 시간 표 (결과 화자 × 정답 화자)
    ov = np.zeros((max(nh, 1), ref.shape[1]))
    for k in range(nh):
        ov[k] = ref[hyp == k].sum(axis=0)
    rows, cols = linear_sum_assignment(-ov)
    mapping = {int(r): int(c) for r, c in zip(rows, cols) if r < nh}
    speech_h = hyp >= 0
    miss = np.maximum(nref - speech_h, 0).sum()
    fa = np.maximum(speech_h.astype(int) - nref, 0).sum()
    correct = 0
    for k, j in mapping.items():
        correct += (ref[:, j] & (hyp == k)).sum()
    conf = np.minimum(nref, speech_h.astype(int)).sum() - correct
    return DerResult((miss + fa + conf) / total, miss / total, fa / total, conf / total, total * hop, mapping)


def split_rate(ref, hyp_labels):
    """같은 사람이 둘로 갈라진 정도: 정답 화자마다, 혼자 말하는 음성 프레임 중
    가장 많이 받은 결과 화자 밖으로 간 비율. 반환 (전체 비율, [화자별 비율]).

    결과가 음성 아님(-1)으로 둔 프레임은 세지 않는다(놓침은 DER이 따로 잰다).
    두 사람이 한 결과 화자로 합쳐진 경우는 0으로 나오므로 DER 혼동과 함께 본다.
    """
    n = min(len(ref), len(hyp_labels))
    ref, hyp = ref[:n], np.asarray(hyp_labels[:n])
    solo = ref.sum(axis=1) == 1
    per, tot, bad = [], 0, 0
    for j in range(ref.shape[1]):
        h = hyp[solo & ref[:, j]]
        h = h[h >= 0]
        if not len(h):
            per.append(0.0)
            continue
        top = np.bincount(h).max()
        per.append(1.0 - top / len(h))
        tot += len(h)
        bad += len(h) - top
    return (bad / tot if tot else 0.0), per


SHORT_BINS = ((0.3, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 1e9))


def utterance_accuracy(utts, names, ref, hyp_labels, mapping, hop=HOP_S, min_frames=10):
    """발화 단위 정답률. utts: [(시작, 끝, 정답 화자 이름), ...], names: ref 열의 화자 이름,
    mapping: score()의 결과 화자 → 정답 열 번호.

    발화 안에서 그 화자 혼자 말하는 프레임만 보고, 결과가 음성으로 잡은 프레임의 과반이
    그 화자에 대응한 결과 화자이면 맞음. 반환 [(길이, 맞음 여부)] (판정할 프레임이 부족하면 뺀다).
    """
    n = min(len(ref), len(hyp_labels))
    ref, hyp = ref[:n], np.asarray(hyp_labels[:n])
    col = {k: i for i, k in enumerate(names)}
    inv = {}
    for k, j in mapping.items():
        inv[j] = k
    solo = ref.sum(axis=1) == 1
    out = []
    for s, e, who in utts:
        j = col.get(who)
        if j is None:
            continue
        a, b = max(0, int(round(s / hop))), min(n, int(round(e / hop)))
        sel = solo[a:b] & ref[a:b, j]
        h = hyp[a:b][sel]
        h = h[h >= 0]
        if len(h) < min_frames:
            continue
        good = (h == inv[j]).sum() if j in inv else 0
        out.append((float(e - s), bool(good * 2 > len(h))))
    return out


def bin_accuracy(rows, bins=SHORT_BINS):
    """utterance_accuracy 결과를 길이 구간별 (구간, 맞은 수, 전체 수)로 묶는다."""
    res = []
    for lo, hi in bins:
        sel = [ok for d, ok in rows if lo <= d < hi]
        res.append(((lo, hi), sum(sel), len(sel)))
    return res
