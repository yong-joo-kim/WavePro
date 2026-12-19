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
