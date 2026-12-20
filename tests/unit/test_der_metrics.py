"""화자 분리 품질 지표: 갈라짐률·발화 단위 정답률."""
import numpy as np

from wavepro.audio import der


def _ref(n, segs):
    return der.ref_matrix(segs, n)


def test_split_rate_zero_when_each_speaker_one_cluster():
    ref, _ = _ref(400, {"a": [(0.0, 2.0)], "b": [(2.0, 4.0)]})
    hyp = np.r_[np.zeros(200, int), np.ones(200, int)]
    total, per = der.split_rate(ref, hyp)
    assert total == 0.0 and per == [0.0, 0.0]


def test_split_rate_counts_frames_outside_main_cluster():
    ref, _ = _ref(400, {"a": [(0.0, 4.0)]})
    hyp = np.r_[np.zeros(300, int), np.full(100, 2)]  # 한 사람이 화자 0과 2로 갈라짐
    total, per = der.split_rate(ref, hyp)
    assert abs(total - 0.25) < 1e-9 and abs(per[0] - 0.25) < 1e-9


def test_split_rate_ignores_non_speech_and_overlap():
    ref, _ = _ref(400, {"a": [(0.0, 4.0)], "b": [(3.0, 4.0)]})
    hyp = np.r_[np.zeros(200, int), np.full(100, -1), np.full(100, 1)]  # 겹침 구간(3~4초)은 세지 않음
    total, _ = der.split_rate(ref, hyp)
    assert total == 0.0


def test_utterance_accuracy_short_answer_wrong_speaker():
    segs = {"a": [(0.0, 3.0), (3.6, 6.0)], "b": [(3.0, 3.6)]}
    ref, names = _ref(600, segs)
    hyp = np.zeros(600, int)  # 짧은 대답(b)까지 모두 화자 0으로
    hyp[:5] = 1  # 화자 1이 존재하도록(대응표에서 b ↔ 1)
    r = der.score(ref, hyp, collar=0.0)
    rows = der.utterance_accuracy([(0.0, 3.0, "a"), (3.0, 3.6, "b"), (3.6, 6.0, "a")], names, ref, hyp, r.mapping)
    assert [ok for _, ok in rows] == [True, False, True]
    bins = der.bin_accuracy(rows)
    assert bins[0] == ((0.3, 1.0), 0, 1)  # 0.6초 대답 1건 중 0건 맞음
    assert bins[1][2] == 0 and bins[2] == ((2.0, 4.0), 2, 2)


def test_utterance_accuracy_unmapped_cluster_is_wrong_and_too_short_skipped():
    segs = {"a": [(0.0, 2.0)], "b": [(2.0, 4.0)]}
    ref, names = _ref(400, segs)
    hyp = np.r_[np.zeros(200, int), np.full(200, 1)]
    mapping = {0: 0}  # 결과 화자 1은 대응 없음 → b 발화는 틀림
    rows = der.utterance_accuracy([(0.0, 2.0, "a"), (2.0, 4.0, "b"), (4.0, 4.05, "a")], names, ref, hyp, mapping)
    assert [ok for _, ok in rows] == [True, False]
