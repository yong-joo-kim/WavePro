"""신경망 화자 분리(짧은 대답 다시 판정) 시험."""
import numpy as np
import pytest

from wavepro.audio import diarize as D
from wavepro.audio import features as F
from wavepro.audio import nnspk


def _res(labels):
    labels = np.asarray(labels)
    return D.Result([], 2, len(labels) / 100, labels >= 0, labels, {}, np.full(len(labels), -1, int))


def test_fbank_frames_match_8k_frames():
    x8 = np.random.default_rng(0).standard_normal(8000 * 3).astype(np.float32) * 0.1
    x16 = np.repeat(x8, 2)
    fb = nnspk.fbank(x16)
    assert fb.shape == (F.n_frames(len(x8)), 80)
    assert np.isfinite(fb).all()


def test_fuse_short_changes_only_short_confident_runs():
    base = np.zeros(600, int)  # 기존 방식: 모두 화자 0
    nn = base.copy()
    nn[100:160] = 1   # 0.6초 짧은 대답 → 바꾼다
    nn[300:500] = 1   # 2초 → 긴 말은 기존 방식을 따른다
    conf = np.ones(600)
    out, _, changed = D._fuse_short(_res(base), nn, np.full(600, -1, int), 1.0, conf=conf, min_conf=0.6)
    assert changed == 1
    assert (out[100:160] == 1).all() and (out[300:500] == 0).all()


def test_fuse_short_skips_low_confidence():
    base = np.zeros(300, int)
    nn = base.copy()
    nn[100:160] = 1
    conf = np.full(300, 0.3)
    out, _, changed = D._fuse_short(_res(base), nn, np.full(300, -1, int), 1.0, conf=conf, min_conf=0.6)
    assert changed == 0 and (out == 0).all()


def test_missing_model_falls_back_to_classic(synth_speech=None):
    rng = np.random.default_rng(1)
    x = rng.standard_normal(8000 * 4).astype(np.float32) * 0.05
    a = D.diarize(x, 8000, D.Params(engine="nn", nn_seg="없는파일.onnx", n_speakers=2))
    b = D.diarize(x, 8000, D.Params(engine="classic", n_speakers=2))
    assert a.n_speakers == b.n_speakers and np.array_equal(a.labels, b.labels)


def test_bundled_models_run():
    pytest.importorskip("onnxruntime")
    from wavepro.audio import nndiar
    seg, emb = D.NN_DIR / "seg.onnx", D.NN_DIR / "spk_nn.onnx"
    if not (seg.exists() and emb.exists()):
        pytest.skip("모델 파일 없음")
    rng = np.random.default_rng(2)
    t = np.arange(8000 * 12) / 8000
    x = (0.2 * np.sin(2 * np.pi * 150 * t) * (rng.random(len(t)) > 0.2)).astype(np.float32)
    speech = np.ones(F.n_frames(len(x)), bool)
    out = nndiar.relabel(x, speech, 2, str(seg), str(emb))
    if out is not None:  # 말소리가 아니라 구간 모델이 화자를 못 찾을 수 있다
        labels, labels2, info = out
        assert len(labels) == len(speech) and labels.max() < 2


# ================= 묶기 보정 (2026-12-20 원인 분석: 한쪽이 적게 말한 통화, 제3 화자) =================
def _blobs(sizes, order=None, seed=0, noise=0.05):
    """서로 직교하는 방향의 지문 묶음. order: 창이 놓이는 순서(묶음 번호 배열), 없으면 묶음별로 이어서."""
    rng = np.random.default_rng(seed)
    lab = np.concatenate([np.full(n, i) for i, n in enumerate(sizes)]) if order is None else np.asarray(order)
    base = np.eye(len(sizes), 16)
    y = base[lab] + noise * rng.standard_normal((len(lab), 16))
    return y / np.linalg.norm(y, axis=1, keepdims=True), lab


def _cluster(Y, k=2, ctx=("x", "speech", "seg", "emb"), **kw):
    from types import SimpleNamespace
    p = D.Params(n_speakers=k, **kw)
    spk = SimpleNamespace(ctx=ctx, Sb=None)
    return D.spk_cluster(p, Y @ Y.T, Y, [(i, i + 1) for i in range(len(Y))], k, 0.0, 200, np.random.default_rng(0), spk, None)


def test_split_speaker_is_repaired_with_pair_centers(monkeypatch):
    """k-평균이 한 사람을 반으로 쪼개면(두 중심이 0.8 넘게 닮음) 대화 구조로 잡은 중심으로 다시 나눈다."""
    from wavepro.audio import nndiar
    Y, true = _blobs([95, 5])
    half = np.arange(len(Y)) % 2  # 한 사람을 반으로 쪼갠 결과(적게 말한 사람도 양쪽에 섞임)
    monkeypatch.setattr(D, "_kmeans", lambda y, k, rng, **kw: half.copy())
    monkeypatch.setattr(nndiar, "pair_centers", lambda *a, **k: np.eye(2, 16))
    lab, kk, info = _cluster(Y)
    assert kk == 2 and info["method"] == "pair_centers" and info["split_sim"] > 0.8
    assert (lab == true).all() or (lab == 1 - true).all()
    lab, kk, info = _cluster(Y, nn_split_sim=0.0)  # 끄면 k-평균 결과 그대로
    assert info["method"] == "kmeans" and np.array_equal(lab, half)
    monkeypatch.setattr(nndiar, "pair_centers", lambda *a, **k: None)  # 쌍이 모자라 중심을 못 잡으면 k-평균 결과
    assert np.array_equal(_cluster(Y)[0], half)


def test_well_separated_kmeans_is_left_alone(monkeypatch):
    from wavepro.audio import nndiar
    called = []
    monkeypatch.setattr(nndiar, "pair_centers", lambda *a, **k: called.append(1))
    Y, true = _blobs([60, 40])
    lab, kk, info = _cluster(Y)
    assert kk == 2 and info["method"] == "kmeans" and not called
    assert (lab == true).all() or (lab == 1 - true).all()


def test_third_speaker_only_in_auto_and_only_in_time_blocks():
    """화자 수 자동(nn_auto)에서 세 묶음이 서로 닮지 않고, 한 쌍이 서로 맞닿지 않을 때만 3명으로 본다."""
    Y, true = _blobs([40, 30, 20])  # 세 사람이 시간대를 나눠 말한다(전화 돌려주기)
    lab, kk, info = _cluster(Y, nn_auto=True)
    assert kk == 3 and info["method"] == "third" and len(np.unique(lab)) == 3
    assert _cluster(Y)[1] == 2                             # 2명 지정이면 그대로 2명
    assert _cluster(Y, nn_auto=True, nn_third_sim=0.0)[1] == 2  # 끄면 2명
    order = np.arange(90) % 3                               # 세 묶음이 번갈아 나온다(겹친 말·잡음이 따로 묶인 경우)
    Y2, _ = _blobs([30, 30, 30], order=order)
    assert _cluster(Y2, nn_auto=True)[1] == 2
    Y3, _ = _blobs([40, 40, 5])                             # 셋째 묶음이 너무 짧다(8창 미만)
    assert _cluster(Y3, nn_auto=True)[1] == 2


def test_pair_centers_needs_pairs():
    from wavepro.audio import nndiar
    seg, emb = str(D.NN_DIR / "seg.onnx"), str(D.NN_DIR / "spk_nn.onnx")
    if not nndiar.available(seg, emb):
        pytest.skip("신경망 모델 없음")
    x = np.zeros(8000 * 12, np.float32)
    assert nndiar.pair_centers(x, np.zeros(1200, bool), seg, emb) is None  # 음성이 없으면 쌍도 없다
    assert nndiar.pair_centers(x, np.zeros(1200, bool), "없는파일.onnx", emb) is None


# ================= P4 경미 결함 조치 (검증보고서 14장 qm-1·qm-2) =================
def test_broken_model_file_is_treated_as_missing(tmp_path):
    from wavepro.audio import nndiar
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"not a model")
    assert nndiar.load_seg(str(bad)) is None and nnspk.load(str(bad)) is None
    assert not nndiar.available(str(bad), str(bad))


def test_nn_regroup_failure_keeps_classic_result(monkeypatch):
    """신경망 지문으로 다시 묶는 단계가 실패해도 기존 방식 결과를 돌려준다."""
    from wavepro.audio import nndiar
    labels = np.r_[np.zeros(300, int), np.ones(300, int)]
    base = D.Result([], 2, 6.0, labels >= 0, labels, {}, np.full(600, -1, int))
    calls = []

    def classic(samples, rate, p, progress, stop, speech):
        calls.append(p.spk_nn)
        if p.spk_nn:
            raise RuntimeError("지문 모델 실패")
        return base
    monkeypatch.setattr(nndiar, "available", lambda *a: True)
    monkeypatch.setattr(D, "_diarize_classic", classic)
    monkeypatch.setattr(D, "_nn_relabel", lambda nd, x, res, *a: res)
    out = D.diarize(np.zeros(48000, np.float32), 8000, D.Params(n_speakers=2))
    assert out is base and len(calls) == 2 and "지문 모델 실패" in out.info["nn_error"]


def test_nn_win_applies_only_to_regroup_stage(monkeypatch):
    """v0.3.1: 말 덩어리 안 창·재분할 생략은 신경망 지문으로 다시 묶는 단계에만 쓴다(화자 수 판정 단계는 그대로)."""
    from wavepro.audio import nndiar
    labels = np.r_[np.zeros(300, int), np.ones(300, int)]
    base = D.Result([], 2, 6.0, labels >= 0, labels, {}, np.full(600, -1, int))
    seen = []

    def classic(samples, rate, p, progress, stop, speech):
        seen.append((bool(p.spk_nn), p.win_runs, p.win_s, p.shift_s, p.reseg_iters))
        return base
    monkeypatch.setattr(nndiar, "available", lambda *a: True)
    monkeypatch.setattr(D, "_diarize_classic", classic)
    monkeypatch.setattr(D, "_nn_relabel", lambda nd, x, res, *a: res)
    assert D.Params().nn_win is True
    D.diarize(np.zeros(48000, np.float32), 8000, D.Params())
    assert seen == [(False, False, 1.5, 0.75, 3), (True, True, 1.2, 0.6, 0)]
    seen.clear()
    D.diarize(np.zeros(48000, np.float32), 8000, D.Params(nn_win=False))
    assert seen == [(False, False, 1.5, 0.75, 3), (True, False, 1.5, 0.75, 3)]


def test_fuse_short_low_confidence_needs_voiceprint_agreement():
    """v0.3.2: 확신이 낮은 짧은 조각은 목소리 지문이 같은 화자를 가리킬 때만 바꾼다. 확신이 높으면 지문을 묻지 않는다."""
    base = np.zeros(600, int)
    nn = base.copy()
    nn[200:260] = 1
    conf = np.full(600, 0.3)
    asked = []

    def agree(fr, target, cur):
        asked.append((int(fr[0]), int(fr[-1]), target, cur))
        return True
    out, _, n = D._fuse_short(_res(base), nn, np.full(600, -1, int), 1.0, conf=conf, min_conf=0.6, verify=agree)
    assert n == 1 and (out[200:260] == 1).all() and asked == [(200, 259, 1, 0)]
    out, _, n = D._fuse_short(_res(base), nn, np.full(600, -1, int), 1.0, conf=conf, min_conf=0.6, verify=lambda *a: False)
    assert n == 0 and (out == 0).all()
    out, _, n = D._fuse_short(_res(base), nn, np.full(600, -1, int), 1.0, conf=conf, min_conf=0.6, verify=agree, lo_conf=0.5)
    assert n == 0                                                     # 아주 낮은 확신은 보지 않는다
    asked.clear()
    out, _, n = D._fuse_short(_res(base), nn, np.full(600, -1, int), 1.0, conf=np.full(600, 0.9), min_conf=0.6, verify=agree)
    assert n == 1 and asked == []
    assert D.Params().nn_short_verify is True


def test_short_verifier_without_long_runs_changes_nothing(monkeypatch):
    """한 화자가 1.5초 이상 이어 말한 곳이 없으면 지문 중심을 못 잡는다: 확인 함수를 만들지 않는다(빈 평균으로 계산하지 않음)."""
    class Bound:
        check = None

        def embed_windows(self, feat, wins):
            assert wins, "빈 창 목록으로 지문을 재면 안 된다"
            return np.tile(np.eye(4)[0], (len(wins), 1))

    class Model:
        def bind(self, x, sp_idx):
            return Bound()
    monkeypatch.setattr(nnspk, "load", lambda path: Model())
    labels = np.r_[np.zeros(400, int), np.ones(60, int), np.zeros(200, int)]   # 화자 1은 0.6초뿐
    assert D._short_verifier(np.zeros(8000, np.float32), _res(labels), "x.onnx", 0.0) is None


def test_embedding_batches_listen_to_stop():
    class M:
        dim = 4

        def run(self, feats):
            return np.zeros((len(feats), 4))
    b = nnspk.Bound(M(), np.zeros((100, 80), np.float32), 1.0, 0.0)

    def check():
        raise D.DiarizeStopped()
    b.check = check
    with pytest.raises(D.DiarizeStopped):
        b.embed_windows(None, [(0, 50), (50, 100)])


class _ScanBound:
    """시험용 지문 모델: 창 안에서 화자 1이 말한 비율만큼 화자 1 쪽으로 기운 지문을 낸다."""
    check = None

    def __init__(self, truth):
        self.truth, self.calls = np.asarray(truth, float), 0

    def embed_windows(self, feat, wins):
        self.calls += len(wins)
        f = np.array([self.truth[s:e].mean() for s, e in wins])
        v = np.stack([1 - f, f], 1)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def _scan_ctx(truth, speakers=(0, 1)):
    n = len(truth)
    b = _ScanBound(truth)
    return b, (b, {c: np.eye(2)[c] for c in speakers}, np.arange(n), np.arange(n))


def test_scan_voice_finds_short_answer_inside_long_run():
    """상대 말 한가운데의 0.6초 대답: 구간 모델이 못 봐도 창 지문이 다른 화자를 가리키면 그 부분만 바꾼다."""
    truth = np.zeros(2000, int)
    truth[1000:1060] = 1
    b, ctx = _scan_ctx(truth)
    out, changed = D._scan_voice(np.zeros(2000, int), ctx, 2, 0.5, 0.1, 0.05, 1.0)
    assert (out[1015:1045] == 1).all()
    assert (out[:950] == 0).all() and (out[1110:] == 0).all()
    assert 30 <= changed <= 80


def test_scan_voice_ignores_too_short_blip():
    """0.2초짜리는 0.5초 창의 과반이 못 된다: 바꾸지 않는다."""
    truth = np.zeros(2000, int)
    truth[1000:1020] = 1
    b, ctx = _scan_ctx(truth)
    out, changed = D._scan_voice(np.zeros(2000, int), ctx, 2, 0.5, 0.1, 0.05, 1.0)
    assert changed == 0 and (out == 0).all()


def test_scan_voice_needs_every_speaker_center():
    truth = np.zeros(2000, int)
    truth[1000:1060] = 1
    b, ctx = _scan_ctx(truth, speakers=(0,))
    labels = np.zeros(2000, int)
    out, changed = D._scan_voice(labels, ctx, 2, 0.5, 0.1, 0.05, 1.0)
    assert changed == 0 and out is labels and b.calls == 0


def test_scan_voice_staged_matches_full_with_fewer_windows():
    """성기게 훑고 어긋난 곳만 촘촘히 재도 결과는 같고, 잰 창 수는 준다."""
    truth = np.zeros(6000, int)
    truth[1000:1060] = 1
    truth[3000:3400] = 1
    labels = np.zeros(6000, int)
    labels[3000:3400] = 1
    labels[5000:5100] = -1  # 화자를 정하지 않은 프레임은 그대로 둔다
    b1, c1 = _scan_ctx(truth)
    full, _ = D._scan_voice(labels, c1, 2, 0.5, 0.1, 0.05, 1.0)
    b2, c2 = _scan_ctx(truth)
    staged, _ = D._scan_voice(labels, c2, 2, 0.5, 0.1, 0.05, 1.0, (0.15, 0.05))
    assert np.array_equal(full, staged)
    assert (staged[5000:5100] == -1).all() and (staged[1015:1045] == 1).all()
    assert b2.calls < 0.6 * b1.calls


def test_scan_voice_short_audio_is_left_alone():
    b, ctx = _scan_ctx(np.zeros(30, int))
    out, changed = D._scan_voice(np.zeros(30, int), ctx, 2, 0.5, 0.1, 0.05, 1.0, (0.15, 0.05))
    assert changed == 0 and b.calls == 0


def test_add_overlap_marks_the_other_speaker_of_the_pair():
    """구간 모델이 동시 발화로 본 곳: 두 화자 중 최종 주 화자가 아닌 쪽이 두 번째 화자가 된다. 짧은 표시는 버린다."""
    n = 400
    labels = np.zeros(n, int)
    labels[300:330] = 1                      # 지문 훑기로 주 화자가 B로 바뀐 짧은 대답
    labels[380:] = -1
    nn1 = np.zeros(n, int)
    nn2 = np.full(n, -1, int)
    nn2[100:150] = 1                         # A가 말하는 도중 B가 0.5초 겹침
    nn2[200:210] = 1                         # 0.1초: 버린다
    nn2[300:330] = 1                         # 주 화자가 B가 된 곳: 겹친 A가 두 번째 화자
    nn2[385:400] = 1                         # 음성이 아닌 곳
    old = np.full(n, -1, int)
    old[50:60] = 1                           # 이미 있던 표시는 그대로
    out = D._add_overlap(labels, old, nn1, nn2, 20)
    assert (out[100:150] == 1).all() and (out[200:210] == -1).all()
    assert (out[300:330] == 0).all() and (out[385:] == -1).all() and (out[50:60] == 1).all()
    assert (out[:50] == -1).all() and (out[150:200] == -1).all()


def test_overlap_is_off_by_default():
    assert D.Params().nn_overlap is False

