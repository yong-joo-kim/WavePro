"""화자 음색 지문 모델(i-vector + LDA + PLDA) 학습. numpy만 쓴다.

1) feat : 학습 화자 대화로 모노 대화를 합성해 프레임 특징·프레임 화자 라벨을 data/ktel/feat/에 저장
2) train: UBM → 전체 변이 행렬 T(EM) → 1.5초 창 i-vector → LDA → PLDA → src/wavepro/models/spk.npz

사용:
  .venv/Scripts/python tools/train_spk.py feat --n 600
  .venv/Scripts/python tools/train_spk.py train
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from scipy.linalg import eigh  # noqa: E402

import ktel  # noqa: E402
from wavepro.audio import der, diarize as D, features as F, ivector as IV  # noqa: E402

FEAT_DIR = Path("data/ktel/feat")
WIN, SHIFT = 150, 75  # 실행과 같은 1.5초 창, 0.75초 이동


def cmd_feat(a):
    ds = ktel.load_index(a.root)
    train, _, _ = ktel.split_speakers(ds)
    rng = np.random.default_rng(a.seed)
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    order = rng.permutation(len(train))[:a.n]
    t0 = time.perf_counter()
    for i, k in enumerate(order):
        out = FEAT_DIR / f"{train[k].name}.npz"
        if out.exists():
            continue
        mix, ref, meta = ktel.build_dialog(train[k], rng, max_seconds=a.max_seconds)
        R, names = der.ref_matrix(ref, F.n_frames(len(mix)))
        speech = R.any(1)
        feat = F.speaker_features(mix, mask=speech)
        n = min(len(feat), len(R))
        lab = np.where(R[:n].sum(1) == 1, R[:n].argmax(1), np.where(R[:n].sum(1) > 1, -2, -1)).astype(np.int8)
        np.savez(out, feat=feat[:n].astype(np.float16), lab=lab, speakers=np.array(names))
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(order)}  {time.perf_counter() - t0:.0f}초", flush=True)


def load_feats(limit=None):
    files = sorted(FEAT_DIR.glob("*.npz"))[:limit]
    out = []
    for f in files:
        z = np.load(f)
        out.append((z["feat"].astype(np.float64), z["lab"].astype(int), list(z["speakers"])))
    return out


def single_runs(lab):
    """같은 화자가 혼자 말하는 연속 구간 [(시작, 끝, 화자)]."""
    d = np.flatnonzero(np.diff(lab) != 0) + 1
    b = np.concatenate([[0], d, [len(lab)]])
    return [(s, e, lab[s]) for s, e in zip(b[:-1], b[1:]) if lab[s] >= 0]


def segments(lab, win, shift, min_len):
    out = []
    for s, e, c in single_runs(lab):
        if e - s < min_len:
            continue
        if e - s <= win:
            out.append((s, e, c))
            continue
        for t in range(s, e - win + 1, shift):
            out.append((t, t + win, c))
    return out


def collect_stats(ext, data, win, shift, min_len, max_per_dialog=None, rng=None):
    """(N, F, 화자 전역 ID) 모음."""
    Ns, Fs, ys = [], [], []
    for feat, lab, names in data:
        segs = segments(lab, win, shift, min_len)
        if max_per_dialog and len(segs) > max_per_dialog:
            segs = [segs[i] for i in sorted(rng.choice(len(segs), max_per_dialog, replace=False))]
        if not segs:
            continue
        post = ext.ubm_posteriors(feat)
        for s, e, c in segs:
            n = post[s:e].sum(0)
            Ns.append(n)
            Fs.append((post[s:e].T @ feat[s:e] - n[:, None] * ext.mu).astype(np.float32))
            ys.append(names[c])
    return np.array(Ns), np.array(Fs), np.array(ys)


def train_T(ext, N, Fc, r, iters, rng, log):
    c, d = ext.mu.shape
    T = rng.standard_normal((c, d, r)) * 0.1  # 백색화 공간
    Fw = Fc / np.sqrt(ext.var)[None]
    for it in range(iters):
        ext.T = T
        ext.TT = np.matmul(T.transpose(0, 2, 1), T).reshape(c, r * r)
        A = np.zeros((c, r, r))
        Cacc = np.zeros((c, d, r))
        for s in range(0, len(N), 2000):
            n, fw = N[s:s + 2000], Fw[s:s + 2000]
            L = (n @ ext.TT).reshape(len(n), r, r) + np.eye(r)[None]
            Li = np.linalg.inv(L)
            b = fw.reshape(len(n), c * d) @ T.reshape(c * d, r)
            w = (Li @ b[:, :, None])[:, :, 0]
            Eww = Li + w[:, :, None] * w[:, None, :]
            A += (n.T @ Eww.reshape(len(n), r * r)).reshape(c, r, r)
            Cacc += (fw.reshape(len(n), c * d).T @ w).reshape(c, d, r)
        T = np.matmul(Cacc, np.linalg.inv(A))
        log(f"  T 반복 {it + 1}/{iters}")
    ext.T = T
    ext.TT = np.matmul(T.transpose(0, 2, 1), T).reshape(c, r * r)
    return T


def lda(X, y, dim):
    mu = X.mean(0)
    Xc = X - mu
    Sw = np.zeros((X.shape[1],) * 2)
    Sb = np.zeros_like(Sw)
    for c in np.unique(y):
        xc = Xc[y == c]
        m = xc.mean(0)
        Sw += (xc - m).T @ (xc - m)
        Sb += len(xc) * np.outer(m, m)
    Sw /= len(X)
    Sb /= len(X)
    vals, vecs = eigh(Sb, Sw + 1e-6 * np.trace(Sw) / len(Sw) * np.eye(len(Sw)))
    return mu, vecs[:, ::-1][:, :dim]


def plda_cov(Y, y):
    mu = Y.mean(0)
    Yc = Y - mu
    Sw = np.zeros((Y.shape[1],) * 2)
    means = []
    for c in np.unique(y):
        yc = Yc[y == c]
        m = yc.mean(0)
        Sw += (yc - m).T @ (yc - m)
        means.append(m)
    Sw /= len(Y)
    M = np.array(means)
    Sb = M.T @ M / len(M)
    return mu, Sb, Sw


def cmd_train(a):
    def log(*a, **k):
        print(*a, **k, flush=True)
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    data = load_feats(a.limit)
    log(f"특징 대화 {len(data)}건 읽음 ({time.perf_counter() - t0:.0f}초)")
    # 1) UBM
    frames = np.vstack([f[(l >= 0)][rng.random((l >= 0).sum()) < a.ubm_frac] for f, l, _ in data])
    log(f"UBM 학습: 프레임 {len(frames)}개, 성분 {a.C}")
    ubm = D.train_gmm(frames, a.C, iters=15, rng=rng)
    ext = IV.IvectorExtractor(ubm.w, ubm.mu, ubm.var, np.zeros((a.C, frames.shape[1], a.R)))
    del frames
    # 2) T: 혼자 말한 구간 4초 조각
    N, Fc, y = collect_stats(ext, data, 400, 400, 100, max_per_dialog=a.t_per_dialog, rng=rng)
    log(f"T 학습: 조각 {len(N)}개, 화자 {len(set(y))}명, 차원 {a.R} ({time.perf_counter() - t0:.0f}초)")
    train_T(ext, N, Fc, a.R, a.t_iters, rng, log)
    del N, Fc
    # 3) 1.5초 창 i-vector → LDA → PLDA
    N, Fc, y = collect_stats(ext, data, WIN, SHIFT, 50, max_per_dialog=a.w_per_dialog, rng=rng)
    iv = np.vstack([ext.extract(N[s:s + 4000], Fc[s:s + 4000].astype(np.float64)) for s in range(0, len(N), 4000)])
    del N, Fc
    log(f"창 i-vector {len(iv)}개, 화자 {len(set(y))}명 ({time.perf_counter() - t0:.0f}초)")
    iv_mean, W = lda(iv, y, a.lda)
    Y = (iv - iv_mean) @ W
    Y /= np.linalg.norm(Y, axis=1, keepdims=True)
    Y *= np.sqrt(Y.shape[1])
    pm, Sb, Sw = plda_cov(Y, y)
    Q, P, const = IV.plda_params(Sb, Sw)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, w=ubm.w.astype(np.float32), mu=ubm.mu.astype(np.float32), var=ubm.var.astype(np.float32),
                        T=ext.T.astype(np.float32), iv_mean=iv_mean.astype(np.float32), lda=W.astype(np.float32),
                        plda_mean=pm.astype(np.float32), Q=Q.astype(np.float32), P=P.astype(np.float32),
                        const=np.float32(const), threshold=np.float32(0.0))
    # 같은/다른 화자 구분 확인 (학습 창 일부)
    model = IV.SpeakerModel.load(out)
    sel = rng.choice(len(iv), min(3000, len(iv)), replace=False)
    S = model.back.score_matrix(model.back.project(iv[sel]))
    iu = np.triu_indices(len(sel), 1)
    same = (y[sel][:, None] == y[sel][None, :])[iu]
    sc = S[iu]
    ths = np.quantile(sc, np.linspace(0, 1, 401))
    eer = min(max((sc[~same] >= t).mean(), (sc[same] < t).mean()) for t in ths)
    log(f"저장 {out} ({out.stat().st_size / 1e6:.1f} MB), 학습 창 EER {eer * 100:.1f}%, 전체 {time.perf_counter() - t0:.0f}초")


REAL_DIR = Path("data/real/feat")


def cmd_realfeat(a):
    """실제 통화 rx/tx 쌍: rx+tx 모노의 화자 특징과 프레임별 화자(채널 음성 구간)를 저장한다."""
    from wavepro.audio import merge, vad, wavio
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    pairs = [e for d in a.dirs for e in merge.find_pairs(Path(a.root) / d) if e.complete]
    for i, e in enumerate(pairs):
        out = REAL_DIR / f"{e.key}.npz"
        if out.exists():
            continue
        rx = F.prepare(wavio.read(e.rx).mono(), wavio.read_info(e.rx).rate)
        tx = F.prepare(wavio.read(e.tx).mono(), wavio.read_info(e.tx).rate)
        n = min(len(rx), len(tx))
        rx, tx = rx[:n], tx[:n]
        sr, st = vad.detect(rx), vad.detect(tx)
        m = min(len(sr), len(st))
        sr, st = sr[:m], st[:m]
        feat = F.speaker_features(rx + tx, mask=sr | st)
        k = min(len(feat), m)
        lab = np.full(k, -1, np.int8)
        lab[sr[:k] & ~st[:k]] = 0
        lab[st[:k] & ~sr[:k]] = 1
        lab[sr[:k] & st[:k]] = -2
        np.savez(out, feat=feat[:k].astype(np.float16), lab=lab, speakers=np.array([f"{e.key}_rx", f"{e.key}_tx"]))
        print(f"  {i + 1}/{len(pairs)} {e.key}", flush=True)


def cmd_backend(a):
    """UBM·T는 a.base 모델 그대로 두고, 상담 자료 + 실제 통화 창 지문으로 LDA·PLDA를 다시 학습한다."""
    def log(*x):
        print(*x, flush=True)
    rng = np.random.default_rng(1)
    t0 = time.perf_counter()
    with np.load(a.base) as z:
        base = {k: z[k] for k in z.files}
    ext = IV.IvectorExtractor(base["w"].astype(np.float64), base["mu"].astype(np.float64), base["var"].astype(np.float64),
                              base["T"].astype(np.float64))
    sets = []
    if a.ktel > 0:
        sets.append(("상담", load_feats(a.ktel_limit), a.ktel))
    real = []
    for f in sorted(REAL_DIR.glob("*.npz")):
        z = np.load(f)
        real.append((z["feat"].astype(np.float64), z["lab"].astype(int), list(z["speakers"])))
    sets.append(("실제", real, a.real))
    ivs, ys = [], []
    for name, data, per in sets:
        N, Fc, y = collect_stats(ext, data, WIN, SHIFT, 50, max_per_dialog=per, rng=rng)
        iv = np.vstack([ext.extract(N[s:s + 4000], Fc[s:s + 4000].astype(np.float64)) for s in range(0, len(N), 4000)])
        log(f"{name}: 창 {len(iv)}개, 화자 {len(set(y))}명 ({time.perf_counter() - t0:.0f}초)")
        ivs.append(iv)
        ys.append(y)
    iv, y = np.vstack(ivs), np.concatenate(ys)
    iv_mean, W = lda(iv, y, a.lda)
    Y = (iv - iv_mean) @ W
    Y /= np.linalg.norm(Y, axis=1, keepdims=True)
    Y *= np.sqrt(Y.shape[1])
    pm, Sb, Sw = plda_cov(Y, y)
    Q, P, const = IV.plda_params(Sb, Sw)
    base.update(iv_mean=iv_mean.astype(np.float32), lda=W.astype(np.float32), plda_mean=pm.astype(np.float32),
                Q=Q.astype(np.float32), P=P.astype(np.float32), const=np.float32(const), threshold=np.float32(0.0))
    np.savez_compressed(a.out, **base)
    log(f"저장 {a.out} ({time.perf_counter() - t0:.0f}초)")


def cmd_plda_cov(a):
    """설치된 모델의 지문 공간(LDA·길이 정규화 뒤)에서 화자 사이·화자 안 공분산(Sb, Sw)을 재서 모델에 덧붙인다.
    기존 값(Q·P 등)은 바꾸지 않는다. 화자 분리의 VB-HMM 재분할(diarize.vbx)이 쓴다."""
    rng = np.random.default_rng(2)
    t0 = time.perf_counter()
    model = IV.SpeakerModel.load(a.model)
    data = load_feats(a.limit)
    for f in sorted(REAL_DIR.glob("*.npz")):
        z = np.load(f)
        data.append((z["feat"].astype(np.float64), z["lab"].astype(int), list(z["speakers"])))
    N, Fc, y = collect_stats(model.ext, data, WIN, SHIFT, 50, max_per_dialog=a.per_dialog, rng=rng)
    iv = np.vstack([model.ext.extract(N[s:s + 4000], Fc[s:s + 4000].astype(np.float64)) for s in range(0, len(N), 4000)])
    Y = model.back.project(iv)
    _, Sb, Sw = plda_cov(Y, y)
    with np.load(a.model) as z:
        base = {k: z[k] for k in z.files}
    base.update(Sb=Sb.astype(np.float32), Sw=Sw.astype(np.float32))
    np.savez_compressed(a.out or a.model, **base)
    ev = np.linalg.eigvalsh(np.linalg.solve(Sw, Sb))
    print(f"창 {len(Y)}개, 화자 {len(set(y))}명, 사이/안 분산비 최대 {ev.max():.2f} 중앙 {np.median(ev):.3f} "
          f"→ {a.out or a.model} ({time.perf_counter() - t0:.0f}초)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("feat")
    f.add_argument("--root", default=None)
    f.add_argument("--n", type=int, default=600)
    f.add_argument("--seed", type=int, default=21)
    f.add_argument("--max-seconds", type=float, default=None)
    t = sub.add_parser("train")
    t.add_argument("--limit", type=int, default=None)
    t.add_argument("--C", type=int, default=64)
    t.add_argument("--R", type=int, default=100)
    t.add_argument("--lda", type=int, default=50)
    t.add_argument("--ubm-frac", type=float, default=0.05)
    t.add_argument("--t-iters", type=int, default=6)
    t.add_argument("--t-per-dialog", type=int, default=40)
    t.add_argument("--w-per-dialog", type=int, default=80)
    t.add_argument("--out", default=str(IV.MODEL_PATH))
    r = sub.add_parser("realfeat")
    r.add_argument("root")
    r.add_argument("--dirs", nargs="+", required=True)
    b = sub.add_parser("backend")
    b.add_argument("--base", default="data/ktel/spk_full.npz")
    b.add_argument("--ktel", type=int, default=80, help="상담 대화마다 창 수 (0 = 상담 자료 안 씀)")
    b.add_argument("--ktel-limit", type=int, default=None)
    b.add_argument("--real", type=int, default=400, help="실제 통화마다 창 수")
    b.add_argument("--lda", type=int, default=50)
    b.add_argument("--out", required=True)
    c = sub.add_parser("plda-cov")
    c.add_argument("--model", default=str(IV.MODEL_PATH))
    c.add_argument("--limit", type=int, default=None)
    c.add_argument("--per-dialog", type=int, default=80)
    c.add_argument("--out", default=None, help="저장 경로(기본: --model에 덮어씀)")
    a = ap.parse_args()
    {"feat": cmd_feat, "train": cmd_train, "realfeat": cmd_realfeat, "backend": cmd_backend,
     "plda-cov": cmd_plda_cov}[a.cmd](a)


if __name__ == "__main__":
    main()
