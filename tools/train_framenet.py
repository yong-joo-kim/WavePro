"""프레임 판정 신경망(무음 / 한 사람 / 동시 발화) 학습. numpy만 쓴다.

사용:
  .venv/Scripts/python tools/train_framenet.py --train data/synth/trainA --test data/synth/testB --out 경로.npz
학습 자료는 tools/diar_synth.py로 만든다. --real 폴더의 rx/tx 쌍은 더해서 모노로 만들어 추가 시험한다.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from wavepro.audio import der, features as F, framenet as FN, merge, wavio  # noqa: E402


def load_dir(folder, limit=None):
    """(기본 특징 목록, 프레임 라벨 목록). 라벨 = 동시에 말하는 화자 수(최대 2)."""
    feats, labels = [], []
    files = sorted(Path(folder).glob("*.wav"))[:limit]
    for w in files:
        x = wavio.read(w).mono()
        base = FN.frame_features(x)
        meta = json.loads(w.with_suffix(".json").read_text(encoding="utf-8"))
        ref, _ = der.ref_matrix(meta["ref"], len(base))
        feats.append(base)
        labels.append(np.minimum(ref.sum(1), 2))
    return feats, labels


def load_real(folder):
    from diar_eval import reference
    feats, labels = [], []
    for e in merge.find_pairs(Path(folder)):
        if not e.complete:
            continue
        rx = F.prepare(wavio.read(e.rx).mono(), wavio.read_info(e.rx).rate)
        tx = F.prepare(wavio.read(e.tx).mono(), wavio.read_info(e.tx).rate)
        n = min(len(rx), len(tx))
        base = FN.frame_features(rx[:n] + tx[:n])
        ref, _ = der.ref_matrix(reference(rx[:n], tx[:n]), len(base))
        feats.append(base)
        labels.append(np.minimum(ref.sum(1), 2))
    return feats, labels


def init(dims, rng):
    p = {}
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        p[f"W{i}"] = (rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32)
        p[f"b{i}"] = np.zeros(b, np.float32)
    return p


def forward(p, x, n_layers):
    hs = [x]
    h = x
    for i in range(n_layers):
        h = h @ p[f"W{i}"] + p[f"b{i}"]
        if i < n_layers - 1:
            h = np.maximum(h, 0.0)
        hs.append(h)
    return hs


def train(x, y, dims, epochs=12, batch=512, lr=1e-3, wd=1e-5, class_w=None, seed=0, log=print):
    rng = np.random.default_rng(seed)
    p = init(dims, rng)
    nl = len(dims) - 1
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    t = 0
    cw = np.ones(dims[-1], np.float32) if class_w is None else np.asarray(class_w, np.float32)
    for ep in range(epochs):
        order = rng.permutation(len(x))
        tot = 0.0
        a = lr * (0.5 * (1 + np.cos(np.pi * ep / epochs)))  # 코사인 감쇠
        for s in range(0, len(x), batch):
            idx = order[s:s + batch]
            xb, yb = x[idx], y[idx]
            hs = forward(p, xb, nl)
            z = hs[-1] - hs[-1].max(1, keepdims=True)
            pr = np.exp(z)
            pr /= pr.sum(1, keepdims=True)
            w = cw[yb]
            tot += float(-(w * np.log(pr[np.arange(len(yb)), yb] + 1e-9)).sum())
            g = pr
            g[np.arange(len(yb)), yb] -= 1.0
            g *= (w / w.sum())[:, None]
            for i in range(nl - 1, -1, -1):
                gw = hs[i].T @ g + wd * p[f"W{i}"]
                gb = g.sum(0)
                if i > 0:
                    g = (g @ p[f"W{i}"].T) * (hs[i] > 0)
                t += 0 if i else 1
                for k, gr in ((f"W{i}", gw), (f"b{i}", gb)):
                    m[k] = 0.9 * m[k] + 0.1 * gr
                    v[k] = 0.999 * v[k] + 0.001 * gr * gr
                    mh = m[k] / (1 - 0.9 ** max(t, 1))
                    vh = v[k] / (1 - 0.999 ** max(t, 1))
                    p[k] -= a * mh / (np.sqrt(vh) + 1e-8)
        log(f"  에폭 {ep + 1}/{epochs} 손실 {tot / len(x):.4f}")
    return p


def report(name, net, feats, labels):
    conf = np.zeros((3, 3), int)
    for b, y in zip(feats, labels):
        z = net.logits(FN.stack_context(b)).argmax(1)
        np.add.at(conf, (y, z), 1)
    acc = np.trace(conf) / conf.sum()
    sp_t, sp_p = conf[1:].sum(1).sum(), conf[:, 1:].sum()
    miss = conf[1:, 0].sum() / max(sp_t, 1)
    fa = conf[0, 1:].sum() / max(conf[0].sum(), 1)
    ov_r = conf[2, 2] / max(conf[2].sum(), 1)
    ov_p = conf[2, 2] / max(conf[:, 2].sum(), 1)
    print(f"{name}: 정확도 {acc * 100:.1f}%  음성 놓침 {miss * 100:.1f}%  무음 오탐 {fa * 100:.1f}%  "
          f"동시 발화 재현 {ov_r * 100:.1f}% 정밀 {ov_p * 100:.1f}%  (프레임 {conf.sum()}, 음성 {sp_t}, 동시 {conf[2].sum()})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--real", default="data/sample")
    ap.add_argument("--out", default=str(FN.MODEL_PATH))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--max-frames", type=int, default=600000)
    ap.add_argument("--hidden", default="256,128")
    a = ap.parse_args()
    t0 = time.perf_counter()
    feats, labels = [], []
    for d in a.train:
        f, l = load_dir(d)
        feats += f
        labels += l
    print(f"학습 파일 {len(feats)}개, 특징 {time.perf_counter() - t0:.0f}초")
    x = np.vstack([FN.stack_context(b) for b in feats])
    y = np.concatenate(labels).astype(int)
    rng = np.random.default_rng(0)
    if len(x) > a.max_frames:
        sel = rng.choice(len(x), a.max_frames, replace=False)
        x, y = x[sel], y[sel]
    mu, sd = x.mean(0), x.std(0) + 1e-3
    xn = ((x - mu) / sd).astype(np.float32)
    counts = np.bincount(y, minlength=3)
    print("라벨 분포(무음/한 사람/동시):", counts.tolist())
    cw = (counts.sum() / (3 * np.maximum(counts, 1))) ** 0.5
    dims = [x.shape[1]] + [int(h) for h in a.hidden.split(",")] + [3]
    p = train(xn, y, dims, epochs=a.epochs, class_w=cw)
    p["mu"], p["sd"] = mu.astype(np.float32), sd.astype(np.float32)
    net = FN.FrameNet(p)
    net.save(a.out)
    print(f"저장: {a.out}  ({Path(a.out).stat().st_size / 1024:.0f} KB), 전체 {time.perf_counter() - t0:.0f}초")
    report("학습 세트", net, feats[:40], labels[:40])
    for d in a.test:
        f, l = load_dir(d)
        report(f"시험 {d}", net, f, l)
    if a.real:
        f, l = load_real(a.real)
        report("실제 rx/tx 합성 모노", net, f, l)


if __name__ == "__main__":
    main()
