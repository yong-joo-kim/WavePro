"""화자 수 판정기 학습: 1·2·3명 합성 대화에서 단서(diarize.count_vector)를 모아 다항 로지스틱 회귀를 학습한다.

사용:
  .venv/Scripts/python tools/train_count.py feat data/ktel/count_train --out data/ktel/count_train.npz [--spk 모델]
  .venv/Scripts/python tools/train_count.py feat data/ktel/count --out data/ktel/count_test.npz
  .venv/Scripts/python tools/train_count.py train data/ktel/count_train.npz --test data/ktel/count_test.npz [--save]

현재 판정기(2026-12-19, 두 번째):
  .venv/Scripts/python tools/train_count.py train data/real_count/train_km.npz --test data/real_count/test_km.npz \
      --extra data/real_count/tune26_pairs.npz:1 data/real_count/mono_confirmed.npz:5 data/real_count/personal43.npz:3 \
      data/real_count/personal_short2.npz:10 --prior2 1.0 --save
  - tune26_pairs: 조정용 실제 통화 26쌍(rx+tx 섞음, 2명)
  - mono_confirmed: 사용자가 듣고 확인한 한 채널 통화 9건(0006·0009·0013·0019 1명, 0480·1610·2106·1040·0280 2명)
  - personal43: 사용자 개인 통화 녹음 43건(한 채널, 사용자 확인 모두 2명). 단서만 담고 음성은 없다
  - personal_short2: 그중 12초 통화 1건. 다른 자료로는 2명으로 배우지 못해 비중을 따로 준다

정답 화자 수는 파일 이름 끝(cnt_0000_2.wav의 2)이다. --save면 src/wavepro/models/count.npz에 저장한다.
"""
import argparse
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # 작업 프로세스마다 1스레드 (과다 경쟁 방지)
    os.environ.setdefault(_v, "1")
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from wavepro.audio import diarize, wavio  # noqa: E402

CLUSTER = "ahc"


def _init(spk_path, cluster="kmeans"):
    global CLUSTER
    CLUSTER = cluster
    from wavepro.audio import ivector
    if spk_path:
        m = ivector.SpeakerModel.load(spk_path)
        diarize._spk_model = lambda: m
    diarize._count_model = lambda: None  # 단서를 모을 때는 판정기를 쓰지 않는다


def _one(path):
    x = wavio.read(path).mono()
    res = diarize.diarize(x, 8000, diarize.Params(collect_count=True, spk_cluster=CLUSTER))
    return res.info.get("count_vec")


def feat(a):
    files = sorted(Path(a.folder).glob("*.wav"))
    t0 = time.perf_counter()
    vecs, ys, names = [], [], []
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(a.spk, a.cluster)) as ex:
        for i, (f, v) in enumerate(zip(files, ex.map(_one, files))):
            if v is None:
                continue
            vecs.append(v)
            ys.append(int(f.stem.rsplit("_", 1)[1]))
            names.append(f.stem)
            if (i + 1) % 30 == 0:
                print(f"  {i + 1}/{len(files)} ({time.perf_counter() - t0:.0f}초)", flush=True)
    np.savez(a.out, X=np.array(vecs), y=np.array(ys), names=np.array(names))
    print(f"저장 {a.out}: {len(vecs)}건, 정답 분포 {np.bincount(ys).tolist()}")


def fit(X, y, classes, l2=1.0):
    mean, scale = X.mean(0), X.std(0) + 1e-6
    Z = (X - mean) / scale
    C, D = len(classes), Z.shape[1]
    Y = np.array([[c == v for c in classes] for v in y], float)

    def loss(w):
        W, b = w[:C * D].reshape(C, D), w[C * D:]
        s = Z @ W.T + b
        s -= s.max(1, keepdims=True)
        lp = s - np.log(np.exp(s).sum(1, keepdims=True))
        p = np.exp(lp)
        g = (p - Y) / len(Z)
        f = -(Y * lp).sum() / len(Z) + 0.5 * l2 * (W ** 2).sum() / len(Z)
        gW = g.T @ Z + l2 * W / len(Z)
        return f, np.concatenate([gW.ravel(), g.sum(0)])
    r = minimize(loss, np.zeros(C * D + C), jac=True, method="L-BFGS-B")
    return diarize.CountModel(mean, scale, r.x[:C * D].reshape(C, D), r.x[C * D:], classes)


def report(name, m, X, y):
    pred = np.array([m.classes[i] for i in m.proba(X).argmax(1)])
    acc = (pred == y).mean() * 100
    conf = {t: {p: int(((y == t) & (pred == p)).sum()) for p in m.classes} for t in m.classes}
    print(f"{name}: 정확 {acc:.1f}% ({(pred == y).sum()}/{len(y)})  정답→예측 {conf}")
    return acc


def with_prior2(m, prior2):
    """2명 쪽 사전 가중(로그). 실제 통화는 대부분 2명이다."""
    if prior2:
        m.b = m.b.copy()
        m.b[m.classes.index(2)] += prior2
    return m


def load_training(a):
    """기본 자료 + 추가 자료(파일:반복 횟수). 반복 횟수만큼 같은 예를 늘려 비중을 준다."""
    d = np.load(a.data)
    Xs, ys = [d["X"]], [d["y"]]
    for spec in a.extra:
        path, _, w = spec.rpartition(":") if ":" in Path(spec).name else (spec, "", "1")
        e = np.load(path)
        Xs.append(np.repeat(e["X"], int(w), 0))
        ys.append(np.repeat(e["y"], int(w)))
        print(f"추가 자료 {path}: {len(e['y'])}건 x{w}, 정답 분포 {np.bincount(e['y']).tolist()}")
    return np.vstack(Xs), np.concatenate(ys)


def train(a):
    X, y = load_training(a)
    classes = [1, 2, 3]
    best = None
    for l2 in a.l2:
        m = with_prior2(fit(X, y, classes, l2), a.prior2)
        print(f"--- l2 {l2}")
        report("학습", m, X, y)
        if a.test:
            t = np.load(a.test)
            acc = report("시험", m, t["X"], t["y"])
            if best is None or acc > best[0]:
                best = (acc, l2, m)
    if a.save:
        m = best[2] if best else with_prior2(fit(X, y, classes, a.l2[0]), a.prior2)
        m.save()
        print(f"저장 {diarize.COUNT_MODEL_PATH}" + (f" (l2 {best[1]})" if best else ""))
    w = np.abs(fit(X, y, classes, a.l2[0]).W).sum(0)
    print("단서 비중:", ", ".join(f"{n} {v:.2f}" for n, v in sorted(zip(diarize.COUNT_FEATURES, w), key=lambda t: -t[1])))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("feat")
    f.add_argument("folder")
    f.add_argument("--out", required=True)
    f.add_argument("--spk", default=None)
    f.add_argument("--cluster", default="kmeans", help="2·3명 분리의 군집 방식: ahc | spectral | kmeans")
    f.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    t = sub.add_parser("train")
    t.add_argument("data")
    t.add_argument("--test", default=None)
    t.add_argument("--l2", type=float, nargs="*", default=[1.0])
    t.add_argument("--save", action="store_true")
    t.add_argument("--extra", nargs="*", default=[], help="추가 자료 npz[:반복 횟수] (실제 통화 확인 자료 등)")
    t.add_argument("--prior2", type=float, default=0.0, help="2명 쪽 사전 가중(로그)")
    a = ap.parse_args()
    feat(a) if a.cmd == "feat" else train(a)


if __name__ == "__main__":
    main()
