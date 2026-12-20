"""화자 분리 품질 평가: rx/tx 쌍을 더해 모노로 만들고 채널별 음성 구간을 정답으로 DER을 잰다.

사용: .venv/Scripts/python tools/diar_eval.py [음성 폴더] [--speakers N]
"""
import argparse
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # 병렬 작업마다 1스레드
    os.environ.setdefault(_v, "1")
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from wavepro.audio import der, diarize, features as F, merge, vad, wavio  # noqa: E402

if os.environ.get("WAVEPRO_EVAL_SPK"):  # --spk: 병렬 작업 프로세스에도 같은 화자 지문 모델을 쓴다
    from wavepro.audio import ivector as _iv
    _spk = _iv.SpeakerModel.load(os.environ["WAVEPRO_EVAL_SPK"])
    diarize._spk_model = lambda: _spk


REF3 = False  # --ref3: 한 채널에 두 사람이 있으면(전화 돌려주기 등) 그 채널의 정답을 두 화자로 나눈다


def split_channel(x, speech, max_sim=0.45, min_wins=8, max_switch=0.1):
    """한 채널(혼자 녹음된 쪽)에 두 사람이 있는지 본다. 있으면 프레임별 0/1 라벨(음성 아님 -1), 없으면 None.

    그 채널만의 신경망 지문(1.5초 창)을 둘로 나눠, 두 묶음이 서로 닮지 않고(중심 코사인 < max_sim) 둘 다 충분히 길며
    (min_wins 창 이상) 시간대가 갈려 있으면(창 순서에서 라벨이 바뀌는 비율 < max_switch) 두 사람으로 본다.
    한 사람의 채널은 두 묶음의 중심 코사인이 0.85 안팎이다(조정 76쌍 중앙값)."""
    from wavepro.audio import nnspk
    nn = nnspk.load(str(Path(diarize.NN_DIR) / "spk_nn.onnx"))
    sp_idx = np.flatnonzero(speech)
    wins = [w for w in diarize._windows(np.ones(len(sp_idx), bool), 150, 75) if w[1] - w[0] >= 50]
    if nn is None or len(wins) < 2 * min_wins:
        return None
    Y = nn.bind(x, sp_idx).embed_windows(None, wins)
    lab = diarize._kmeans(Y, 2, np.random.default_rng(0))
    n = np.bincount(lab, minlength=2)
    if n.min() < min_wins:
        return None
    c = np.array([Y[lab == g].mean(0) for g in (0, 1)])
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    if float(c[0] @ c[1]) >= max_sim or float((np.diff(lab) != 0).mean()) >= max_switch:
        return None
    out = np.full(len(speech), -1, int)
    for (a, b), g in zip(wins, lab):
        out[sp_idx[(a + b) // 2 - 37:(a + b) // 2 + 38]] = g  # 창 가운데 0.75초(이동 간격)만 그 창의 라벨로
    known = np.flatnonzero(out >= 0)
    rest = sp_idx[out[sp_idx] < 0]
    if len(known) and len(rest):
        pos = np.searchsorted(known, rest).clip(0, len(known) - 1)
        left = known[np.maximum(pos - 1, 0)]
        out[rest] = np.where(np.abs(left - rest) <= np.abs(known[pos] - rest), out[left], out[known[pos]])
    return out


def reference(rx, tx):
    """채널별 음성 구간(정답). 혼선이 거의 없는 송수신 분리 녹음을 전제로 한다.
    REF3이면 한 채널에 두 사람이 있을 때 그 채널을 rx·rx2처럼 두 화자로 나눈다(구간마다 많은 쪽)."""
    out = {}
    for name, x in (("rx", rx), ("tx", tx)):
        speech = vad.detect(x)
        segs = vad.to_segments(speech)
        lab = split_channel(x, speech) if REF3 else None
        if lab is None:
            out[name] = segs
            continue
        out[name], out[name + "2"] = [], []
        for s, e in segs:
            v = lab[int(round(s * 100)):int(round(e * 100))]
            v = v[v >= 0]
            out[name + ("2" if len(v) and v.mean() > 0.5 else "")].append((s, e))
    return out


def evaluate(entry, params, max_seconds=None):
    rx = F.prepare(wavio.read(entry.rx).mono(), wavio.read_info(entry.rx).rate)
    tx = F.prepare(wavio.read(entry.tx).mono(), wavio.read_info(entry.tx).rate)
    n = min(len(rx), len(tx))
    if max_seconds:
        n = min(n, int(max_seconds * F.STT_RATE))
    rx, tx = rx[:n], tx[:n]
    mix = rx + tx
    t0 = time.perf_counter()
    res = diarize.diarize(mix, F.STT_RATE, params)
    el = time.perf_counter() - t0
    nf = len(res.labels)
    segs = reference(rx, tx)
    ref, names = der.ref_matrix(segs, nf)
    r = der.score(ref, res.labels)
    sp, _ = der.split_rate(ref, res.labels)
    acc = der.utterance_accuracy([(s, e, k) for k, v in segs.items() for s, e in v], names, ref, res.labels, r.mapping)
    return r, res, el, n / F.STT_RATE, sp, acc, len(segs)


def _synth_one(path, params):
    w = Path(path)
    meta = json.loads(w.with_suffix(".json").read_text(encoding="utf-8"))
    x = wavio.read(w).mono()
    t0 = time.perf_counter()
    res = diarize.diarize(x, F.STT_RATE, params)
    el = time.perf_counter() - t0
    ref, names = der.ref_matrix(meta["ref"], len(res.labels))
    r = der.score(ref, res.labels)
    sp, _ = der.split_rate(ref, res.labels)
    utts = [(s, e, who) for s, e, who, kind in meta.get("utts", []) if kind != "bc"]
    acc = der.utterance_accuracy(utts, names, ref, res.labels, r.mapping)
    true_k = sum(1 for v in meta["ref"].values() if v)
    return dict(name=w.stem, r=r, split=sp, acc=acc, k=res.n_speakers, true_k=true_k, el=el, dur=len(x) / F.STT_RATE)


def summarize(rows, title):
    """DER·갈라짐률·화자 수·짧은 대답 정답률 요약 한 덩어리."""
    tot = np.zeros(4)
    sp_num = sp_den = 0.0
    acc = []
    ok = over = bad = 0
    t_audio = t_proc = 0.0
    for o in rows:
        r = o["r"]
        bad += r.der > 0.30
        tot += np.array([r.miss, r.false_alarm, r.confusion, 1.0]) * r.scored
        sp_num += o["split"] * r.scored
        sp_den += r.scored
        acc += o["acc"]
        ok += o["k"] == o["true_k"]
        over += o["k"] > o["true_k"]
        t_audio += o["dur"]
        t_proc += o["el"]
    m, f, c, s = tot
    n = len(rows)
    lines = [f"{title}: {n}건  DER {(m + f + c) / max(s, 1e-9) * 100:.1f}% (놓침 {m / max(s, 1e-9) * 100:.1f} / 오탐 {f / max(s, 1e-9) * 100:.1f} / "
             f"혼동 {c / max(s, 1e-9) * 100:.1f})  갈라짐 {sp_num / max(sp_den, 1e-9) * 100:.1f}%  "
             f"화자 수 정확 {ok}/{n} · 많게 판정 {over}/{n} · DER 30% 초과 {bad}/{n}  처리 {t_proc / max(t_audio, 1e-9) * 100:.1f}%"]
    parts = []
    for (lo, hi), good, cnt in der.bin_accuracy(acc):
        lab = f"{lo:g}~{hi:g}초" if hi < 1e8 else f"{lo:g}초~"
        parts.append(f"{lab} {good / cnt * 100:.1f}% ({good}/{cnt})" if cnt else f"{lab} -")
    lines.append("  발화 정답률: " + " · ".join(parts))
    return "\n".join(lines)


def evaluate_synth(folder, params, limit=None, jobs=1, verbose=False):
    """합성 대화 폴더: DER, 갈라짐률(같은 사람이 둘로), 화자 수, 발화 길이별 정답률(짧은 대답)."""
    files = sorted(Path(folder).glob("*.wav"))[:limit]
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(jobs) as ex:
            rows = list(ex.map(_synth_one, [str(f) for f in files], [params] * len(files)))
    else:
        rows = [_synth_one(str(f), params) for f in files]
    if verbose:
        for o in rows:
            print(f"  {o['name']}: 화자 {o['k']}/{o['true_k']}  {o['r'].row()}  갈라짐 {o['split'] * 100:.1f}%", flush=True)
    print(summarize(rows, str(folder)), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="data/sample")
    ap.add_argument("--speakers", type=int, default=0)
    ap.add_argument("--synth", nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-model", action="store_true", help="음성·동시 발화 판정 모델을 쓰지 않음")
    ap.add_argument("--no-spk", action="store_true", help="화자 지문 모델을 쓰지 않음")
    ap.add_argument("--spk", default=None, help="화자 지문 모델 파일(기본: 설치된 모델)")
    ap.add_argument("--thr", type=float, nargs="*", default=[None], help="PLDA 병합 문턱(여러 개면 차례로)")
    ap.add_argument("--real", action="store_true", help="rx/tx 쌍도 평가")
    ap.add_argument("--dirs", nargs="*", default=[], help="하위 폴더 중 이것만 (예: 19 20 21)")
    ap.add_argument("--max-seconds", type=float, default=None, help="통화 앞부분 이 초까지만")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--ref3", action="store_true", help="한 채널에 두 사람이 있으면 정답을 3명으로 나눈다")
    ap.add_argument("--jobs", type=int, default=1, help="합성 평가 병렬 작업 수")
    ap.add_argument("--cluster", default="kmeans", help="화자 수가 정해졌을 때 군집 방식: kmeans | spectral | ahc")
    ap.add_argument("--level", type=float, nargs="*", default=[0.0], help="목소리 크기 점수 비중(여러 개면 차례로)")
    ap.add_argument("--set", nargs="*", default=[], help="Params 값 바꾸기 (예: recheck=False recheck_margin=2)")
    a = ap.parse_args()
    global REF3
    REF3 = a.ref3
    if a.spk:
        from wavepro.audio import ivector
        os.environ["WAVEPRO_EVAL_SPK"] = a.spk
        m = ivector.SpeakerModel.load(a.spk)
        diarize._spk_model = lambda: m
    for thr in a.thr:
        for lw in a.level:
            params = diarize.Params(n_speakers=a.speakers, use_model=not a.no_model, use_spk_model=not a.no_spk,
                                    plda_threshold=thr, level_weight=lw,
                                    spk_cluster=a.cluster)
            for kv in a.set:  # --set 이름=값
                key, val = kv.split("=", 1)
                cur = getattr(params, key)
                setattr(params, key, val.lower() in ("1", "true") if isinstance(cur, bool) else type(cur)(val) if cur is not None else float(val))
            if a.set:
                print("설정:", " ".join(a.set), flush=True)
            print(f"--- 문턱 {thr} · 크기 비중 {lw}", flush=True)
            run_all(a, params)


def run_all(a, params):
    for d in a.synth:
        evaluate_synth(d, params, a.limit, a.jobs, a.verbose)
    if a.synth and not a.real:
        return
    tot = np.zeros(4)
    root = Path(a.folder)
    dirs = [root] + sorted(d for d in root.iterdir() if d.is_dir() and (not a.dirs or d.name in a.dirs))
    ok = cnt = 0
    rows = []
    t_audio = t_proc = 0.0
    for d in dirs:
        for e in merge.find_pairs(d):
            if not e.complete:
                continue
            r, res, el, dur, sp, acc, true_k = evaluate(e, params, a.max_seconds)
            rows.append(dict(name=e.key, r=r, split=sp, acc=acc, k=res.n_speakers, true_k=true_k, el=el, dur=dur))
            cnt += 1
            ok += res.n_speakers == 2
            t_audio += dur
            t_proc += el
            info = {k: v for k, v in res.info.items() if k not in ('init_labels', 'count_vec')}
            print(f"{e.key}: {dur:6.1f}초  화자 {res.n_speakers}명{'(정답 3명)' if true_k == 3 else ''}  {r.row()}  갈라짐 {sp * 100:.1f}%  처리 {el:.1f}초 ({el / dur * 100:.1f}%)"
                  + (f"  {info}" if a.verbose else ""), flush=True)
            tot += np.array([r.miss, r.false_alarm, r.confusion, 1.0]) * r.scored
    if tot[3]:
        m, f, c, s = tot
        print(f"전체 {cnt}쌍: DER {(m + f + c) / s * 100:.1f}% (놓침 {m / s * 100:.1f} / 오탐 {f / s * 100:.1f} / 혼동 {c / s * 100:.1f}), "
              f"채점 {s:.1f}초 · 2명으로 판정 {ok}/{cnt} · 처리 {t_proc / max(t_audio, 1e-9) * 100:.1f}%")
        print(summarize(rows, f"실제 통화 {cnt}쌍"), flush=True)


if __name__ == "__main__":
    main()
