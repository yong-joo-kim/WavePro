"""화자 분리 품질 평가: rx/tx 쌍을 더해 모노로 만들고 채널별 음성 구간을 정답으로 DER을 잰다.

사용: .venv/Scripts/python tools/diar_eval.py [음성 폴더] [--speakers N]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from wavepro.audio import der, diarize, features as F, merge, vad, wavio  # noqa: E402


def reference(rx, tx):
    """채널별 음성 구간(정답). 혼선이 거의 없는 송수신 분리 녹음을 전제로 한다."""
    return {"rx": vad.to_segments(vad.detect(rx)), "tx": vad.to_segments(vad.detect(tx))}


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
    ref, _ = der.ref_matrix(reference(rx, tx), nf)
    r = der.score(ref, res.labels)
    return r, res, el, n / F.STT_RATE


def evaluate_synth(folder, params, limit=None):
    """합성 대화 폴더: 화자 수 정확도와 전체 DER."""
    tot = np.zeros(4)
    ok = cnt = 0
    t_audio = t_proc = 0.0
    for w in sorted(Path(folder).glob("*.wav"))[:limit]:
        meta = json.loads(w.with_suffix(".json").read_text(encoding="utf-8"))
        x = wavio.read(w).mono()
        t0 = time.perf_counter()
        res = diarize.diarize(x, F.STT_RATE, params)
        t_proc += time.perf_counter() - t0
        t_audio += len(x) / F.STT_RATE
        ref, _ = der.ref_matrix(meta["ref"], len(res.labels))
        r = der.score(ref, res.labels)
        tot += np.array([r.miss, r.false_alarm, r.confusion, 1.0]) * r.scored
        true_k = sum(1 for v in meta["ref"].values() if v)
        ok += res.n_speakers == true_k
        cnt += 1
    m, f, c, s = tot
    print(f"{folder}: {cnt}건  화자 수 정확 {ok}/{cnt}  DER {(m + f + c) / s * 100:.1f}% "
          f"(놓침 {m / s * 100:.1f} / 오탐 {f / s * 100:.1f} / 혼동 {c / s * 100:.1f})  처리 {t_proc / t_audio * 100:.1f}%")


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
    ap.add_argument("--cluster", default="kmeans", help="화자 수가 정해졌을 때 군집 방식: kmeans | spectral | ahc")
    ap.add_argument("--level", type=float, nargs="*", default=[0.0], help="목소리 크기 점수 비중(여러 개면 차례로)")
    ap.add_argument("--set", nargs="*", default=[], help="Params 값 바꾸기 (예: recheck=False recheck_margin=2)")
    a = ap.parse_args()
    if a.spk:
        from wavepro.audio import ivector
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
        evaluate_synth(d, params, a.limit)
    if a.synth and not a.real:
        return
    tot = np.zeros(4)
    root = Path(a.folder)
    dirs = [root] + sorted(d for d in root.iterdir() if d.is_dir() and (not a.dirs or d.name in a.dirs))
    ok = cnt = 0
    t_audio = t_proc = 0.0
    for d in dirs:
        for e in merge.find_pairs(d):
            if not e.complete:
                continue
            r, res, el, dur = evaluate(e, params, a.max_seconds)
            cnt += 1
            ok += res.n_speakers == 2
            t_audio += dur
            t_proc += el
            info = {k: v for k, v in res.info.items() if k not in ('init_labels', 'count_vec')}
            print(f"{e.key}: {dur:6.1f}초  화자 {res.n_speakers}명  {r.row()}  처리 {el:.1f}초 ({el / dur * 100:.1f}%)"
                  + (f"  {info}" if a.verbose else ""), flush=True)
            tot += np.array([r.miss, r.false_alarm, r.confusion, 1.0]) * r.scored
    if tot[3]:
        m, f, c, s = tot
        print(f"전체 {cnt}쌍: DER {(m + f + c) / s * 100:.1f}% (놓침 {m / s * 100:.1f} / 오탐 {f / s * 100:.1f} / 혼동 {c / s * 100:.1f}), "
              f"채점 {s:.1f}초 · 2명으로 판정 {ok}/{cnt} · 처리 {t_proc / max(t_audio, 1e-9) * 100:.1f}%")


if __name__ == "__main__":
    main()
