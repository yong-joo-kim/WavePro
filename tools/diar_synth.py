"""화자 분리 학습·평가용 합성 대화 생성기.

rx/tx 송수신 분리 녹음에서 화자별 발화를 잘라 발화 은행을 만들고, 이를 섞어 정답이 있는 모노 대화를 만든다.
- 화자 2명(가끔 3명), 차례 말하기 + 동시 발화(맞장구·끼어들기)
- 상대 목소리 혼입(-30~-6dB, 지연 0~250ms, 대역 필터), 배경 잡음, 음량 차이
- 가짜 화자: 재표본화로 음높이·성도 길이를 바꿔(±4~12%) 목소리 수를 늘린다

출력: {out}/{이름}.wav (8kHz 16비트 모노), {out}/{이름}.json (프레임별 정답)
사용: .venv/Scripts/python tools/diar_synth.py --pairs 키1,키2 --n 300 --out data/synth/train
"""
import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
from scipy.signal import butter, resample_poly, sosfilt  # noqa: E402

from wavepro.audio import features as F, merge, vad, wavio  # noqa: E402

RATE = F.STT_RATE
HOP = int(F.HOP_S * RATE)


@dataclass
class Utt:
    speaker: str
    x: np.ndarray


def noise_from_channel(x, mask, min_s=0.3):
    """말이 없는 구간의 실제 배경 잡음 조각 (디지털 무음은 뺀다)."""
    out = []
    for s, e in vad.to_segments(~mask):
        a, b = int(s * RATE) + 400, int(e * RATE) - 400  # 발화 경계에서 50ms씩 떨어진다
        if b - a >= min_s * RATE and _rms(x[a:b]) > 1e-5:
            out.append(x[a:b].copy())
    return out


def bank_from_pair(entry, min_s=0.4, max_s=8.0, noise=None):
    """쌍의 채널별 발화 목록. 화자 이름 = '{키}_rx' / '{키}_tx'. noise 목록이 주어지면 배경 잡음도 모은다."""
    out = []
    for side, path in (("rx", entry.rx), ("tx", entry.tx)):
        x = F.prepare(wavio.read(path).mono(), wavio.read_info(path).rate)
        mask = vad.detect(x)
        if noise is not None:
            noise += noise_from_channel(x, mask)
        for s, e in vad.to_segments(mask):
            a, b = int(s * RATE), int(e * RATE)
            while b - a > max_s * RATE:  # 긴 발화는 쪼갠다
                out.append(Utt(f"{entry.key}_{side}", x[a:a + int(max_s * RATE)]))
                a += int(max_s * RATE)
            if b - a >= min_s * RATE:
                out.append(Utt(f"{entry.key}_{side}", x[a:b]))
    return out


def perturb_speaker(utts, factor):
    """재표본화로 음높이·성도 길이를 바꾼 가짜 화자."""
    up, down = int(round(1000 * factor)), 1000
    return [Utt(f"{u.speaker}@{factor:.2f}", resample_poly(u.x, down, up).astype(np.float32)) for u in utts]


def _rms(x):
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-9)


def _bleed(x, rng):
    """혼입 경로: 대역 필터 + 지연."""
    lo, hi = rng.uniform(250, 500), rng.uniform(2500, 3600)
    sos = butter(2, [lo, hi], btype="band", fs=RATE, output="sos")
    y = sosfilt(sos, x).astype(np.float32)
    d = int(rng.uniform(0, 0.25) * RATE)
    return np.concatenate([np.zeros(d, np.float32), y])[:len(x)]


def _noise_bed(noise, length, rng):
    """실제 배경 잡음 조각을 이어 붙여 길이를 채운다."""
    parts, n = [], 0
    while n < length:
        c = noise[rng.integers(len(noise))]
        parts.append(c)
        n += len(c)
    return np.concatenate(parts)[:length]


OPTS = {"gain_low": -25.0, "gain_low_prob": 0.3, "bleed_prob": 0.8, "bleed_max_db": -6.0,
        "overlap_max": 0.35, "noise_max_db": -35.0}


def make_dialog(speakers, rng, target_s=60.0, noise=None, opts=None):
    """speakers: {이름: [Utt]} 중 2~3명으로 대화를 만든다.

    반환: 혼합 신호, 정답(화자별 직접 음성 프레임 마스크), 혼입 마스크(프레임별 혼입 있음), 메타.
    """
    names = list(speakers)
    k = 3 if rng.random() < 0.15 and len(names) >= 3 else 2
    who = list(rng.choice(names, k, replace=False))
    o = {**OPTS, **(opts or {})}
    gain_db = {w: rng.uniform(o["gain_low"], 0) if rng.random() < o["gain_low_prob"] else rng.uniform(-8, 0) for w in who}  # 작게 녹음된 화자도 만든다
    total = int(target_s * RATE) + RATE * 10
    direct = {w: np.zeros(total, np.float32) for w in who}
    bleed_on = rng.random() < o["bleed_prob"]
    bleed_db = rng.uniform(-30, o["bleed_max_db"])
    t = int(rng.uniform(0.2, 1.0) * RATE)
    prev = None
    overlap_rate = rng.uniform(0.0, o["overlap_max"])
    while t < target_s * RATE:
        cand = [w for w in who if w != prev] if prev and rng.random() < 0.85 else who
        w = cand[rng.integers(len(cand))]
        u = speakers[w][rng.integers(len(speakers[w]))]
        x = u.x / _rms(u.x) * 0.05 * 10 ** (gain_db[w] / 20)
        if rng.random() < overlap_rate and prev is not None:
            start = max(0, t - int(rng.uniform(0.2, 1.5) * RATE))  # 앞 발화 끝과 겹침
        else:
            start = t + int(rng.uniform(0.05, 1.2) * RATE)
        end = min(total, start + len(x))
        direct[w][start:end] += x[:end - start]
        t = max(t, end)
        prev = w
    length = min(total, t + int(0.5 * RATE))
    mix = np.zeros(length, np.float32)
    for w in who:
        mix += direct[w][:length]
    bleed_sig = np.zeros(length, np.float32)
    if bleed_on:  # 각 화자 소리가 상대 쪽 마이크로 새어 들어온 것처럼 작게 한 번 더 더한다
        for w in who:
            bleed_sig += _bleed(direct[w][:length], rng) * 10 ** (bleed_db / 20)
        mix += bleed_sig
    noise_db = rng.uniform(-60, o["noise_max_db"])
    if noise and rng.random() < 0.85:  # 실제 녹음의 배경 잡음
        bed = _noise_bed(noise, length, rng)
        mix += (bed / _rms(bed) * 10 ** (noise_db / 20)).astype(np.float32)
    else:
        mix += (rng.standard_normal(length) * 10 ** (noise_db / 20)).astype(np.float32)
    peak = np.abs(mix).max()
    if peak > 0.98:
        mix *= 0.98 / peak
    nf = F.n_frames(length)
    labels = {}
    for w in who:
        m = vad.detect(direct[w][:length], energy=None) if _rms(direct[w]) > 1e-6 else np.zeros(nf, bool)
        labels[w] = m[:nf]
    meta = {"speakers": who, "bleed_db": round(bleed_db, 1) if bleed_on else None,
            "noise_db": round(noise_db, 1), "overlap_rate": round(overlap_rate, 2)}
    return mix, labels, meta


def build_bank(keys, folder, perturb=(0.88, 0.93, 1.07, 1.12)):
    pairs = {e.key: e for e in merge.find_pairs(Path(folder)) if e.complete}
    utts, noise = [], []
    for k in keys:
        utts += bank_from_pair(pairs[k], noise=noise)
    by = {}
    for u in utts:
        by.setdefault(u.speaker, []).append(u)
    for name in list(by):
        for f in perturb:
            for u in perturb_speaker(by[name], f):
                by.setdefault(u.speaker, []).append(u)
    return by, noise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="data/sample")
    ap.add_argument("--pairs", required=True, help="쉼표로 구분한 쌍 키")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    bank, noise = build_bank(a.pairs.split(","), a.folder)
    print("화자", len(bank), "명, 발화", sum(len(v) for v in bank.values()), "개, 배경 잡음 조각", len(noise), "개")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(a.n):
        mix, labels, meta = make_dialog(bank, rng, a.seconds * rng.uniform(0.5, 1.5), noise)
        name = f"synth_{i:04d}"
        wavio.write(out / f"{name}.wav", mix[:, None], RATE, 2, replace=True)
        segs = {w: vad.to_segments(m) for w, m in labels.items()}
        (out / f"{name}.json").write_text(json.dumps({"ref": segs, **meta}, ensure_ascii=False), encoding="utf-8")
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{a.n}")


if __name__ == "__main__":
    main()
