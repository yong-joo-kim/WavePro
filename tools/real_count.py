"""실제 통화 rx/tx 쌍으로 화자 수 판정기 자료(1·2·3명 모노)를 만든다. 정답 수는 파일 이름 끝(cnt_0000_2.wav).

- 2명: rx + tx (통화 앞 --seconds초)
- 1명: rx 또는 tx 한 채널만 (번갈아)
- 3명: 한 통화(rx + tx)의 앞이나 뒤에 다른 내선 통화의 고객(rx) 음성 20~40초를 0.5초 쉼을 두고 잇는다(전화 돌려받기 같은 상황)

사용: .venv/Scripts/python tools/real_count.py "D:/…/20241119" --dirs 16 17 18 --out data/real_count/train
자료는 저장소에 넣지 않는다(data/).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from wavepro.audio import features as F, merge, vad, wavio  # noqa: E402

RATE = F.STT_RATE


def load(p):
    return F.prepare(wavio.read(p).mono(), wavio.read_info(p).rate)


def speech_chunk(x, rng, lo=20.0, hi=40.0):
    """음성이 많은 구간 lo~hi초."""
    n = int(rng.uniform(lo, hi) * RATE)
    if len(x) <= n:
        return x
    sp = vad.detect(x).astype(float)
    hop = int(F.HOP_S * RATE)
    c = np.concatenate([[0], np.cumsum(sp)])
    w = n // hop
    if len(c) <= w + 1:
        return x[:n]
    best = int(np.argmax(c[w:] - c[:-w]))
    return x[best * hop:best * hop + n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    pairs = [e for d in a.dirs for e in merge.find_pairs(Path(a.root) / d) if e.complete]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    i = 0

    def save(x, k):
        nonlocal i
        x = x.astype(np.float32)
        peak = np.abs(x).max()
        if peak > 0.98:
            x *= 0.98 / peak
        wavio.write(out / f"cnt_{i:04d}_{k}.wav", x[:, None], RATE, 2, replace=True)
        i += 1

    ext = lambda e: e.key.rsplit("_", 1)[-1]  # noqa: E731 (내선 번호)
    for j, e in enumerate(pairs):
        rx, tx = load(e.rx), load(e.tx)
        n = min(len(rx), len(tx), int(a.seconds * RATE))
        if n < 15 * RATE:
            continue
        rx, tx = rx[:n], tx[:n]
        if vad.detect(rx).sum() < 300 or vad.detect(tx).sum() < 300:  # 한쪽이 거의 말하지 않은 통화는 건너뛴다
            continue
        mix = rx + tx
        save(mix, 2)
        save(rx if j % 2 == 0 else tx, 1)
        others = [o for o in pairs if ext(o) != ext(e) and o.key != e.key]
        o = others[rng.integers(len(others))]
        c = speech_chunk(load(o.rx), rng)
        gap = np.zeros(int(0.5 * RATE), np.float32)
        save(np.concatenate([mix, gap, c]) if rng.random() < 0.5 else np.concatenate([c, gap, mix]), 3)
    print(f"{out}: {i}건 (통화 {len(pairs)}쌍)")


if __name__ == "__main__":
    main()
