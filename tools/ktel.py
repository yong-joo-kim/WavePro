"""AI Hub 상담 음성(KtelSpeech) 자료: 목록, 화자 기준 분할, 정답이 있는 모노 대화 합성.

자료 폴더(환경 변수 WAVEPRO_KTEL 또는 --root):
  [원천]…_wav_1/D61/J92/10시간-1/{대화}/{번호}.wav   (8kHz·16비트·모노, 발화마다 한 화자)
  [라벨]…_label_1/D61/J92/10시간-1/{대화}/{대화}.json (화자 ID·성별·상담원/고객, 발화 순서)

자료는 저장소에 넣지 않는다. 학습 결과(모델)만 src/wavepro/models/에 둔다.
"""
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
from scipy.signal import butter, sosfilt  # noqa: E402

from wavepro.audio import features as F, vad, wavio  # noqa: E402

DEFAULT_ROOT = r"D:\backup제외\AI Hub 상담 데이터 데이터 100시간 단위 취합"
RATE = F.STT_RATE


@dataclass
class Utterance:
    path: str
    speaker: str


@dataclass
class Dialog:
    name: str
    utts: list
    speakers: dict = field(default_factory=dict)  # id → {"gender", "type"}


def _find(root, prefix):
    for d in os.listdir(root):
        if d.startswith(prefix):
            return os.path.join(root, d)
    raise FileNotFoundError(f"{prefix} 폴더가 없습니다: {root}")


def load_index(root=None, cache="data/ktel_index.json"):
    """대화 목록. 처음 한 번 라벨을 읽어 cache에 저장한다."""
    root = root or os.environ.get("WAVEPRO_KTEL", DEFAULT_ROOT)
    if cache and os.path.exists(cache):
        raw = json.load(open(cache, encoding="utf-8"))
    else:
        wav_root, lab_root = _find(root, "[원천]"), _find(root, "[라벨]")
        raw = []
        for dirpath, _, files in os.walk(lab_root):
            for f in files:
                if not f.endswith(".json"):
                    continue
                j = json.load(open(os.path.join(dirpath, f), encoding="utf-8-sig"))["dataSet"]
                rel = os.path.relpath(dirpath, lab_root)
                utts = []
                for u in j["dialogs"]:
                    wav = os.path.join(wav_root, rel, os.path.basename(u["audioPath"]))
                    if os.path.exists(wav):
                        utts.append([wav, u["speaker"]])
                spk = {s["id"]: {"gender": s["gender"], "type": s["type"]} for s in j["typeInfo"]["speakers"]}
                raw.append({"name": f[:-5], "utts": utts, "speakers": spk})
        raw.sort(key=lambda d: d["name"])
        if cache:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            json.dump(raw, open(cache, "w", encoding="utf-8"), ensure_ascii=False)
    return [Dialog(d["name"], [Utterance(*u) for u in d["utts"]], d["speakers"]) for d in raw]


def split_speakers(dialogs, test_frac=0.15, seed=7):
    """화자 기준 분할. 반환: (학습 대화, 시험 대화, 시험 화자 집합).

    두 화자가 모두 시험 화자인 대화만 시험, 모두 학습 화자인 대화만 학습에 쓴다.
    """
    rng = np.random.default_rng(seed)
    spk = sorted({u.speaker for d in dialogs for u in d.utts})
    test = set(rng.choice(spk, int(len(spk) * test_frac), replace=False).tolist())
    train_d, test_d = [], []
    for d in dialogs:
        ids = {u.speaker for u in d.utts}
        if ids <= test:
            test_d.append(d)
        elif not ids & test:
            train_d.append(d)
    return train_d, test_d, test


def read_utt(path):
    a = wavio.read(path)
    return F.prepare(a.mono(), a.rate)


def trim(x, margin=0.05):
    """발화 앞뒤의 쉼을 잘라 낸다(정답 구간을 발화 안쪽으로 맞추기 위해)."""
    m = vad.detect(x)
    if not m.any():
        return x[:0]
    idx = np.flatnonzero(m)
    a = max(0, int((idx[0] * F.HOP_S - margin) * RATE))
    b = min(len(x), int(((idx[-1] + 1) * F.HOP_S + F.WIN_S + margin) * RATE))
    return x[a:b]


OPTS = {
    "gap": (-0.4, 1.2),  # 앞 발화 끝에서 다음 발화 시작까지(초). 음수는 겹침
    "overlap_prob": 0.15,  # 겹쳐 시작할 확률
    "backchannel_prob": 0.15,  # 상대 발화 중간에 짧은 맞장구(상대 다른 발화의 앞 0.3~0.8초)를 넣을 확률
    "bleed_prob": 0.5,  # 상대 쪽 소리 혼입(메아리) 확률(대화마다)
    "bleed_db": (-30.0, -10.0),
    "gain_db": (-12.0, 0.0),  # 화자별 음량(대화마다)
    "noise_db": (-65.0, -40.0),
    "max_utts": 40,
}


def build_dialog(dlg, rng, opts=None, max_seconds=None):
    """대화 순서대로 발화를 이어 모노 대화를 만든다. 반환: (신호, {화자: [(시작, 끝)]}, 메타)."""
    o = {**OPTS, **(opts or {})}
    utts = dlg.utts[:o["max_utts"]]
    who = sorted({u.speaker for u in utts})
    gains = {w: 10 ** (rng.uniform(*o["gain_db"]) / 20) for w in who}
    pieces = []  # (시작 샘플, 화자, 신호)
    t = int(rng.uniform(0.2, 0.8) * RATE)
    prev_end = t
    clips = {}
    for u in utts:
        x = trim(read_utt(u.path))
        if len(x) < 0.2 * RATE:
            continue
        x = x / (np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-9) * 0.05 * gains[u.speaker]
        clips.setdefault(u.speaker, []).append(x)
        if rng.random() < o["overlap_prob"]:
            gap = rng.uniform(o["gap"][0], 0.0)
        else:
            gap = rng.uniform(0.05, o["gap"][1])
        start = max(0, prev_end + int(gap * RATE))
        pieces.append((start, u.speaker, x.astype(np.float32)))
        prev_end = max(prev_end, start + len(x))
        if max_seconds and prev_end > max_seconds * RATE:
            break
    # 맞장구: 긴 발화 가운데에 상대의 짧은 소리를 넣는다
    extra = []
    for start, w, x in pieces:
        others = [v for v in who if v != w and clips.get(v)]
        if len(x) > 3 * RATE and others and rng.random() < o["backchannel_prob"]:
            v = others[rng.integers(len(others))]
            c = clips[v][rng.integers(len(clips[v]))]
            c = c[:int(rng.uniform(0.3, 0.8) * RATE)]
            pos = start + int(rng.uniform(0.3, 0.7) * len(x))
            extra.append((pos, v, c))
    pieces += extra
    length = max(s + len(x) for s, _, x in pieces) + int(0.5 * RATE)
    direct = {w: np.zeros(length, np.float32) for w in who}
    for s, w, x in pieces:
        direct[w][s:s + len(x)] += x
    mix = sum(direct.values())
    bleed = None
    if rng.random() < o["bleed_prob"]:
        bleed = rng.uniform(*o["bleed_db"])
        sos = butter(2, [rng.uniform(250, 500), rng.uniform(2500, 3600)], btype="band", fs=RATE, output="sos")
        d = int(rng.uniform(0.02, 0.25) * RATE)
        for w in who:
            y = sosfilt(sos, direct[w]).astype(np.float32) * 10 ** (bleed / 20)
            mix[d:] += y[:length - d]
    noise_db = rng.uniform(*o["noise_db"])
    mix = mix + (rng.standard_normal(length) * 10 ** (noise_db / 20)).astype(np.float32)
    peak = np.abs(mix).max()
    if peak > 0.98:
        mix *= 0.98 / peak
    ref = {}
    for s, w, x in pieces:  # 정답: 발화 구간 안의 음성 프레임(발화마다 VAD로 짧은 쉼 제외)
        m = vad.detect(x)
        for a, b in vad.to_segments(m):
            ref.setdefault(w, []).append((round(s / RATE + a, 2), round(s / RATE + b, 2)))
    meta = {"dialog": dlg.name, "speakers": who, "bleed_db": bleed, "noise_db": round(noise_db, 1),
            "types": {w: dlg.speakers.get(w, {}).get("type") for w in who}}
    return mix.astype(np.float32), ref, meta


def write_set(dialogs, out, n, seed, opts=None, max_seconds=None):
    """합성 대화 n건을 out에 저장한다 (diar_synth.py와 같은 형식)."""
    rng = np.random.default_rng(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    order = rng.permutation(len(dialogs))[:n]
    for i, k in enumerate(order):
        mix, ref, meta = build_dialog(dialogs[k], rng, opts, max_seconds)
        name = f"ktel_{i:04d}"
        wavio.write(out / f"{name}.wav", mix[:, None], RATE, 2, replace=True)
        (out / f"{name}.json").write_text(json.dumps({"ref": ref, **meta}, ensure_ascii=False), encoding="utf-8")
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{n}", flush=True)


def count_dialogs(dialogs, n, seed=13):
    """화자 수 판정 시험용: 시험 대화로 1명·2명·3명 대화를 n건씩 만든다(대화 객체 목록).
    1명 = 한 대화의 첫 화자 발화만, 3명 = 한 대화(2명)에 다른 대화의 한 화자 발화를 번갈아 끼운다."""
    rng = np.random.default_rng(seed)
    order = [dialogs[i] for i in rng.permutation(len(dialogs))]
    out = []
    for i in range(n):
        d = order[i % len(order)]
        first = d.utts[0].speaker
        out.append(Dialog(f"{d.name}-1", [u for u in d.utts if u.speaker == first], d.speakers))
        out.append(d)
        e = order[(i + n) % len(order)]
        third = [u for u in e.utts if u.speaker == e.utts[0].speaker and u.speaker not in {v.speaker for v in d.utts}]
        mixed, j = [], 0
        for k, u in enumerate(d.utts):
            mixed.append(u)
            if k % 3 == 2 and j < len(third):
                mixed.append(third[j])
                j += 1
        out.append(Dialog(f"{d.name}+{e.name}", mixed, {**d.speakers, **e.speakers}))
    return out


def write_dialogs(dialogs, out, seed, max_seconds=None):
    rng = np.random.default_rng(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for i, d in enumerate(dialogs):
        mix, ref, meta = build_dialog(d, rng, {"max_utts": 60}, max_seconds)
        name = f"cnt_{i:04d}_{len(ref)}"
        wavio.write(out / f"{name}.wav", mix[:, None], RATE, 2, replace=True)
        (out / f"{name}.json").write_text(json.dumps({"ref": ref, **meta}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--n-test", type=int, default=60)
    ap.add_argument("--n-train", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--n-count", type=int, default=0, help="화자 수 시험: 1·2·3명 대화를 이만큼씩 (data/ktel/count)")
    ap.add_argument("--n-count-train", type=int, default=0, help="화자 수 판정기 학습: 학습 화자로 1·2·3명 대화 (data/ktel/count_train)")
    a = ap.parse_args()
    ds = load_index(a.root)
    tr, te, test_spk = split_speakers(ds)
    print(f"대화 {len(ds)}건, 화자 {len({u.speaker for d in ds for u in d.utts})}명 → "
          f"학습 대화 {len(tr)}건 / 시험 대화 {len(te)}건 (시험 화자 {len(test_spk)}명)")
    if a.n_test:
        write_set(te, "data/ktel/test", min(a.n_test, len(te)), seed=11, max_seconds=a.max_seconds)
    if a.n_count:
        write_dialogs(count_dialogs(te, a.n_count), "data/ktel/count", seed=14, max_seconds=a.max_seconds or 90)
    if a.n_count_train:
        write_dialogs(count_dialogs(tr, a.n_count_train, seed=15), "data/ktel/count_train", seed=16, max_seconds=a.max_seconds or 90)
    if a.n_train:
        write_set(tr, "data/ktel/train", min(a.n_train, len(tr)), seed=12, max_seconds=a.max_seconds)
