"""화자 분리 대화록 (화자 N명). Qt에 의존하지 않는다.

화자별 WAV는 원본과 길이가 같으므로 인식 단어 시각이 곧 원본 시각이다.
- 같은 단어가 동시 발화 구간에서 두 화자 결과에 모두 나오면, 그 시각의 주 화자 쪽만 남긴다.
- 화자가 바뀌거나 같은 화자라도 0.8초 이상 쉬면 새 발화. 한 줄은 `[mm:ss.cc ~ mm:ss.cc] 이름: 문장`.
"""
import re

from wavepro.stt.dialog import GAP_S, fmt_ts, current_line  # noqa: F401 (다른 모듈이 함께 쓴다)

LINE_RE = re.compile(r"^\s*\[(\d+):([0-5]\d)\.(\d\d)(?:\s*~\s*\d+:[0-5]\d\.\d\d)?\]")


def line_time(line):
    """대화록 줄 앞 [mm:ss.cc ~ mm:ss.cc]의 시작 시각(초). 시각이 없으면 None."""
    m = LINE_RE.match(line or "")
    if not m:
        return None
    return int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 100

VERSION = 1


def _primary_at(segments, t):
    """시각 t의 주 화자 후보들(그 시각을 덮는 구간의 화자 집합)."""
    return {s["speaker"] for s in segments if s["start"] <= t < s["end"]}


def merge_words(words_by_speaker, segments=None):
    """{화자 번호: [단어]} → 시간순 단어 목록 (word, start, end, speaker). 동시 발화 중복 단어는 하나만 남긴다."""
    out = []
    for spk, words in words_by_speaker.items():
        for w in words or []:
            try:
                word, s, e = str(w["word"]).strip(), float(w["start"]), float(w["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if word:
                out.append({"word": word, "start": round(s, 3), "end": round(e, 3), "speaker": int(spk)})
    out.sort(key=lambda w: (w["start"], w["speaker"]))
    if segments:
        keep = []
        for w in out:
            dup = next((k for k in keep[-6:] if k["word"] == w["word"] and k["speaker"] != w["speaker"]
                        and min(k["end"], w["end"]) - max(k["start"], w["start"]) > 0.5 * (w["end"] - w["start"])), None)
            if dup is None:
                keep.append(w)
                continue
            mid = 0.5 * (w["start"] + w["end"])
            owners = _primary_at(segments, mid)
            if w["speaker"] in owners and dup["speaker"] not in owners:
                keep[keep.index(dup)] = w
        out = keep
    return out


def utterances(words, names, gap=GAP_S):
    """단어 → 발화 [{speaker, name, start, end, text}]."""
    utts = []
    for w in words:
        cur = utts[-1] if utts else None
        if cur is None or cur["speaker"] != w["speaker"] or w["start"] - cur["end"] >= gap - 1e-9:
            utts.append({"speaker": w["speaker"], "name": names.get(w["speaker"], f"화자 {w['speaker'] + 1}"),
                         "start": w["start"], "end": w["end"], "words": [w["word"]]})
        else:
            cur["words"].append(w["word"])
            cur["end"] = max(cur["end"], w["end"])
    for u in utts:
        u["text"] = " ".join(u.pop("words"))
    return utts


def line_of(u):
    return f"[{fmt_ts(u['start'])} ~ {fmt_ts(u['end'])}] {u['name']}: {u['text']}"


def to_text(utts):
    return "".join(line_of(u) + "\n" for u in utts)


def build(words_by_speaker, names, segments=None, **extra):
    """대화록 기록(JSON 사전)과 대화록 문자열."""
    words = merge_words(words_by_speaker, segments)
    utts = utterances(words, names)
    rec = {"version": VERSION, **extra, "names": {str(k): v for k, v in names.items()}, "words": words, "utterances": utts}
    return rec, to_text(utts)


def rename(rec, names):
    """화자 이름만 바꿔 기록과 대화록을 다시 만든다(다시 인식하지 않음)."""
    utts = utterances(rec.get("words", []), names)
    rec = {**rec, "names": {str(k): v for k, v in names.items()}, "utterances": utts}
    return rec, to_text(utts)
