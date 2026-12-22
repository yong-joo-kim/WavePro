"""화자 분리 작업 한 건: 음성 읽기 → 화자 분리 → 화자별 WAV 저장 → 화자별 음성인식 → 대화록 저장.

Qt에 의존하지 않는다. mp3·m4a 디코더(decode)와 음성인식 함수(transcribe)는 주입한다(시험에서 가짜로 바꿈).
저장 파일 (paths 참고)
- 화자분리 음성 Wav:      {바탕}.spk-A.wav … (원본과 같은 길이, 다른 화자 구간은 무음, 8kHz·16비트·모노)
- 화자분리 음성인식 Text: {바탕}.diar.json(화자 구간·이름·설정), {바탕}.diar.stt.json(단어·발화), {바탕}.diar.stt.txt(대화록)
"""
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from wavepro import config, paths
from wavepro.audio import convert, diarize, features as F, transcode, wavio
from wavepro.stt import client, diar_dialog

RATE = F.STT_RATE
FORMAT_VERSION = 1


SHORT_S = 30.0  # 이보다 짧은 통화는 화자 지문을 잡을 말이 모자라 화자 분리 오류가 늘어난다 (2026-12-22 사용자 요청: 20초 → 측정 뒤 30초, 시험결과 19.2)
SHORT_WARNING = "30초 미만 짧은 통화는 화자 분리 오류가 늘어납니다. 결과를 확인하세요."


MAX_S = 1800.0  # 30분. 화자 분리 메모리가 음성 길이에 비례한다(1분에 약 0.18 GB: 30분 5.4 GB, 60분 10.5 GB — 시험결과 19.3)
LONG_WARNING = "30분을 넘는 음성은 화자 분리하지 않습니다. 30분 이하로 나눠 처리하세요."


def is_long(seconds):
    """화자 분리 길이 제한(MAX_S)을 넘는가. 길이를 모르면 넘지 않은 것으로 본다."""
    return bool(seconds) and seconds > MAX_S


def is_short(seconds):
    """경고할 만큼 짧은 통화인가. 길이를 모르면(None·0) 경고하지 않는다."""
    return bool(seconds) and 0 < seconds < SHORT_S


def wav_seconds(path):
    """wav 헤더로 본 길이(초). 읽을 수 없으면 None."""
    try:
        info = wavio.read_info(path)
    except (wavio.UnsupportedWav, OSError, EOFError, ValueError):
        return None
    return info.frames / info.rate


class DiarError(Exception):
    """사용자에게 보일 실패 이유."""


def letter(i):
    return diarize.SPEAKER_NAMES[i] if i < len(diarize.SPEAKER_NAMES) else str(i + 1)


def default_names(k):
    return {i: diarize.speaker_name(i) for i in range(k)}


def load_audio(path, decode=None, stop=None):
    """8kHz 모노 float32. wav는 직접 읽고 mp3·m4a는 decode(path, stop, on_progress)로 읽는다."""
    path = Path(path)
    if path.suffix.lower() == ".wav":
        try:
            a = wavio.read(path)
        except (wavio.UnsupportedWav, OSError) as e:
            raise DiarError(f"음성파일을 읽을 수 없습니다: {e}") from e
        return F.prepare(a.samples, a.rate)
    if decode is None:
        raise DiarError(f"{path.suffix} 파일을 읽을 디코더가 없습니다")
    try:
        samples, rate = decode(path, stop, None)
    except transcode.ConvertStopped:  # 읽는 중 중지는 실패가 아니라 중지다 (P4 dm-2)
        raise diarize.DiarizeStopped() from None
    except Exception as e:
        raise DiarError(f"음성파일을 읽을 수 없습니다: {e}") from e
    samples = np.asarray(samples, np.float32)
    if samples.size == 0:
        raise DiarError("소리 자료가 없습니다")
    return F.prepare(samples, rate)


def segments_json(segs):
    return [{"start": s.start, "end": s.end, "speaker": s.speaker} for s in segs]


def segments_from_json(items):
    return [diarize.Segment(float(d["start"]), float(d["end"]), int(d["speaker"])) for d in items]


def stage_speaker_wavs(folders, base, x, segs, k, abort=None):
    """화자별 WAV를 모두 임시 파일({이름}.{tag}.new)로 쓴다. 쓰는 중에 중지·실패하면 임시 파일을 지우고 예외를 낸다.
    반환: [(임시 파일, 최종 파일)]. 실제 교체는 commit_speaker_wavs가 한다(NFR-12)."""
    staged = []
    tag = uuid.uuid4().hex[:8]
    try:
        for i in range(k):
            sig = diarize.speaker_signal(x, RATE, segs, i)
            p = paths.diar_spk_wav_path(folders, base, letter(i))
            tmp = p.with_name(f"{p.name}.{tag}.new")
            p.parent.mkdir(parents=True, exist_ok=True)
            staged.append((tmp, p))  # 쓰다 실패하면 wavio가 지우지만, 다 쓴 앞 화자 파일은 여기서 지운다
            wavio.write(tmp, sig[:, None], RATE, 2, abort=abort)
        if abort is not None and abort():
            raise diarize.DiarizeStopped()
    except BaseException as e:
        discard_staged(staged)
        if isinstance(e, wavio.WriteAborted):
            raise diarize.DiarizeStopped() from e
        raise
    return staged


def discard_staged(staged):
    for tmp, _ in staged:
        tmp.unlink(missing_ok=True)


def commit_speaker_wavs(folders, base, staged, k):
    """임시 화자별 WAV로 한꺼번에 바꾼다. 바꾸기 직전에 이전 대화록·화자 구간 기록을 지워,
    바꾸는 도중 실패해도 새 WAV와 이전 기록이 짝지어 남지 않게 한다(남는 WAV는 .diar.json이 없어 미처리로 보인다)."""
    clear_dialog(folders, base)
    paths.diar_json_path(folders, base).unlink(missing_ok=True)
    try:
        for tmp, p in staged:
            wavio.replace_file(tmp, p)
    finally:
        discard_staged(staged)
    remove_stale_wavs(folders, base, k)
    return [p for _, p in staged]


def _stage_recognize_commit(folders, base, src, x, segs, k, names, meta, do_stt, stt_cfg, transcribe, report, stop, model):
    """화자별 WAV를 임시로 쓰고 → (켰으면) 음성인식 → 모두 끝난 뒤에야 화자별 WAV·.diar.json·대화록으로 바꾼다.
    중지하면 임시 파일만 지워 처리 전 상태(이전 결과가 있으면 그대로, 없으면 미처리 ○)로 둔다(2026-12-19 사용자 결정).
    음성인식이 실패(서버 오류 등)하면 화자 분리 결과(화자별 WAV·.diar.json)는 저장하고 실패를 알린다(◐)."""
    staged = stage_speaker_wavs(folders, base, x, segs, k, abort=stop.is_set)
    words = None
    try:
        if do_stt:
            if stt_cfg is None:
                raise DiarError("음성인식 서버 설정이 없습니다")
            report(4, 0.0, "음성인식")
            words = recognize(folders, base, x, segs, k, stt_cfg, transcribe,
                              progress=lambda i, v: report(4, (i + v) / k, f"음성인식 {names[i]}"), stop=stop, model=model)
        if stop.is_set():
            raise diarize.DiarizeStopped()
    except (diarize.DiarizeStopped, transcode.ConvertStopped):
        discard_staged(staged)
        raise diarize.DiarizeStopped() from None
    except BaseException:
        if stop.is_set():
            discard_staged(staged)
            raise diarize.DiarizeStopped() from None
        commit_speaker_wavs(folders, base, staged, k)
        paths.write_json(paths.diar_json_path(folders, base), meta)
        raise
    commit_speaker_wavs(folders, base, staged, k)
    paths.write_json(paths.diar_json_path(folders, base), meta)
    text = ""
    if words is not None:
        _, text = save_dialog(folders, base, words, names, segs, {"source": Path(src).name})
    return text


def clear_dialog(folders, base):
    """이전 대화록을 지운다(FR-58). 새 화자 구간과 맞지 않는 예전 대화록이 남아 완료로 보이지 않게,
    새 결과를 쓰기 직전에 부른다. 완료 판단 파일(.txt)을 먼저 지운다."""
    for p in (paths.diar_txt_path(folders, base), paths.diar_stt_json_path(folders, base)):
        try:
            p.unlink()
        except FileNotFoundError:
            pass


def remove_stale_wavs(folders, base, k):
    """이번 화자 수보다 많은 이전 화자 파일을 지운다(화자 수가 줄었을 때)."""
    for i in range(k, len(diarize.SPEAKER_NAMES)):
        p = paths.diar_spk_wav_path(folders, base, letter(i))
        if p.exists():
            p.unlink()


def recognize(folders, base, x, segs, k, stt_cfg, transcribe=None, progress=None, stop=None, model=None):
    """화자별 신호를 차례로 인식. {화자: 단어 목록}. model이 없으면 설정의 첫 모델."""
    transcribe = transcribe or client.transcribe_with_retry
    model = model or (stt_cfg.get("models") or ["model_v2"])[0]
    stt_cfg = config.masked(dict(stt_cfg, result=dict(stt_cfg.get("result") or {}, word_alignment=True)))  # 단어 시간이 있어야 대화록을 만든다
    words = {}
    for i in range(k):
        sig = diarize.speaker_signal(x, RATE, segs, i)
        pcm = convert.to_stt_pcm(sig, RATE)

        def prog(v, i=i):
            if progress:
                progress(i, v)
        if stop is not None and stop.is_set():
            raise diarize.DiarizeStopped()
        r = transcribe(pcm, stt_cfg, model, f"wavepro-diar-{uuid.uuid4().hex[:10]}", on_progress=prog, stop=stop)
        words[i] = r.get("words") or []
    return words


def save_dialog(folders, base, words, names, segs, extra=None):
    rec, text = diar_dialog.build(words, names, segments_json(segs), **(extra or {}))
    paths.write_json(paths.diar_stt_json_path(folders, base), rec)  # 대화록(.txt)이 있어야 완료로 보므로 나중에 쓴다
    paths.write_text_atomic(paths.diar_txt_path(folders, base), text)
    return rec, text


def run(src, folders, stt_cfg=None, decode=None, transcribe=None, params=None, do_stt=True,
        progress=None, stop=None, model=None):
    """한 파일 처리. progress(단계 번호 1~5, 0~1, 글자). stop: threading.Event.
    반환: {"base", "n_speakers", "segments", "speaker_time", "text", "duration", "elapsed"}."""
    stop = stop or threading.Event()
    t0 = time.perf_counter()
    base = paths.diar_base(src)

    def report(step, v, msg):
        if progress:
            progress(step, v, msg)
        if stop.is_set():
            raise diarize.DiarizeStopped()

    report(1, 0.0, "음성 읽기")
    x = load_audio(src, decode, stop)
    if stop.is_set():
        raise diarize.DiarizeStopped()
    if is_long(len(x) / RATE):  # 메모리가 모자라 멈추기 전에 이유를 밝혀 거부한다
        m, s = divmod(int(len(x) / RATE), 60)
        raise DiarError(f"{LONG_WARNING} (이 파일 {m}분 {s:02d}초, 메모리가 음성 길이에 비례해 듭니다)")
    report(2, 0.0, "화자 분리")
    res = diarize.diarize(x, RATE, params, progress=lambda v, m: report(2, v, m), stop=stop.is_set)
    if res.n_speakers == 0:
        raise DiarError("음성 없음: 0.5초 이상의 음성을 찾지 못했습니다")
    k, segs = res.n_speakers, res.segments
    names = default_names(k)
    p = params or diarize.Params()
    meta = {"version": FORMAT_VERSION, "source": Path(src).name, "duration": round(len(x) / RATE, 2),
            "n_speakers": k, "names": {str(i): n for i, n in names.items()}, "segments": segments_json(segs),
            "speaker_time": [round(t, 2) for t in res.speaker_time()],
            "params": {"n_speakers": p.n_speakers, "max_speakers": p.max_speakers},
            "info": {kk: v for kk, v in res.info.items() if not isinstance(v, np.ndarray)}}
    report(3, 0.0, "화자별 음성 저장")
    text = _stage_recognize_commit(folders, base, src, x, segs, k, names, meta, do_stt, stt_cfg, transcribe, report, stop, model)
    report(5, 1.0, "완료")
    return {"base": base, "n_speakers": k, "segments": segs, "speaker_time": res.speaker_time(), "text": text,
            "duration": len(x) / RATE, "elapsed": time.perf_counter() - t0}


def rename_speakers(folders, base, names):
    """화자 이름만 바꾼다: .diar.json과 대화록을 다시 쓴다(다시 인식하지 않음)."""
    meta = paths.read_json(paths.diar_json_path(folders, base)) or {}
    meta["names"] = {str(k): v for k, v in names.items()}
    paths.write_json(paths.diar_json_path(folders, base), meta)
    rec = paths.read_json(paths.diar_stt_json_path(folders, base))
    if rec is None:
        return None
    rec, text = diar_dialog.rename(rec, {int(k): v for k, v in names.items()})
    paths.write_json(paths.diar_stt_json_path(folders, base), rec)
    paths.write_text_atomic(paths.diar_txt_path(folders, base), text)
    return text


def redo(src, folders, segments, names, stt_cfg=None, decode=None, transcribe=None, do_stt=True,
         progress=None, stop=None, model=None):
    """구간을 고친 뒤 화자별 WAV와 인식·대화록을 다시 만든다(화자 분리는 다시 하지 않음).
    segments: [Segment], names: {화자 번호: 이름}. 화자 번호는 0부터 빈 번호 없이 다시 매긴다."""
    stop = stop or threading.Event()
    t0 = time.perf_counter()
    base = paths.diar_base(src)

    def report(step, v, msg):
        if progress:
            progress(step, v, msg)
        if stop.is_set():
            raise diarize.DiarizeStopped()

    report(1, 0.0, "음성 읽기")
    x = load_audio(src, decode, stop)
    used = sorted({s.speaker for s in segments})
    if not used:
        raise DiarError("화자 구간이 없습니다")
    remap = {old: new for new, old in enumerate(used)}
    segs = sorted((diarize.Segment(s.start, s.end, remap[s.speaker]) for s in segments if s.end > s.start),
                  key=lambda s: s.start)
    k = len(used)
    names = {remap[o]: names.get(o, diarize.speaker_name(remap[o])) for o in used}
    report(3, 0.0, "화자별 음성 저장")
    # 이전 기록은 화자별 WAV를 바꿀 때 지워지므로 먼저 읽어 둔다
    meta = paths.read_json(paths.diar_json_path(folders, base)) or {"version": FORMAT_VERSION, "source": Path(src).name}
    speaker_time = [0.0] * k
    for s in segs:
        speaker_time[s.speaker] += s.duration
    meta.update({"duration": round(len(x) / RATE, 2), "n_speakers": k, "segments": segments_json(segs),
                 "names": {str(i): n for i, n in names.items()}, "speaker_time": [round(t, 2) for t in speaker_time],
                 "edited": True})
    text = _stage_recognize_commit(folders, base, src, x, segs, k, names, meta, do_stt, stt_cfg, transcribe, report, stop, model)
    report(5, 1.0, "완료")
    return {"base": base, "n_speakers": k, "segments": segs, "speaker_time": speaker_time, "text": text,
            "duration": len(x) / RATE, "elapsed": time.perf_counter() - t0}


def load_result(folders, base):
    """저장된 결과: (meta dict 또는 None, 대화록 글 또는 None)."""
    meta = paths.read_json(paths.diar_json_path(folders, base))
    try:
        text = paths.diar_txt_path(folders, base).read_text(encoding="utf-8")
    except (OSError, ValueError):
        text = None
    return meta, text
