"""화면이 멈추지 않도록 음성인식·파일 작업을 작업 스레드에서 실행 (NFR-04)."""
import json
import threading
import time
import uuid
from dataclasses import dataclass
from functools import partial

from PySide6.QtCore import QObject, QThread, Signal

from wavepro import config, paths
from wavepro.audio import convert, merge, transcode, wavio
from wavepro.stt import client, dialog
from wavepro.ui.decoder import qt_decode


class SttWorker(QThread):
    """신호에 작업자 자신을 함께 실어 보내, 받는 쪽(메인 창 메서드)이 어느 작업인지 알 수 있게 한다.
    메인 창의 바운드 메서드로 연결하면 Qt가 화면 스레드에서 실행한다(대기열 연결)."""
    progressed = Signal(object, float)        # (작업자, 0~1)
    result = Signal(object, object, str)      # (작업자, {"transcript","words"} 또는 None, 오류 메시지)

    def __init__(self, pcm, stt_cfg, model, parent=None, transcribe=None):
        super().__init__(parent)
        self.pcm = pcm
        self.cfg = stt_cfg
        self.model = model
        self.tag = None
        self.stop_event = threading.Event()
        self._transcribe = transcribe or client.transcribe_with_retry

    def cancel(self):
        self.stop_event.set()

    @property
    def cancelled(self):
        return self.stop_event.is_set()

    def run(self):
        try:
            r = self._transcribe(self.pcm, self.cfg, self.model, f"wavepro-{uuid.uuid4().hex[:12]}",
                                 on_progress=lambda x: self.progressed.emit(self, x), stop=self.stop_event)
            self.result.emit(self, {"transcript": r["transcript"], "words": r.get("words") or []}, "")
        except client.SttError as e:
            self.result.emit(self, None, str(e))
        except Exception as e:  # 예상 못 한 오류도 화면에 알린다
            self.result.emit(self, None, f"{type(e).__name__}: {e}")


class TaskWorker(QThread):
    """시간이 걸리는 계산·파일 저장(노이즈 제거, Wav 쓰기)을 작업 스레드에서 실행한다 (NFR-04)."""
    result = Signal(object, object, str)   # (작업자, 반환값 또는 None, 오류 메시지)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn
        self.tag = None

    def cancel(self):
        pass

    def run(self):
        try:
            self.result.emit(self, self.fn(), "")
        except OSError as e:
            self.result.emit(self, None, f"파일 저장 실패: {e}")
        except Exception as e:
            self.result.emit(self, None, f"{type(e).__name__}: {e}")


class HealthWorker(QThread):
    done = Signal(bool, str)

    def __init__(self, server, parent=None):
        super().__init__(parent)
        self.server = server

    def run(self):
        ok, msg = client.health(self.server)
        self.done.emit(ok, msg)


# ================= 대화 병합 (v0.2.0, FR-34~FR-39, FR-44, FR-45, NFR-04) =================
@dataclass
class MergeTask:
    """한 쌍 처리 지시."""
    entry: object               # audio.merge.PairEntry
    offset_ms: int = 0
    # 처리 종류와 병합 Wav 생성을 따로 둔다 (FR-45, FR-47):
    # - merge_run: [대화병합 실행]·일괄 처리(True)는 시작할 때 이전 대화록을 지운다. [다시 인식](False)은 지우지 않는다
    # - wav_channels: 병합 Wav 채널 수 1 모노 / 2 스테레오, 0이면 만들지 않음([다시 인식] 또는 생성 끔)
    merge_run: bool = True
    wav_channels: int = 1
    force: frozenset = frozenset()  # 결과가 있어도 새로 인식할 채널 ('rx'/'tx', 파일 쪽)
    fail_nowords: bool = True   # 단어 시간 없는 채널 결과면 실패로 기록 (일괄 처리, OI-09)
    commit_at_end: bool = False  # 두 채널이 모두 성공해야 채널 결과 파일을 바꾼다 ([다시 인식], FR-37)
    agent_side: str = merge.DEFAULT_AGENT_SIDE  # 상담사 파일 'tx'(기본) | 'rx' (FR-48). 역할 대응은 audio.merge 함수로만 푼다


class MergeFail(Exception):
    pass


def prepare_pair(folders, task, stop):
    """작업 스레드: 채널 결과 확인 → 두 파일 읽기·맞춤 → 병합 음성 저장(생성할 때만) → 인식할 채널의 PCM.
    오류는 {"error": 이유}로 돌려준다(쓰다 만 파일은 남기지 않음, NFR-09)."""
    try:
        e = task.entry
        words, need = {}, []
        for side in merge.SIDES:  # 채널 인식 결과는 파일 이름 기준이라 화자 지정을 바꿔도 그대로 다시 쓴다 (FR-36, FR-48)
            state, w = paths.channel_result(folders, getattr(e, side).stem)
            if side in task.force or state == "none":
                need.append(side)
            elif state == "words":
                words[side] = w
            elif task.fail_nowords:
                raise MergeFail(f"{merge.side_label(side, task.agent_side)} 결과에 단어 시간 없음 (.stt.json 없음) · 기존 문장 유지")
            else:
                need.append(side)
        try:
            rx_a, tx_a = merge.read_pair(e)
        except wavio.UnsupportedWav as ex:
            raise MergeFail(f"형식 오류: {ex}")
        prep = merge.prepare(rx_a, tx_a)
        if stop.is_set():
            raise MergeFail("사용자 중지")
        if task.wav_channels:  # 교체 직전에 중지됐으면 병합 Wav를 바꾸지 않는다 (dm-5). 생성 끔이면 기존 Wav를 그대로 둔다 (FR-47)
            merge.write_merge(paths.merge_wav_path(folders, e.key), prep, task.offset_ms, abort=stop.is_set,
                              channels=task.wav_channels, agent_side=task.agent_side)
        pcm = {}
        for side, a in (("rx", rx_a), ("tx", tx_a)):
            if side in need:
                pcm[side] = convert.to_stt_pcm(a.samples, a.rate)
        n = len(merge.apply_offset(prep, task.offset_ms, task.agent_side)[0])
        return {"words": words, "pcm": pcm, "duration": n / prep.rate}
    except MergeFail as ex:
        return {"error": str(ex)}
    except wavio.WriteAborted:
        return {"error": "사용자 중지"}
    except OSError as ex:
        return {"error": f"파일 저장 실패: {ex}"}


class MergeJob(QObject):
    """한 쌍 처리·일괄 처리 진행자. 쌍마다 병합(작업 스레드) → 채널 인식 결과 확보(고객 → 상담사 차례, OI-06)
    → 대화록 생성·저장을 한다. 음성인식은 메인 창과 같은 stt_factory로 만들어 시험에서 서버 없이 돈다.
    작업 스레드의 신호는 이 객체의 바운드 메서드로 받고, 바깥으로는 자신을 실어 보낸다(람다 연결 금지)."""
    progressed = Signal(object, object)          # (작업, {"index","total","key","stage","side","role","ratio"})
    pairDone = Signal(object, str, bool, str)    # (작업, 키, 성공, 이유)
    finished = Signal(object, object)            # (작업, 결과 {"ok","failed","skipped","not_done","stopped"})

    def __init__(self, folders, tasks, stt_factory, stt_got, live_workers, skipped=(), parent=None):
        super().__init__(parent)
        self.folders = folders
        self.tasks = list(tasks)
        self.stt_factory = stt_factory
        self.stt_got = stt_got          # ((stt 설정, 모델), 오류 메시지)
        self.live = live_workers        # 창을 닫을 때 기다릴 작업 스레드 모음 (메인 창 _workers)
        self.result = {"ok": [], "failed": [], "skipped": list(skipped), "not_done": [], "stopped": False}
        self.i = -1
        self.stopped = False
        self.done = False
        self.stop_event = threading.Event()
        self._worker = None
        self._cur = None

    # ---------- 진행 ----------
    def start(self):
        self._next_pair()

    def cancel(self):
        """중지: 바로 멈춘 것으로 알리고(1초 안, OI-12) 늦게 오는 결과는 버린다. 진행 중이던 쌍의 대화록은 저장하지 않는다."""
        if self.done:
            return
        self.stopped = True
        self.stop_event.set()
        if self._worker is not None:
            self._worker.cancel()
        self.result["stopped"] = True
        self.result["not_done"] = [t.entry.key for t in self.tasks[max(0, self.i):]]
        self._finish()

    def _finish(self):
        self.done = True
        self._worker = None
        self.finished.emit(self, self.result)

    def _emit(self, stage, side=None, ratio=0.0):
        """side는 파일 쪽, role은 역할('cust'/'agent'). 화면의 단계 번호는 역할 기준(2/4 고객, 3/4 상담사)이다."""
        t = self.tasks[self.i]
        role = merge.side_role(side, t.agent_side) if side else None
        self.progressed.emit(self, {"index": self.i + 1, "total": len(self.tasks), "key": t.entry.key,
                                    "stage": stage, "side": side, "role": role, "ratio": ratio})

    def _label(self, side):
        return merge.side_label(side, self.tasks[self.i].agent_side)

    def _track(self, w):
        self._worker = w
        self.live.add(w)

    def _release(self, w):
        self.live.discard(w)
        w.wait(2000)
        w.deleteLater()
        if w is self._worker:
            self._worker = None

    def _next_pair(self):
        if self.stopped:
            return
        self.i += 1
        if self.i >= len(self.tasks):
            self._finish()
            return
        task = self.tasks[self.i]
        self._cur = {"task": task, "words": {}, "texts": {}, "pcm": {}}
        try:  # 병합 실행은 (병합 Wav 생성 여부와 관계없이) 시작할 때 이전 기록·대화록을 지운다. 중지·실패하면 이 쌍은
            # ○ 미처리로 남고, 새 보정의 병합 Wav와 옛 보정의 대화록이 함께 ✔로 남는 일이 없다 (FR-45, DM-1).
            # [다시 인식]은 병합 Wav를 바꾸지 않고 기록 보정값을 쓰므로 지우지 않는다: 실패하면 기존 결과 그대로 (FR-37, D-03)
            if task.merge_run:
                paths.clear_merge_result(self.folders, task.entry.key, task.offset_ms)
        except OSError as ex:
            self._emit(self._first_stage(task))
            self._fail(f"이전 대화록을 지우지 못했습니다: {ex}")
            return
        self._emit(self._first_stage(task))
        w = TaskWorker(partial(prepare_pair, self.folders, task, self.stop_event), self.parent())
        w.result.connect(self._on_prepared)
        self._track(w)
        w.start()

    @staticmethod
    def _first_stage(task):
        """1단계 이름: 병합 Wav를 쓸 때만 '병합 음성 저장'. [다시 인식]·생성 끔은 두 파일을 읽어 준비만 한다 (FR-47)."""
        return "병합 음성 저장" if task.wav_channels else "음성 준비"

    def _fail(self, reason):
        key = self.tasks[self.i].entry.key
        self.result["failed"].append((key, reason))
        self.pairDone.emit(self, key, False, reason)
        self._next_pair()

    def _on_prepared(self, w, r, err):
        self._release(w)
        if self.stopped or self.done:
            return
        if r is None or "error" in r:
            self._fail(err or r["error"])
            return
        self._cur.update(words=dict(r["words"]), pcm=r["pcm"])
        self._next_channel()

    def _next_channel(self):
        cur = self._cur
        sides = merge.role_sides(cur["task"].agent_side)
        for side in (sides[r] for r in merge.ROLES):  # 고객 → 상담사 차례 (OI-06, FR-48)
            if side in cur["pcm"] and side not in cur["words"]:
                got, err = self.stt_got
                if not got:
                    self._fail(f"{self._label(side)} 인식 실패: {err}")
                    return
                stt = config.masked(got[0])
                stt["result"] = dict(stt.get("result") or {}, word_alignment=True)  # 대화록은 단어 시간으로 만든다
                self._emit(f"{self._label(side)} 인식", side, 0.0)
                w = self.stt_factory(cur["pcm"][side], stt, got[1], self.parent())
                w.tag = side
                w.progressed.connect(self._on_stt_progress)
                w.result.connect(self._on_stt_result)
                self._track(w)
                w.start()
                return
            if side not in cur["pcm"]:
                self._emit(f"{self._label(side)} 인식 결과 재사용 · 서버 요청 없음", side, 1.0)
        self._write_dialog()

    def _on_stt_progress(self, w, ratio):
        if w is self._worker and not self.stopped:
            self._emit(f"{self._label(w.tag)} 인식", w.tag, ratio)

    def _on_stt_result(self, w, r, err):
        mine = w is self._worker
        self._release(w)
        if self.stopped or self.done or not mine:
            return
        side = w.tag
        if not isinstance(r, dict):
            self._fail(f"{self._label(side)} 인식 실패: {err}")
            return
        cur = self._cur
        words, text = list(r.get("words") or []), r.get("transcript", "") or ""
        if text.strip() and not words:  # 문장은 있는데 단어 시간이 없으면 대화록을 만들 수 없다 (FR-36, DM-2)
            self._fail(f"{self._label(side)} 인식 결과에 단어 시간 없음")
            return
        cur["words"][side] = words
        cur["texts"][side] = text
        if not cur["task"].commit_at_end:
            try:  # 성공한 채널 결과는 바로 남긴다 (FR-36). 메인 창 ②와 같은 파일
                paths.save_channel_result(self.folders, getattr(cur["task"].entry, side).stem, cur["texts"][side], cur["words"][side])
            except OSError as ex:
                self._fail(f"파일 저장 실패: {ex}")
                return
        self._next_channel()

    def _write_dialog(self):
        cur, task = self._cur, self._cur["task"]
        e = task.entry
        self._emit("대화록 만들기·저장")
        try:
            if task.commit_at_end:
                for side, text in cur["texts"].items():
                    paths.save_channel_result(self.folders, getattr(e, side).stem, text, cur["words"][side])
            sides = merge.role_sides(task.agent_side)
            rec, text = dialog.build(cur["words"].get(sides["cust"]), cur["words"].get(sides["agent"]), task.offset_ms,
                                     task.agent_side, key=e.key, rx_file=e.rx.name, tx_file=e.tx.name)
            rec["agent_side"] = merge.norm_agent_side(task.agent_side)  # 이번 처리의 상담사 파일 (FR-48)
            if task.merge_run:  # 이번 처리의 병합 Wav 생성 여부·채널 수 (FR-47)
                rec["wav"] = {"made": bool(task.wav_channels), "channels": task.wav_channels or None}
            else:  # [다시 인식]은 병합 Wav를 바꾸지 않으므로 지난 기록을 그대로 옮긴다
                prev = paths.load_merge_record(self.folders, e.key) or {}
                if isinstance(prev.get("wav"), dict):
                    rec["wav"] = prev["wav"]
            paths.write_text_atomic(paths.merge_json_path(self.folders, e.key), json.dumps(rec, ensure_ascii=False, indent=1))
            paths.write_text_atomic(paths.merge_txt_path(self.folders, e.key), text)
        except OSError as ex:
            self._fail(f"파일 저장 실패: {ex}")
            return
        self.result["ok"].append(e.key)
        self.pairDone.emit(self, e.key, True, "")
        self._next_pair()


# ================= 음성 변환 (v0.3.0, FR-49) =================
def read_stt_pcm(path):
    """작업 스레드: 변환한 .wav를 읽어 인식용 PCM으로 (FR-50). (pcm, "") 또는 (None, 이유)."""
    try:
        a = wavio.read(path)
    except (wavio.UnsupportedWav, OSError) as e:
        return None, f".wav를 읽을 수 없음: {e}"
    return convert.to_stt_pcm(a.samples, a.rate), ""


class ConvertWorker(QThread):
    """mp3·m4a를 차례로 8000 Hz·16 bit·모노 .wav로 바꾼다. 디코딩(QAudioDecoder)도 이 스레드 안에서
    지역 이벤트 루프로 돌린다(ui.decoder.qt_decode). 한 파일이 실패해도 다음 파일을 계속한다.
    신호에 작업자 자신을 실어 보내고, 받는 쪽(변환 창)은 바운드 메서드로 연결한다(람다 연결 금지)."""
    fileStarted = Signal(object, int)            # (작업자, 항목 번호)
    progressed = Signal(object, int, float)      # (작업자, 항목 번호, 지금까지 디코딩한 초)
    fileDone = Signal(object, int, str, str)     # (작업자, 항목 번호, 'ok'/'exists'/'fail'/'stopped', 메시지)
    allDone = Signal(object, object)             # (작업자, {"ok","exists","failed","stopped","not_done"})

    def __init__(self, items, overwrite=False, decode=None, parent=None):
        """items: [(항목 번호, 원본 경로)] 또는 [(항목 번호, 원본 경로, 저장 경로)].
        저장 경로를 빼면 원본과 같은 폴더에 저장한다. decode: 시험용 디코더 주입 (기본 ui.decoder.qt_decode)."""
        super().__init__(parent)
        self.items = [(it[0], it[1], it[2] if len(it) > 2 else None) for it in items]
        self.overwrite = overwrite
        self.stop_event = threading.Event()
        self._decode = decode or qt_decode
        self._cur = None

    def cancel(self):
        self.stop_event.set()

    @property
    def cancelled(self):
        return self.stop_event.is_set()

    def _progress(self, seconds):
        self.progressed.emit(self, self._cur, float(seconds))

    def run(self):
        res = {"ok": [], "exists": [], "failed": [], "stopped": False, "not_done": []}
        for k, (idx, src, dst) in enumerate(self.items):
            if self.stop_event.is_set():
                res["stopped"] = True
                res["not_done"] = [i for i, *_ in self.items[k:]]
                break
            self._cur = idx
            self.fileStarted.emit(self, idx)
            t0 = time.monotonic()
            try:
                info = transcode.convert_file(src, self._decode, self.overwrite, self.stop_event, self._progress, dst=dst)
                res["ok"].append(idx)
                # 걸린 시간과 음성 길이를 구분해 보인다(음성 길이만 '332.5초'로 보이면 변환 시간으로 오해함)
                self.fileDone.emit(self, idx, "ok",
                                   f"{time.monotonic() - t0:.1f}초 걸림 · 음성 길이 {transcode.clock(info.duration)}")
            except transcode.AlreadyExists:
                res["exists"].append(idx)
                self.fileDone.emit(self, idx, "exists", "이미 있음")
            except transcode.ConvertStopped:
                res["stopped"] = True
                res["not_done"] = [i for i, *_ in self.items[k:]]
                self.fileDone.emit(self, idx, "stopped", "사용자 중지")
                break
            except transcode.ConvertError as e:
                res["failed"].append((idx, str(e)))
                self.fileDone.emit(self, idx, "fail", str(e))
            except OSError as e:
                res["failed"].append((idx, f"파일 저장 실패: {e}"))
                self.fileDone.emit(self, idx, "fail", f"파일 저장 실패: {e}")
            except Exception as e:  # 예상 못 한 오류도 그 파일만 실패로 알리고 계속한다
                res["failed"].append((idx, f"{type(e).__name__}: {e}"))
                self.fileDone.emit(self, idx, "fail", f"{type(e).__name__}: {e}")
        self.allDone.emit(self, res)


class DiarWorker(QThread):
    """화자 분리 작업 (diar_job.run / diar_job.redo)을 파일마다 차례로 실행한다. 한 파일이 실패해도 다음 파일을 계속한다.
    신호에 작업자 자신을 실어 보내고, 받는 쪽(화자 분리 창)은 바운드 메서드로 연결한다(람다 연결 금지).
    items: [(항목 번호, 원본 경로)] — redo가 있으면 (항목 번호, 원본 경로, 구간, 이름) 한 건."""
    fileStarted = Signal(object, int)                    # (작업자, 항목 번호)
    progressed = Signal(object, int, int, float, str)    # (작업자, 항목 번호, 단계 1~5, 0~1, 글자)
    fileDone = Signal(object, int, object, str)          # (작업자, 항목 번호, 결과 dict 또는 None, 오류 ("" 성공, "중지"))
    allDone = Signal(object, bool)                       # (작업자, 중지했는지)

    def __init__(self, items, folders, stt_cfg=None, model=None, params=None, do_stt=True, decode=None,
                 transcribe=None, redo=False, parent=None):
        super().__init__(parent)
        self.items = list(items)
        self.folders, self.stt_cfg, self.model, self.params = folders, stt_cfg, model, params
        self.do_stt, self.redo = do_stt, redo
        self._decode = decode or qt_decode
        self._transcribe = transcribe
        self.stop_event = threading.Event()
        self.tag = None

    def cancel(self):
        self.stop_event.set()

    @property
    def cancelled(self):
        return self.stop_event.is_set()

    def run(self):
        from wavepro import diar_job
        from wavepro.audio import diarize
        for it in self.items:
            idx, src = it[0], it[1]
            if self.stop_event.is_set():
                break
            self.fileStarted.emit(self, idx)

            def prog(step, v, msg, idx=idx):
                self.progressed.emit(self, idx, int(step), float(v), str(msg))
            try:
                if self.redo:
                    res = diar_job.redo(src, self.folders, it[2], it[3], self.stt_cfg, self._decode, self._transcribe,
                                        self.do_stt, prog, self.stop_event, self.model)
                else:
                    res = diar_job.run(src, self.folders, self.stt_cfg, self._decode, self._transcribe, self.params,
                                       self.do_stt, prog, self.stop_event, self.model)
                self.fileDone.emit(self, idx, res, "")
            except (diarize.DiarizeStopped, transcode.ConvertStopped):
                self.fileDone.emit(self, idx, None, "중지")
            except client.SttError as e:
                self.fileDone.emit(self, idx, None, "중지" if self.stop_event.is_set() else f"음성인식 실패: {e}")
            except (diar_job.DiarError, transcode.ConvertError, wavio.UnsupportedWav) as e:
                self.fileDone.emit(self, idx, None, str(e))
            except OSError as e:
                self.fileDone.emit(self, idx, None, f"파일 오류: {e}")
            except Exception as e:  # 예상 못 한 오류도 화면에 알린다
                self.fileDone.emit(self, idx, None, f"{type(e).__name__}: {e}")
        self.allDone.emit(self, self.stop_event.is_set())
