"""대화 병합 창 (FR-31~FR-48, 화면설계서 8장).

왼쪽 쌍 목록, 오른쪽 위 2단 파형(① 고객·L / ② 상담사·R), 오른쪽 아래 결과 탭([대화록]·[고객 인식]·[상담사 인식]).
화면의 파형·재생 대상·결과 탭·단계 번호는 역할('cust' 고객 / 'agent' 상담사) 기준이다. 어느 파일(rx/tx)이 상담사인지는
도구 모음 [상담사 파일 tx | rx](FR-48)로 정하고, 파일 쪽 ↔ 역할 대응은 audio.merge의 함수(role_sides 등)로만 푼다.
파형과 결과 사이 경계는 끌어서 높이를 나눈다(D-11). 창이 열려 있는 동안 메인 창은 쓸 수 없다(모달).
처리(병합·채널 인식·대화록)는 workers.MergeJob이 작업 스레드로 진행하고, 이 창은 진행 신호를 바운드 메서드로 받는다.
"""
import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (QColor, QFont, QGuiApplication, QKeySequence, QPainter, QPen, QShortcut, QSyntaxHighlighter,
                           QTextCharFormat, QTextCursor, QTextFormat)
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFrame, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                               QRadioButton, QSizePolicy, QSplitter, QStackedWidget, QTabWidget, QTextEdit, QToolButton,
                               QVBoxLayout, QWidget)

from wavepro import config, paths
from wavepro.audio import merge, wavio
from wavepro.audio.merge import ROLE_NAME, ROLES
from wavepro.stt import dialog
from wavepro.ui.blink import blinker
from wavepro.ui.dialogs import HelpDialog
from wavepro.ui.player import Player
from wavepro.ui.theme import C, SPEAKER_COLOR, SPEAKER_TEXT, WAVE
from wavepro.ui.waveform import WaveformView, peaks
from wavepro.ui.workers import MergeJob, MergeTask

FILTERS = ["전체", "미처리", "병합 완료", "짝 없음"]
TARGET_NAMES = {"both": "양쪽", "cust": "고객만", "agent": "상담사만"}
NO_RESULT = "○ 결과 없음 · [대화병합 실행] 필요"
LOST_NOTE = "중지하거나 실패하면 이전 대화록은 남지 않고 이 쌍은 ○ 미처리가 됩니다."
STEP_NO = {"병합": 1, "cust": 2, "agent": 3, "대화록": 4}   # 단계 번호는 역할 기준 (FR-48)
ROLE_NO = {"cust": "①", "agent": "②"}           # 파형 단 번호
ROLE_CH = {"cust": "L", "agent": "R"}            # 스테레오·양쪽 재생 채널
CH_NAMES = {1: "모노", 2: "스테레오"}            # 병합 Wav 채널 수 → 이름 (FR-47)


# ---------- 확인 창 (시험에서는 이 두 함수를 바꿔 끼운다) ----------
def ask_yes_no(parent, title, text, yes_text):
    """되돌릴 수 없는 동작 확인. 기본 단추는 '아니요'이고 Esc도 '아니요'다 (8.6)."""
    box = QMessageBox(QMessageBox.Icon.Question, title, text, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, parent)
    yes = box.button(QMessageBox.StandardButton.Yes)
    yes.setText(yes_text)
    yes.setProperty("kind", "danger")
    no = box.button(QMessageBox.StandardButton.No)
    no.setText("아니요")
    no.setProperty("kind", "primary")
    box.setDefaultButton(no)
    box.setEscapeButton(no)
    return box.exec() == QMessageBox.StandardButton.Yes


def ask_save(parent, title, text):
    """저장 / 저장 안 함 / 취소 (기본 '저장'). 돌려주는 값: 'save' / 'discard' / 'cancel'."""
    box = QMessageBox(QMessageBox.Icon.Question, title, text, QMessageBox.StandardButton.Save
                      | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel, parent)
    box.button(QMessageBox.StandardButton.Save).setText("저장")
    box.button(QMessageBox.StandardButton.Save).setProperty("kind", "primary")
    box.button(QMessageBox.StandardButton.Discard).setText("저장 안 함")
    box.button(QMessageBox.StandardButton.Cancel).setText("취소")
    box.setDefaultButton(QMessageBox.StandardButton.Save)
    box.setEscapeButton(QMessageBox.StandardButton.Cancel)
    r = box.exec()
    return {QMessageBox.StandardButton.Save: "save", QMessageBox.StandardButton.Discard: "discard"}.get(r, "cancel")


def fmt_ms(v):
    """보정 표시: 0ms, +180ms, -120ms"""
    return f"{v:+d}ms" if v else "0ms"


def fmt_lcd(t):
    t = max(0.0, t or 0.0)
    return f"{int(t // 3600):02d}:{int(t // 60) % 60:02d}:{t % 60:04.1f}"


def _badge(label, kind, text):
    label.setText(text)
    label.setProperty("badge", kind)
    label.style().unpolish(label)
    label.style().polish(label)


class SpeakerHighlighter(QSyntaxHighlighter):
    """대화록 줄: 시각은 고정폭 회색, 화자는 색 + 굵은 글자 (NFR-06)."""

    def __init__(self, doc, mono_family):
        super().__init__(doc)
        self.ts = QTextCharFormat()
        self.ts.setForeground(QColor(C["gray-60"]))
        self.ts.setFontFamilies([mono_family])
        self.spk = {}
        for role in ROLES:
            f = QTextCharFormat()
            f.setForeground(QColor(SPEAKER_TEXT[role]))
            f.setFontWeight(QFont.Weight.Bold)
            self.spk[ROLE_NAME[role]] = f

    def highlightBlock(self, text):
        m = dialog.LINE_TIME_RE.match(text)
        if not m:
            return
        self.setFormat(0, m.end(), self.ts)
        rest = text[m.end():]
        for name, f in self.spk.items():
            i = rest.find(name + ":")
            if 0 <= i <= 2:
                self.setFormat(m.end() + i, len(name) + 1, f)
                return


class DialogEdit(QPlainTextEdit):
    """대화록 편집칸. 발화 줄 왼쪽에 4px 화자 색 띠를, 현재 발화 줄 시각 뒤에 ▶를 그린다 (화면설계서 8.3, dm-1).
    글자에는 손대지 않으므로 그리기만 하고 대화록 내용은 바뀌지 않는다."""

    BAND_W = 4

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.cur_line = None
        self.document().setDocumentMargin(10)

    @staticmethod
    def speaker_of(text):
        """대화록 줄의 화자 역할 'cust'/'agent' (줄의 화자 이름으로 판단). 발화 줄이 아니면 None."""
        m = dialog.LINE_TIME_RE.match(text)
        if not m:
            return None
        rest = text[m.end():].lstrip()
        for role, name in ROLE_NAME.items():
            if rest.startswith(name + ":"):
                return role
        return None

    def paintEvent(self, e):
        super().paintEvent(e)
        p = QPainter(self.viewport())
        off = self.contentOffset()
        block = self.firstVisibleBlock()
        h = self.viewport().height()
        while block.isValid():
            geo = self.blockBoundingGeometry(block).translated(off)
            if geo.top() > h:
                break
            role = self.speaker_of(block.text())
            if role is not None and block.isVisible():
                p.fillRect(QRectF(2, geo.top() + 2, self.BAND_W, geo.height() - 4), QColor(SPEAKER_COLOR[role]))
                if block.blockNumber() == self.cur_line:
                    m = dialog.LINE_TIME_RE.match(block.text())
                    c = QTextCursor(block)
                    c.setPosition(block.position() + m.end())
                    r = self.cursorRect(c)
                    x, cy, s = r.left() + 1, r.center().y(), 4.0
                    p.setRenderHint(QPainter.RenderHint.Antialiasing)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(C["warning-60"]))
                    p.drawPolygon([QPointF(x, cy - s), QPointF(x + s * 1.2, cy), QPointF(x, cy + s)])
            block = block.next()
        p.end()


class MergeOverview(QWidget):
    """전체 보기 띠: 두 채널을 파랑·진회색으로 겹쳐 그리고 보기 범위·재생 위치를 표시한다. 클릭하면 보기 위치를 옮긴다."""

    def __init__(self, views, parent=None):
        super().__init__(parent)
        self.views = views  # {"cust": WaveformView, "agent": WaveformView}
        self.setFixedHeight(36)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def _main(self):
        return max(self.views.values(), key=lambda v: v.duration)

    def _move_to(self, x):
        v = self._main()
        if not v.duration:
            return
        t = x / max(1, self.width()) * v.duration
        half = (v.view[1] - v.view[0]) / 2
        v.set_view(t - half, t + half)

    def mousePressEvent(self, e):
        self._move_to(e.position().x())

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.MouseButton.LeftButton:
            self._move_to(e.position().x())

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), WAVE["overview_bg"])
        p.setPen(QPen(WAVE["grid_mid"], 1))
        p.drawLine(0, 0, self.width(), 0)
        main = self._main()
        if not main.duration:
            p.end()
            return
        w, h = self.width(), self.height()
        mid = h / 2
        for role in reversed(ROLES):  # 상담사를 먼저 그리고 고객을 위에 겹친다
            v = self.views[role]
            if v.mono is None or not v.duration:
                continue
            pk = peaks(v.mono, v.rate, 0, main.duration, w)
            if pk is None:
                continue
            lo, hi, valid = pk
            p.setPen(QPen(v.wave_color or QColor(SPEAKER_COLOR[role]), 1))
            idx = np.where(valid)[0]
            y0 = mid - np.minimum(1.0, hi[idx] * 1.6) * mid * 0.9
            y1 = mid - np.maximum(-1.0, lo[idx] * 1.6) * mid * 0.9 + 1
            for x, a0, a1 in zip(idx.tolist(), y0.tolist(), y1.tolist()):
                p.drawLine(QPointF(x + 0.5, a0), QPointF(x + 0.5, a1))
        X = lambda t: t / main.duration * w
        p.setPen(QPen(WAVE["view_box"], 1.5))
        a, b = X(main.view[0]), X(main.view[1])
        p.drawRect(QRectF(a + 1, 1, max(3, b - a - 2), h - 2))
        if main.playhead is not None:
            p.setPen(QPen(WAVE["play"], 1))
            p.drawLine(QPointF(X(main.playhead), 0), QPointF(X(main.playhead), h))
        p.end()


class OffsetEdit(QLineEdit):
    """상담사 시작 보정(ms) 입력칸. ↑/↓와 휠은 10ms씩 바꾼다(D-10). 범위·정수 검사는 창이 한다."""

    def _step(self, d):
        v = merge.valid_offset(self.text())
        if v is None:
            v = 0
        self.setText(str(max(merge.OFFSET_MIN_MS, min(merge.OFFSET_MAX_MS, v + d))))

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Up and not e.modifiers():
            self._step(10)
        elif e.key() == Qt.Key.Key_Down and not e.modifiers():
            self._step(-10)
        else:
            super().keyPressEvent(e)

    def wheelEvent(self, e):
        if self.isEnabled():
            self._step(10 if e.angleDelta().y() > 0 else -10)


class BatchChoiceDialog(QDialog):
    """전체 쌍 일괄 처리 선택 창: 미처리 쌍만(기본) / 처리한 쌍도 다시 처리 (FR-44)."""

    def __init__(self, src, n_todo, n_done, n_nopair, parent=None, wav_channels=1, agent_side=merge.DEFAULT_AGENT_SIDE):
        super().__init__(parent)
        self.setWindowTitle("전체 쌍 일괄 처리")
        self.setMinimumWidth(600)
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 20, 24, 16)
        v.setSpacing(10)
        t = QLabel("전체 쌍 일괄 처리")
        t.setStyleSheet("font-size:19px; font-weight:700;")
        v.addWidget(t)
        wav = (f"병합 음성({CH_NAMES[wav_channels]}) 저장 → " if wav_channels
               else "병합 Wav는 만들지 않고 ")
        sides = merge.role_sides(agent_side)
        info = QLabel(f"원본 음성 폴더 {src}의 쌍을 목록 순서대로 {wav}채널 인식 결과 확보 → 대화록 저장합니다. "
                      f"화자 지정: 상담사 = {sides['agent']} 파일, 고객 = {sides['cust']} 파일.")
        info.setWordWrap(True)
        v.addWidget(info)
        self.rb_todo = QRadioButton(f"미처리 쌍만 ({n_todo}쌍) · 기본")
        self.rb_all = QRadioButton(f"처리한 쌍도 다시 처리 ({n_todo + n_done}쌍)")
        self.rb_todo.setChecked(True)
        v.addWidget(self.rb_todo)
        h1 = QLabel(f"✔ 병합 완료한 쌍 {n_done}개는 건너뜁니다", objectName="hint")
        h1.setContentsMargins(24, 0, 0, 0)
        v.addWidget(h1)
        v.addWidget(self.rb_all)
        h2 = QLabel(("병합 음성과 대화록을 덮어씁니다" if wav_channels else "대화록을 덮어씁니다(이미 있는 .merge.wav는 그대로 둠)")
                    + ". 시작할 때 한 번만 확인하고 쌍마다 묻지 않습니다", objectName="hint")
        h2.setContentsMargins(24, 0, 0, 0)
        h2.setWordWrap(True)
        v.addWidget(h2)
        note = QLabel(f"⚠ 짝 없음 {n_nopair}쌍은 건너뜁니다 · 쌍마다 기록된 보정값(없으면 0ms)을 씁니다 · "
                      "이미 있는 채널 인식 결과는 다시 인식하지 않습니다 · 한 쌍이 실패해도 다음 쌍을 계속합니다", objectName="hint")
        note.setWordWrap(True)
        v.addWidget(note)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("시작")
        bb.button(QDialogButtonBox.StandardButton.Ok).setProperty("kind", "primary")
        bb.button(QDialogButtonBox.StandardButton.Cancel).setText("취소")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def mode(self):
        return "all" if self.rb_all.isChecked() else "todo"


class BatchResultDialog(QDialog):
    """일괄 처리 결과: 성공·건너뜀·실패(·처리하지 않음) 개수와 목록 (FR-45)."""

    def __init__(self, result, parent=None):
        super().__init__(parent)
        stopped = result.get("stopped")
        self.setWindowTitle("일괄 처리를 중지했습니다" if stopped else "일괄 처리 결과")
        self.setMinimumWidth(600)
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 20, 24, 16)
        v.setSpacing(10)
        t = QLabel(self.windowTitle())
        t.setStyleSheet("font-size:19px; font-weight:700;")
        v.addWidget(t)
        if stopped:
            m = QLabel("[중지]로 멈췄습니다. 진행 중이던 쌍은 대화록을 저장하지 않아 ○ 미처리로 남았고, 이미 끝난 쌍의 파일은 그대로 둡니다.")
            m.setWordWrap(True)
            v.addWidget(m)
        h = QHBoxLayout()
        self.badges = {}
        for k, kind, text in (("ok", "ok", "✓ 성공"), ("skipped", "none", "– 건너뜀"), ("failed", "err", "✕ 실패"),
                              ("not_done", "none", "○ 처리하지 않음")):
            if k == "not_done" and not stopped:
                continue
            b = QLabel()
            _badge(b, kind, f"{text} {len(result.get(k) or [])}")
            self.badges[k] = b
            h.addWidget(b)
        h.addStretch(1)
        v.addLayout(h)
        lines = [f"✓ {k}" for k in result.get("ok") or []]
        lines += [f"– {k} · {why}" for k, why in result.get("skipped") or []]
        lines += [f"✕ {k} · {why}" for k, why in result.get("failed") or []]
        lines += [f"○ {k} · 처리하지 않음" for k in result.get("not_done") or []]
        self.listing = QPlainTextEdit("\n".join(lines), readOnly=True)
        self.listing.setMaximumHeight(300)
        v.addWidget(self.listing)
        ok = QPushButton("확인")
        ok.setProperty("kind", "primary")
        ok.clicked.connect(self.accept)
        v.addWidget(ok, alignment=Qt.AlignmentFlag.AlignRight)


class MergeWindow(QDialog):
    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.mono_family = main.mono_family
        self.setWindowTitle("대화 병합")
        self.setModal(True)
        self.player = Player(self)
        self.player.position.connect(self._on_play_pos)
        self.player.stopped.connect(self._on_play_stop)
        self.player.error.connect(self._on_play_error)
        self.entries = []
        self.infos = {}          # 경로 → WavInfo 또는 오류 문자열 (헤더만, NFR-03)
        self.done_keys = set()
        self.cur = -1            # 현재 쌍 번호 (entries)
        self.last_key = None
        self.prep = None         # merge.Prepared (짝이 있을 때)
        self.single = None       # 짝 없는 쌍: 있는 파일 쪽 'rx'/'tx'
        self.single_mono = None  # 짝 없는 쌍의 모노 신호
        self.sig = {}            # 맞춘 신호 {"cust","agent"} (역할 기준)
        self.rate = 8000
        self.offset_rec = 0      # 기록된 보정값
        self.offset_cur = 0      # 파형·재생에 적용한 보정값
        self.agent_rec = merge.DEFAULT_AGENT_SIDE  # 기록된 상담사 파일 (FR-48)
        self.target = "both"
        self.dirty = False
        self._loading = False
        self._syncing = False
        self._line_times = []
        self._picked_line = None
        self._cur_line = None
        self._stop_to_zero = False
        self._restart_at = None
        self.job = None
        self.job_kind = None     # "single" / "rerec" / "batch"
        self._job_wav = False    # 지금 작업이 병합 Wav를 쓰는지 (FR-47)
        self.busy_key = None
        self.last_batch_result = None
        self.result_dialog = None
        self._closing = False
        self._build()
        self._shortcuts()

    # ================= 화면 구성 =================
    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)
        self.title = QLabel("대화 병합", objectName="paneTitle")
        root.addWidget(self.title)
        root.addLayout(self._build_toolbar())
        root.addWidget(self._build_batch_bar())
        body = QHBoxLayout()
        body.setSpacing(8)
        body.addWidget(self._build_pair_list())
        sp = self.split = QSplitter(Qt.Orientation.Vertical, objectName="mergeSplit")
        sp.setChildrenCollapsible(False)
        sp.setHandleWidth(8)
        sp.addWidget(self._build_wave_pane())
        sp.addWidget(self._build_result_pane())
        sp.setStretchFactor(0, 7)
        sp.setStretchFactor(1, 5)
        sp.handle(1).setToolTip("끌어서 파형·결과 영역 높이를 조절합니다")
        self._split_init = True
        body.addWidget(sp, 1)
        root.addLayout(body, 1)
        self.prog = QProgressBar(textVisible=False)
        self.prog.setRange(0, 1000)
        root.addWidget(self.prog)
        foot = QHBoxLayout()
        self.lbl_step = QLabel()
        self.lbl_step.setStyleSheet("font-weight:700;")
        blinker().watch(self.lbl_step, self._working)  # 병합·인식 중에는 단계 글자를 깜박인다 (2026-12-20 사용자 요청)
        self.msg = QLabel(objectName="hint")
        self.msg.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.btn_close = QPushButton("닫기")
        self.btn_close.clicked.connect(self.reject)
        foot.addWidget(self.lbl_step)
        foot.addWidget(self.msg, 1)
        foot.addWidget(self.btn_close)
        root.addLayout(foot)
        for b in self.findChildren(QPushButton) + self.findChildren(QToolButton):
            # Space·Enter가 단축키로 가도록 단추가 키 초점을 가져가지 않게 한다 (8.7)
            if isinstance(b, QPushButton):
                b.setAutoDefault(False)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def _build_toolbar(self):
        h = QHBoxLayout()
        h.setSpacing(8)
        self.btn_run = QPushButton("▶ 대화병합 실행 F5")
        self.btn_run.setProperty("kind", "primary")
        self.btn_run.setMinimumHeight(40)
        self.btn_run.clicked.connect(self.run_or_stop)
        self.btn_rerec = QPushButton("다시 인식")
        self.btn_rerec.setToolTip("두 채널을 새로 인식해 채널 결과와 대화록을 다시 만듭니다 (Ctrl+F5)")
        self.btn_rerec.clicked.connect(self.rerecognize)
        self.btn_batch = QPushButton("전체 쌍 일괄 처리")
        self.btn_batch.setToolTip("폴더 안 모든 쌍을 차례로 처리합니다 (Ctrl+Shift+F5)")
        self.btn_batch.clicked.connect(self.start_batch)
        for b in (self.btn_run, self.btn_rerec, self.btn_batch):
            h.addWidget(b)
        sep = QFrame(objectName="sep")
        sep.setFixedHeight(32)
        h.addWidget(sep)
        h.addWidget(QLabel("상담사 시작 보정"))
        self.offset_edit = OffsetEdit("0")
        self.offset_edit.setFixedWidth(96)
        self.offset_edit.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.offset_edit.setFont(QFont(self.mono_family))
        self.offset_edit.setAccessibleName("상담사 시작 보정 (ms)")
        self.offset_edit.setToolTip("−5000 ~ +5000 사이 정수(ms). ↑↓·휠은 10ms씩. +는 상담사를 뒤로 미룹니다")
        self.offset_edit.textChanged.connect(self._offset_changed)
        h.addWidget(self.offset_edit)
        h.addWidget(QLabel("ms"))
        self.lbl_offset_hint = QLabel("(−5000 ~ +5000)", objectName="hint")
        h.addWidget(self.lbl_offset_hint)
        self.offset_badge = QLabel()
        _badge(self.offset_badge, "warn", "⚠ 보정 변경됨(다시 병합 필요)")
        self.offset_badge.hide()
        h.addWidget(self.offset_badge)
        h.addLayout(self._build_agent_option())
        self.side_badge = QLabel()
        _badge(self.side_badge, "warn", "⚠ 화자 지정 변경됨(다시 병합 필요)")
        self.side_badge.hide()
        h.addWidget(self.side_badge)
        sep2 = QFrame(objectName="sep")
        sep2.setFixedHeight(32)
        h.addWidget(sep2)
        h.addLayout(self._build_wav_options())
        h.addStretch(1)
        v = QVBoxLayout()
        v.setSpacing(2)
        lab = QLabel("리얼타임 페이싱")
        lab.setStyleSheet("font-size:13px; color:#464c53;")
        self.pacing = QComboBox()
        main_pacing = getattr(self.main, "pacing", None)
        if main_pacing is not None:  # 메인 창 도구 모음과 같은 설정값 (FR-28)
            self.pacing.addItems([main_pacing.itemText(i) for i in range(main_pacing.count())])
            self.pacing.setCurrentIndex(main_pacing.currentIndex())
            self.pacing.setToolTip(main_pacing.toolTip())
            self.pacing.currentIndexChanged.connect(main_pacing.setCurrentIndex)
            main_pacing.currentIndexChanged.connect(self.pacing.setCurrentIndex)
        v.addWidget(lab)
        v.addWidget(self.pacing)
        h.addLayout(v)
        return h

    def _build_wav_options(self):
        """병합 Wav 생성 옵션 (FR-47): [☑ 병합 Wav 생성] 위, [모노 | 스테레오] 아래. 값은 config.local.json에 저장한다.
        한 쌍 [대화병합 실행]과 [전체 쌍 일괄 처리]가 이 값을 쓴다([다시 인식]은 병합 Wav를 쓰지 않음)."""
        opts = config.merge_options(getattr(self.main, "cfg", None) or {})
        v = QVBoxLayout()
        v.setSpacing(2)
        self.chk_wav = QCheckBox("병합 Wav 생성")
        self.chk_wav.setStyleSheet("font-size:13px;")
        self.chk_wav.setChecked(opts["make_wav"])
        self.chk_wav.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Space가 재생 단축키로 가게 한다 (8.7)
        self.chk_wav.setToolTip("끄면 .merge.wav를 만들지 않고 대화록(.merge.stt.txt·.merge.stt.json)만 저장합니다. "
                                "이미 있는 .merge.wav는 그대로 둡니다")
        self.chk_wav.toggled.connect(self._wav_option_changed)
        v.addWidget(self.chk_wav)
        seg = QHBoxLayout()
        seg.setSpacing(0)
        grp = self.wav_ch_group = QButtonGroup(self)
        self.wav_ch = {}
        for name, label, tip in (("mono", "모노", "고객 + 상담사를 한 채널로 더해 저장합니다(넘치는 표본만 자름)"),
                                 ("stereo", "스테레오", "L = 고객(rx), R = 상담사(tx) 2채널로 저장합니다")):
            b = QPushButton(label)
            b.setCheckable(True)
            b.setProperty("kind", "toggle")
            b.setToolTip(tip)
            b.setAccessibleName(f"병합 Wav {label}")
            grp.addButton(b)
            seg.addWidget(b)
            self.wav_ch[name] = b
            b.clicked.connect(self._wav_option_changed)
        self.wav_ch[opts["wav_channels"]].setChecked(True)
        v.addLayout(seg)
        return v

    def _build_agent_option(self):
        """화자 지정 옵션 (FR-48): '상담사 파일' 위, [tx | rx] 아래. 기본 tx(= 상담사, rx = 고객). config.local.json에 저장하고
        한 쌍 [대화병합 실행]·[다시 인식]·[전체 쌍 일괄 처리]가 모두 현재 값을 쓴다."""
        opts = config.merge_options(getattr(self.main, "cfg", None) or {})
        v = QVBoxLayout()
        v.setSpacing(2)
        lab = QLabel("상담사 파일")
        lab.setStyleSheet("font-size:13px; color:#464c53;")
        lab.setToolTip("화자분리 파일 중 어느 쪽이 상담사인지 정합니다. tx = 상담사이면 rx = 고객입니다")
        v.addWidget(lab)
        seg = QHBoxLayout()
        seg.setSpacing(0)
        self.agent_group = QButtonGroup(self)
        self.agent_btn = {}
        for side in merge.AGENT_SIDES:
            other = merge.role_sides(side)["cust"]
            b = QPushButton(side)
            b.setCheckable(True)
            b.setProperty("kind", "toggle")
            b.setToolTip(f"{side} = 상담사, {other} = 고객. 상담사 시작 보정은 {side} 파일에 적용하고 "
                         "스테레오는 L = 고객, R = 상담사로 저장합니다"
                         + (" (기본)" if side == merge.DEFAULT_AGENT_SIDE else ""))
            b.setAccessibleName(f"상담사 파일 {side}")
            self.agent_group.addButton(b)
            seg.addWidget(b)
            self.agent_btn[side] = b
            b.clicked.connect(self._agent_side_changed)
        self.agent_btn[opts["agent_side"]].setChecked(True)
        self._agent_shown = opts["agent_side"]
        v.addLayout(seg)
        return v

    def agent_side(self):
        """현재 상담사 파일 'tx'/'rx' (FR-48)."""
        return "rx" if self.agent_btn["rx"].isChecked() else "tx"

    def sides(self):
        """역할 → 파일 쪽 {"cust": ..., "agent": ...} (현재 화자 지정)."""
        return merge.role_sides(self.agent_side())

    def merge_options(self):
        """config.local.json에 저장할 대화 병합 옵션 전체 (FR-47, FR-48)."""
        return {**self.wav_options(), "agent_side": self.agent_side()}

    def _save_options(self):
        cfg = getattr(self.main, "cfg", None)
        if cfg is not None:
            cfg["merge"] = self.merge_options()
            self.main._save_cfg()

    def set_agent_side(self, side):
        """상담사 파일 고르기(시험·단축 호출용). 단추를 누른 것과 같다."""
        b = self.agent_btn.get(side)
        if b is not None and b.isEnabled():
            b.click()

    def _agent_side_changed(self, *_):
        """상담사 파일을 바꾸면 저장하고, 파형·재생·결과 탭을 바뀐 역할로 다시 보인다(결과 파일은 바꾸지 않음)."""
        a = self.agent_side()
        if a == self._agent_shown:
            return
        self._agent_shown = a
        self._save_options()
        playing = self.player.is_playing()
        pos = self._playhead()
        self._show_signals()
        self._load_channel_tabs()
        if playing:  # 바뀐 역할(보정 대상)로 같은 위치에서 이어 재생 (FR-42)
            self._restart_at = self.player.current() or pos or 0.0
            self.player.stop()
        s = merge.role_sides(a)
        self.message(f"상담사 파일 {s['agent']} · 고객 파일 {s['cust']} · 다음 처리부터 적용합니다")
        self._update_offset_badge()
        self._update_controls()

    def wav_options(self):
        """현재 병합 Wav 옵션 {"make_wav": bool, "wav_channels": "mono"|"stereo"}."""
        return {"make_wav": self.chk_wav.isChecked(),
                "wav_channels": "stereo" if self.wav_ch["stereo"].isChecked() else "mono"}

    def wav_channels(self):
        """작업에 넘길 병합 Wav 채널 수: 0 만들지 않음 / 1 모노 / 2 스테레오."""
        o = self.wav_options()
        return merge.WAV_CHANNELS[o["wav_channels"]] if o["make_wav"] else 0

    def _wav_option_changed(self, *_):
        self._save_options()
        self._update_controls()

    def _build_batch_bar(self):
        bar = self.batch_bar = QFrame(objectName="batchBar")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        h = QHBoxLayout(bar)
        h.setContentsMargins(12, 6, 12, 6)
        h.setSpacing(10)
        lab = QLabel("● 일괄 처리 중")
        lab.setStyleSheet(f"font-weight:700; color:{C['info-60']};")
        h.addWidget(lab)
        self.lbl_batch_n = QLabel("전체 0 / 0쌍")
        h.addWidget(self.lbl_batch_n)
        self.batch_prog = QProgressBar(textVisible=False)
        self.batch_prog.setFixedWidth(200)
        self.batch_prog.setRange(0, 1000)
        h.addWidget(self.batch_prog)
        self.lbl_batch_key = QLabel()
        self.lbl_batch_key.setFont(QFont(self.mono_family))
        h.addWidget(self.lbl_batch_key)
        self.lbl_batch_stage = QLabel()
        h.addWidget(self.lbl_batch_stage)
        self.ch_prog = QProgressBar(textVisible=False)
        self.ch_prog.setFixedWidth(140)
        self.ch_prog.setRange(0, 1000)
        h.addWidget(self.ch_prog)
        self.lbl_ch_pct = QLabel("0%")
        h.addWidget(self.lbl_ch_pct)
        hint = QLabel("처리 중에도 파형 보기·재생은 됩니다", objectName="hint")
        hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        h.addWidget(hint, 1)
        self.btn_stop = QPushButton("■ 중지")
        self.btn_stop.setProperty("kind", "danger")
        self.btn_stop.clicked.connect(self.stop_job)
        h.addWidget(self.btn_stop)
        bar.hide()
        return bar

    def _build_pair_list(self):
        f = QFrame(objectName="pane")
        f.setFixedWidth(300)
        v = QVBoxLayout(f)
        v.setContentsMargins(10, 8, 10, 8)
        v.setSpacing(6)
        v.addWidget(QLabel("쌍 목록", objectName="paneTitle"))
        self.lbl_src = QLabel(objectName="paneSub")
        self.lbl_src.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        v.addWidget(self.lbl_src)
        flt = QHBoxLayout()
        self.search = QLineEdit(placeholderText="원본이름 검색")
        self.search.textChanged.connect(self._filter)
        self.flt_state = QComboBox()
        self.flt_state.addItems(FILTERS)
        self.flt_state.currentIndexChanged.connect(self._filter)
        flt.addWidget(self.search, 1)
        flt.addWidget(self.flt_state)
        v.addLayout(flt)
        self.pair_list = QListWidget()
        self.pair_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)  # 300px 안에서 끝을 …로 줄인다
        self.pair_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.pair_list.itemClicked.connect(self._on_item_clicked)
        self.pair_list.itemActivated.connect(self._on_item_clicked)
        v.addWidget(self.pair_list, 1)
        nav = QHBoxLayout()
        self.btn_prev = QPushButton("◀ 이전")
        self.btn_prev.setToolTip("이전 쌍 (PgUp)")
        self.btn_prev.clicked.connect(self.prev_pair)
        self.btn_next = QPushButton("다음 ▶")
        self.btn_next.setToolTip("다음 쌍 (PgDn)")
        self.btn_next.clicked.connect(self.next_pair)
        nav.addWidget(self.btn_prev)
        nav.addWidget(self.btn_next)
        v.addLayout(nav)
        self.lbl_sum = QLabel(objectName="hint")
        self.lbl_sum.setWordWrap(True)
        v.addWidget(self.lbl_sum)
        return f

    def _build_wave_pane(self):
        f = QFrame(objectName="pane")
        v = QVBoxLayout(f)
        v.setContentsMargins(1, 1, 1, 1)
        v.setSpacing(0)
        head = QWidget(objectName="paneHead")
        hh = QHBoxLayout(head)
        hh.setContentsMargins(10, 6, 10, 6)
        hh.setSpacing(6)
        hh.addWidget(QLabel("대화 파형", objectName="paneTitle"))
        grp = QButtonGroup(self)
        tg = QHBoxLayout()
        tg.setSpacing(0)
        self.tg = {}
        for i, t in enumerate(merge.TARGETS):
            b = QPushButton(TARGET_NAMES[t])
            b.setCheckable(True)
            b.setProperty("kind", "toggle")
            b.setToolTip(f"재생 대상: {TARGET_NAMES[t]} (Ctrl+{i + 1})")
            grp.addButton(b)
            tg.addWidget(b)
            self.tg[t] = b
            b.clicked.connect(self._on_target_clicked)
        self.tg["both"].setChecked(True)
        hh.addLayout(tg)
        self.btn_play = QPushButton("▶ 재생")
        self.btn_play.setProperty("kind", "primary")
        self.btn_play.setToolTip("재생 / 일시정지 (Space)")
        self.btn_play.clicked.connect(self.toggle_play)
        stop = QPushButton("■ 정지")
        stop.setToolTip("정지하고 처음으로")
        stop.clicked.connect(self.stop_play)
        hh.addWidget(self.btn_play)
        hh.addWidget(stop)
        self.lcd = QLabel("00:00:00.0", objectName="lcd")
        hh.addWidget(self.lcd)
        self.view_badge = QLabel()
        self.view_badge.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        _badge(self.view_badge, "none", "보기 -")
        hh.addWidget(self.view_badge, 1)
        for text, slot, tip in (("확대", self.zoom_in, "두 파형 함께 확대 (Shift+↑)"), ("축소", self.zoom_out, "두 파형 함께 축소 (Shift+↓)"),
                                ("전체", self.zoom_all, "전체 보기 (Shift+A)")):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            hh.addWidget(b)
        v.addWidget(head)
        self.waves, self.tags, self.wave_stack, self.missing = {}, {}, {}, {}
        for role in ROLES:  # ① 고객(위) ② 상담사(아래). 키는 역할이다 (FR-48)
            tag = QLabel(objectName="spkTag")
            tag.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            self.tags[role] = tag
            v.addWidget(tag)
            w = WaveformView(selectable=False, mono_family=self.mono_family)
            w.setMinimumHeight(70)
            w.wave_color = QColor(SPEAKER_COLOR[role])
            w.playheadMoved.connect(self._on_wave_click)
            self.waves[role] = w
            miss = QLabel(objectName="missing")
            miss.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.missing[role] = miss
            st = QStackedWidget()
            st.addWidget(w)
            st.addWidget(miss)
            self.wave_stack[role] = st
            v.addWidget(st, 1)
        self.waves["cust"].viewChanged.connect(self._sync_from_cust)
        self.waves["agent"].viewChanged.connect(self._sync_from_agent)
        self.overview = MergeOverview(self.waves)
        v.addWidget(self.overview)
        return f

    def _build_result_pane(self):
        f = QFrame(objectName="pane")
        v = QVBoxLayout(f)
        v.setContentsMargins(1, 1, 1, 1)
        v.setSpacing(0)
        head = QWidget(objectName="paneHead")
        hh = QHBoxLayout(head)
        hh.setContentsMargins(10, 6, 10, 6)
        hh.addWidget(QLabel("결과", objectName="paneTitle"))
        self.res_badge = QLabel()
        _badge(self.res_badge, "none", "○ 결과 없음")
        hh.addWidget(self.res_badge)
        hh.addStretch(1)
        self.btn_save = QPushButton("저장")
        self.btn_save.setProperty("kind", "primary")
        self.btn_save.setToolTip("고친 대화록 저장 (Ctrl+S)")
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self.save_dialog)
        hh.addWidget(self.btn_save)
        v.addWidget(head)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.dialog_text = DialogEdit(objectName="stt")
        self.dialog_text.setPlaceholderText(NO_RESULT)
        self.dialog_text.textChanged.connect(self._dialog_edited)
        self.dialog_text.viewport().installEventFilter(self)
        self.highlighter = SpeakerHighlighter(self.dialog_text.document(), self.mono_family)
        self.tabs.addTab(self.dialog_text, "대화록")
        self.ch_text, self.ch_path, self.ch_note = {}, {}, {}
        for role in ROLES:  # [고객 인식]·[상담사 인식]: 그 역할로 지정된 파일의 채널 결과를 보인다 (FR-48)
            w = QWidget()
            wv = QVBoxLayout(w)
            wv.setContentsMargins(0, 0, 0, 0)
            wv.setSpacing(0)
            note = QLabel(objectName="readOnlyNote")
            note.setWordWrap(True)
            wv.addWidget(note)
            t = QPlainTextEdit(objectName="stt", readOnly=True)
            t.setStyleSheet(f"QPlainTextEdit#stt {{ background: {C['gray-5']}; }}")
            t.setPlaceholderText("아직 인식 결과가 없습니다. [대화병합 실행] 때 인식해 이 파일로 저장합니다.")
            wv.addWidget(t, 1)
            p = QLabel(objectName="hint")
            p.setContentsMargins(12, 4, 12, 4)
            p.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            wv.addWidget(p)
            self.ch_text[role], self.ch_path[role], self.ch_note[role] = t, p, note
            self.tabs.addTab(w, f"{ROLE_NAME[role]} 인식")
        v.addWidget(self.tabs, 1)
        foot = QWidget(objectName="paneFoot")
        foot.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        fh = QHBoxLayout(foot)
        fh.setContentsMargins(12, 4, 12, 4)
        self.lbl_res_path = QLabel()
        self.lbl_res_path.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        fh.addWidget(self.lbl_res_path, 1)
        fh.addWidget(QLabel("UTF-8 · 발화마다 한 줄 · 줄을 누르면 그 시각으로 이동"))
        v.addWidget(foot)
        return f

    def _shortcuts(self):
        keys = (("F5", self.run_or_stop), ("Ctrl+F5", self.rerecognize), ("Ctrl+Shift+F5", self.start_batch),
                ("Ctrl+S", self.save_dialog), ("Space", self.toggle_play),
                ("Ctrl+1", self._target_both), ("Ctrl+2", self._target_cust), ("Ctrl+3", self._target_agent),
                ("Left", self._nudge_back), ("Right", self._nudge_fwd), ("Shift+Left", self._nudge_back1), ("Shift+Right", self._nudge_fwd1),
                ("Shift+Up", self.zoom_in), ("Shift+Down", self.zoom_out), ("Shift+A", self.zoom_all), ("Shift+S", self.zoom_utterance),
                ("Ctrl+Up", self.vzoom_in), ("Ctrl+Down", self.vzoom_out), ("PgUp", self.prev_pair), ("PgDown", self.next_pair),
                ("Ctrl+Tab", self.next_tab), ("Ctrl+Shift+Tab", self.prev_tab), ("F1", self.show_help))
        self._sc = {}
        for key, slot in keys:
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(slot)
            self._sc[key] = sc

    # ================= 열기·쌍 목록 =================
    def _working(self):
        return self.job is not None

    def open_for(self, prefer_key=None):
        """메인 창이 부른다: 원본 폴더의 쌍을 다시 읽고, prefer_key(D-08) → 마지막 쌍 → 첫 쌍 순으로 고른 뒤 모달로 연다."""
        f = self.main.folders
        self.lbl_src.setText(f.src)
        self.lbl_src.setToolTip(f.src)
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.entries = merge.find_pairs(f.src)
            self.infos = {}
            for e in self.entries:
                for p in (e.rx, e.tx):
                    if p is not None:
                        try:
                            self.infos[p] = wavio.read_info(p)
                        except (wavio.UnsupportedWav, OSError) as ex:
                            self.infos[p] = str(ex)
            self.done_keys = paths.merge_done_keys(f)
        finally:
            QGuiApplication.restoreOverrideCursor()
        self.dirty = False
        self._fill_list()
        keys = [e.key.lower() for e in self.entries]
        pick = next((k for k in (prefer_key, self.last_key) if k and k.lower() in keys), None)
        self.cur = -1
        self._resize()
        self.open()
        if self._split_init:
            self._split_init = False
            self.layout().activate()
            total = sum(self.split.sizes())
            self.split.setSizes([total * 7 // 12, total - total * 7 // 12])
        if self.entries:
            self.load_pair(keys.index(pick.lower()) if pick else 0)
        else:
            self._clear()
            self.message("원본 음성 폴더에 _rx.wav / _tx.wav 쌍이 없습니다.", error=True)
        conflict = paths.merge_conflict_message(f)
        if conflict:
            self.message(conflict + " 대화 병합 저장·일괄 처리를 하지 않습니다. [저장 폴더]에서 바꾸세요.", error=True)
        self._update_controls()

    def _resize(self):
        scr = (self.main.screen() or QGuiApplication.primaryScreen()).availableGeometry()
        w, h = min(1392, scr.width() - 48), min(852, scr.height() - 48)
        self.setMinimumSize(min(1200, w), min(760, h))
        self.resize(max(w, self.minimumWidth()), max(h, self.minimumHeight()))

    def _entry(self):
        return self.entries[self.cur] if 0 <= self.cur < len(self.entries) else None

    def state_of(self, e):
        if e.key == self.busy_key:
            return "busy"
        if not e.complete:
            return "nopair"
        return "done" if e.key.lower() in self.done_keys else "todo"

    def _duration(self, e):
        ds = [self.infos[p].duration for p in (e.rx, e.tx) if p is not None and isinstance(self.infos.get(p), wavio.WavInfo)]
        return max(ds) if ds else None

    def _fill_list(self):
        self.pair_list.clear()
        for i, e in enumerate(self.entries):
            it = QListWidgetItem()
            it.setData(Qt.ItemDataRole.UserRole, i)
            self.pair_list.addItem(it)
            self._item_text(i)
        self._filter()

    def _item_text(self, i):
        it = self.pair_list.item(i)
        if it is None:
            return
        e = self.entries[i]
        st = self.state_of(e)
        d = self._duration(e)
        dur = f"{d:.1f}초" if d is not None else "읽기 불가"
        if st == "done":
            sym, line2, color = "✔", f"병합 완료 · 보정 {fmt_ms(paths.merge_offset(self.main.folders, e.key))}", C["success-60"]
        elif st == "nopair":
            sym, line2, color = "⚠", f"짝 없음 · _{e.missing}.wav 없음", C["warning-60"]
        elif st == "busy":
            sym, line2, color = "●", "처리 중", C["primary-50"]
        else:
            off = paths.merge_offset(self.main.folders, e.key)  # 중지·실패해도 맞춘 보정값은 남는다 (ND-1)
            sym, line2, color = "○", "미처리" + (f" · 보정 {fmt_ms(off)}" if off else ""), C["gray-50"]
        it.setText(f"{sym}  {e.key}   {dur}\n     {line2}")
        it.setForeground(QColor(color) if st != "todo" else QColor(C["gray-90"]))
        it.setToolTip(f"{e.key} · {line2}")
        it.setData(Qt.ItemDataRole.UserRole + 1, st)

    def _refresh_list(self):
        self.done_keys = paths.merge_done_keys(self.main.folders)
        for i in range(len(self.entries)):
            self._item_text(i)
        self._filter()

    def _filter(self):
        q = self.search.text().strip().lower()
        mode = self.flt_state.currentIndex()
        want = {1: ("todo", "busy"), 2: ("done",), 3: ("nopair",)}.get(mode)
        for i in range(self.pair_list.count()):
            it = self.pair_list.item(i)
            e = self.entries[i]
            st = it.data(Qt.ItemDataRole.UserRole + 1)
            it.setHidden(bool((q and q not in e.key.lower()) or (want and st not in want)))
        states = [self.state_of(e) for e in self.entries]
        self.lbl_sum.setText(f"전체 {len(states)}쌍 · ✔ 완료 {states.count('done')} · ○ 미처리 {states.count('todo') + states.count('busy')}"
                             f" · ⚠ 짝 없음 {states.count('nopair')}")

    def _visible_rows(self):
        return [i for i in range(self.pair_list.count()) if not self.pair_list.item(i).isHidden()]

    def _on_item_clicked(self, it):
        i = it.data(Qt.ItemDataRole.UserRole)
        if i != self.cur:
            self.select_pair(i)

    def select_pair(self, i):
        """쌍 고르기 (FR-33): 처리 중에는 바꿀 수 없고, 대화록을 고쳤으면 저장 여부를 묻는다."""
        if self.job is not None:
            self.pair_list.setCurrentRow(self.cur)
            return False
        if not self.confirm_dirty():
            self.pair_list.setCurrentRow(self.cur)
            return False
        self.load_pair(i)
        return True

    def _step(self, d):
        rows = self._visible_rows()
        if not rows or self.job is not None:
            return
        if self.cur in rows:
            k = (rows.index(self.cur) + d) % len(rows)
        else:
            k = 0 if d > 0 else len(rows) - 1
        if rows[k] != self.cur:
            self.select_pair(rows[k])

    def prev_pair(self):
        self._step(-1)

    def next_pair(self):
        self._step(1)

    # ================= 쌍 불러오기 =================
    def _clear(self):
        self.prep, self.single, self.single_mono, self.sig = None, None, None, {}
        for role in ROLES:
            self.waves[role].set_audio(None, 8000)
            self.wave_stack[role].setCurrentIndex(0)
            self.tags[role].setText("")
        self.title.setText("대화 병합")
        self._set_dialog_text("")
        for role in ROLES:
            self.ch_text[role].setPlainText("")
            self.ch_path[role].setText("")
        _badge(self.res_badge, "none", "○ 결과 없음")
        self.overview.update()

    def load_pair(self, i):
        self.player.stop()
        self.cur = i
        e = self.entries[i]
        self.last_key = e.key
        self.pair_list.setCurrentRow(i)
        self.title.setText(f"대화 병합  {e.key} ({i + 1} / {len(self.entries)}쌍)")
        self.setWindowTitle(f"대화 병합 — {e.key}")
        self.prep, self.single, self.single_mono, self.sig = None, None, None, {}
        self.offset_rec = paths.merge_offset(self.main.folders, e.key) if e.complete else 0
        self.agent_rec = paths.merge_agent_side(self.main.folders, e.key) if e.complete else merge.DEFAULT_AGENT_SIDE
        self._loading = True
        self.offset_edit.setText(str(self.offset_rec))
        self._loading = False
        self.offset_cur = self.offset_rec
        err = ""
        try:
            if e.complete:
                rx_a, tx_a = merge.read_pair(e)
                self.prep = merge.prepare(rx_a, tx_a)
                self.rate = self.prep.rate
            else:
                side = "rx" if e.rx is not None else "tx"
                a = wavio.read(getattr(e, side))
                self.single = side
                self.rate = a.rate
                self.single_mono = merge.to_mono(a.samples)
        except (wavio.UnsupportedWav, OSError) as ex:
            err = str(ex)
            self.prep, self.single, self.single_mono, self.sig = None, None, None, {}
        self._show_signals(reset_view=True)
        self._load_results()
        self.lcd.setText(fmt_lcd(0))
        if err:
            self.message(f"{e.key}: 읽을 수 없는 쌍입니다 ({err})", error=True)
        elif not e.complete:
            self.message(f"{e.key}: 짝 없음 · {e.key}_{e.missing}.wav 파일이 없습니다. 일괄 처리에서는 건너뜁니다.")
        else:
            self.message(f"{e.key} 불러옴")
        self._update_offset_badge()
        self._update_controls()

    def _show_signals(self, reset_view=False):
        """현재 보정값으로 맞춘 신호를 두 파형에 넣는다. 보기·재생 위치는 유지한다(reset_view면 전체 보기)."""
        e = self._entry()
        sides = self.sides()
        if self.prep is not None:  # 보정은 상담사로 지정된 파일에 적용한다 (FR-34, FR-48)
            cust, agent = merge.apply_offset(self.prep, self.offset_cur, self.agent_side())
            self.sig = {"cust": cust, "agent": agent}
        elif self.single is not None:
            self.sig = {merge.side_role(self.single, self.agent_side()): self.single_mono}
        main = self._main_wave()
        keep = None if reset_view else (main.view if main.duration else None, self._playhead())
        for role in ROLES:
            w = self.waves[role]
            x = self.sig.get(role)
            side = sides[role]
            path = getattr(e, side) if e else None
            if x is None:
                w.set_audio(None, self.rate)
                self.missing[role].setText(f"⚠ 짝 없음 · {e.key}_{side}.wav 파일이 없습니다" if e and path is None
                                           else "파일을 읽을 수 없습니다")
                self.wave_stack[role].setCurrentIndex(1 if e else 0)
            else:
                w.set_audio(x, self.rate)
                self.wave_stack[role].setCurrentIndex(0)
        if keep and keep[0]:
            self._set_view(*keep[0])
        if keep and keep[1] is not None:
            self._set_playhead(keep[1])
        self._update_tags()
        self.overview.update()

    def _update_tags(self):
        e = self._entry()
        sides = self.sides()
        for role in ROLES:  # 라벨에 역할과 실제 파일 쪽을 함께 쓴다 (FR-48)
            side = sides[role]
            path = getattr(e, side) if e else None
            parts = [f"<b style='color:{SPEAKER_TEXT[role]}'>{ROLE_NO[role]} {ROLE_NAME[role]}</b> {side} · {ROLE_CH[role]}"]
            if path is None:
                parts.append("파일 없음")
            else:
                parts.append(path.name)
                info = self.infos.get(path)
                if isinstance(info, wavio.WavInfo):
                    parts.append(f"{info.rate} Hz · {info.bits} bit · {wavio.channel_name(info.channels)}")
            if role == "agent" and self.prep is not None:
                parts.append(f"보정 {fmt_ms(self.offset_cur)}")
            muted = self.target not in ("both", role)
            if muted:
                parts.append("소리 끔")
            self.tags[role].setText(" · ".join(parts))
            c = QColor(SPEAKER_COLOR[role])
            if muted:
                c.setAlpha(77)  # 재생 대상에서 빠진 채널은 30%로 흐리게 + "소리 끔" 글자
            self.waves[role].wave_color = c
            self.waves[role].update()
        self.overview.update()

    def _load_results(self):
        e = self._entry()
        f = self.main.folders
        if e is None:
            return
        txt = paths.read_text(paths.merge_txt_path(f, e.key)) if e.complete else None
        self._set_dialog_text(txt or "")
        st = self.state_of(e)
        if not e.complete:
            self.dialog_text.setPlaceholderText(f"⚠ 짝 없음 · {e.key}_{e.missing}.wav 파일이 없어 병합할 수 없습니다. 일괄 처리에서는 건너뜁니다.")
            _badge(self.res_badge, "warn", "⚠ 짝 없음")
        elif st == "done":
            self.dialog_text.setPlaceholderText("문장 없음 · 두 채널 모두 인식된 단어가 없습니다")
            rec = paths.load_merge_record(f, e.key) or {}
            note = " · 문장 없음" if not (txt or "").strip() else ""
            if txt is not None and txt != dialog.to_text(rec.get("utterances") or []) and not note:
                note = " · 고쳐 저장함"
            _badge(self.res_badge, "ok", f"✓ 병합 완료 · 보정 {self.offset_rec}ms{note}")
        else:
            _badge(self.res_badge, "none", "○ 결과 없음")
        try:
            self.lbl_res_path.setText(f"{paths.merge_txt_path(f, e.key)}")
        except ValueError:
            self.lbl_res_path.setText("")
        self._load_channel_tabs()

    def _load_channel_tabs(self):
        """[고객 인식]·[상담사 인식] 탭과 미처리 쌍의 채널 결과 안내. 역할에 지정된 파일의 결과를 읽는다 (FR-36, FR-48).
        대화록 글자는 건드리지 않으므로 화자 지정을 바꿀 때 고치던 대화록이 지워지지 않는다."""
        e = self._entry()
        if e is None:
            return
        f = self.main.folders
        sides = self.sides()
        if e.complete and self.state_of(e) != "done":
            have = []
            for role in ROLES:
                s, _ = paths.channel_result(f, getattr(e, sides[role]).stem)
                have.append(f"{ROLE_NAME[role]}({sides[role]}) "
                            f"{'✓ 있음' if s == 'words' else '⚠ 단어 시간 없음' if s == 'nowords' else '○ 없음'}")
            self.dialog_text.setPlaceholderText(f"{NO_RESULT}\n\n채널 인식 결과: {' · '.join(have)}")
        for role in ROLES:
            side = sides[role]
            path = getattr(e, side)
            name = path.name if path is not None else f"{e.key}_{side}.wav"
            self.ch_note[role].setText(f"ⓘ 읽기 전용 · {ROLE_NAME[role]}({side}) 채널 인식 결과(메인 창과 같은 파일)입니다. "
                                       f"수정은 메인 창에서 {name}을(를) 열어 ② 원본 음성인식 결과에서 합니다.")
            if path is None:
                self.ch_text[role].setPlainText("")
                self.ch_path[role].setText("파일 없음")
                continue
            t = paths.read_text(paths.full_stt_path(f, path.stem))
            self.ch_text[role].setPlainText(t or "")
            s, _ = paths.channel_result(f, path.stem)
            self.ch_path[role].setText(f"{paths.full_stt_path(f, path.stem)}" + (" · ⚠ 단어 시간(.stt.json) 없음" if s == "nowords" else ""))

    def _set_dialog_text(self, text):
        self._loading = True
        self.dialog_text.setPlainText(text)
        self._loading = False
        self.dirty = False
        self._picked_line = None
        self._cur_line = None
        self._parse_lines()
        self._highlight(None)
        self.btn_save.setEnabled(False)

    def _parse_lines(self):
        self._line_times = [dialog.line_time(b) for b in self.dialog_text.toPlainText().split("\n")]

    # ================= 보정 =================
    def _offset_changed(self, text):
        if self._loading:
            return
        v = merge.valid_offset(text)
        bad = v is None
        self.offset_edit.setProperty("error", bad)
        self.offset_edit.style().unpolish(self.offset_edit)
        self.offset_edit.style().polish(self.offset_edit)
        self.lbl_offset_hint.setText("−5000 ~ +5000 사이 정수만 입력" if bad else "(−5000 ~ +5000)")
        self.lbl_offset_hint.setStyleSheet(f"color:{C['danger-60']}; font-weight:700;" if bad else "")
        if not bad and v != self.offset_cur and self.prep is not None:
            playing = self.player.is_playing()
            pos = self._playhead()
            self.offset_cur = v
            self._show_signals()
            if playing:  # 바뀐 보정값으로 같은 위치에서 이어 재생 (FR-42)
                self._play_from(pos or 0.0)
        self._update_offset_badge()
        self._update_controls()

    def offset_value(self):
        return merge.valid_offset(self.offset_edit.text())

    def _update_offset_badge(self, announce=True):
        """병합 완료한 쌍에서 보정값·화자 지정이 기록과 다르면 배지로 알린다. 완료 상태(✔)는 그대로 둔다 (FR-34, FR-48)."""
        e = self._entry()
        v = self.offset_value()
        done = e is not None and self.state_of(e) == "done"
        changed = done and v is not None and v != self.offset_rec
        a = self.agent_side()
        side_changed = done and a != self.agent_rec
        # 둘 다 바뀌면 배지 하나로 합쳐 도구 모음 최소 폭(NFR-07, 1200px 이하)을 지킨다
        self.offset_badge.setVisible(changed)
        self.offset_badge.setText("⚠ 보정·화자 지정 변경됨(다시 병합 필요)" if changed and side_changed
                                  else "⚠ 보정 변경됨(다시 병합 필요)")
        self.side_badge.setVisible(side_changed and not changed)
        tips = []
        if changed:
            tips.append(f"보정 기록값 {self.offset_rec}ms → 현재 {v}ms.")
        if side_changed:
            tips.append(f"화자 지정 기록: 상담사 = {self.agent_rec} 파일 → 현재: 상담사 = {a} 파일.")
        tip = " ".join(tips) + " [대화병합 실행]으로 다시 병합해야 파일에 반영됩니다"
        self.offset_badge.setToolTip(tip)
        self.side_badge.setToolTip(tip)
        if announce and (changed or side_changed):
            what = []
            if changed:
                what.append(f"보정 변경됨 · 기록값 {self.offset_rec}ms → 현재 {v}ms")
            if side_changed:
                what.append(f"화자 지정 변경됨 · 기록 상담사 {self.agent_rec} → 현재 상담사 {a}")
            self.message(" · ".join(what) + " · [대화병합 실행]으로 다시 병합해야 파일에 반영됩니다")

    # ================= 파형·재생 =================
    def _sync_from_cust(self, a, b):
        self._sync(self.waves["agent"], a, b)

    def _sync_from_agent(self, a, b):
        self._sync(self.waves["cust"], a, b)

    def _sync(self, other, a, b):
        """한쪽에서 확대·스크롤하면 다른 쪽도 같은 시간 범위를 보인다 (FR-41)."""
        if not self._syncing:
            self._syncing = True
            try:
                if other.duration:
                    other.set_view(a, b)
            finally:
                self._syncing = False
        total = max(w.duration for w in self.waves.values())
        _badge(self.view_badge, "none", f"보기 {a:.3f} ~ {b:.3f}초 / 전체 {total:.3f}초")
        self.overview.update()

    def _main_wave(self):
        return max(self.waves.values(), key=lambda w: w.duration)

    def _set_view(self, a, b):
        self._main_wave().set_view(a, b)

    def _playhead(self):
        return self._main_wave().playhead

    def _set_playhead(self, t):
        for w in self.waves.values():
            if w.duration:
                w.set_playhead(t)
        self.lcd.setText(fmt_lcd(t or 0))
        self.overview.update()

    def zoom_in(self):
        w = self._main_wave()
        a, b = w.view
        w.zoom_at(w.playhead if w.playhead is not None and a <= w.playhead <= b else (a + b) / 2, 0.6)

    def zoom_out(self):
        w = self._main_wave()
        a, b = w.view
        w.zoom_at((a + b) / 2, 1 / 0.6)

    def zoom_all(self):
        self._main_wave().zoom_all()

    def vzoom_in(self):
        for w in self.waves.values():
            w.set_vzoom(w.vzoom * 1.5)

    def vzoom_out(self):
        for w in self.waves.values():
            w.set_vzoom(w.vzoom / 1.5)

    def zoom_utterance(self):
        """고른 발화 맞춤(D-07): 누른 줄 또는 재생 중 강조된 줄의 시작 ~ 다음 발화 시작."""
        k = self._picked_line if self._picked_line is not None else self._cur_line
        if k is None or k >= len(self._line_times) or self._line_times[k] is None:
            return
        t0 = self._line_times[k]
        nxt = [t for t in self._line_times[k + 1:] if t is not None and t > t0]
        t1 = nxt[0] if nxt else self._main_wave().duration
        pad = max(0.2, (t1 - t0) * 0.05)
        self._set_view(t0 - pad, t1 + pad)

    def _signal(self):
        if self.prep is not None:
            return merge.play_signal(self.sig["cust"], self.sig["agent"], self.target)
        if self.single is not None:
            return self.single_mono[:, None]
        return None

    def _play_from(self, t):
        x = self._signal()
        if x is None:
            return False
        dur = len(x) / self.rate
        if t >= dur - 0.01:
            t = 0.0
        ok = self.player.play("merge", x, self.rate, t)
        self.btn_play.setText("❚❚ 일시정지" if ok else "▶ 재생")
        return ok

    def toggle_play(self):
        if self.player.is_playing():
            self.player.stop()  # 일시정지: 위치 유지 (D-05)
            return
        self._play_from(self._playhead() or 0.0)

    def stop_play(self):
        """■ 정지: 재생 위치를 처음(0)으로 (D-05)."""
        if self.player.is_playing():
            self._stop_to_zero = True
            self.player.stop()
        else:
            self._set_playhead(0.0)
            self._highlight(None)

    def _on_play_pos(self, tag, t):
        if tag != "merge":
            return
        self._set_playhead(t)
        self._highlight(dialog.current_line(self._line_times, t))

    def _on_play_stop(self, tag, t):
        if tag != "merge":
            return
        self.btn_play.setText("▶ 재생")
        if self._restart_at is not None:
            t, self._restart_at = self._restart_at, None
            self._set_playhead(t)
            self._play_from(t)
            return
        if self._stop_to_zero:
            self._stop_to_zero = False
            self._set_playhead(0.0)
            self._highlight(None)
            return
        if t is not None:
            self._set_playhead(t)

    def _on_play_error(self, m):
        self.message(m, error=True)

    def seek(self, t):
        """재생 위치 이동. 재생 중이면 그 위치부터 이어 재생한다."""
        t = max(0.0, min(self._main_wave().duration, t))
        if self.player.is_playing():
            self._restart_at = t
            self.player.stop()
        else:
            self._set_playhead(t)
            a, b = self._main_wave().view
            if not (a <= t <= b):
                self._main_wave().reveal(t, t)

    def _on_wave_click(self, t):
        self.seek(t)

    def _nudge(self, d):
        self.seek((self._playhead() or 0.0) + d)

    def _nudge_back(self):
        self._nudge(-0.1)

    def _nudge_fwd(self):
        self._nudge(0.1)

    def _nudge_back1(self):
        self._nudge(-1.0)

    def _nudge_fwd1(self):
        self._nudge(1.0)

    def set_target(self, target):
        """재생 대상 (FR-42). 재생 중에 바꾸면 같은 위치에서 바뀐 대상으로 이어 재생한다."""
        if target not in merge.TARGETS:
            return
        self.target = target
        self.tg[target].setChecked(True)
        self._update_tags()
        if self.player.is_playing():
            self._restart_at = self.player.current() or self._playhead() or 0.0
            self.player.stop()

    def _on_target_clicked(self):
        for t, b in self.tg.items():
            if b.isChecked():
                self.set_target(t)

    def _target_both(self):
        self.set_target("both")

    def _target_cust(self):
        self.set_target("cust")

    def _target_agent(self):
        self.set_target("agent")

    def next_tab(self):
        self.tabs.setCurrentIndex((self.tabs.currentIndex() + 1) % self.tabs.count())

    def prev_tab(self):
        self.tabs.setCurrentIndex((self.tabs.currentIndex() - 1) % self.tabs.count())

    def show_help(self):
        HelpDialog(self).exec()

    # ================= 대화록 =================
    def eventFilter(self, obj, ev):
        if obj is self.dialog_text.viewport() and ev.type() == QEvent.Type.MouseButtonRelease:
            cur = self.dialog_text.cursorForPosition(ev.position().toPoint())
            self.click_line(cur.blockNumber())
        return super().eventFilter(obj, ev)

    def click_line(self, k):
        """대화록 줄을 누르면 그 줄 [mm:ss.cc] 시각으로 이동한다. 시각이 없거나 형식이 틀린 줄은 아무 동작도 하지 않는다 (FR-43)."""
        if not (0 <= k < len(self._line_times)) or self._line_times[k] is None:
            return False
        self._picked_line = k
        t = self._line_times[k]
        self.seek(t)
        self._main_wave().reveal(t, t)
        self._highlight(k)
        return True

    def _highlight(self, k):
        """현재 발화 줄 강조 (warning-5 바탕). 보이지 않으면 그 줄로 스크롤한다."""
        self._cur_line = k
        self.dialog_text.cur_line = k
        self.dialog_text.viewport().update()
        if k is None:
            self.dialog_text.setExtraSelections([])
            return
        block = self.dialog_text.document().findBlockByNumber(k)
        if not block.isValid():
            return
        sel = QTextEdit.ExtraSelection()
        sel.format.setBackground(QColor(C["warning-5"]))
        sel.format.setProperty(QTextFormat.Property.FullWidthSelection, True)
        sel.cursor = QTextCursor(block)
        self.dialog_text.setExtraSelections([sel])
        geo = self.dialog_text.blockBoundingGeometry(block).translated(self.dialog_text.contentOffset())
        if geo.top() < 0 or geo.bottom() > self.dialog_text.viewport().height():
            self.dialog_text.verticalScrollBar().setValue(k)

    def _dialog_edited(self):
        self._parse_lines()
        if self._loading:
            return
        self.dirty = True
        self.btn_save.setEnabled(self.job is None)
        _badge(self.res_badge, "edit", "✎ 수정됨 (저장 안 됨)")

    def save_dialog(self):
        """대화록 저장 (FR-40): {키}.merge.stt.txt만 덮어쓴다(json·채널 결과는 그대로)."""
        e = self._entry()
        if e is None or not self.dirty or self.job is not None or self.state_of(e) != "done":
            return False
        text = self.dialog_text.toPlainText()
        if text and not text.endswith("\n"):
            text += "\n"
        try:
            path = paths.merge_txt_path(self.main.folders, e.key)
            paths.write_text_atomic(path, text)
        except (OSError, ValueError) as ex:
            self.message(f"대화록 저장 실패: {ex}", error=True)
            return False
        self.dirty = False
        self.btn_save.setEnabled(False)
        self._refresh_list()
        st = self.state_of(e)
        _badge(self.res_badge, "ok", f"✓ 병합 완료 · 보정 {self.offset_rec}ms · 고쳐 저장함")
        self.message(f"{path} 저장")
        return True

    def confirm_dirty(self):
        """대화록을 고치고 저장하지 않았으면 저장 / 저장 안 함 / 취소를 묻는다. 계속해도 되면 True."""
        if not self.dirty:
            return True
        e = self._entry()
        r = ask_save(self, "대화록 저장", f"{e.key}.merge.stt.txt 대화록을 고치고 저장하지 않았습니다. 저장할까요?")
        if r == "cancel":
            return False
        if r == "save" and not self.save_dialog():
            return False
        if r == "discard":
            self._load_results()
        self.dirty = False
        return True

    # ================= 실행 =================
    def _blocked(self):
        """설정 파일로 병합 폴더가 겹치면 저장·일괄 처리를 하지 않는다 (FR-02)."""
        m = paths.merge_conflict_message(self.main.folders)
        if m:
            self.message(m + " [저장 폴더]에서 바꾸세요.", error=True)
            return True
        return False

    def _needs_server(self, e, force):
        f = self.main.folders
        return any(side in force or paths.channel_result(f, getattr(e, side).stem)[0] == "none" for side in merge.SIDES)

    def run_or_stop(self):
        if self.job is not None:
            if self.job_kind in ("single", "rerec"):
                self.stop_job()
            return
        self.run_pair()

    def run_pair(self):
        """[대화병합 실행] (FR-34~FR-39, FR-47): 병합 음성 저장(생성 옵션을 켰을 때) → 채널 결과 확보 → 대화록 저장."""
        e = self._entry()
        if e is None or self.job is not None:
            return
        if not e.complete:
            self.message(f"⚠ 짝 없음 · {e.key}_{e.missing}.wav 파일이 없어 병합할 수 없습니다.", error=True)
            return
        off = self.offset_value()
        if off is None:
            self.message("상담사 시작 보정은 −5000 ~ +5000 사이 정수만 입력합니다.", error=True)
            return
        if self._blocked():
            return
        f = self.main.folders
        channels = self.wav_channels()
        agent = self.agent_side()
        if self.state_of(e) == "done":  # 다시 병합 확인은 완료 상태(대화록 두 파일) 기준 (FR-39, FR-47)
            edited = self.dirty or "고쳐 저장함" in self.res_badge.text()
            wav = paths.merge_wav_path(f, e.key)
            files = f"{paths.merge_txt_path(f, e.key)}\n{paths.merge_json_path(f, e.key)}"
            if channels:
                head = (f"{e.key}는 이미 병합했습니다. 다시 병합하면 병합 음성({CH_NAMES[channels]})과 대화록을 "
                        f"새로 만들어 덮어씁니다.\n\n{wav}\n{files}\n\n")
            else:
                head = (f"{e.key}는 이미 병합했습니다. 다시 병합하면 대화록을 새로 만들어 덮어씁니다. "
                        f"병합 Wav는 만들지 않으며 이미 있는 {e.key}.merge.wav는 그대로 둡니다.\n\n{files}\n\n")
            text = (head
                    + ("✎ 고친 대화록도 새로 만든 것으로 바뀝니다." if edited else "대화록을 고친 적이 있어도 새로 만든 것으로 바뀝니다.")
                    + f"\n\n보정 {self.offset_rec}ms → {off}ms"
                    + (f" · 상담사 파일 {self.agent_rec} → {agent}" if agent != self.agent_rec else f" · 상담사 파일 {agent}")
                    + " · 채널 인식 결과는 다시 인식하지 않고 씁니다 · "
                      "원본 _rx.wav·_tx.wav는 바꾸지 않습니다\n\n" + LOST_NOTE)
            if not ask_yes_no(self, "다시 병합", text, "다시 병합"):
                self.message("다시 병합하지 않았습니다 · 파일을 바꾸지 않았습니다")
                return
        force = set()
        for side in merge.SIDES:
            stem = getattr(e, side).stem
            if paths.channel_result(f, stem)[0] == "nowords":
                name = merge.side_label(side, agent)
                text = (f"{name} 채널 결과 {stem}.stt.txt는 있으나 단어 시간(.stt.json)이 없어 대화록을 만들 수 없습니다. "
                        f"{name} 채널을 다시 인식해 기존 문장을 덮어쓸까요? 메인 창 ②에서 고친 문장도 새 인식 결과로 바뀝니다.")
                if not ask_yes_no(self, "단어 시간 없는 채널 결과", text, "다시 인식해 덮어쓰기"):
                    self.message("처리를 멈췄습니다 · 단어 시간 없는 채널 결과를 그대로 둡니다")
                    return
                force.add(side)
        got = self.main._stt_config()
        if self._needs_server(e, force) and not got[0]:
            self.message(got[1], error=True)
            return
        self.dirty = False
        self._start_job("single", [MergeTask(e, off, merge_run=True, wav_channels=channels, force=frozenset(force),
                                             fail_nowords=False, agent_side=agent)], got)

    def rerecognize(self):
        """[다시 인식] (FR-37, D-02·D-03): 병합 완료 쌍에서 두 채널을 새로 인식하고 대화록을 다시 만든다. 보정은 기록값."""
        e = self._entry()
        if e is None or self.job is not None or self.state_of(e) != "done":
            return
        if self._blocked():
            return
        f = self.main.folders
        files = "\n".join(str(p) for p in (paths.full_stt_path(f, e.rx.stem), paths.full_stt_path(f, e.tx.stem), paths.merge_txt_path(f, e.key)))
        text = ("두 채널을 새로 인식해 채널 결과 파일을 덮어쓰고, 대화록을 다시 만들어 저장합니다.\n\n" + files +
                "\n\n메인 창 ② 원본 음성인식 결과에도 새 결과가 보입니다. 고친 대화록은 새로 만든 것으로 바뀝니다.\n"
                "중지하거나 인식이 실패하면 채널 결과 파일과 대화록을 그대로 둡니다(✔ 병합 완료 유지) · "
                "병합 음성은 바꾸지 않습니다 · 보정은 기록값을 씁니다"
                + (f"\n\n⚠ 화자 지정은 현재 값(상담사 = {self.agent_side()} 파일)을 씁니다. 기록({self.agent_rec})과 다르며, "
                   "병합 음성은 바꾸지 않으므로 병합 음성에도 반영하려면 [대화병합 실행]으로 다시 병합하세요"
                   if self.agent_side() != self.agent_rec else ""))
        if not ask_yes_no(self, "다시 인식", text, "다시 인식"):
            return
        got = self.main._stt_config()
        if not got[0]:
            self.message(got[1], error=True)
            return
        self.dirty = False
        self._start_job("rerec", [MergeTask(e, self.offset_rec, merge_run=False, wav_channels=0, force=frozenset(merge.SIDES),
                                            fail_nowords=False, commit_at_end=True, agent_side=self.agent_side())], got)

    def choose_batch_mode(self, n_todo, n_done, n_nopair):
        """일괄 처리 선택 창. 'todo' / 'all' / None(취소)."""
        dlg = BatchChoiceDialog(self.main.folders.src, n_todo, n_done, n_nopair, self, self.wav_channels(), self.agent_side())
        return dlg.mode() if dlg.exec() == QDialog.DialogCode.Accepted else None

    def start_batch(self):
        """[전체 쌍 일괄 처리] (FR-44)."""
        if self.job is not None or not self.entries:
            return
        if not self.confirm_dirty():
            return
        if self._blocked():
            return
        states = [self.state_of(e) for e in self.entries]
        n_todo, n_done, n_nopair = states.count("todo"), states.count("done"), states.count("nopair")
        mode = self.choose_batch_mode(n_todo, n_done, n_nopair)
        if mode is None:
            return
        channels = self.wav_channels()
        agent = self.agent_side()
        if mode == "all" and n_done:
            what = (f"병합 음성({CH_NAMES[channels]})과 대화록을 덮어씁니다" if channels
                    else "대화록을 덮어씁니다. 병합 Wav는 만들지 않으며 이미 있는 .merge.wav는 그대로 둡니다")
            if not ask_yes_no(self, "처리한 쌍도 다시 처리",
                              f"병합 완료한 {n_done}쌍의 {what}. 고친 대화록도 새로 만든 것으로 바뀝니다. "
                              "쌍마다 다시 묻지 않습니다. 중지하거나 실패한 쌍은 이전 대화록이 남지 않고 ○ 미처리가 됩니다. "
                              "계속할까요?", "다시 처리"):
                return
        tasks, skipped = [], []
        f = self.main.folders
        for e, st in zip(self.entries, states):
            if st == "nopair":
                skipped.append((e.key, "짝 없음"))
            elif st == "done" and mode == "todo":
                skipped.append((e.key, "이미 처리함"))
            else:
                tasks.append(MergeTask(e, paths.merge_offset(f, e.key), merge_run=True, wav_channels=channels, fail_nowords=True,
                                       agent_side=agent))
        self._start_job("batch", tasks, self.main._stt_config(), skipped)

    def _start_job(self, kind, tasks, got, skipped=()):
        self.player.stop()
        self.job_kind = kind
        self._job_wav = any(t.wav_channels for t in tasks)  # 완료 메시지에 .merge.wav를 말할지
        job = MergeJob(self.main.folders, tasks, self.main.stt_factory, got, self.main._workers, skipped, self.main)
        job.progressed.connect(self._on_job_progress)
        job.pairDone.connect(self._on_pair_done)
        job.finished.connect(self._on_job_finished)
        self.job = job
        self.prog.setValue(0)
        if kind == "batch":
            self.batch_bar.show()
            self.lbl_batch_n.setText(f"전체 0 / {len(tasks)}쌍")
            self.batch_prog.setValue(0)
        self._update_controls()
        # 지난 작업의 "완료" 메시지가 새 작업 중에 남아 끝난 것처럼 보이지 않게 바꾼다
        self.message("일괄 처리 중 · [■ 중지]로 멈출 수 있습니다" if kind == "batch"
                     else "처리 중 · [■ 인식 중지]로 멈출 수 있습니다")
        job.start()

    def stop_job(self):
        """[중지]·[인식 중지]: 1초 안에 멈춘다 (FR-45, OI-12)."""
        if self.job is not None:
            self.job.cancel()

    def _on_job_progress(self, job, info):
        if job is not self.job:
            return
        if self.busy_key != info["key"]:
            prev, self.busy_key = self.busy_key, info["key"]
            for i, e in enumerate(self.entries):
                if e.key in (prev, info["key"]):
                    self._item_text(i)
            self._filter()
        stage, side = info["stage"], info.get("role")  # 단계 번호는 역할 기준(2/4 고객, 3/4 상담사), 글자에 파일 쪽 (FR-48)
        no = STEP_NO.get(side) or (4 if stage.startswith("대화록") else 1)
        pct = int(round(info["ratio"] * 100))
        # "3/4"가 쌍 개수로 읽히지 않게 단계임을 밝히고, 일괄 처리면 몇 번째 쌍인지 앞에 붙인다.
        # 음성을 다 보낸 뒤(100%)에도 서버가 결과를 줄 때까지 시간이 걸리므로 기다리는 중임을 보인다.
        step = f"단계 {no}/4 · {stage}"
        if side and "재사용" not in stage:
            step += " · 음성 전송 완료, 결과 기다리는 중" if pct >= 100 else f" {pct}%"
        if self.job_kind == "batch":
            step = f"[{info['index']}/{info['total']}쌍] " + step
        self.lbl_step.setText(step)
        self.prog.setValue(int(((no - 1) + (info["ratio"] if side else 0)) / 4 * 1000))
        if self.job_kind == "batch":
            n, total = info["index"], info["total"]
            self.lbl_batch_n.setText(f"전체 {n} / {total}쌍")
            self.batch_prog.setValue(int((n - 1) / max(1, total) * 1000))
            self.lbl_batch_key.setText(f"현재 쌍 {info['key']}")
            self.lbl_batch_stage.setText(stage)
            self.ch_prog.setValue(int(info["ratio"] * 1000) if side else 0)
            self.lbl_ch_pct.setText(f"{pct}%" if side else "")

    def _on_pair_done(self, job, key, ok, reason):
        if job is not self.job:
            return
        self.busy_key = None
        self._refresh_list()  # 쌍 하나가 끝날 때마다 목록 상태를 바꾼다 (FR-44)
        if not ok and self.job_kind == "batch":
            self.message(f"{key} 실패: {reason} · 다음 쌍을 계속합니다", error=True)

    def _on_job_finished(self, job, result):
        if job is not self.job:
            return
        kind = self.job_kind
        self.job = None
        self.job_kind = None
        self.busy_key = None
        self.batch_bar.hide()
        self.lbl_step.setText("")
        self.prog.setValue(1000 if result["ok"] else 0)
        self._refresh_list()
        e = self._entry()
        if e is not None:
            self.offset_rec = paths.merge_offset(self.main.folders, e.key) if e.complete else 0
            self.agent_rec = paths.merge_agent_side(self.main.folders, e.key) if e.complete else merge.DEFAULT_AGENT_SIDE
            self._load_results()
        if kind == "batch":
            self.last_batch_result = result
            n = f"성공 {len(result['ok'])} · 건너뜀 {len(result['skipped'])} · 실패 {len(result['failed'])}"
            if result["stopped"]:
                self.message(f"일괄 처리를 중지했습니다 · {n} · 처리하지 않음 {len(result['not_done'])}")
            else:
                self.message(f"일괄 처리를 마쳤습니다 · {n}", error=bool(result["failed"]))
            # 중지하고 닫는 중이면 결과 창을 메인 창 위에 띄운다
            self.result_dialog = BatchResultDialog(result, self.main if self._closing else self)
            self.result_dialog.open()
        elif result["stopped"] and kind == "rerec":
            self.message("인식을 중지했습니다 · 기존 채널 결과와 대화록을 그대로 두었습니다 (✔ 병합 완료 유지)")
        elif result["stopped"]:
            self.message("인식을 중지했습니다 · 대화록을 저장하지 않았습니다 (이 쌍은 ○ 미처리로 남음)")
        elif result["failed"] and kind == "rerec":
            self.message(f"다시 인식 실패: {result['failed'][0][1]} · 기존 채널 결과와 대화록을 그대로 두었습니다", error=True)
        elif result["failed"]:
            self.message(f"대화 병합 실패: {result['failed'][0][1]} · 대화록을 저장하지 않았습니다", error=True)
        else:
            self.tabs.setCurrentIndex(0)
            what = "다시 인식 완료" if kind == "rerec" else "대화 병합 완료"
            made = kind == "single" and self._job_wav  # 실제로 쓴 파일만 말한다 (FR-47)
            self.message(f"{e.key} {what} · " + (".merge.wav · " if made else "") + ".merge.stt.txt · .merge.stt.json 저장"
                         + (" · 문장 없음" if not self.dialog_text.toPlainText().strip() else ""))
        self._update_offset_badge(announce=False)  # 중지·실패 이유 메시지를 덮지 않는다 (dm-4)
        self._update_controls()

    # ================= 상태 =================
    def _update_controls(self):
        e = self._entry()
        busy = self.job is not None
        single_busy = busy and self.job_kind in ("single", "rerec")
        paired = e is not None and e.complete and self.prep is not None
        off_ok = self.offset_value() is not None
        st = self.state_of(e) if e else None
        self.btn_run.setText("■ 인식 중지" if single_busy else "▶ 대화병합 실행 F5")
        self.btn_run.setProperty("kind", "danger" if single_busy else "primary")
        self.btn_run.style().unpolish(self.btn_run)
        self.btn_run.style().polish(self.btn_run)
        self.btn_run.setEnabled(single_busy or (not busy and paired and off_ok))
        if e is not None and not e.complete:
            self.btn_run.setToolTip(f"짝 없음: {e.key}_{e.missing}.wav 파일이 없습니다")
        else:
            self.btn_run.setToolTip(("병합 음성 저장 → " if self.chk_wav.isChecked() else "")
                                    + "채널 인식 결과 확보 → 대화록 저장 (F5)")
        self.btn_rerec.setEnabled(not busy and paired and st == "done")
        self.btn_rerec.setToolTip("두 채널을 새로 인식해 채널 결과와 대화록을 다시 만듭니다 (Ctrl+F5)" if st == "done"
                                  else "병합 완료한 쌍에서만 씁니다")
        self.btn_batch.setEnabled(not busy and bool(self.entries))
        self.offset_edit.setEnabled(not busy and paired)
        self.pacing.setEnabled(not busy)
        self.chk_wav.setEnabled(not busy)               # 처리 중에는 바꾸지 않는다 (FR-47)
        for b in self.wav_ch.values():
            b.setEnabled(not busy and self.chk_wav.isChecked())
        for b in self.agent_btn.values():               # 화자 지정도 처리 중에는 바꾸지 않는다 (FR-48)
            b.setEnabled(not busy)
        for w in (self.btn_prev, self.btn_next, self.pair_list):
            w.setEnabled(not busy and bool(self.entries))
        self.dialog_text.setReadOnly(busy or st != "done")  # 대화록 편집은 결과가 있을 때만 (FR-40, dm-3)
        self.btn_save.setEnabled(self.dirty and not busy)

    def message(self, text, error=False):
        self.msg.setText(("✕ " if error else "") + text)
        self.msg.setStyleSheet(f"color:{C['danger-60']}; font-weight:700;" if error else "")
        self.msg.setToolTip(text)

    # ================= 닫기 =================
    def reject(self):
        """[닫기]·[✕]·Esc (FR-31, 8.5-8): 처리 중이면 확인 후 중지, 대화록 수정 중이면 저장 질문."""
        if self.job is not None:
            what = "전체 쌍 일괄 처리" if self.job_kind == "batch" else "대화 병합"
            if not ask_yes_no(self, "처리 중입니다",
                              f"{what} 중입니다. 중지하고 창을 닫을까요? 진행 중이던 쌍은 대화록을 저장하지 않아 ○ 미처리로 남고, "
                              "이미 끝난 쌍의 파일은 그대로 둡니다.", "중지하고 닫기"):
                return
            self._closing = True
            try:
                self.stop_job()
            finally:
                self._closing = False
        if not self.confirm_dirty():
            return
        self.player.stop()
        super().reject()
