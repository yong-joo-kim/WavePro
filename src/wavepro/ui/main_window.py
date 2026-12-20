"""WavePro 메인 창: 4분할(① 원본 파형, ② 원본 인식 결과, ③ 학습용 Wave, ④ 학습용 Text) + 파일 목록 서랍 + 상태줄.
자동분할생성과 대화 병합은 별도 창에서 진행한다(창이 열려 있으면 메인 창은 쓸 수 없다)."""
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRect, QSize, Qt, QTimer
from PySide6.QtGui import (QAction, QColor, QDoubleValidator, QFontMetrics, QGuiApplication, QIcon, QKeySequence, QPainter, QPixmap,
                           QShortcut, QTextCharFormat, QTextCursor)
from PySide6.QtWidgets import (QApplication, QButtonGroup, QComboBox, QDialog, QDoubleSpinBox, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea,
                               QSizePolicy, QSplitter, QStackedWidget, QTextEdit, QToolButton, QVBoxLayout, QWidget)

from wavepro import __version__, config, paths
from wavepro.audio import autosplit, convert, denoise, merge, segment, transcode, wavio
from wavepro.audio.autosplit import Seg
from wavepro.paths import Folders
from wavepro.stt import client
from wavepro.ui import convert_window, diar_window, merge_window
from wavepro.ui.blink import blinker
from wavepro.ui.dialogs import FolderDialog, HelpDialog, SettingsDialog, pick_folder
from wavepro.ui.player import Player
from wavepro.ui.segments import SegmentTable, fmt_t
from wavepro.ui.theme import C, ElideLabel
from wavepro.ui.waveform import OverviewBar, WaveformView
from wavepro.ui.workers import SttWorker, TaskWorker


class TimeEdit(QLineEdit):
    """초 단위 숫자 입력칸(0.001초). QDoubleSpinBox는 PySide6 6.12에서 화살표를 없애고 스타일을 입히면
    글자 영역이 1px로 줄어 숫자가 가려지므로, 숫자만 받는 입력칸으로 대신한다."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._lo, self._hi = 0.0, 0.0
        self._validator = QDoubleValidator(0.0, 0.0, 3, self)
        self._validator.setNotation(QDoubleValidator.Notation.StandardNotation)
        self.setValidator(self._validator)
        self.setValue(0.0)

    def setRange(self, lo, hi):
        self._lo, self._hi = float(lo), float(hi)
        self._validator.setRange(self._lo, self._hi, 3)

    def value(self):
        try:
            return max(self._lo, min(self._hi, float(self.text())))
        except ValueError:
            return self._lo

    def setValue(self, v):
        self.setText(f"{float(v):.3f}")


PACING_NAMES = ["사용", "사용 안 함"]
PACING_TIP = ("서버로 음성을 실제 재생 속도에 맞춰 보낼지 정합니다.\n사용: 녹취 길이만큼 걸립니다.\n"
              "사용 안 함: 훨씬 빠릅니다. 실시간 입력만 받는 서버에서는 인식이 실패할 수 있습니다.")


class FileCombo(QComboBox):
    """파일 선택칸: 휠이 지나가다 파일이 바뀌고 진행 중인 인식이 멈추지 않게 한다."""

    def wheelEvent(self, e):
        e.ignore()


def fmt_lcd(t):
    t = max(0.0, t or 0.0)
    return f"{int(t // 3600):02d}:{int(t // 60) % 60:02d}:{t % 60:04.1f}"


def set_badge(label, kind, text):
    """배지: 색과 함께 기호를 붙여 상태를 표시한다 (NFR-06)."""
    sym = {"ok": "✓ ", "warn": "● ", "edit": "✎ ", "err": "✕ "}.get(kind, "")
    label.setText(sym + text)
    blinker().set(label, "인식 중" in text)  # 인식 중에는 깜박여서 일하는 중임을 알린다 (2026-12-20 사용자 요청)
    label.setProperty("badge", kind)
    label.style().unpolish(label)
    label.style().polish(label)


@dataclass
class Pair:
    n: int
    wav: Path
    txt: Path
    after: np.ndarray            # 저장된(노이즈 제거 후) 샘플
    before: np.ndarray | None    # 같은 구간 원음 (이번 작업에서 만든 쌍만)
    rate: int
    t0: float | None = None
    t1: float | None = None
    text: str = ""
    state: str = "ok"            # recognizing / ok / err
    error: str = ""
    nr: int = 2
    deleted: bool = False
    rerun: tuple | None = None   # 다시 인식 중이면 (이전 텍스트, 상태, 오류)
    worker: object = field(default=None, repr=False)

    @property
    def duration(self):
        return len(self.after) / self.rate


class MainWindow(QMainWindow):
    def __init__(self, cfg, ui_font="Malgun Gothic", mono="Consolas", stt_factory=None, media_decode=None):
        super().__init__()
        self.cfg = cfg
        self.mono_family = mono
        self.stt_factory = stt_factory or SttWorker   # 시험에서 가짜 작업자 주입
        self.media_decode = media_decode              # 음성 변환 디코더 (None이면 QAudioDecoder, 시험에서 가짜 주입)
        self.folders = Folders.from_dict(cfg.get("folders"))
        self.sources = []
        self.infos = {}
        self.counts = {}
        self.merge_keys = {}    # 짝 있는 rx/tx 경로(소문자) → 대화 병합 키 (FR-46)
        self.merge_done = set()  # 병합 완료한 키(소문자)
        self.merge_dlg = None   # 대화 병합 창 (처음 열 때 만든다)
        self.convert_dlg = None  # 음성 변환 창 (처음 열 때 만든다, FR-49)
        self.diar_dlg = None  # 화자 분리 창 (처음 열 때 만든다)
        self.diar_transcribe = None  # 화자 분리 음성인식 함수 (None이면 실제 서버, 시험에서 가짜 주입)
        self.cur = -1
        self.audio = None
        self.profile = None
        self.pairs = []
        self.meta = {"words": [], "parts": {}}  # 현재 원본의 단어 시간·분할 구간 기록 (stt.json)
        self._src_words = ([], 0.0)  # ② 글에 해당하는 단어 시간과 시간 보정(선택 구간 인식이면 구간 시작 초)
        self._src_spans = None       # ② 글의 단어별 글자 위치 (글이 바뀌면 다시 계산)
        self._src_offset = 0.0
        self._src_req_range = None   # 인식 중인 ② 선택 구간 (원본 초). 전체 인식이면 None
        self._src_range = None       # ② 단어 시간이 덮는 선택 구간 (원본 초). 전체 인식·기록이면 None
        self.cur_pair = -1
        self._src_dirty = False
        self._out_dirty = False
        self.show_before = False
        self.src_worker = None
        self._workers = set()
        self._pending = {}      # 인식 중인 쌍: str(wav 경로) → Pair (파일을 바꿨다 돌아와도 같은 객체를 쓴다)
        self._creating = False  # 노이즈 제거·저장 작업 중
        self.auto_mode = False  # 자동분할생성 창이 열려 있음
        self.segs = []          # 자동 분할 구간
        self._auto_key = None   # 구간 기록의 주인 (folders, 원본이름)
        self._auto_nr = 0       # 구간 소리에 적용한 노이즈 제거 강도
        self._auto_worker = None
        self._auto_saving = False
        self._auto_src_key = None  # 구간을 나눌 때 쓴 인식 결과의 표시값
        self._play_seg = None   # 재생 중인 구간
        self.player = Player(self)
        self.player.position.connect(self._on_play_pos)
        self.player.stopped.connect(self._on_play_stop)
        self.player.error.connect(lambda m: self.message(m, error=True))
        self.setWindowTitle(f"WavePro {__version__} — 음성학습용 Wave/Text 생성기")
        self.resize(1600, 960)
        self.setMinimumSize(1360, 720)  # 1440×900 화면(작업 표시줄 제외 약 850px)에 들어가도록 (M-4)
        self._build()
        self._load_stt_label()
        self._update_controls()
        QTimer.singleShot(0, self._startup)

    # 수정 상태: 바뀔 때마다 ②④ [저장] 버튼을 켜고 끈다 (편집하거나 문장을 가져오면 활성화)
    @property
    def src_dirty(self):
        return self._src_dirty

    @src_dirty.setter
    def src_dirty(self, v):
        self._src_dirty = bool(v)
        if hasattr(self, "btn_src_save"):
            self.btn_src_save.setEnabled(self._src_dirty)

    @property
    def out_dirty(self):
        return self._out_dirty

    @out_dirty.setter
    def out_dirty(self, v):
        self._out_dirty = bool(v)
        if hasattr(self, "btn_out_save"):
            self.btn_out_save.setEnabled(self._out_dirty)

    # ================= 화면 구성 =================
    def _build(self):
        central = QWidget(objectName="central")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self._build_menu()
        root.addWidget(self._build_toolbar())
        self.work = QWidget()
        grid = QGridLayout(self.work)
        grid.setContentsMargins(8, 8, 8, 8)
        grid.setSpacing(8)
        grid.addWidget(self._build_src_pane(), 0, 0)
        grid.addWidget(self._build_stt_pane(), 0, 1)
        grid.addWidget(self._build_out_pane(), 1, 0)
        grid.addWidget(self._build_txt_pane(), 1, 1)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 2)
        grid.setRowStretch(0, 3)
        grid.setRowStretch(1, 2)
        root.addWidget(self.work, 1)
        root.addWidget(self._build_status())
        self._build_drawer()
        self._build_auto_dialog()

    def _act(self, menu, text, slot, key=None):
        a = QAction(text, self)
        if key:
            a.setShortcut(QKeySequence(key))
            a.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        a.triggered.connect(slot)
        menu.addAction(a)
        self.addAction(a)
        return a

    def _build_menu(self):
        mb = self.menuBar()
        m = mb.addMenu("파일(&F)")
        self._act(m, "음성 폴더 열기…", self.choose_source)
        self._act(m, "저장 폴더 설정…", self.open_folder_dialog, "Ctrl+O")
        m.addSeparator()
        self._act(m, "이전 파일", lambda: self.step_file(-1), "PgUp")
        self._act(m, "다음 파일", lambda: self.step_file(1), "PgDown")
        self._act(m, "파일 목록 보기", self.toggle_drawer, "Ctrl+L")
        m.addSeparator()
        self._act(m, "끝내기", self.close, "Alt+F4")
        m = mb.addMenu("편집(&E)")
        self._act(m, "시작 마크", self.mark_start, "[")
        self._act(m, "끝 마크", self.mark_end, "]")
        self._act(m, "마크 해제", lambda: self.wave.set_selection(None), "Esc")
        self._act(m, "전체 선택", lambda: self.wave.set_selection((0, self.wave.duration)), "Ctrl+A")
        m.addSeparator()
        self.act_create = self._act(m, "학습용 파일 생성하기", self.create_pair, "Ctrl+Return")
        self._act(m, "선택한 학습용 파일 쌍 삭제", self.delete_pair, "Del")
        m = mb.addMenu("보기(&V)")
        self._act(m, "확대", lambda: self._zoom(0.6), "Shift+Up")
        self._act(m, "축소", lambda: self._zoom(1 / 0.6), "Shift+Down")
        self._act(m, "선택 구간 맞춤", lambda: self.wave.zoom_selection(), "Shift+S")
        self._act(m, "전체 보기", lambda: self.wave.zoom_all(), "Shift+A")
        m.addSeparator()
        self._act(m, "세로 확대", lambda: self.wave.set_vzoom(self.wave.vzoom * 1.5), "Ctrl+Up")
        self._act(m, "세로 축소", lambda: self.wave.set_vzoom(self.wave.vzoom / 1.5), "Ctrl+Down")
        m = mb.addMenu("재생(&P)")
        self._act(m, "원본 재생 / 일시정지", self.toggle_src_play, "Space")
        self._act(m, "선택 구간 재생", self.play_selection, "Shift+Space")
        self._act(m, "학습용 파일 재생", self.play_out, "Ctrl+Space")
        self._act(m, "정지", self.player.stop)
        self._act(m, "재생 위치 0.1초 뒤로", lambda: self._nudge(-0.1), "Left")
        self._act(m, "재생 위치 0.1초 앞으로", lambda: self._nudge(0.1), "Right")
        self._act(m, "재생 위치 1초 뒤로", lambda: self._nudge(-1), "Shift+Left")
        self._act(m, "재생 위치 1초 앞으로", lambda: self._nudge(1), "Shift+Right")
        m = mb.addMenu("음성인식(&R)")
        self._act(m, "원본 음성인식 실행", lambda: self.run_src_stt(False), "F5")
        self._act(m, "선택 구간만 인식", lambda: self.run_src_stt(True), "Shift+F5")
        self._act(m, "인식 중지", self.stop_src_stt)
        m.addSeparator()
        self._act(m, "학습용 파일 다시 인식", self.run_out_stt, "Ctrl+F5")
        self.act_auto = self._act(mb, "자동분할생성(&A)", self.open_auto, "F6")  # 누르면 바로 창이 열린다
        self.act_merge = self._act(mb, "대화병합(&M)", self.open_merge, "F7")  # [자동분할생성] 바로 오른쪽 (FR-31)
        self.act_convert = self._act(mb, "음성 변환(&C)", self.open_convert, "F8")  # mp3·m4a → 8kHz·16bit·모노 .wav (FR-49)
        self.act_diar = self._act(mb, "화자 분리(&D)", self.open_diar, "F9")  # 실행 메뉴 맨 뒤 (2026-12-18 사용자 결정)
        m = mb.addMenu("설정(&O)")
        self._act(m, "음성인식 서버 설정…", self.open_settings)  # 저장 폴더 설정은 파일 메뉴에만 둔다
        m = mb.addMenu("도움말(&H)")
        self._act(m, "단축키 안내", lambda: HelpDialog(self).exec(), "F1")
        self._act(m, "WavePro 정보", lambda: QMessageBox.information(self, "WavePro 정보", f"WavePro {__version__}\n음성학습용 Wave/Text 생성기"))
        # Ctrl+S: 숨긴 메뉴 항목은 비활성화되어 단축키가 동작하지 않으므로 QShortcut을 쓴다 (M-1)
        self.sc_save = QShortcut(QKeySequence.StandardKey.Save, self)
        self.sc_save.setContext(Qt.ShortcutContext.WindowShortcut)
        self.sc_save.activated.connect(lambda: self.save_text(None))
        # 메뉴줄 오른쪽: 이전/현재/다음
        nav = self._nav = QWidget(mb)  # 참조를 유지해야 Python이 위젯을 지우지 않는다
        h = QHBoxLayout(nav)
        h.setContentsMargins(0, 2, 8, 2)
        h.setSpacing(8)
        self.btn_prev = QPushButton("◀ 이전")
        self.btn_prev.setToolTip("이전 파일 (PgUp)")
        self.btn_prev.clicked.connect(lambda: self.step_file(-1))
        self.lbl_cur = QLabel("파일 없음")
        self.lbl_cur.setMinimumWidth(360)
        self.lbl_cur.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_cur.setStyleSheet("font-weight:700; padding:0 12px; background:#f4f5f6; border:1px solid #e6e8ea; border-radius:6px;")
        self.btn_next = QPushButton("다음 ▶")
        self.btn_next.setToolTip("다음 파일 (PgDn)")
        self.btn_next.clicked.connect(lambda: self.step_file(1))
        for w in (self.btn_prev, self.lbl_cur, self.btn_next):
            h.addWidget(w)
        mb.setCornerWidget(nav, Qt.Corner.TopRightCorner)

    def _icon(self, sym, color="#464c53"):
        """기호 글자를 22px 아이콘으로 그린다 (이미지 파일 없이 폐쇄망 배포)."""
        pm = QPixmap(QSize(28, 28) * self.devicePixelRatioF())
        pm.setDevicePixelRatio(self.devicePixelRatioF())
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        f = p.font()
        f.setPixelSize(20)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor(color))
        p.drawText(QRect(0, 0, 28, 28), Qt.AlignmentFlag.AlignCenter, sym)
        p.end()
        return QIcon(pm)

    def _tb(self, sym, label, slot, tip, color="#464c53"):
        b = QToolButton(objectName="tb")
        b.setIcon(self._icon(sym, color))
        b.setIconSize(QSize(24, 24))
        b.setText(label)
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        b.setToolTip(tip)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        b.clicked.connect(slot)
        return b

    def _sep(self):
        s = QFrame(objectName="sep")
        s.setFixedHeight(32)
        return s

    def _build_toolbar(self):
        bar = QWidget(objectName="toolbar")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        h = QHBoxLayout(bar)
        h.setContentsMargins(8, 6, 8, 6)
        h.setSpacing(2)
        h.addWidget(self._tb("📂", "음성 폴더", self.choose_source, "원본 음성 폴더 열기"))
        h.addWidget(self._tb("📁", "저장 폴더", self.open_folder_dialog, "원본 음성 폴더와 저장 폴더 설정 (Ctrl+O)"))
        h.addWidget(self._tb("☰", "파일 목록", self.toggle_drawer, "파일 목록 (Ctrl+L)"))
        h.addWidget(self._sep())
        h.addWidget(self._tb("▶", "재생", self.toggle_src_play, "원본 재생 / 일시정지 (Space)", "#256ef4"))
        h.addWidget(self._tb("▷", "구간 재생", self.play_selection, "선택 구간 재생 (Shift+Space)", "#256ef4"))
        h.addWidget(self._tb("■", "정지", self.player.stop, "정지"))
        self.lcd = QLabel("00:00:00.0", objectName="lcd")
        h.addWidget(self.lcd)
        h.addWidget(self._sep())
        h.addWidget(self._tb("[", "시작 마크", self.mark_start, "재생 위치를 시작으로 ( [ )", "#8a5c00"))
        h.addWidget(self._tb("]", "끝 마크", self.mark_end, "재생 위치를 끝으로 ( ] )", "#8a5c00"))
        h.addWidget(self._tb("✕", "마크 해제", lambda: self.wave.set_selection(None), "마크 해제 (Esc)"))
        h.addWidget(self._sep())
        h.addWidget(self._tb("＋", "확대", lambda: self._zoom(0.6), "확대 (Shift+↑)"))
        h.addWidget(self._tb("－", "축소", lambda: self._zoom(1 / 0.6), "축소 (Shift+↓)"))
        h.addWidget(self._tb("⤢", "구간 맞춤", lambda: self.wave.zoom_selection(), "선택 구간 맞춤 (Shift+S)"))
        h.addWidget(self._tb("⇔", "전체", lambda: self.wave.zoom_all(), "전체 보기 (Shift+A)"))
        h.addWidget(self._sep())
        self.nr = self._tool_combo(h, "노이즈 제거", [denoise.LEVEL_NAMES[i] for i in range(4)], int(self.cfg.get("nr_level", 2)))
        self.nr.currentIndexChanged.connect(self._nr_changed)
        pacing = (self.cfg.get("stt") or {}).get("realtime_pacing", False)
        self.pacing = self._tool_combo(h, "리얼타임 페이싱", PACING_NAMES, 0 if pacing else 1)
        self.pacing.setToolTip(PACING_TIP)
        self.pacing.currentIndexChanged.connect(self._pacing_changed)
        self.btn_create = QPushButton("학습용 파일 생성하기", objectName="create")
        self.btn_create.setProperty("kind", "primary")
        self.btn_create.clicked.connect(self.create_pair)
        h.addSpacing(4)
        h.addWidget(self.btn_create)
        h.addStretch(1)
        return bar

    def _tool_combo(self, box, title, items, index):
        """위에 작은 이름을 붙인 선택 칸."""
        v = QVBoxLayout()
        v.setSpacing(2)
        lab = QLabel(title)
        lab.setStyleSheet("font-size:13px; color:#464c53;")
        c = QComboBox()
        c.addItems(items)
        c.setCurrentIndex(index)
        c.setAccessibleName(title)
        v.addWidget(lab)
        v.addWidget(c)
        box.addLayout(v)
        return c

    def _pane(self, no, title):
        f = QFrame(objectName="pane")
        v = QVBoxLayout(f)
        v.setContentsMargins(1, 1, 1, 1)
        v.setSpacing(0)
        head = QWidget(objectName="paneHead")
        hh = QHBoxLayout(head)
        hh.setContentsMargins(10, 6, 10, 6)  # 1440×900 이하 화면에서도 ④ 단추 글자가 잘리지 않게 간격을 줄인다 (C-7)
        hh.setSpacing(6)
        n = QLabel(str(no), objectName="paneNo")
        n.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hh.addWidget(n)
        hh.addWidget(QLabel(title, objectName="paneTitle"))
        v.addWidget(head)
        foot = QWidget(objectName="paneFoot")
        foot.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        fh = QHBoxLayout(foot)
        fh.setContentsMargins(12, 4, 12, 4)
        fh.setSpacing(12)
        return f, v, hh, foot, fh

    def _sub(self, text=""):
        lab = QLabel(text, objectName="paneSub")
        lab.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        return lab

    def _build_src_pane(self):
        f, v, hh, foot, fh = self._pane(1, "원본 파형")
        self.src_sub = self._sub()
        hh.addWidget(self.src_sub, 1)
        self.view_badge = QLabel()
        set_badge(self.view_badge, "none", "보기 -")
        hh.addWidget(self.view_badge)
        self.btn_src_play = QPushButton("▶ 원본 재생")
        self.btn_src_play.setProperty("kind", "primary")
        self.btn_src_play.setToolTip("원본 재생 / 일시정지 (Space)")
        self.btn_src_play.clicked.connect(self.toggle_src_play)
        b2 = QPushButton("구간 재생")
        b2.setToolTip("선택 구간만 재생 (Shift+Space)")
        b2.clicked.connect(self.play_selection)
        b3 = QPushButton("■ 정지")
        b3.clicked.connect(self.player.stop)
        for b in (self.btn_src_play, b2, b3):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            hh.addWidget(b)
        self.wave = WaveformView(mono_family=self.mono_family)
        self.wave.selectionChanged.connect(self._on_selection)
        self.wave.playheadMoved.connect(self._on_wave_click)
        self.wave.viewChanged.connect(lambda a, b: set_badge(self.view_badge, "none", f"보기 {a:.3f} ~ {b:.3f}초"))
        v.addWidget(self.wave, 1)
        v.addWidget(OverviewBar(self.wave))
        fh.addWidget(QLabel("선택 구간"))
        self.sp_start = self._spin()
        self.sp_end = self._spin()
        fh.addWidget(QLabel("시작"))
        fh.addWidget(self.sp_start)
        fh.addWidget(QLabel("초  끝"))
        fh.addWidget(self.sp_end)
        fh.addWidget(QLabel("초"))
        self.lbl_len = QLabel("길이 -")
        fh.addWidget(self.lbl_len)
        fh.addStretch(1)
        v.addWidget(foot)
        # 안내 글은 따로 한 줄로 둔다: 같은 줄에 두면 길이 경고("30초 초과")가 길어질 때 "끌어"만 남고 잘렸다
        # (2026-12-20 사용자 보고). 그래도 좁으면 줄을 바꿔 모두 보인다
        self.sel_hint = QLabel("파형을 끌어서 구간 선택 · 노란 경계선을 끌어 미세 조정 · 확대/축소는 위 [＋]·[－] 단추(Shift+↑/↓)", objectName="hint")
        self.sel_hint.setWordWrap(True)
        self.sel_hint.setToolTip(self.sel_hint.text())
        self.sel_hint.setContentsMargins(8, 0, 8, 4)
        v.addWidget(self.sel_hint)
        return f

    def _spin(self):
        s = TimeEdit()
        s.setFixedWidth(104)
        s.editingFinished.connect(self._spin_changed)
        return s

    def _build_stt_pane(self):
        f, v, hh, foot, fh = self._pane(2, "원본 음성인식 결과")
        self.src_badge = QLabel()
        set_badge(self.src_badge, "none", "미실행")
        hh.addWidget(self.src_badge)
        hh.addStretch(1)
        self.btn_recog = QPushButton("음성인식 실행")
        self.btn_recog.setProperty("kind", "primary")
        self.btn_recog.setToolTip("음성인식 서버로 원본 전체 인식, 결과 자동 저장 (F5)")
        self.btn_recog.clicked.connect(lambda: self.run_src_stt(False))
        self.btn_src_save = QPushButton("저장")
        self.btn_src_save.setProperty("kind", "primary")
        self.btn_src_save.setToolTip("수정한 원본 인식 결과 저장 (Ctrl+S). 인식 결과는 자동 저장됩니다")
        self.btn_src_save.clicked.connect(lambda: self.save_text("src"))
        self.btn_src_save.setEnabled(False)
        hh.addWidget(self.btn_recog)
        hh.addWidget(self.btn_src_save)
        self.src_prog = QProgressBar(textVisible=False)
        self.src_prog.setRange(0, 1000)
        v.addWidget(self.src_prog)
        self.src_text = QPlainTextEdit(objectName="stt")
        self.src_text.setPlaceholderText("[음성인식 실행]을 누르면 음성인식 서버의 인식 결과가 여기에 표시되고 자동 저장됩니다. 직접 수정하고 저장할 수 있습니다.")
        self.src_text.textChanged.connect(self._src_edited)
        v.addWidget(self.src_text, 1)
        self.lbl_server = QLabel()
        self.lbl_src_info = QLabel()
        self.lbl_full_dir = QLabel()
        self.lbl_full_dir.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        fh.addWidget(self.lbl_server)
        fh.addWidget(self.lbl_src_info)
        fh.addWidget(self.lbl_full_dir, 1)
        v.addWidget(foot)
        return f

    def _build_out_pane(self):
        f, v, hh, foot, fh = self._pane(3, "생성된 학습용 Wave")
        self.out_sub = self._sub("아직 생성된 파일이 없습니다")
        hh.addWidget(self.out_sub, 1)
        self.tg_after = QPushButton("노이즈 제거 후")
        self.tg_before = QPushButton("원음")
        self.tg_after.setToolTip("저장된 파일(노이즈 제거 후)의 파형과 소리")
        self.tg_before.setToolTip("같은 구간을 노이즈 제거 없이 자른 원음 (파일로 저장하지 않음)")
        grp = QButtonGroup(self)
        for b in (self.tg_after, self.tg_before):
            b.setCheckable(True)
            b.setProperty("kind", "toggle")
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            grp.addButton(b)
        self.tg_after.setChecked(True)
        self.tg_after.toggled.connect(self._toggle_before)
        tg = QHBoxLayout()
        tg.setSpacing(0)
        tg.addWidget(self.tg_after)
        tg.addWidget(self.tg_before)
        hh.addLayout(tg)
        self.btn_out_play = QPushButton("▶ 재생")
        self.btn_out_play.setToolTip("학습용 파일 재생 (Ctrl+Space)")
        self.btn_out_play.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_out_play.clicked.connect(self.play_out)
        hh.addWidget(self.btn_out_play)
        self.btn_out_del = QPushButton("🗑 삭제")
        self.btn_out_del.setProperty("kind", "danger")
        self.btn_out_del.setToolTip("선택한 학습용 파일 쌍(part-N.wav · stt-N.txt) 삭제 (Del)")
        self.btn_out_del.setAccessibleName("선택한 학습용 파일 쌍 삭제")
        self.btn_out_del.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_out_del.clicked.connect(self.delete_pair)
        hh.addWidget(self.btn_out_del)
        chips = QWidget(objectName="chips")
        self.chip_box = QHBoxLayout(chips)
        self.chip_box.setContentsMargins(12, 6, 12, 6)
        self.chip_box.setSpacing(8)
        self.chip_box.addStretch(1)
        sc = QScrollArea()
        sc.setWidget(chips)
        sc.setWidgetResizable(True)
        sc.setFixedHeight(46)
        sc.setFrameShape(QFrame.Shape.NoFrame)
        sc.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        v.addWidget(sc)
        self.chip_group = QButtonGroup(self)
        self.out_stack = QStackedWidget()
        empty = QLabel("①에서 음성이 명료한 구간을 선택하고\n[학습용 파일 생성하기]를 누르세요", objectName="empty")
        empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.out_wave = WaveformView(selectable=False, mono_family=self.mono_family)
        self.out_stack.addWidget(empty)
        self.out_stack.addWidget(self.out_wave)
        v.addWidget(self.out_stack, 1)
        self.lbl_out_path = QLabel()
        self.lbl_out_path.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_out_fmt = QLabel()
        fh.addWidget(self.lbl_out_path, 1)
        fh.addWidget(self.lbl_out_fmt)
        v.addWidget(foot)
        return f

    def _build_txt_pane(self):
        f, v, hh, foot, fh = self._pane(4, "학습용 Text")
        self.out_badge = QLabel()
        set_badge(self.out_badge, "none", "-")
        hh.addWidget(self.out_badge)
        hh.addStretch(1)
        self.btn_out_recog = b0 = QPushButton("음성인식 실행")
        b0.setProperty("kind", "primary")
        b0.setToolTip("선택한 분할 음성파일(part-N.wav)을 다시 인식해 stt-N.txt에 자동 저장 (Ctrl+F5)")
        b0.clicked.connect(self.run_out_stt)
        b1 = QPushButton("문장 전체 가져오기")
        b1.setToolTip("② 원본 음성인식 결과 전체를 가져옵니다 (가져온 뒤 [저장])")
        b1.clicked.connect(self.copy_from_src)
        self.btn_out_part = bp = QPushButton("선택 구간 문장 가져오기")
        bp.setToolTip("③에서 선택한 학습용 Wave 구간에 해당하는 ② 문장만 가져옵니다 (가져온 뒤 [저장])")
        bp.clicked.connect(self.copy_part_from_src)
        self.btn_out_save = b2 = QPushButton("저장")
        b2.setProperty("kind", "primary")
        b2.setToolTip("수정한 학습용 텍스트 저장 (Ctrl+S)")
        b2.clicked.connect(lambda: self.save_text("out"))
        b2.setEnabled(False)
        hh.addWidget(b1)
        hh.addWidget(bp)
        hh.addWidget(b0)
        hh.addWidget(b2)
        self.out_prog = QProgressBar(textVisible=False)
        self.out_prog.setRange(0, 1000)
        v.addWidget(self.out_prog)
        self.out_text = QPlainTextEdit(objectName="stt")
        self.out_text.setPlaceholderText("학습용 파일을 생성하면 잘라낸 음성을 자동으로 음성인식하여 여기에 표시합니다. 들어보고 틀린 부분을 고친 뒤 저장하세요.")
        self.out_text.setEnabled(False)
        self.out_text.textChanged.connect(self._out_edited)
        v.addWidget(self.out_text, 1)
        self.lbl_txt_path = QLabel("-")
        self.lbl_txt_path.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        fh.addWidget(self.lbl_txt_path, 1)
        fh.addWidget(QLabel("UTF-8 · 한 줄 전사"))
        v.addWidget(foot)
        return f

    def _build_auto_pane(self):
        f, v, hh, foot, fh = self._pane(3, "자동 분할 구간")
        self.auto_badge = QLabel()
        set_badge(self.auto_badge, "none", "-")
        hh.addWidget(self.auto_badge)
        hh.addStretch(1)
        self.btn_auto_all = QPushButton("전체 선택")
        self.btn_auto_all.setToolTip("모든 구간의 저장 선택을 켜거나 끕니다")
        self.btn_auto_all.clicked.connect(self.auto_select_all)
        self.btn_auto_run = QPushButton("자동 분할 실행")
        self.btn_auto_run.setToolTip("원본 인식 결과를 4~15초 구간으로 나눕니다. 선택한 노이즈 제거 강도를 적용합니다")
        self.btn_auto_run.clicked.connect(self.run_auto_split)
        self.btn_auto_save = QPushButton("선택 저장")
        self.btn_auto_save.setProperty("kind", "primary")
        self.btn_auto_save.setToolTip("선택한 구간 분할된 Wave 파일과 음성인식 Text 파일을 자동 분할 폴더(auto-part-wav·auto-part-stt)에 저장 (Ctrl+S)")
        self.btn_auto_save.clicked.connect(self.save_auto)
        self.btn_merge_prev = QPushButton("앞 구간과 합치기")
        self.btn_merge_prev.setToolTip("선택한 구간을 바로 앞 구간과 하나로 합칩니다 (Ctrl+Shift+↑)")
        self.btn_merge_prev.clicked.connect(lambda: self.merge_seg(-1))
        self.btn_merge_next = QPushButton("뒤 구간과 합치기")
        self.btn_merge_next.setToolTip("선택한 구간을 바로 뒤 구간과 하나로 합칩니다 (Ctrl+Shift+↓)")
        self.btn_merge_next.clicked.connect(lambda: self.merge_seg(1))
        for b in (self.btn_merge_prev, self.btn_merge_next, self.btn_auto_all, self.btn_auto_run, self.btn_auto_save):
            hh.addWidget(b)
        self.auto_stack = QStackedWidget()
        self.auto_empty = QLabel(objectName="empty")
        self.auto_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.seg_table = SegmentTable()
        self.seg_table.picked.connect(self._on_seg_picked)
        self.seg_table.playClicked.connect(self.play_seg)
        self.seg_table.edited.connect(self._on_seg_edited)
        self.auto_stack.addWidget(self.auto_empty)
        self.auto_stack.addWidget(self.seg_table)
        v.addWidget(self.auto_stack, 1)
        self.lbl_auto_dirs = QLabel()
        self.lbl_auto_dirs.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        fh.addWidget(self.lbl_auto_dirs, 1)
        v.addWidget(foot)
        self._auto_timer = QTimer(self)  # 문장 수정은 잠시 뒤 구간 기록에 저장한다
        self._auto_timer.setSingleShot(True)
        self._auto_timer.setInterval(500)
        self._auto_timer.timeout.connect(self._auto_write_record)
        return f

    def _build_auto_wave_pane(self):
        f, v, hh, _, _ = self._pane(1, "원본 파형")
        hh.addStretch(1)
        self.auto_lcd = QLabel("00:00:00.0", objectName="lcd")
        self.btn_auto_play = QPushButton("▶ 원본 재생")
        self.btn_auto_play.setProperty("kind", "primary")
        self.btn_auto_play.setToolTip("원본 재생 / 일시정지 (Space)")
        self.btn_auto_play.clicked.connect(self.toggle_src_play)
        stop = QPushButton("■ 정지")
        stop.clicked.connect(self.player.stop)
        hh.addWidget(self.auto_lcd)
        hh.addWidget(self.btn_auto_play)
        hh.addWidget(stop)
        self.auto_wave = WaveformView(selectable=False, mono_family=self.mono_family)
        self.auto_wave.playheadMoved.connect(self._on_wave_click)
        self.auto_wave.bandEdited.connect(self._on_band_edited)
        v.addWidget(self.auto_wave, 1)
        v.addWidget(OverviewBar(self.auto_wave))
        return f

    def _build_auto_text_pane(self):
        f, v, hh, _, _ = self._pane(2, "원본 음성인식 결과")
        hh.addStretch(1)
        self.btn_auto_recog = QPushButton("음성인식 실행")
        self.btn_auto_recog.setProperty("kind", "primary")
        self.btn_auto_recog.setToolTip("원본 전체를 인식합니다. 끝나면 구간을 자동으로 나눕니다 (F5)")
        self.btn_auto_recog.clicked.connect(lambda: self.run_src_stt(False))
        hh.addWidget(self.btn_auto_recog)
        prog = QProgressBar(textVisible=False)
        prog.setRange(0, 1000)
        self.src_prog.valueChanged.connect(prog.setValue)
        v.addWidget(prog)
        self.auto_text = QPlainTextEdit(objectName="stt", readOnly=True)
        self.auto_text.setPlaceholderText("[음성인식 실행]을 누르면 인식 결과가 여기에 표시됩니다. 원본 문장 수정은 메인 창 ②에서 합니다.")
        v.addWidget(self.auto_text, 1)
        return f

    def _build_auto_dialog(self):
        """자동분할생성 창: 파일 선택부터 저장까지 이 창에서 끝낸다. 열려 있는 동안 메인 창은 쓸 수 없어 두 작업이 섞이지 않는다."""
        d = self.auto_dlg = QDialog(self)
        d.setWindowTitle("자동분할생성")
        d.resize(1280, 840)
        d.setMinimumSize(1100, 640)
        d.finished.connect(self._auto_closed)
        root = QVBoxLayout(d)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)
        top = QHBoxLayout()
        top.setSpacing(8)
        self.btn_auto_prev = QPushButton("◀ 이전")
        self.btn_auto_prev.setToolTip("이전 파일 (PgUp)")
        self.btn_auto_prev.clicked.connect(lambda: self.step_file(-1))
        self.auto_file = FileCombo()
        self.auto_file.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.auto_file.setAccessibleName("원본 녹취 파일")
        self.auto_file.currentIndexChanged.connect(self._auto_pick_file)
        self.btn_auto_next = QPushButton("다음 ▶")
        self.btn_auto_next.setToolTip("다음 파일 (PgDn)")
        self.btn_auto_next.clicked.connect(lambda: self.step_file(1))
        top.addWidget(self.btn_auto_prev)
        top.addWidget(self.auto_file, 1)
        top.addWidget(self.btn_auto_next)
        top.addWidget(self._sep())
        zoom = (("＋", "확대", lambda: self._auto_zoom(0.6), "확대 (Shift+↑)", "Shift+Up"),
                ("－", "축소", lambda: self._auto_zoom(1 / 0.6), "축소 (Shift+↓)", "Shift+Down"),
                ("⤢", "구간 맞춤", self._auto_zoom_seg, "고른 구간 맞춤 (Shift+S)", "Shift+S"),
                ("⇔", "전체", lambda: self.auto_wave.zoom_all(), "전체 보기 (Shift+A)", "Shift+A"))
        for sym, label, slot, tip, _ in zoom:  # 구간 시작·끝을 세밀하게 끌 수 있게 파형을 확대한다
            top.addWidget(self._tb(sym, label, slot, tip))
        top.addWidget(self._sep())
        self.auto_nr =self._tool_combo(top, "노이즈 제거", [denoise.LEVEL_NAMES[i] for i in range(4)], self.nr.currentIndex())
        self.auto_pacing = self._tool_combo(top, "리얼타임 페이싱", PACING_NAMES, self.pacing.currentIndex())
        self.auto_pacing.setToolTip(PACING_TIP)
        for a, b in ((self.nr, self.auto_nr), (self.pacing, self.auto_pacing)):  # 메인 창과 값을 함께 쓴다
            a.currentIndexChanged.connect(b.setCurrentIndex)
            b.currentIndexChanged.connect(a.setCurrentIndex)
        root.addLayout(top)
        upper = QWidget()
        uh = QHBoxLayout(upper)
        uh.setContentsMargins(0, 0, 0, 0)
        uh.setSpacing(8)
        uh.addWidget(self._build_auto_wave_pane(), 3)
        uh.addWidget(self._build_auto_text_pane(), 2)
        # 위(파형·원본 문장)와 아래(구간 목록) 사이 경계를 끌어 높이를 나눈다. 창을 늘리면 두 영역이 같은 비율로 커진다
        sp = self.auto_split = QSplitter(Qt.Orientation.Vertical, objectName="autoSplit")
        sp.setChildrenCollapsible(False)
        sp.setHandleWidth(8)
        sp.addWidget(upper)
        sp.addWidget(self._build_auto_pane())
        sp.setStretchFactor(0, 1)
        sp.setStretchFactor(1, 1)
        self._auto_split_even = True  # 처음 열 때 반씩 나눈다. 그 뒤는 사용자가 정한 높이를 유지한다
        sp.handle(1).setToolTip("끌어서 위·아래 영역 높이를 조절합니다")
        root.addWidget(sp, 1)
        foot = QHBoxLayout()
        self.auto_msg = QLabel(objectName="hint")
        self.auto_msg.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        close = QPushButton("닫기")
        close.clicked.connect(d.reject)
        foot.addWidget(self.auto_msg, 1)
        foot.addWidget(close)
        root.addLayout(foot)
        for b in d.findChildren(QPushButton):  # Space·Enter가 단축키와 문장 수정에 쓰이도록 단추가 키를 가져가지 않게 한다
            b.setAutoDefault(False)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for key, slot in (("Space", self.toggle_src_play), ("Ctrl+Space", self._auto_play_current), ("Ctrl+S", self.save_auto),
                          ("F5", lambda: self.run_src_stt(False)), ("PgUp", lambda: self.step_file(-1)),
                          ("PgDown", lambda: self.step_file(1)),
                          ("Ctrl+Shift+Up", lambda: self.merge_seg(-1)), ("Ctrl+Shift+Down", lambda: self.merge_seg(1)),
                          *((z[4], z[2]) for z in zoom),
                          ("Ctrl+Up", lambda: self.auto_wave.set_vzoom(self.auto_wave.vzoom * 1.5)),
                          ("Ctrl+Down", lambda: self.auto_wave.set_vzoom(self.auto_wave.vzoom / 1.5))):
            QShortcut(QKeySequence(key), d).activated.connect(slot)

    def _build_status(self):
        box = QWidget(objectName="statusBox")
        box.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        def row(*specs):
            w = QWidget()
            h = QHBoxLayout(w)
            h.setContentsMargins(0, 3, 0, 3)
            h.setSpacing(0)
            out = []
            for width, name in specs:
                lab = QLabel()
                if name:
                    lab.setObjectName(name)
                if width:
                    lab.setFixedWidth(width)
                else:
                    lab.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
                h.addWidget(lab, 0 if width else 1)
                out.append(lab)
            v.addWidget(w)
            return out

        # 저장 폴더 7곳을 1440px에서 줄이지 않고 보이도록 앞 칸을 좁혔다 (v0.2.0, NFR-07)
        self.st_ch, self.st_dur1, self.st_sel, self.st_msg = row((64, None), (80, "num"), (260, "num"), (0, None))
        self.st_orig, self.st_dur2, self.st_fmt, self.st_prog = row((64, None), (80, "num"), (440, "fmt"), (0, None))
        old = self.st_prog  # 저장 폴더 7곳: 넘치면 끝을 …로 줄인다 (D-06, NFR-07)
        self.st_prog = ElideLabel()
        self.st_prog.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        old.parentWidget().layout().replaceWidget(old, self.st_prog)
        old.deleteLater()
        self.st_orig.setText("원본")
        self.st_dur1.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.st_dur2.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return box

    def _build_drawer(self):
        d = QFrame(self.work, objectName="drawer")
        d.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        v = QVBoxLayout(d)
        v.setContentsMargins(1, 1, 1, 1)
        v.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(12, 8, 12, 8)
        head.addWidget(QLabel("파일 목록", objectName="paneTitle"))
        self.drawer_dir = self._sub()
        head.addWidget(self.drawer_dir, 1)
        close = QPushButton("닫기")
        close.clicked.connect(self.toggle_drawer)
        head.addWidget(close)
        v.addLayout(head)
        flt = QHBoxLayout()
        flt.setContentsMargins(12, 0, 12, 8)
        self.flt_text = QLineEdit(placeholderText="파일 이름 검색")
        self.flt_state = QComboBox()
        self.flt_state.addItems(["전체", "미처리", "생성 완료"])
        self.flt_text.textChanged.connect(self._filter_list)
        self.flt_state.currentIndexChanged.connect(self._filter_list)
        flt.addWidget(self.flt_text, 1)
        flt.addWidget(self.flt_state)
        v.addLayout(flt)
        self.file_list = QListWidget()
        self.file_list.itemActivated.connect(lambda it: self._open_from_list(it))
        self.file_list.itemClicked.connect(lambda it: self._open_from_list(it))
        v.addWidget(self.file_list, 1)
        self.drawer_sum = QLabel(objectName="hint")
        self.drawer_sum.setContentsMargins(12, 6, 12, 6)
        v.addWidget(self.drawer_sum)
        d.hide()
        self.drawer = d

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.drawer.setGeometry(8, 8, 420, max(200, self.work.height() - 16))

    # ================= 폴더·파일 =================
    def _startup(self):
        if self.folders.src and Path(self.folders.src).is_dir():
            self.open_folders(self.folders)
        else:
            self.message("[저장 폴더]에서 원본 음성 폴더를 지정하세요.")
            self.open_folder_dialog()

    def choose_source(self):
        d = pick_folder(self, "원본 음성 폴더 선택", self.folders.src or str(Path.home()))
        if d:
            self.open_folders(replace(self.folders, src=str(Path(d))))

    def open_folder_dialog(self):
        dlg = FolderDialog(self.folders, self)
        if dlg.exec():
            self.open_folders(dlg.folders())

    def open_folders(self, folders):
        if not self.confirm_unsaved():
            return
        self.stop_src_stt()
        self._auto_flush()
        self._auto_cancel()
        self.folders = folders
        self.cfg["folders"] = asdict(folders)
        self._save_cfg()
        self._scan_sources(folders)
        self.drawer_dir.setText(self.folders.src)
        self._fill_list()
        self.cur = -1
        if not self.sources:
            self._clear_file()
            self.message(f"원본 음성 폴더에 .wav 파일이 없습니다: {folders.src}" + self._convert_hint(folders.src), error=True)
            return
        self.load_index(self._first_index(), ask=False)
        if paths.folder_conflict(folders):  # 설정 파일로 겹친 폴더를 열면 바로 알린다 (V3R-2)
            self.message(paths.folder_conflict_message(folders) + " 자동분할생성은 [저장 폴더]에서 바꾼 뒤 쓸 수 있습니다.", error=True)
        elif paths.merge_folder_conflicts(folders):
            self.message(paths.merge_conflict_message(folders) + " 대화 병합은 [저장 폴더]에서 바꾼 뒤 쓸 수 있습니다.", error=True)

    def _scan_sources(self, folders):
        """원본 폴더의 .wav 목록과 헤더 정보·생성 쌍 수·병합 표시를 다시 읽는다."""
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            # 지정한 원본 음성 폴더 안의 .wav만 대상이다(다른 폴더를 대신 보여 주지 않는다 — 2026-12-20 사용자 결정)
            self.sources = paths.list_sources(folders.src)
            self.infos = {}
            for p in self.sources:  # 헤더만 읽는다 (NFR-03)
                try:
                    self.infos[p] = wavio.read_info(p)
                except (wavio.UnsupportedWav, OSError) as e:
                    self.infos[p] = str(e)
            self.counts = paths.pair_counts(folders)
            self._load_merge_marks()
        finally:
            QGuiApplication.restoreOverrideCursor()

    def _first_index(self):
        """처음 열 파일: 읽을 수 있는 파일 중 학습용 파일이 없는 첫 파일."""
        readable = [i for i, p in enumerate(self.sources) if isinstance(self.infos.get(p), wavio.WavInfo)]
        return next((i for i in readable if not self.counts.get(self.sources[i].stem.lower())), readable[0] if readable else 0)

    @staticmethod
    def _convert_hint(folder):
        """폴더에 mp3·m4a가 있으면 [음성 변환] 안내를 덧붙인다 (FR-49)."""
        n = len(transcode.list_targets(folder)) if folder else 0
        return f" · mp3·m4a {n}개는 [음성 변환](F8)으로 .wav를 만드세요" if n else ""

    def _load_merge_marks(self):
        """파일 목록의 병합 표시 자료: 짝 있는 rx/tx와 병합 완료 키 (FR-46)."""
        self.merge_keys = merge.partner_keys(self.sources)
        self.merge_done = paths.merge_done_keys(self.folders)

    def _fill_list(self):
        self.file_list.clear()
        self.auto_file.blockSignals(True)
        self.auto_file.clear()
        for i, p in enumerate(self.sources):
            it = QListWidgetItem()
            it.setData(Qt.ItemDataRole.UserRole, i)
            self.file_list.addItem(it)
            self.auto_file.addItem("")
            self._list_text(i)
        self.auto_file.blockSignals(False)
        self._filter_list()

    def _list_text(self, i):
        it = self.file_list.item(i)
        if it is None:
            return
        p = self.sources[i]
        n = self.counts.get(p.stem.lower(), 0)
        info = self.infos.get(p)
        ok = isinstance(info, wavio.WavInfo)
        dur = f"{info.duration:.1f}초" if ok else "읽기 불가"
        key = self.merge_keys.get(str(p).lower())
        mark = ""
        tip = wavio.describe(info) if ok else f"건너뜀: {info}"
        if key is not None:  # 짝 있는 _rx/_tx에만 병합 표시를 덧붙인다 (FR-46)
            done = key.lower() in self.merge_done
            mark = "    병합 ✔" if done else "    병합 ○"
            tip += f"\n{'대화 병합 완료' if done else '대화 병합 미처리'} (짝: {key})"
        it.setText(f"{'✔' if n else '○' if ok else '✕'}  {p.name}    {f'{n}쌍 · ' if n else ''}{dur}{mark}")
        self.auto_file.setItemText(i, it.text())
        it.setToolTip(tip)
        it.setData(Qt.ItemDataRole.UserRole + 1, n)

    def _filter_list(self):
        q = self.flt_text.text().strip().lower()
        mode = self.flt_state.currentIndex()
        for i in range(self.file_list.count()):
            it = self.file_list.item(i)
            p = self.sources[i]
            n = it.data(Qt.ItemDataRole.UserRole + 1) or 0
            hide = (q and q not in p.name.lower()) or (mode == 1 and n) or (mode == 2 and not n)
            it.setHidden(bool(hide))
        done = sum(1 for p in self.sources if self.counts.get(p.stem.lower()))
        self.drawer_sum.setText(f"전체 {len(self.sources):,}개 · 생성 완료 {done:,}개 · 미처리 {len(self.sources) - done:,}개")

    def _open_from_list(self, it):
        i = it.data(Qt.ItemDataRole.UserRole)
        if i != self.cur:
            self.load_index(i)

    def toggle_drawer(self):
        self.drawer.setVisible(not self.drawer.isVisible())
        if self.drawer.isVisible():
            self.drawer.raise_()
            if 0 <= self.cur < self.file_list.count():
                self.file_list.setCurrentRow(self.cur)
                self.file_list.scrollToItem(self.file_list.item(self.cur))
            self.flt_text.setFocus()

    def step_file(self, d):
        """이전/다음 파일. 읽을 수 없는 파일은 건너뛴다 (NFR-05)."""
        n = len(self.sources)
        for k in range(1, n + 1):
            i = (self.cur + d * k) % n
            if isinstance(self.infos.get(self.sources[i]), wavio.WavInfo):
                if i != self.cur:
                    self.load_index(i)
                return
        self.message("읽을 수 있는 다른 파일이 없습니다.")

    def confirm_unsaved(self):
        if not (self.src_dirty or self.out_dirty):
            return True
        which = "②원본 인식 결과" if self.src_dirty else ""
        if self.out_dirty:
            which += (", " if which else "") + "④학습용 Text"
        r = QMessageBox.question(self._box_parent(), "저장하지 않은 텍스트", f"{which}를 수정했습니다. 저장할까요?",
                                 QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel)
        if r == QMessageBox.StandardButton.Cancel:
            return False
        if r == QMessageBox.StandardButton.Save:
            if self.src_dirty and not self.save_text("src"):
                return False
            if self.out_dirty and not self.save_text("out"):
                return False
        self.src_dirty = self.out_dirty = False
        return True

    def _clear_file(self):
        """읽을 수 없는 파일·빈 폴더: 이전 파일 내용이 남지 않도록 ②~④를 모두 비운다 (m-1)."""
        self.audio = None
        self.wave.set_audio(None, 8000)
        self.auto_wave.set_audio(None, 8000)
        self._spin_range()
        self.pairs = []
        self.meta = {"words": [], "parts": {}}
        self._src_words = ([], 0.0)
        self._src_range = None
        self._auto_set_segs([], None)
        self.cur_pair = -1
        self._render_chips()
        self._show_pair()
        self._set_src_text("")
        set_badge(self.src_badge, "none", "-")
        self.src_prog.setValue(0)
        self.lbl_src_info.setText("")
        self.src_dirty = self.out_dirty = False
        self.lbl_cur.setText("파일 없음")
        self._update_controls()

    def load_index(self, i, ask=True):
        if ask and not self.confirm_unsaved():
            return
        self.player.stop()
        self.stop_src_stt()
        self._auto_flush()
        self._auto_cancel()
        self.cur = i
        p = self.sources[i]
        self.lbl_cur.setText(f"{p.name}  ({i + 1} / {len(self.sources):,})")
        self.setWindowTitle(f"WavePro {__version__} — {p}")
        self.src_sub.setText(p.name)
        self.file_list.setCurrentRow(i)
        self._auto_show_file()
        try:
            self.audio = wavio.read(p)
        except (wavio.UnsupportedWav, OSError) as e:
            self._clear_file()
            self.lbl_cur.setText(f"{p.name}  ({i + 1} / {len(self.sources):,})")
            self.message(f"{p.name}: 읽을 수 없는 파일입니다 ({e}). 다음 파일로 넘어가세요.", error=True)
            self._update_status()
            return
        self.profile = None
        self.wave.set_audio(self.audio.mono(), self.audio.rate)
        if self.auto_mode:
            self.auto_wave.set_audio(self.audio.mono(), self.audio.rate)
        self._show_time(0)
        self._spin_range()
        # ② 기존 원본 인식 결과
        text = paths.read_text(paths.full_stt_path(self.folders, p.stem))
        self._set_src_text(text or "")
        set_badge(self.src_badge, "ok" if text is not None else "none", "저장됨" if text is not None else "미실행")
        self.src_prog.setValue(0)
        self.lbl_src_info.setText("")
        self.meta = paths.load_meta(self.folders, p.stem)  # 원본 인식 단어 시간 + 분할 구간
        self._src_words = (self.meta.get("words") or [], 0.0)
        self._src_range = None
        self._auto_load(p.stem)
        # ③④ 기존 학습용 쌍
        self.pairs = []
        for n in sorted(paths.existing_numbers(self.folders, p.stem)):
            pair = self._load_pair(p.stem, n)
            if pair:
                self.pairs.append(pair)
        self.cur_pair = len(self.pairs) - 1
        self._render_chips()
        self._show_pair()
        self._update_status()
        self._update_controls()
        self.message(f"{p.name} 불러옴" + (f" · 기존 학습용 파일 {len(self.pairs)}쌍" if self.pairs else ""))

    def _load_pair(self, base, n):
        wav = paths.part_wav_path(self.folders, base, n)
        txt = paths.part_txt_path(self.folders, base, n)
        if str(wav) in self._pending:  # 아직 인식 중인 쌍은 같은 객체를 다시 쓴다 (M-2)
            return self._pending[str(wav)]
        samples, rate = np.zeros((0, 1), np.float32), self.audio.rate
        if wav.exists():
            try:
                a = wavio.read(wav)
                samples, rate = a.samples, a.rate
            except (wavio.UnsupportedWav, OSError):
                pass
        text = paths.read_text(txt)
        span = self.meta.get("parts", {}).get(str(n))
        t0, t1, before = None, None, None
        if span and len(span) == 2:  # 구간 기록이 있으면 원본 구간 표시·원음 비교를 되살린다
            t0, t1 = float(span[0]), float(span[1])
            before = segment.fade(segment.cut(self.audio.samples, self.audio.rate, t0, t1), self.audio.rate)
        return Pair(n, wav, txt, samples, before, rate, t0, t1, text=text or "", state="ok" if text is not None else "err",
                    error="" if text is not None else "텍스트 파일 없음")

    # ================= 선택 구간 =================
    def _spin_range(self):
        d = self.wave.duration
        for s in (self.sp_start, self.sp_end):
            s.blockSignals(True)
            s.setRange(0, d)
            s.blockSignals(False)
        # 새 파일을 넣으면 파형 선택이 신호 없이 지워지므로 시작·끝·길이 표시를 함께 비운다
        self._on_selection(self.wave.sel)

    def _on_selection(self, sel):
        for s, v in ((self.sp_start, sel[0] if sel else 0), (self.sp_end, sel[1] if sel else 0)):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)
        if sel:
            ln = sel[1] - sel[0]
            over = ln > segment.MAX_SEG_S
            self.lbl_len.setText(f"길이 {ln:.3f}초{' — 30초 초과' if over else ''} (최대 30초)")
            self.lbl_len.setObjectName("over" if over else "")
            self.lbl_len.style().unpolish(self.lbl_len)
            self.lbl_len.style().polish(self.lbl_len)
        else:
            self.lbl_len.setText("길이 - (최대 30초)")
            self.lbl_len.setObjectName("")
            self.lbl_len.style().unpolish(self.lbl_len)
            self.lbl_len.style().polish(self.lbl_len)
        self._update_status()
        self._update_controls()

    def _spin_changed(self):
        a, b = self.sp_start.value(), self.sp_end.value()
        if b > a:
            self.wave.set_selection((a, b))
        elif self.sp_start.hasFocus() or self.sp_end.hasFocus() or b != 0:
            self._on_selection(self.wave.sel)  # 입력칸을 실제 선택 값으로 되돌린다 (m-6)
            self.message("끝은 시작보다 커야 합니다.", error=True)

    def _cur_pos(self):
        if self.player.is_playing("src"):
            return self.player.current()
        return self.wave.playhead or 0.0

    def mark_start(self):
        if self.audio is None:
            return
        t = self._cur_pos()
        if t >= self.wave.duration - segment.MIN_SEG_S:  # 파일 끝에서는 앞 1초를 선택한다 (m-5)
            self.wave.set_selection((max(0.0, self.wave.duration - 1.0), self.wave.duration))
            return
        end = self.wave.sel[1] if self.wave.sel and self.wave.sel[1] > t + 0.05 else min(self.wave.duration, t + 1.0)
        self.wave.set_selection((t, end))

    def mark_end(self):
        if self.audio is None:
            return
        t = self._cur_pos()
        if t <= segment.MIN_SEG_S:  # 파일 처음에서는 뒤 1초를 선택한다
            self.wave.set_selection((0.0, min(self.wave.duration, 1.0)))
            return
        start = self.wave.sel[0] if self.wave.sel and self.wave.sel[0] < t - 0.05 else max(0.0, t - 1.0)
        self.wave.set_selection((start, t))

    def _zoom(self, k):
        if self.audio is None:
            return
        c = (self.wave.sel[0] + self.wave.sel[1]) / 2 if self.wave.sel and k < 1 else (self.wave.view[0] + self.wave.view[1]) / 2
        self.wave.zoom_at(c, k)

    def _auto_zoom(self, k):
        """자동분할생성 창 파형 확대·축소. 확대는 고른 구간을 가운데에 둔다."""
        if self.audio is None:
            return
        s, v = self._cur_seg(), self.auto_wave.view
        c = (s.t0 + s.t1) / 2 if s and k < 1 else (v[0] + v[1]) / 2
        self.auto_wave.zoom_at(c, k)

    def _auto_zoom_seg(self):
        s = self._cur_seg()
        if s is None:
            self.message("구간을 먼저 고르세요.")
            return
        pad = max(0.3, s.duration * 0.1)  # 경계 밖도 조금 보여야 끌어서 늘릴 수 있다
        self.auto_wave.set_view(s.t0 - pad, s.t1 + pad)

    def _nudge(self, d):
        if self.audio is None:
            return
        t = max(0.0, min(self.wave.duration, (self.wave.playhead or 0.0) + d))
        self.wave.set_playhead(t)
        self.lcd.setText(fmt_lcd(t))

    # ================= 재생 =================
    def toggle_src_play(self):
        if self.audio is None:
            return
        if self.player.is_playing("src"):
            self.player.stop()  # 일시정지: 재생 위치 유지
            return
        wave = self._wave()
        start = wave.playhead or 0.0
        if start >= wave.duration - 0.05:
            start = 0.0
        if self.player.play("src", self.audio.samples, self.audio.rate, start):
            self.btn_src_play.setText("❚❚ 일시정지")
            self.btn_auto_play.setText("❚❚ 일시정지")
            self.message("원본 재생 중")

    def play_selection(self):
        if self.audio is None or not self.wave.sel:
            self.message("선택 구간이 없습니다.")
            return
        if self.player.play("sel", self.audio.samples, self.audio.rate, *self.wave.sel):
            self.message("원본 선택 구간 재생 중")

    def play_out(self):
        p = self._pair()
        if p is None or not len(p.after):
            self.message("생성된 학습용 파일이 없습니다.")
            return
        before = self.show_before and p.before is not None
        if self.player.play("out", p.before if before else p.after, p.rate):
            self.message("분할 음성 재생 중 " + ("(노이즈 제거 전 원음)" if before else "(노이즈 제거 후, 저장본)"))

    def _wave(self):
        return self.auto_wave if self.auto_mode else self.wave

    def _show_time(self, t):
        self.lcd.setText(fmt_lcd(t))
        self.auto_lcd.setText(fmt_lcd(t))

    def _on_play_pos(self, tag, t):
        if tag in ("src", "sel"):
            self._wave().set_playhead(t)
            self._show_time(t)
        elif tag == "seg" and self._play_seg is not None:
            self.auto_wave.set_playhead(self._play_seg.t0 + t)
            self._show_time(self._play_seg.t0 + t)
        elif tag == "out":
            self.out_wave.set_playhead(t)

    def _on_play_stop(self, tag, t):
        if tag in ("src", "sel"):
            self.btn_src_play.setText("▶ 원본 재생")
            self.btn_auto_play.setText("▶ 원본 재생")
            if t is not None:
                self._wave().set_playhead(t)
                self._show_time(t)
        elif tag == "out":
            self.out_wave.set_playhead(None)
        elif tag == "seg":
            self._play_seg = None
            self.seg_table.set_playing(None)
        self.message("정지")

    # ================= 음성인식 =================
    def _stt_config(self):
        try:
            stt = config.load_stt(self.cfg)
        except config.SttConfigError as e:
            return None, str(e)
        model = self.cfg.get("model") or (stt.get("models") or ["model_v2"])[0]
        return (stt, model), ""

    def _load_stt_label(self):
        got, err = self._stt_config()
        if got:
            stt, model = got
            self.lbl_server.setText(f"서버 {config.server_label(stt)} · {model}")
            self.lbl_server.setToolTip(f"설정 출처: {stt['source']} · API 키 {config.mask(stt.get('api_key', '')) or '없음'}")
        else:
            self.lbl_server.setText("✕ 음성인식 API 키 미설정 ([설정] → [음성인식 서버 설정])" if "API 키" in err
                                    else "✕ 음성인식 서버 미설정 ([설정] → [음성인식 서버 설정])")
            self.lbl_server.setToolTip(err)

    def open_settings(self):
        dlg = SettingsDialog(self.cfg, self)
        if dlg.exec():
            self.cfg.update(config.masked(dlg.values()))  # 새 키도 화면에 찍힐 때 가린다
            self._save_cfg()
            self._load_stt_label()
            self._refresh_src_badge()  # 설정 전에 붙은 "✕ 서버 미설정" 배지를 현재 상태로 바꾼다
            self.message(f"음성인식 서버 설정 저장: {self.lbl_server.text()}")

    def _refresh_src_badge(self):
        """② 배지를 현재 상태로 다시 표시: 인식 중 / 수정됨 / 저장된 결과 있음 / 미실행."""
        if self.src_worker is not None:
            return
        if self.src_dirty:
            set_badge(self.src_badge, "edit", "수정됨 (저장 안 됨)")
        elif self.audio is not None and paths.full_stt_path(self.folders, self.sources[self.cur].stem).exists():
            set_badge(self.src_badge, "ok", "저장됨")
        else:
            set_badge(self.src_badge, "none", "미실행")

    def run_src_stt(self, selection_only):
        if self.src_worker is not None:
            self.stop_src_stt()
            return
        if self.audio is None:
            return
        got, err = self._stt_config()
        if not got:
            self.message(err, error=True)
            set_badge(self.src_badge, "err", "서버 미설정")
            return
        if selection_only and not self.wave.sel:
            self.message("선택 구간이 없습니다.")
            return
        x = segment.cut(self.audio.samples, self.audio.rate, *self.wave.sel) if selection_only else self.audio.samples
        self._src_scope = f"선택 구간 {len(x) / self.audio.rate:.3f}초" if selection_only else f"{len(x) / self.audio.rate:.3f}초 음성"
        self._src_full = not selection_only
        self._src_offset = self.wave.sel[0] if selection_only else 0.0  # 선택 구간 인식의 단어 시간은 구간 시작 기준
        self._src_req_range = tuple(self.wave.sel) if selection_only else None
        stt = config.masked(got[0])
        stt["result"] = dict(stt.get("result") or {}, word_alignment=True)  # 단어별 시간 → 선택 구간 문장 가져오기
        self.src_worker = self._start_stt(convert.to_stt_pcm(x, self.audio.rate), (stt, got[1]), "src")
        self._recog_text("인식 중지")
        set_badge(self.src_badge, "warn", "인식 중…")
        if self.auto_mode:
            self._auto_refresh()
        self.src_prog.setValue(0)
        self.src_text.setReadOnly(True)  # 인식 중 입력한 내용이 결과로 덮이지 않게 (m-3)

    def _recog_text(self, text):
        self.btn_recog.setText(text)
        self.btn_auto_recog.setText(text)

    def _start_stt(self, pcm, got, tag):
        w = self.stt_factory(pcm, got[0], got[1], self)
        w.tag = tag
        w.progressed.connect(self._on_stt_progress)
        w.result.connect(self._on_stt_result)
        self._workers.add(w)
        w.start()
        return w

    def _on_stt_progress(self, w, r):
        if w.tag == "src" and w is self.src_worker:
            self.src_prog.setValue(int(r * 1000))
        elif isinstance(w.tag, Pair) and self._pair() is w.tag:
            self.out_prog.setValue(int(r * 1000))

    def _on_stt_result(self, w, r, err):
        self._workers.discard(w)
        w.wait(2000)
        w.deleteLater()
        if isinstance(r, dict):
            text, words = r.get("transcript", ""), r.get("words") or []
        else:
            text, words = r, []
        if w.tag == "src":
            if w is self.src_worker:  # 중지했거나 파일을 바꾼 뒤 도착한 결과는 버린다
                self._src_stt_ok(text, words) if text is not None else self._src_stt_fail(err)
        elif isinstance(w.tag, Pair):
            self._pair_stt_done(w.tag, text, err)

    def stop_src_stt(self):
        if self.src_worker is not None:
            self.src_worker.cancel()
            self.src_worker = None
            self._recog_text("음성인식 실행")
            set_badge(self.src_badge, "warn", "중지됨")
            self.src_prog.setValue(0)
            self.src_text.setReadOnly(False)

    def _src_stt_ok(self, text, words=()):
        self.src_worker = None
        self.src_text.setReadOnly(False)
        self._recog_text("음성인식 실행")
        self._set_src_text(text)
        self._src_words = (list(words), self._src_offset)
        self._src_range = self._src_req_range
        self.src_prog.setValue(1000)
        self.lbl_src_info.setText(self._src_scope)
        if self._src_full:  # 원본 전체 인식 결과는 바로 저장한다(기존 파일 덮어쓰기)
            base = self.sources[self.cur].stem
            self.meta["words"] = list(words)  # 단어별 시간: 학습용 파일 생성 시 선택 구간 문장을 가져온다
            try:
                paths.save_meta(self.folders, base, self.meta)
            except OSError as e:
                self.message(f"단어 시간 기록 저장 실패: {e}", error=True)
            if self.save_text("src", quiet=True):
                set_badge(self.src_badge, "ok", "자동 저장됨")
                note = "" if words else " · 단어 시간 정보 없음(선택 구간 문장 가져오기 불가)"
                self.message(f"원본 음성인식 완료 · {paths.full_stt_path(self.folders, base)} 자동 저장{note}", error=not words)
            self._auto_refresh()
            if words:
                self._auto_after_stt(base)
            return
        self.src_dirty = True  # 선택 구간만 인식한 결과는 전체 결과를 덮어쓰지 않도록 자동 저장하지 않는다
        set_badge(self.src_badge, "edit", "선택 구간 인식 (저장 안 됨)")
        self.message("선택 구간 인식 완료. 원본 전체 결과로 저장하려면 [저장]을 누르세요.")

    def _src_stt_fail(self, err):
        self.src_worker = None
        self.src_text.setReadOnly(False)
        self._recog_text("음성인식 실행")
        set_badge(self.src_badge, "err", "인식 실패")
        self.src_prog.setValue(0)
        self.message(f"원본 음성인식 실패: {err}", error=True)

    # ================= 학습용 파일 생성 =================
    def create_pair(self):
        if self.audio is None:
            return
        sel = self.wave.sel
        if not sel:  # 구간을 고르지 않음: 30초 이하 파일은 전체, 더 길면 고르는 방법을 알린다
            dur = self.audio.duration
            if not segment.selection_ok(0.0, dur):
                self.message(f"① 원본 파형에서 마우스로 끌어 {segment.MAX_SEG_S:.0f}초 이하 구간을 고른 뒤 [학습용 파일 생성하기]를 누르세요. "
                             f"(이 파일은 {dur:.1f}초라 전체를 한 번에 만들 수 없습니다)", error=True)
                return
            sel = (0.0, dur)
        if not segment.selection_ok(*sel):
            self.message("0.05초 이상 30초 이하의 구간을 선택하세요.", error=True)
            return
        if self._creating:
            self.message("이전 학습용 파일을 저장하는 중입니다. 잠시 후 다시 누르세요.")
            return
        if self.out_dirty and not self.confirm_unsaved():
            return
        a = self.audio
        level = self.nr.currentIndex()
        base = self.sources[self.cur].stem
        folders, profile, rate, sampwidth = self.folders, self.profile, a.rate, a.info.sampwidth
        raw = segment.cut(a.samples, rate, *sel)
        mono = a.mono() if level and profile is None else None

        def job():  # 작업 스레드: 잡음 추정 → 노이즈 제거 → 페이드 → 번호 정해 저장 (NFR-04)
            prof = profile if mono is None else denoise.estimate_profile(mono, rate)
            applied = level if (level and prof is not None and len(raw) >= prof.nperseg) else 0
            after = segment.fade(denoise.reduce(raw, rate, prof, applied), rate)
            before = segment.fade(raw, rate)
            n = paths.next_number(folders, base)
            for _ in range(100):  # 다른 프로그램이 같은 번호를 먼저 만든 경우 다음 번호
                wav = paths.part_wav_path(folders, base, n)
                try:
                    wavio.write(wav, after, rate, sampwidth)
                    return {"n": n, "wav": wav, "after": after, "before": before, "profile": prof, "applied": applied}
                except FileExistsError:
                    n += 1
            raise OSError("저장할 번호를 정하지 못했습니다.")

        self._creating = True
        self.out_text.setReadOnly(True)  # 만드는 동안 ④에 입력한 내용이 새 쌍 표시로 사라지지 않게 (n-1)
        self._update_controls()
        self.message("학습용 파일 만드는 중… (노이즈 제거·저장)")
        w = TaskWorker(job, self)
        w.tag = {"base": base, "folders": folders, "sel": sel, "level": level, "rate": rate, "audio": a}
        w.result.connect(self._on_created)
        self._workers.add(w)
        w.start()

    def _on_created(self, w, r, err):
        self._workers.discard(w)
        w.wait(2000)
        w.deleteLater()
        self._creating = False
        self.out_text.setReadOnly(False)
        self._update_controls()
        if r is None:
            self.message(f"학습용 파일 생성 실패: {err}", error=True)
            return
        t = w.tag
        base, folders, sel, level = t["base"], t["folders"], t["sel"], t["level"]
        here = self.audio is t["audio"]  # 생성하는 동안 다른 파일로 넘어가지 않았는지
        if here and self.profile is None:
            self.profile = r["profile"]
        # 분할 음성을 다시 인식하지 않고, ② 원본 인식의 단어 시간으로 선택 구간 문장만 가져와 자동 저장한다
        meta = self.meta if here else paths.load_meta(folders, base)
        text, why = self._span_text(*sel, meta=meta)
        pair = Pair(r["n"], r["wav"], paths.part_txt_path(folders, base, r["n"]), r["after"], r["before"], t["rate"],
                    sel[0], sel[1], text=text, nr=r["applied"])
        if why is None:
            pair.state = "ok"
        else:
            pair.state, pair.error = "err", why
        meta.setdefault("parts", {})[str(pair.n)] = [round(sel[0], 3), round(sel[1], 3)]
        try:
            paths.write_text(pair.txt, text)
            paths.save_meta(folders, base, meta)
        except OSError as e:
            pair.state, pair.error = "err", f"텍스트 저장 실패: {e}"
        self.counts[base.lower()] = self.counts.get(base.lower(), 0) + 1
        idx = next((i for i, p in enumerate(self.sources) if p.stem == base), None)
        if idx is not None:
            self._list_text(idx)
        self._filter_list()
        if here:
            self.pairs.append(pair)
            self.cur_pair = len(self.pairs) - 1
            self._render_chips()
            self._show_pair()
            self._update_status()
        note = denoise.LEVEL_NAMES[level] if r["applied"] == level else "적용 못 함(원본이 짧거나 무음 구간 부족)"
        if pair.state == "ok":
            self.message(f"생성: {pair.wav.name} / {pair.txt.name} ({pair.duration:.3f}초, 노이즈 제거 {note}) · 선택 구간 문장 자동 저장",
                         error=r["applied"] != level)
        else:
            self.message(f"생성: {pair.wav.name} · {pair.error}. ② [음성인식 실행] 후 ④ [선택 구간 문장 가져오기]를 누르거나 "
                         f"④ [음성인식 실행]으로 분할 음성을 인식하세요.", error=True)

    def _pair_stt_done(self, pair, text, err):
        """다른 파일로 넘어간 뒤 결과가 와도 텍스트 파일은 저장한다.
        - 쌍을 삭제했거나 Wav가 없으면 저장하지 않는다.
        - 사용자가 먼저 텍스트를 저장했으면 덮어쓰지 않는다 (M-2)."""
        pair.worker = None
        if self._pending.get(str(pair.wav)) is pair:  # 지운 뒤 같은 번호로 새로 만든 쌍의 표시는 건드리지 않는다 (n-2)
            del self._pending[str(pair.wav)]
        if pair.deleted or not pair.wav.exists():
            return
        if pair.rerun is not None:  # [음성인식 실행]으로 다시 인식: 성공하면 덮어쓰고, 실패하면 기존 텍스트 유지
            prev, pair.rerun = pair.rerun, None
            if text is not None:
                try:
                    paths.write_text(pair.txt, text)
                    pair.text, pair.state, pair.error = text, "ok", ""
                    self.message(f"{pair.wav.name} 다시 인식 · {pair.txt.name} 자동 저장")
                except OSError as e:
                    pair.text, pair.state, pair.error = prev[0], prev[1], f"텍스트 저장 실패: {e}"
                    self.message(f"{pair.txt.name} 저장 실패: {e}", error=True)
            else:
                pair.text, pair.state, pair.error = prev[0], prev[1], prev[2]
                self.message(f"{pair.wav.name} 음성인식 실패: {err} · 기존 텍스트를 유지합니다.", error=True)
            if self._pair() is pair:
                self._show_pair()
            return
        try:
            if not paths.write_text_new(pair.txt, text or ""):  # 실패해도 빈 텍스트 파일을 만든다 (FR-11)
                pair.text = paths.read_text(pair.txt) or ""
                pair.state, pair.error = "ok", ""
                if self._pair() is pair and not self.out_dirty:
                    self._show_pair()
                self.message(f"{pair.txt.name}: 사용자가 저장한 텍스트를 유지했습니다 (늦게 온 인식 결과는 쓰지 않음).")
                return
        except OSError as e:
            err = f"{err} / 텍스트 저장 실패: {e}" if err else f"텍스트 저장 실패: {e}"
        pair.text = text or ""
        pair.state = "ok" if text is not None and not err else "err"
        pair.error = err
        if self._pair() is pair:
            self._show_pair()
        if pair.state == "ok":
            self.message(f"{pair.wav.name} / {pair.txt.name} 생성 완료")
        else:
            self.message(f"{pair.wav.name} 생성, 음성인식 실패: {err} · ④에 직접 입력 후 저장하세요.", error=True)

    def run_out_stt(self):
        """④ [음성인식 실행]: 선택한 분할 음성파일을 다시 인식해 stt-N.txt에 자동 저장(덮어쓰기)."""
        p = self._pair()
        if p is None or not len(p.after):
            self.message("인식할 학습용 파일이 없습니다.")
            return
        if p.state == "recognizing" or self._creating:
            self.message("음성인식이 진행 중입니다. 끝난 뒤 다시 누르세요.")
            return
        if self.out_dirty:
            r = QMessageBox.question(self, "다시 인식", "④에서 고친 내용이 인식 결과로 바뀝니다. 계속할까요?",
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if r != QMessageBox.StandardButton.Yes:
                return
        got, err = self._stt_config()
        if not got:
            self.message(err, error=True)
            return
        p.rerun = (p.text, p.state, p.error)
        p.state = "recognizing"
        self._pending[str(p.wav)] = p
        self._show_pair()
        self.message(f"{p.wav.name} 음성인식 중…")
        p.worker = self._start_stt(convert.to_stt_pcm(p.after, p.rate), got, p)

    def _pair(self):
        return self.pairs[self.cur_pair] if 0 <= self.cur_pair < len(self.pairs) else None

    def _render_chips(self):
        while self.chip_box.count() > 1:
            it = self.chip_box.takeAt(0)
            w = it.widget()
            if w:
                if isinstance(w, QPushButton):
                    self.chip_group.removeButton(w)
                w.deleteLater()
        if not self.pairs:
            lab = QLabel("이 원본에서 만든 학습용 파일 쌍이 여기에 표시됩니다", objectName="hint")
            self.chip_box.insertWidget(0, lab)
            return
        for i, p in enumerate(self.pairs):
            span = f"  {p.t0:.3f}~{p.t1:.3f}" if p.t0 is not None else f"  {p.duration:.3f}초"
            b = QPushButton(f"part-{p.n}{span}")
            b.setProperty("kind", "chip")
            bf = b.font()
            bf.setPixelSize(13)
            bf.setBold(True)
            b.setMinimumWidth(QFontMetrics(bf).horizontalAdvance(b.text()) + 32)
            b.setCheckable(True)
            b.setChecked(i == self.cur_pair)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setToolTip(f"{p.wav}\n{p.txt}\n클릭: 보기 · 더블클릭: ①에 구간 다시 표시")
            b.clicked.connect(lambda _=False, i=i: self.select_pair(i))
            b.mouseDoubleClickEvent = lambda e, p=p: self._reselect(p)
            self.chip_group.addButton(b)
            self.chip_box.insertWidget(i, b)

    def _reselect(self, p):
        if p.t0 is not None:
            self.wave.set_selection((p.t0, p.t1))
            self.wave.zoom_selection()

    def select_pair(self, i):
        if i == self.cur_pair:
            return
        if self.out_dirty and not self.confirm_unsaved():
            self._render_chips()
            return
        self.cur_pair = i
        self._render_chips()
        self._show_pair()

    def _show_pair(self):
        p = self._pair()
        self.out_text.blockSignals(True)
        if p is None:
            self.out_stack.setCurrentIndex(0)
            self.out_wave.set_audio(None, 8000)
            self.out_sub.setText("아직 생성된 파일이 없습니다")
            self.out_text.setPlainText("")
            self.out_text.setEnabled(False)
            set_badge(self.out_badge, "none", "-")
            self.lbl_out_path.setText(self._dir_note("wav"))
            self.lbl_out_fmt.setText("")
            self.lbl_txt_path.setText(self._dir_note("part_txt"))
        else:
            self.out_stack.setCurrentIndex(1)
            use_before = self.show_before and p.before is not None
            src = p.before if use_before else p.after
            self.out_wave.set_audio(src.mean(axis=1) if len(src) else np.zeros(1, np.float32), p.rate)
            span = f" · 원본 {p.t0:.3f}~{p.t1:.3f}초 · 노이즈 제거 {denoise.LEVEL_NAMES[p.nr]}" if p.t0 is not None else ""
            self.out_sub.setText(f"{p.wav.name} · {p.duration:.3f}초{span}")
            self.lbl_out_path.setText(str(p.wav))
            self.lbl_out_path.setToolTip(str(p.wav))
            self.lbl_out_fmt.setText(f"{wavio.describe(wavio.WavInfo(p.rate, p.after.shape[1], self.audio.info.sampwidth if self.audio else 2, len(p.after))).split(' · ', 1)[1]} · 10ms 페이드")
            self.lbl_txt_path.setText(str(p.txt))
            self.lbl_txt_path.setToolTip(str(p.txt))
            self.out_text.setPlainText(p.text)
            if p.state == "recognizing":
                self.out_text.setEnabled(False)
                set_badge(self.out_badge, "warn", "인식 중…")
                self.out_prog.setValue(0)
            else:
                self.out_text.setEnabled(True)
                err_label = "문장 없음 · 가져오기 필요" if "단어 시간" in p.error else "인식 실패 · 직접 입력"
                set_badge(self.out_badge, "ok" if p.state == "ok" else "err", "저장됨" if p.state == "ok" else err_label)
                self.out_prog.setValue(1000 if p.state == "ok" else 0)
            self.tg_before.setEnabled(p.before is not None)
            self.tg_before.setToolTip("같은 구간을 노이즈 제거 없이 자른 원음 (파일로 저장하지 않음)" if p.before is not None
                                      else "원음 비교는 이번 작업에서 생성한 파일만 가능합니다")
        self.out_text.blockSignals(False)
        self.out_dirty = False
        self._update_controls()

    def _toggle_before(self, after_checked):
        self.show_before = not after_checked
        self.player.stop() if self.player.is_playing("out") else None
        self._show_pair_wave_only()

    def _show_pair_wave_only(self):
        p = self._pair()
        if p is None:
            return
        src = p.before if self.show_before and p.before is not None else p.after
        self.out_wave.set_audio(src.mean(axis=1) if len(src) else np.zeros(1, np.float32), p.rate)

    def delete_pair(self):
        if self._creating:  # 🗑 단추와 같이 Del·메뉴도 생성 중에는 막는다 (V3-5)
            self.message("학습용 파일을 만드는 중입니다. 잠시 후 다시 누르세요.")
            return
        p = self._pair()
        if p is None:
            return
        r = QMessageBox.question(self, "학습용 파일 쌍 삭제", f"다음 두 파일을 삭제할까요? 되돌릴 수 없습니다.\n\n{p.wav}\n{p.txt}")
        if r != QMessageBox.StandardButton.Yes:
            return
        p.deleted = True
        if p.worker is not None:
            p.worker.cancel()
        self.player.stop() if self.player.is_playing("out") else None
        for f in (p.wav, p.txt):
            try:
                f.unlink(missing_ok=True)
            except OSError as e:
                self.message(f"삭제 실패: {f} ({e})", error=True)
                return
        self.pairs.remove(p)
        if self.meta.get("parts", {}).pop(str(p.n), None) is not None:  # 분할 구간 기록도 지운다
            try:
                paths.save_meta(self.folders, self.sources[self.cur].stem, self.meta)
            except OSError:
                pass
        self._auto_update_count(self.folders, self.sources[self.cur].stem)
        self.cur_pair = min(self.cur_pair, len(self.pairs) - 1)
        self._render_chips()
        self._show_pair()
        self._update_status()
        self.message(f"{p.wav.name} / {p.txt.name} 삭제")

    # ================= 텍스트 =================
    def _set_src_text(self, text):
        self.src_text.blockSignals(True)
        self.src_text.setPlainText(text)
        self.src_text.blockSignals(False)
        self.src_dirty = False
        self._src_spans = None
        self.src_text.setExtraSelections([])
        self.auto_text.setPlainText(text)

    def _src_edited(self):
        self._src_spans = None  # 글을 고치면 글자 위치가 바뀌므로 다시 찾는다
        self.src_text.setExtraSelections([])
        self.src_dirty = True
        set_badge(self.src_badge, "edit", "수정됨 (저장 안 됨)")

    def _on_wave_click(self, t):
        self._show_time(t)
        if self.auto_mode:
            self._auto_locate(t)
        self.sync_src_text(t)

    def sync_src_text(self, t):
        """① 파형에서 누른 시각(t초)의 단어를 ② 인식 결과에서 강조하고 그 위치로 이동한다. 찾은 단어 번호를 돌려준다."""
        words, offset = self._src_words
        view = self.auto_text if self.auto_mode else self.src_text
        if self._src_spans is None:
            self._src_spans = client.word_spans(view.toPlainText(), words, offset)
        k = client.span_at(self._src_spans, t)
        if k is None:
            return None
        seg = self._cur_seg()
        inside = [s for s in self._src_spans if seg and seg.t0 <= (s[2] + s[3]) / 2 <= seg.t1]
        if inside and self._src_spans[k] not in inside:  # 구간 앞 여유를 누르면 앞 구간 단어가 아니라 구간 첫 단어
            k = self._src_spans.index(inside[0])
        a, b = self._src_spans[k][:2]
        marks = [self._src_mark(view, a, b, C["primary-10"], C["primary-70"])]
        if inside:  # 자동 분할 화면: 현재 구간 문장 전체를 옅게 표시한다
            marks.insert(0, self._src_mark(view, inside[0][0], inside[-1][1], C["secondary-5"], C["gray-90"]))
        view.setExtraSelections(marks)
        cur = view.textCursor()
        cur.setPosition(a)  # 글자 커서도 그 단어 앞으로 옮겨 화면에 보이게 한다
        view.setTextCursor(cur)
        view.ensureCursorVisible()
        return k

    def _src_mark(self, view, a, b, bg, fg):
        cur = view.textCursor()
        cur.setPosition(a)
        cur.setPosition(b, QTextCursor.MoveMode.KeepAnchor)
        sel = QTextEdit.ExtraSelection()
        sel.cursor = cur
        fmt = QTextCharFormat()
        fmt.setBackground(QColor(bg))
        fmt.setForeground(QColor(fg))
        sel.format = fmt
        return sel

    def _out_edited(self):
        if self._pair() is not None:
            self.out_dirty = True
            set_badge(self.out_badge, "edit", "수정됨 (저장 안 됨)")

    def copy_from_src(self):
        if self._creating:  # 생성 중에는 ④가 곧 새 쌍으로 바뀌므로 막는다 (n-4)
            self.message("학습용 파일을 만드는 중입니다. 잠시 후 다시 누르세요.")
            return
        if self._pair() is None or not self.out_text.isEnabled():
            self.message("생성된 학습용 파일이 없습니다.")
            return
        text = self.src_text.toPlainText().strip()
        if not text:
            self.message("②에 인식 결과가 없습니다.")
            return
        self.out_text.setPlainText(text)  # textChanged → 수정됨 표시
        self.message("② 문장 전체를 가져왔습니다. 필요한 부분만 남기고 [저장]을 누르세요.")

    def _span_text(self, t0, t1, meta=None):
        """원본 t0~t1초 구간 문장과, 가져오지 못했으면 그 이유(가져왔으면 None).
        원본 전체 인식 기록이 없으면 지금 화면의 ② 선택 구간 인식 단어 시간(구간 시작 기준)을 원본 시각으로 바꿔 쓰되,
        구간이 그 인식 범위 안에 들어갈 때만 쓴다(범위 밖 문장이 빠진 채 저장되지 않게, V3-1)."""
        meta = self.meta if meta is None else meta
        words = meta.get("words") or []
        if words:
            return client.words_in(words, t0, t1), None
        if meta is self.meta:
            words, offset = self._src_words
            rng = self._src_range
            if words and rng is not None:
                if rng[0] - 0.001 <= min(t0, t1) and max(t0, t1) <= rng[1] + 0.001:
                    return client.words_in(words, t0, t1, offset), None
                return "", f"② 선택 구간 인식 범위({rng[0]:.3f}~{rng[1]:.3f}초) 밖이라 단어 시간이 없어 문장을 가져오지 못했습니다"
        return "", "원본 음성인식 결과(단어 시간)가 없어 문장을 가져오지 못했습니다"

    def copy_part_from_src(self):
        """③에서 선택한 학습용 Wave의 원본 구간에 해당하는 ② 문장만 가져온다(단어 시간 사용)."""
        if self._creating:
            self.message("학습용 파일을 만드는 중입니다. 잠시 후 다시 누르세요.")
            return
        p = self._pair()
        if p is None or not self.out_text.isEnabled():
            self.message("생성된 학습용 파일이 없습니다.")
            return
        if p.t0 is None:
            self.message("이 학습용 파일은 원본 구간 기록이 없어 구간 문장을 가져올 수 없습니다. [문장 전체 가져오기]를 쓰세요.", error=True)
            return
        text, why = self._span_text(p.t0, p.t1)
        if why:
            self.message(f"{why}. ② 원본 음성인식을 먼저 실행한 뒤 다시 누르세요.", error=True)  # V3R-1
            return
        if not text:
            self.message(f"원본 {p.t0:.3f}~{p.t1:.3f}초 구간에 인식된 문장이 없습니다.", error=True)
            return
        self.out_text.setPlainText(text)  # textChanged → 수정됨 표시
        self.message(f"원본 {p.t0:.3f}~{p.t1:.3f}초 구간 문장을 가져왔습니다. [저장]을 누르면 저장됩니다.")

    def save_text(self, which=None, quiet=False):
        """②(원본 인식 결과) 또는 ④(학습용 Text)를 저장한다. 기존 파일이 있으면 덮어쓴다."""
        if which is None:
            which = "src" if self.src_text.hasFocus() else "out"
            if which == "out" and not self.out_dirty and self.src_dirty:
                which = "src"
        if self.audio is None:
            return False
        base = self.sources[self.cur].stem
        try:
            if which == "src":
                path = paths.full_stt_path(self.folders, base)
                paths.write_text(path, self.src_text.toPlainText().strip())
                self.src_dirty = False
                set_badge(self.src_badge, "ok", "저장됨")
            else:
                p = self._pair()
                if p is None:
                    self.message("저장할 학습용 텍스트가 없습니다.")
                    return False
                if p.state == "recognizing":  # 인식이 끝난 뒤 저장한다 (m-2)
                    self.message("음성인식이 끝난 뒤 저장하세요.")
                    return False
                path = p.txt
                p.text = self.out_text.toPlainText().strip()
                paths.write_text(path, p.text)
                p.state, p.error = "ok", ""
                self.out_dirty = False
                set_badge(self.out_badge, "ok", "저장됨")
        except OSError as e:
            if which == "src":
                self.src_dirty = True  # 자동 저장에 실패해도 [저장]으로 다시 시도할 수 있게
                set_badge(self.src_badge, "err", "저장 실패")
            self.message(f"저장 실패: {e}", error=True)
            return False
        if not quiet:
            self.message(f"{path} 저장")
        return True

    # ================= 대화 병합 (v0.2.0) =================
    def open_merge(self):
        """[대화병합](F7): 대화 병합 창을 연다 (FR-31, FR-46, 8.5-1)."""
        if self.auto_mode or (self.merge_dlg is not None and self.merge_dlg.isVisible()):
            return
        if not self.folders.src.strip() or not Path(self.folders.src).is_dir():
            self.message("원본 음성 폴더를 먼저 지정하세요. ([저장 폴더]에서 지정)", error=True)
            return
        if self.src_worker is not None:
            self.message("원본 음성인식이 끝난 뒤(또는 [인식 중지] 뒤) 대화 병합 창을 여세요.", error=True)
            return
        if self.src_dirty and self.audio is not None:
            r = merge_window.ask_save(self, "대화 병합 창 열기", "② 원본 음성인식 결과를 고치고 저장하지 않았습니다. "
                                      "대화 병합은 같은 채널 결과 파일을 쓰므로 먼저 정해 주세요.")
            if r == "cancel":
                return
            if r == "save" and not self.save_text("src"):
                return
            if r == "discard":
                self._reload_src_text()
        self.player.stop()
        prefer = None
        if 0 <= self.cur < len(self.sources):  # 메인에서 연 파일이 짝 있는 rx/tx면 그 쌍을 먼저 고른다 (D-08)
            prefer = self.merge_keys.get(str(self.sources[self.cur]).lower())
        if self.merge_dlg is None:
            self.merge_dlg = merge_window.MergeWindow(self)
            self.merge_dlg.finished.connect(self._merge_closed)
        self.merge_dlg.open_for(prefer)

    # ================= 음성 변환 (v0.3.0, FR-49) =================
    def open_convert(self):
        """[음성 변환](F8): 원본 음성 폴더의 mp3·m4a를 .wav로 바꾸는 창을 연다."""
        if self.auto_mode or (self.merge_dlg is not None and self.merge_dlg.isVisible()):
            return
        if self.convert_dlg is not None and self.convert_dlg.isVisible():
            return
        if self.src_worker is not None:
            self.message("원본 음성인식이 끝난 뒤(또는 [인식 중지] 뒤) 음성 변환 창을 여세요.", error=True)
            return
        if not self.confirm_unsaved():  # 지금 연 .wav를 덮어쓰면 다시 불러오므로 고치던 글을 먼저 정한다
            return
        self.player.stop()
        folder = self.folders.src if self.folders.src.strip() and Path(self.folders.src).is_dir() else ""
        if self.convert_dlg is None:
            self.convert_dlg = convert_window.ConvertWindow(self, decode=self.media_decode)
        self.convert_dlg.open_for(folder)

    # ================= 화자 분리 (v0.2.0) =================
    def open_diar(self):
        """[화자 분리](F9): 메인 파일 목록과 같은 .wav를 화자별로 나누는 창을 연다."""
        if self.auto_mode or any(d is not None and d.isVisible() for d in (self.merge_dlg, self.convert_dlg, self.diar_dlg)):
            return
        if self.src_worker is not None:
            self.message("원본 음성인식이 끝난 뒤(또는 [인식 중지] 뒤) 화자 분리 창을 여세요.", error=True)
            return
        self.player.stop()
        folder = self.folders.src if self.folders.src.strip() and Path(self.folders.src).is_dir() else ""
        if self.diar_dlg is None:
            self.diar_dlg = diar_window.DiarWindow(self, decode=self.media_decode, transcribe=self.diar_transcribe)
        self.diar_dlg.open_for(folder)

    def sources_converted(self, folder, written):
        """변환 창이 .wav를 새로 쓰면 부른다(folder = 저장 위치, 코덱 변환 Wav 폴더).
        저장 위치가 원본 음성 폴더이면 파일 목록을 다시 읽고 True, 아니면 목록에 나타나지 않으므로 False
        (대화 병합 쌍 목록은 창을 열 때 다시 읽는다)."""
        if not self.folders.src.strip() or not folder:
            return False
        try:
            same = Path(folder).resolve() == Path(self.folders.src).resolve()
        except OSError:
            same = False
        if same:
            self.refresh_sources(written)
        return same

    def refresh_sources(self, changed=()):
        """원본 폴더 목록을 다시 읽는다. 지금 연 파일은 그대로 두고, 그 파일을 덮어썼으면 다시 불러온다."""
        cur = self.sources[self.cur] if 0 <= self.cur < len(self.sources) else None
        changed = {str(Path(p)).lower() for p in changed}
        self._scan_sources(self.folders)
        self.drawer_dir.setText(self.folders.src)
        self._fill_list()
        self.cur = -1
        if not self.sources:
            self._clear_file()
            return
        keys = [str(p).lower() for p in self.sources]
        if cur is not None and str(cur).lower() in keys:
            i = keys.index(str(cur).lower())
            if str(cur).lower() in changed:
                self.load_index(i, ask=False)
                return
            self.cur = i
            p = self.sources[i]
            self.file_list.setCurrentRow(i)
            self.lbl_cur.setText(f"{p.name}  ({i + 1} / {len(self.sources):,})")
            self._auto_show_file()
            self._update_status()
            self._update_controls()
            return
        self.load_index(self._first_index(), ask=False)

    def _merge_closed(self, _result):
        """병합 창을 닫으면 목록의 처리·병합 표시와 현재 파일 ②를 파일에서 다시 읽는다 (FR-46)."""
        self.counts = paths.pair_counts(self.folders)
        self._load_merge_marks()
        for i in range(len(self.sources)):
            self._list_text(i)
        self._filter_list()
        if self.audio is not None and not self.src_dirty and self.src_worker is None:
            self._reload_src_text()
        self._update_status()
        self.message("대화 병합 창을 닫았습니다 · 파일 목록의 병합 표시와 ②를 다시 읽었습니다")

    def _reload_src_text(self):
        """현재 파일의 ② 원본 인식 결과·단어 시간을 파일에서 다시 읽는다."""
        if self.audio is None or not (0 <= self.cur < len(self.sources)):
            return
        base = self.sources[self.cur].stem
        text = paths.read_text(paths.full_stt_path(self.folders, base))
        self._set_src_text(text or "")
        self.src_dirty = False
        self.meta = paths.load_meta(self.folders, base)
        self._src_words = (self.meta.get("words") or [], 0.0)
        self._src_range = None
        self._src_spans = None
        set_badge(self.src_badge, "ok" if text is not None else "none", "저장됨" if text is not None else "미실행")

    # ================= 자동분할생성 =================
    def open_auto(self):
        """메뉴를 누르면 자동분할생성 창을 연다. 메인 창에서 고치던 글은 먼저 처리한다."""
        src_edited, out_edited = self.src_dirty, self.out_dirty
        if self.auto_mode or not self.confirm_unsaved():
            return
        if src_edited and self.audio is not None:  # [버리기]를 골랐으면 저장된 문장으로 되돌린다
            self._set_src_text(paths.read_text(paths.full_stt_path(self.folders, self.sources[self.cur].stem)) or "")
            self._refresh_src_badge()
        if out_edited:
            self._show_pair()
        self.player.stop()
        self.auto_mode = True
        self.auto_wave.set_audio(self.audio.mono() if self.audio else None, self.audio.rate if self.audio else 8000)
        self.auto_text.setPlainText(self.src_text.toPlainText())
        self._src_spans = None
        self._auto_show_file()
        self._auto_bands()
        self._auto_refresh()
        self.auto_dlg.open()  # 메인 창을 막고 바로 돌아온다
        if self._auto_split_even:
            self._auto_split_even = False
            self.auto_dlg.layout().activate()
            total = sum(self.auto_split.sizes())
            self.auto_split.setSizes([total // 2, total - total // 2])
        self.auto_wave.setFocus()  # 파일 선택칸이 초점을 받으면 방향키 한 번에 파일이 바뀐다
        self._auto_render_missing()
        self.message("파일을 고르고 [음성인식 실행]을 누르세요. 구간을 확인한 뒤 저장할 쌍을 선택해 [선택 저장]을 누릅니다.")

    def _auto_closed(self, _result):
        self._auto_flush()
        self.player.stop()
        self.auto_mode = False
        self._src_spans = None
        self.auto_wave.set_audio(None, 8000)

    def _auto_show_file(self):
        self.auto_file.blockSignals(True)
        self.auto_file.setCurrentIndex(self.cur)
        self.auto_file.blockSignals(False)
        for b in (self.btn_auto_prev, self.btn_auto_next):
            b.setEnabled(len(self.sources) > 1)

    def _auto_pick_file(self, i):
        if i >= 0 and i != self.cur:
            self.load_index(i)
            self._auto_show_file()  # 저장 확인에서 취소하면 원래 파일로 되돌린다

    def _auto_play_current(self):
        self.play_seg(self.seg_table.currentRow())

    def _box_parent(self):
        return self.auto_dlg if self.auto_mode else self

    def _cur_seg(self):
        if not self.auto_mode:
            return None
        row = self.seg_table.currentRow()
        return self.segs[row] if 0 <= row < len(self.segs) else None

    def _auto_set_segs(self, segs, key):
        self._auto_timer.stop()
        self.segs = segs
        self._auto_key = key
        self._auto_mark_saved()
        self.seg_table.set_segs(segs)
        self.auto_stack.setCurrentIndex(1 if segs else 0)
        self._auto_bands()
        self._auto_refresh()

    def _auto_mark_saved(self):
        """파일이 실제로 있으면 저장된 것으로 본다(기록과 파일이 어긋나지 않게)."""
        if self._auto_key is None:
            return
        folders, base = self._auto_key
        for s in self.segs:
            ok = paths.auto_wav_path(folders, base, s.n).exists() and paths.auto_txt_path(folders, base, s.n).exists()
            s.saved_text = (paths.read_text(paths.auto_txt_path(folders, base, s.n)) or "") if ok else None

    def _auto_bands(self):
        def kind(s):
            return "band_short" if s.flag == "short" else "band_on" if s.selected else "band_off"

        def label(s):
            return f"{'⚠' if s.flag else '✓' if s.selected else ''}{s.n}"

        bands = [(s.t0, s.t1, label(s), kind(s)) for s in self.segs] if self.auto_mode else []
        row = self.seg_table.currentRow()
        self.auto_wave.set_bands(bands, row if bands and row >= 0 else None)

    def _auto_refresh(self):
        """구간 창의 안내 문구·배지·버튼을 현재 상태에 맞춘다."""
        busy = self._auto_worker is not None or self._auto_saving
        words = bool(self.meta.get("words"))
        self.btn_auto_run.setEnabled(words and not busy)
        self.btn_auto_save.setEnabled(bool(self.segs) and not busy)
        self.btn_auto_all.setEnabled(bool(self.segs) and not busy)
        row = self.seg_table.currentRow()
        self.btn_merge_prev.setEnabled(not busy and 0 < row < len(self.segs))
        self.btn_merge_next.setEnabled(not busy and 0 <= row < len(self.segs) - 1)
        self.auto_wave.band_edit = bool(self.segs) and not busy  # 소리를 만들거나 저장하는 중에는 시작·끝을 고정한다
        self.auto_wave.update()
        if self.audio is None:
            self.auto_empty.setText("위에서 원본 녹취 파일을 고르세요")
        elif not words:
            self.auto_empty.setText("[음성인식 실행]을 누르면 인식이 끝난 뒤 구간을 자동으로 나눕니다")
        else:
            self.auto_empty.setText("[자동 분할 실행]을 누르면 4~15초 구간으로 나눕니다")
        if self.src_worker is not None:  # 진행 막대가 다 찬 뒤에도 서버 응답을 기다리는 동안 계속 알린다
            set_badge(self.auto_badge, "warn", "음성인식 중…")
        elif busy:
            set_badge(self.auto_badge, "warn", "저장 중…" if self._auto_saving else "소리 준비 중…")
        elif self._auto_stale():
            set_badge(self.auto_badge, "warn", "구간은 이전 인식 결과 기준 · 새로 나누려면 [자동 분할 실행]")
        elif self.segs:
            done = sum(1 for s in self.segs if s.saved_text is not None)
            on = sum(1 for s in self.segs if s.selected)
            set_badge(self.auto_badge, "ok" if done else "none", f"{len(self.segs)}구간 · 선택 {on} · 저장됨 {done}")
        else:
            set_badge(self.auto_badge, "none", "-")
        try:
            f = self.folders
            self.lbl_auto_dirs.setText(f"저장 폴더: {f.full_dir} · {f.auto_wav_dir} · {f.auto_txt_dir}")
        except ValueError:
            self.lbl_auto_dirs.setText("저장 폴더 미설정")

    def _auto_load(self, base):
        """저장해 둔 구간 기록을 읽는다. 원본이 바뀌었으면(길이가 다르면) 기록을 쓰지 않는다."""
        rec = paths.load_split(self.folders, base)
        segs = []
        self._auto_src_key = None
        try:
            if rec and abs(float(rec.get("duration", -1)) - self.audio.duration) < 0.01:
                segs = [Seg(float(g["t0"]), float(g["t1"]), str(g.get("text", "")), str(g.get("flag", "")), int(g["n"]),
                            bool(g.get("selected")), wav_stale=bool(g.get("wav_stale"))) for g in rec["segments"]]
                self._auto_nr = int(rec.get("nr", 0))
                self._auto_src_key = rec.get("stt")
        except (KeyError, TypeError, ValueError):
            segs = []
        self._auto_set_segs(segs, (self.folders, base))
        if self.auto_mode:
            self._auto_render_missing()

    @staticmethod
    def _auto_record(duration, nr, segs, key):
        return {"duration": round(duration, 3), "nr": nr, "stt": key,
                "segments": [{"n": s.n, "t0": round(s.t0, 3), "t1": round(s.t1, 3), "text": s.text,
                              "selected": s.selected, "flag": s.flag, "wav_stale": s.wav_stale} for s in segs]}

    def _auto_write_record(self):
        if self._auto_key is None or not self.segs or self.audio is None:
            return False
        folders, base = self._auto_key
        try:
            paths.save_split(folders, base, self._auto_record(self.audio.duration, self._auto_nr, self.segs, self._auto_src_key))
        except OSError as e:
            self.message(f"구간 기록 저장 실패: {e}", error=True)
            return False
        return True

    def _auto_flush(self):
        """열린 문장 수정칸을 확정하고, 미뤄 둔 구간 기록 저장을 바로 한다."""
        self.seg_table.commit()
        if self._auto_timer.isActive():
            self._auto_timer.stop()
            self._auto_write_record()

    def _auto_cancel(self):
        w = self._auto_worker
        if w is not None:
            deleting = w.cancel()
            self._auto_worker = None  # 늦게 온 결과는 _on_auto_done에서 버린다
            if deleting:  # 저장본 삭제를 시작했으면 삭제와 기록이 끝난 뒤 넘어가야 돌아왔을 때 파일과 기록이 맞는다
                w.wait(30000)
            if w.tag["new"]:  # 그 전 단계(분리·잡음 추정)는 기다리지 않는다: 멈춤을 보고 아무것도 지우지 않는다 (PX-6)
                self.seg_table.setEnabled(True)

    def _on_seg_edited(self):
        self._auto_bands()
        self._auto_refresh()
        self._auto_timer.start()

    def _on_seg_picked(self, i):
        s = self.segs[i]
        self.auto_wave.set_cur_band(i)
        self.auto_wave.reveal(s.t0, s.t1)
        self.auto_wave.set_playhead(s.t0)
        self._show_time(s.t0)
        self.sync_src_text(s.t0)
        self._auto_refresh()  # 앞·뒤 구간과 합치기 단추는 고른 행에 따라 켜고 끈다

    def _on_band_edited(self, i, t0, t1):
        """파형에서 구간 시작·끝을 옮겼다. 문장과 소리를 새 구간에 맞추고, 저장할 때 Wav를 다시 쓴다."""
        if not 0 <= i < len(self.segs) or self._auto_worker is not None or self._auto_saving:
            self._auto_bands()  # 띠를 원래 자리로 되돌린다
            return
        self.seg_table.commit()
        s = self.segs[i]
        if self._play_seg is s:
            self.player.stop()
        words = self.meta.get("words") or []
        auto_text = " ".join(s.text.split()) == client.words_in(words, s.t0, s.t1)  # 문장을 직접 고치지 않았으면 따라 바꾼다
        s.t0, s.t1 = t0, t1
        s.flag = autosplit.length_flag(t1 - t0)
        if auto_text:
            s.text = client.words_in(words, t0, t1)
        s.wav_stale = True
        s.audio = None
        if not self._auto_nr or self.profile is not None:  # 잡음 추정이 끝났으면 한 구간은 바로 만든다
            autosplit.render(self.audio.samples, self.audio.rate, [s], self._auto_nr, self.profile)
        self.seg_table.update_row(i)
        self._on_seg_edited()
        self._src_spans = None
        self.sync_src_text(t0)
        self._auto_render_missing()
        self._show_time(t0)
        note = "" if auto_text else " 직접 고친 문장은 그대로 두었으니 들어 보고 확인하세요."
        self.message(f"구간 {s.n}을 {fmt_t(t0)} ~ {fmt_t(t1)}({t1 - t0:.1f}초)로 바꿨습니다.{note} "
                     "[선택 저장]을 누르면 Wav도 다시 저장합니다.")

    def merge_seg(self, step):
        """선택한 구간을 바로 앞(step=-1) 또는 뒤(step=1) 구간과 합친다. 앞 구간의 번호를 쓰고,
        없어지는 구간의 저장본은 [선택 저장] 때 확인을 거쳐 지운다."""
        if not self.auto_mode or self._auto_worker is not None or self._auto_saving:
            return
        row = self.seg_table.currentRow()
        other = row + step
        if not (0 <= row < len(self.segs)) or not (0 <= other < len(self.segs)):
            self.message("합칠 " + ("앞" if step < 0 else "뒤") + " 구간이 없습니다.")
            return
        self.seg_table.commit()
        i, j = sorted((row, other))
        a, b = self.segs[i], self.segs[j]
        t0, t1 = a.t0, b.t1
        if t1 - t0 > segment.MAX_SEG_S:
            self.message(f"합치면 {t1 - t0:.1f}초로 최대 {segment.MAX_SEG_S:.0f}초를 넘어 합칠 수 없습니다.", error=True)
            return
        if self._play_seg is a or self._play_seg is b:
            self.player.stop()
        words = self.meta.get("words") or []
        stale = self._auto_stale()
        auto_text = not stale and all(" ".join(s.text.split()) == client.words_in(words, s.t0, s.t1) for s in (a, b))
        a.t0, a.t1 = t0, t1
        a.text = client.words_in(words, t0, t1) if auto_text else " ".join(f"{a.text.strip()} {b.text.strip()}".split())
        a.flag = autosplit.length_flag(t1 - t0)
        a.selected = (a.selected or b.selected) and a.flag != "short"
        a.wav_stale = True
        a.audio = None
        if not self._auto_nr or self.profile is not None:  # 잡음 추정이 끝났으면 바로 만든다
            autosplit.render(self.audio.samples, self.audio.rate, [a], self._auto_nr, self.profile)
        del self.segs[j]
        self.seg_table.set_segs(self.segs)
        playing = next((k for k, s in enumerate(self.segs) if s is self._play_seg), None)
        if playing is not None:  # 다른 구간을 재생 중이면 ■ 표시를 되살린다 (V3-4)
            self.seg_table.set_playing(playing)
        self.seg_table.select_row(i)
        self._on_seg_edited()
        self._src_spans = None
        self._on_seg_picked(i)
        self._auto_render_missing()
        flag = {"long": " (15초 초과)", "short": " (4초 미만)"}.get(a.flag, "")
        if auto_text:
            note = ""
        elif stale:  # 다시 인식해 단어가 바뀌었으면 고치지 않은 문장도 새 단어와 달라진다 (V3-6)
            note = " 구간이 이전 인식 결과 기준이라 두 문장을 그대로 이어 붙였으니 들어 보고 확인하세요."
        else:
            note = " 직접 고친 문장은 이어 붙였으니 들어 보고 확인하세요."
        self.message(f"구간 {a.n}과 {b.n}을 합쳐 {fmt_t(t0)} ~ {fmt_t(t1)}({t1 - t0:.1f}초){flag}로 만들었습니다.{note} "
                     "[선택 저장]을 누르면 반영합니다.")

    def _auto_locate(self, t):
        i = autosplit.index_at(self.segs, t)
        if i is not None:
            self.seg_table.select_row(i)
            self.auto_wave.set_cur_band(i)

    def auto_select_all(self):
        can = [s for s in self.segs if segment.selection_ok(s.t0, s.t1)]
        on = not all(s.selected for s in can)
        for s in can:
            s.selected = on
        self.seg_table.refresh_states()
        self._on_seg_edited()

    def play_seg(self, i):
        if not 0 <= i < len(self.segs):
            self.message("재생할 구간을 고르세요.")
            return
        s = self.segs[i]
        if self.player.is_playing("seg") and self._play_seg is s:
            self.player.stop()
            return
        if s.audio is None:
            self.message("구간 소리를 준비하는 중입니다. 잠시 후 다시 누르세요.")
            return
        self.player.stop()
        self._play_seg = s
        if self.player.play("seg", s.audio, self.audio.rate):
            self.seg_table.set_playing(i)
            self.message(f"구간 {s.n} 재생 중 (저장될 소리)")
        else:
            self._play_seg = None

    def _auto_busy(self):
        """확인 창이 떠 있는 동안 인식 결과가 끼어들지 않도록 다른 작업 중에는 시작하지 않는다."""
        if self.src_worker is not None:
            self.message("원본 음성인식이 끝난 뒤 다시 누르세요.")
        elif self._auto_worker is not None or self._auto_saving:
            self.message("구간 작업이 끝난 뒤 다시 누르세요.")
        elif paths.folder_conflict(self.folders):  # 설정 파일을 직접 고친 경우에도 사용자 쌍을 건드리지 않게 (V3-2)
            self.message(paths.folder_conflict_message(self.folders) + " [저장 폴더]에서 바꾸세요.", error=True)
        else:
            return False
        return True

    def _auto_stale(self):
        """구간을 나눈 뒤 원본을 다시 인식해 구간과 인식 결과가 달라졌는지. 예전 기록은 알 수 없으므로 아니라고 본다."""
        return (bool(self.segs) and self._auto_src_key is not None
                and self._auto_src_key != autosplit.words_key(self.meta.get("words") or []))

    def _auto_after_stt(self, base):
        """인식이 끝나면 구간을 나눈다. 이전 구간이나 저장본이 있으면 입력 중에 확인 창이 뜨지 않게 사용자가 직접 실행한다."""
        if paths.folder_conflict(self.folders):  # 겹친 폴더에서는 사용자 쌍을 저장본으로 잘못 세므로 나누지 않는다 (V3R-2)
            self._auto_refresh()
            if self.auto_mode:
                self.message(paths.folder_conflict_message(self.folders) + " [저장 폴더]에서 바꾼 뒤 [자동 분할 실행]을 누르세요.",
                             error=True)
            return
        if not self.segs and not paths.auto_numbers(self.folders, base):
            if self.auto_mode:
                self.run_auto_split()
            return
        self._auto_refresh()
        if self.auto_mode:
            self.message("원본 음성인식을 마쳤습니다. 이전 구간은 그대로입니다. 새 결과로 나누려면 [자동 분할 실행]을 누르세요.")

    def _ask_no_default(self, title, text):
        r = QMessageBox.question(self._box_parent(), title, text, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                 QMessageBox.StandardButton.No)
        return r == QMessageBox.StandardButton.Yes

    def run_auto_split(self):
        if self.audio is None or self._auto_busy():
            return
        words = self.meta.get("words") or []
        if not words:
            self.message("② 원본 음성인식을 먼저 실행하세요(단어 시간 정보가 필요합니다).", error=True)
            return
        self._auto_flush()
        base = self.sources[self.cur].stem
        saved = paths.auto_numbers(self.folders, base)
        if saved or self.segs:
            note = (f"자동 분할 폴더에 저장된 {len(saved)}쌍을 삭제합니다. 되돌릴 수 없습니다." if saved
                    else "수정한 문장과 저장 선택이 사라집니다.")
            if not self._ask_no_default("다시 자동 분할", f"이전 구간을 버리고 다시 나눌까요? {note}"):
                self.message("이전 구간을 유지합니다. ② 문장이 구간 문장과 다를 수 있습니다.")
                return
        self._auto_start(self.meta.get("words") or words, self.segs, sorted(saved), self.nr.currentIndex())

    def _auto_render_missing(self):
        """다시 연 파일의 구간 소리를 기록된 강도로 만든다."""
        missing = [s for s in self.segs if s.audio is None]
        if missing and self.audio is not None and self._auto_worker is None:
            self._auto_start(None, missing, [], self._auto_nr)

    def _auto_start(self, words, segs, remove, level):
        """words가 있으면 새로 나누고 이전 저장본(remove)을 지운다. 없으면 segs의 소리만 만든다."""
        a = self.audio
        rate, samples, profile = a.rate, a.samples, self.profile
        folders, base = self.folders, self.sources[self.cur].stem
        mono = a.mono()
        duration = a.duration
        key = autosplit.words_key(words) if words else None
        stop = threading.Event()
        gate = threading.Lock()   # 멈춤과 삭제 시작이 엇갈리지 않게 한다 (PX-6)
        state = {"deleting": False}

        def cancel():
            """멈추게 하고, 이미 저장본 삭제를 시작했으면 True(그때만 끝날 때까지 기다린다)."""
            with gate:
                stop.set()
                return state["deleting"]

        def job():  # 작업 스레드: 분리 → 잡음 추정 → 구간별 노이즈 제거·페이드 → 이전 저장본 삭제 → 번호 부여
            out = autosplit.split(words, duration, mono, rate) if words else segs
            prof = profile if profile is not None or not level else denoise.estimate_profile(mono, rate)
            full = autosplit.render(samples, rate, out, level, prof, stop)
            with gate:
                if stop.is_set():
                    return {"cancelled": True}
                state["deleting"] = bool(words)
            if words:
                try:
                    for n in remove:
                        paths.auto_remove(folders, base, n)
                except OSError as e:  # 일부만 지워졌으면 이전 구간을 두고 실제 파일 상태를 다시 표시한다
                    return {"remove_failed": str(e)}
                first = paths.auto_next_number(folders, base)
                for i, s in enumerate(out):
                    s.n = first + i
                try:  # 저장본을 지운 뒤에는 파일을 옮겨도 새 구간이 남도록 여기서 기록한다
                    paths.save_split(folders, base, self._auto_record(duration, level, out, key))
                except OSError:
                    pass  # 화면에 표시한 뒤 다시 쓴다
            return {"segs": out, "profile": prof, "full": full, "new": bool(words), "nr": level, "key": key}

        self.player.stop()
        w = TaskWorker(job, self)
        w.tag = {"folders": folders, "base": base, "audio": a, "new": bool(words)}
        w.cancel = cancel  # 파일을 옮기거나 창을 닫으면 구간 사이에서 멈춘다
        self.seg_table.setEnabled(not words)  # 새로 나누는 동안 고친 내용은 어차피 사라지므로 잠근다
        w.result.connect(self._on_auto_done)
        self._workers.add(w)
        self._auto_worker = w
        self._auto_refresh()
        self.message("구간을 나누는 중… (노이즈 제거)" if words else "구간 소리를 준비하는 중…")
        w.start()

    def _auto_update_count(self, folders, base):
        """학습용 저장본이 바뀌면 파일 목록의 ✔·쌍 개수를 다시 센다."""
        if folders != self.folders:
            return
        self.counts[base.lower()] = paths.pair_count(folders, base)
        idx = next((i for i, p in enumerate(self.sources) if p.stem == base), None)
        if idx is not None:
            self._list_text(idx)
        self._filter_list()
        self._update_status()

    def _on_auto_done(self, w, r, err):
        self._workers.discard(w)
        w.wait(2000)
        w.deleteLater()
        if w.tag["new"]:  # 파일을 옮긴 뒤 끝나도 이전 저장본이 지워졌을 수 있다
            self._auto_update_count(w.tag["folders"], w.tag["base"])
        if w is not self._auto_worker:  # 다른 파일로 넘어간 뒤 도착한 결과는 버린다
            return
        self._auto_worker = None
        self.seg_table.setEnabled(True)
        self._auto_refresh()
        if r is None or "remove_failed" in r:
            self._auto_mark_saved()
            self.seg_table.refresh_states()
            self._auto_refresh()
            why = err if r is None else (f"이전 저장본을 삭제하지 못했습니다 ({r['remove_failed']}). 일부는 이미 삭제됐을 수 있습니다. "
                                         "표의 상태를 확인하고, 다시 만들려면 [선택 저장]을 누르세요")
            self.message(f"자동 분할 실패: {why}", error=True)
            return
        if r.get("cancelled"):
            return
        if self.profile is None:
            self.profile = r["profile"]
        if not r["new"]:
            self.message("구간 소리를 준비했습니다.")
            return
        self._auto_nr = r["nr"]
        self._auto_src_key = r["key"]
        self._auto_set_segs(r["segs"], (w.tag["folders"], w.tag["base"]))
        recorded = self._auto_write_record()
        short = sum(1 for s in self.segs if s.flag)
        note = "" if r["full"] else " · 일부 구간은 노이즈 제거를 적용하지 못했습니다"
        note += "" if recorded else " · 구간 기록을 저장하지 못해 파일을 다시 열면 사라질 수 있습니다"
        self.message(f"{len(self.segs)}구간으로 나눴습니다{f' (길이 확인 필요 {short}구간, 저장 선택 해제)' if short else ''}{note}. "
                     "들어 보고 문장을 고친 뒤 [선택 저장]을 누르세요.", error=not (r["full"] and recorded))

    def save_auto(self):
        if self.audio is None or not self.segs:
            self.message("저장할 구간이 없습니다.")
            return
        if self._auto_busy():
            return
        self._auto_flush()
        if self.src_dirty:  # 선택 구간 인식 결과나 수정 중인 글이 원본 전체 결과로 저장되지 않게
            self.message("이 창을 닫고 메인 창 ②에서 원본 음성인식 결과를 먼저 [저장]하세요.", error=True)
            return
        folders, base = self._auto_key
        full = paths.read_text(paths.full_stt_path(folders, base))
        if full is None:
            self.message("원본 음성인식 Text가 없습니다. ② [음성인식 실행]을 먼저 하세요.", error=True)
            return
        chosen = [s for s in self.segs if s.selected]
        empty = next((i for i, s in enumerate(self.segs) if s.selected and not s.text.strip()), None)
        if empty is not None:
            self.seg_table.select_row(empty)
            self.message(f"구간 {self.segs[empty].n}의 문장이 비어 있습니다. 문장을 입력하거나 저장 선택을 해제하세요.", error=True)
            return
        if any(s.audio is None for s in chosen):  # 소리 준비가 실패했거나 멈춘 경우
            self._auto_render_missing()
            self.message("구간 소리를 준비하는 중입니다. 잠시 후 다시 누르세요.")
            return
        have = paths.auto_numbers(folders, base)
        # 저장 선택을 해제했거나 다른 구간에 합쳐져 없어진 구간의 저장본
        drop = sorted(have - {s.n for s in chosen})
        if not chosen and not drop:
            self.message("저장할 구간을 선택하세요.")
            return
        if drop:
            names = "\n".join(paths.auto_wav_path(folders, base, n).name for n in drop[:10])
            more = f"\n… 외 {len(drop) - 10}쌍" if len(drop) > 10 else ""
            if not self._ask_no_default("저장 해제한 쌍 삭제", f"저장 선택을 해제했거나 합쳐서 없어진 {len(drop)}쌍의 Wav와 Text를 자동 분할 폴더에서 삭제합니다."
                                        f" 되돌릴 수 없습니다.\n\n{names}{more}"):
                self.message("저장을 취소했습니다.")
                return
        rate, sampwidth = self.audio.rate, self.audio.info.sampwidth
        # 저장 중 수정해도 이 값으로 저장한다
        items = [(s.n, s.audio, " ".join(s.text.split()), s.wav_stale) for s in chosen]

        def job():
            errors, rewritten = [], []
            for n in drop:
                try:
                    paths.auto_remove(folders, base, n)
                except OSError as e:
                    errors.append(f"{n}번 삭제: {e}")
            for n, audio, text, stale in items:
                try:
                    wav = paths.auto_wav_path(folders, base, n)
                    if stale or not wav.exists():  # 시작·끝을 고친 구간만 다시 쓰고, 나머지는 이미 있으면 그대로 둔다
                        wavio.write(wav, audio, rate, sampwidth, replace=stale)
                    paths.write_text(paths.auto_txt_path(folders, base, n), text)
                    rewritten.append(n)
                except OSError as e:
                    errors.append(f"{n}번: {e}")
            return {"count": len(items), "errors": errors, "written": rewritten}

        self.player.stop()
        self._auto_saving = True
        self._auto_refresh()
        self.message("학습용 파일 저장 중…")
        w = TaskWorker(job, self)
        w.tag = {"key": self._auto_key, "stale": self._auto_stale()}
        w.result.connect(self._on_auto_saved)
        self._workers.add(w)
        w.start()

    def _on_auto_saved(self, w, r, err):
        self._workers.discard(w)
        w.wait(2000)
        w.deleteLater()
        self._auto_saving = False
        self._auto_update_count(*w.tag["key"])
        if w.tag["key"] == self._auto_key:  # 저장 중 다른 파일을 다녀와도 상태를 맞춘다
            done = set(r["written"]) if r else set()
            for s in self.segs:
                if s.n in done:
                    s.wav_stale = False
            self._auto_mark_saved()
            self.seg_table.refresh_states()
        self._auto_write_record()
        self._auto_refresh()
        if r is None:
            self.message(f"학습용 저장 실패: {err}", error=True)
        elif r["errors"]:
            self.message(f"학습용 저장 중 {len(r['errors'])}건 실패: {r['errors'][0]}", error=True)
        else:
            done = f"학습용 {r['count']}쌍을 저장했습니다" if r["count"] else "해제한 쌍을 삭제했습니다"
            note = " · 쌍 문장은 이전 인식 결과 기준입니다" if w.tag["stale"] else ""
            self.message(f"{done}{note} · {w.tag['key'][0].auto_wav_dir}")  # 저장 중 폴더를 바꿔도 저장한 폴더로 안내 (PX-10)

    # ================= 상태 =================
    def _dir_note(self, key):
        try:
            d = self.folders.resolve(key)
        except ValueError:
            return "-"
        return f"{d}{'' if getattr(self.folders, key) else ' (기본값)'}"

    def _update_status(self):
        a = self.audio
        if a is None:
            self.st_ch.setText("-")
            self.st_dur1.setText("-")
            self.st_dur2.setText("-")
            self.st_fmt.setText("-")
            self.st_sel.setText("-")
        else:
            self.st_ch.setText(wavio.channel_name(a.info.channels).capitalize())
            self.st_dur1.setText(f"{a.duration:.3f}")
            self.st_dur2.setText(f"{a.duration:.3f}")
            self.st_fmt.setText(wavio.describe(a.info))
            s = self.wave.sel
            self.st_sel.setText(f"{s[0]:.3f} to {s[1]:.3f} ({s[1] - s[0]:.3f})" if s else f"0.000 to {a.duration:.3f} (전체)")
        done = sum(1 for p in self.sources if self.counts.get(p.stem.lower()))
        try:  # 저장 폴더 7곳: 마지막 폴더 이름만, 직접 지정은 *, 전체 경로·확정 문구는 풍선 도움말 (D-06, FR-19)
            f = self.folders  # 코덱 변환 Wav·Text(음성 변환 저장 위치)는 작업 결과 폴더가 아니므로 풍선 도움말에만 보인다 (FR-49, FR-50)
            short = " · ".join(f"{f.resolve(k).name}{'*' if getattr(f, k).strip() else ''}"
                               for k in paths.FOLDER_KEYS if not k.startswith("codec_"))
            tip = "\n".join(f"{paths.FOLDER_LABELS[k]} → {self._dir_note(k)}" for k in paths.FOLDER_KEYS)
        except ValueError:
            short = tip = "저장 폴더 미설정"
        self.st_prog.setText(f"진행: 생성 완료 {done:,}개 / 전체 {len(self.sources):,}개 · 저장: {short}")
        self.st_prog.setToolTip(tip)
        self.lbl_full_dir.setText(f"원본 음성인식 Text: {self._dir_note('full')}")
        if self._pair() is None:
            self.lbl_out_path.setText(f"사용자 분할 음성 Wav: {self._dir_note('wav')}")
            self.lbl_txt_path.setText(f"사용자 분할 음성인식 Text: {self._dir_note('part_txt')}")

    def _update_controls(self):
        # 구간을 고르지 않았을 때도 누를 수 있다: 30초 이하 파일은 전체로 만들고, 더 길면 구간을 고르라고 안내한다
        # (2026-12-20 사용자 보고: 음성인식 뒤 버튼이 꺼져 있어 학습용 파일을 만들 수 없었다). 30초 넘는 선택은 그대로 막는다 (FR-08)
        sel_ok = segment.selection_ok(*self.wave.sel) if self.wave.sel else True
        ok = self.audio is not None and sel_ok and not self._creating
        self.btn_create.setEnabled(ok)
        self.act_create.setEnabled(ok)
        over = self.wave.sel and (self.wave.sel[1] - self.wave.sel[0]) > segment.MAX_SEG_S
        self.btn_create.setToolTip("선택 구간이 30초를 넘습니다. 구간을 줄여 주세요." if over
                                   else "선택 구간(30초 이내)으로 학습용 Wave/Text 생성 (Ctrl+Enter)" if self.wave.sel
                                   else "① 파형에서 구간을 끌어 고른 뒤 누르세요. 30초 이하 파일은 고르지 않으면 전체로 만듭니다 (Ctrl+Enter)")
        has = self.audio is not None
        for b in (self.btn_prev, self.btn_next):
            b.setEnabled(len(self.sources) > 1)
        self.btn_recog.setEnabled(has)
        self.btn_out_play.setEnabled(self._pair() is not None)
        self.btn_out_del.setEnabled(self._pair() is not None and not self._creating)
        self.btn_out_recog.setEnabled(self._pair() is not None and not self._creating)

    def _nr_changed(self, i):
        self.cfg["nr_level"] = i
        self._save_cfg()

    def _pacing_changed(self, i):
        self.cfg.setdefault("stt", {})["realtime_pacing"] = i == 0
        self._save_cfg()

    def _save_cfg(self):
        if not config.save(self.cfg):
            self.message("설정을 저장하지 못했습니다(쓰기 금지 폴더). 작업은 계속할 수 있습니다.", error=True)

    def message(self, text, error=False):
        self.st_msg.setText(("✕ " if error else "") + text)
        self.st_msg.setStyleSheet("color:#bd2c0f; font-weight:700;" if error else "")
        self.st_msg.setToolTip(text)
        self.auto_msg.setText(self.st_msg.text())
        self.auto_msg.setStyleSheet(self.st_msg.styleSheet())
        self.auto_msg.setToolTip(text)

    def closeEvent(self, e):
        if not self.confirm_unsaved():
            e.ignore()
            return
        self.player.stop()
        self._auto_flush()
        self.hide()  # 남은 작업을 기다리는 동안 창은 바로 닫힌 것처럼 보이게
        for w in list(self._workers):
            w.cancel()
        deadline = time.monotonic() + 35  # 모든 작업자를 합쳐 최대 35초 (연결 대기 30초 + 여유) (C-6, n-3)
        for w in list(self._workers):
            w.wait(max(0, int((deadline - time.monotonic()) * 1000)))
        e.accept()
