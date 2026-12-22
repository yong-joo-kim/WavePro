"""화자 분리 창 (F9, 개발계획서_화자분리 4장).

메인 파일 목록과 같은 .wav를 목록으로 보여 주고(mp3·m4a는 음성 변환 창에서만 보인다), 고른 파일의 목소리를 화자 A·B…로 나눈다.
- [▶ 분리](F5): 체크한 파일을 차례로 처리한다(음성 변환 창의 [▶ 변환]과 같은 방식, 2026-12-19 사용자 요청).
- 화자별 WAV(원본과 같은 길이, 다른 화자 구간은 무음)를 '화자분리 음성 Wav' 폴더에, 대화록·화자 구간을
  '화자분리 음성인식 Text' 폴더에 저장한다(paths 참고). [분리 후 자동 음성인식]을 끄면 화자 구간과 화자별 WAV만 만든다.
- 파형 아래 화자띠로 누가 언제 말했는지 색과 글자로 보인다(색만으로 구분하지 않음, KRDS).
- 화자 이름 바꾸기(다시 인식하지 않음), 구간표에서 구간의 화자 바꾸기 → [화자별 다시 만들기].
작업은 workers.DiarWorker(작업 스레드)가 하고, 이 창은 진행 신호를 바운드 메서드로 받는다(람다 연결 금지).
창이 열려 있는 동안 메인 창은 쓸 수 없다(모달).
"""
from functools import partial
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit, QProgressBar, QPushButton,
                               QSizePolicy, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from wavepro import config, diar_job, paths
from wavepro.audio import diarize
from wavepro.stt import diar_dialog
from wavepro.ui import merge_window
from wavepro.ui.blink import blinker
from wavepro.ui.decoder import qt_decode
from wavepro.ui.player import Player
from wavepro.ui.theme import C, WAVE, ElideLabel
from wavepro.ui.waveform import WaveformView
from wavepro.ui.workers import DiarWorker, TaskWorker

RATE = diar_job.RATE
STEPS = {1: "음성 읽기", 2: "화자 분리", 3: "화자별 음성 저장", 4: "음성인식", 5: "완료"}
# 화자 색: 글자(A·B…)를 함께 쓰므로 색만으로 구분하지 않는다
SPK_COLORS = [C["primary-50"], C["gray-70"], C["success-60"], C["warning-30"], C["danger-50"], C["info-60"],
              C["secondary-70"], C["gray-40"], C["primary-70"], C["warning-60"]]
SEG_COLS = ["번호", "시작", "끝", "길이", "화자"]


def ask_yes_no(parent, title, text, yes_text):
    """덮어쓰기·중지 확인 (시험에서는 이 함수를 바꿔 끼운다). 기본 단추는 '아니요'."""
    return merge_window.ask_yes_no(parent, title, text, yes_text)


def spk_color(i):
    return QColor(SPK_COLORS[i % len(SPK_COLORS)])


def clock(t):
    m, s = divmod(max(0.0, t), 60)
    return f"{int(m):02d}:{s:05.2f}"


class SpeakerBand(QWidget):
    """화자띠: 파형과 같은 보기 범위에 화자 구간을 색 막대 + 글자로 그린다. 누르면 그 시각을 알린다."""
    clicked = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(28)  # 화면설계서 10.2
        self.setMaximumHeight(28)
        self.segments = []
        self.view = (0.0, 1.0)
        self.playhead = None
        self.cur = None       # 강조할 구간 번호
        self.left = 0.0       # 파형 위젯의 눈금 칸 너비(같은 x 좌표를 쓰려고)
        self._font = QFont()
        self._font.setPixelSize(12)
        self._font.setBold(True)

    def set_segments(self, segments, cur=None):
        self.segments, self.cur = list(segments), cur
        self.update()

    def set_view(self, a, b):
        self.view = (a, b)
        self.update()

    def set_playhead(self, t):
        self.playhead = t
        self.update()

    def x_of(self, t):
        a, b = self.view
        w = self.width() - self.left
        return self.left + (t - a) / max(1e-9, b - a) * w

    def t_of(self, x):
        a, b = self.view
        w = max(1.0, self.width() - self.left)
        return a + (x - self.left) / w * (b - a)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), WAVE["overview_bg"])
        p.setFont(self._font)
        a, b = self.view
        h = self.height()
        for i, s in enumerate(self.segments):
            if s.end < a or s.start > b:
                continue
            x0, x1 = self.x_of(s.start), self.x_of(s.end)
            r = QRectF(x0, 3, max(1.0, x1 - x0), h - 6)
            p.fillRect(r, spk_color(s.speaker))
            if i == self.cur:
                p.setPen(QPen(QColor(C["gray-90"]), 2))
                p.drawRect(r)
            if r.width() >= 16:
                p.setPen(QColor("#ffffff"))
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, diar_job.letter(s.speaker))
        if self.playhead is not None and a <= self.playhead <= b:
            p.setPen(QPen(WAVE["play"], 1))
            x = self.x_of(self.playhead)
            p.drawLine(int(x), 0, int(x), h)

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(max(0.0, self.t_of(e.position().x())))


class DiarWindow(QDialog):
    def __init__(self, main, decode=None, transcribe=None):
        super().__init__(main)
        self.main = main
        self.decode = decode            # None이면 DiarWorker가 ui.decoder.qt_decode를 쓴다 (시험에서 가짜 주입)
        self.transcribe = transcribe    # None이면 stt.client.transcribe_with_retry (시험에서 가짜 주입)
        self.folder = ""
        self.files = []                 # 원본 파일 경로 목록 (이름순)
        self.state = {}                 # 경로 → "done" / "split"(인식 없이 분리만) / "" / "busy" / "fail: …"
        self.conflict = {}              # 결과 이름 바탕이 겹쳐 처리하지 않는 파일 → 앞 파일 이름 (P4 dm-7)
        self.long = set()               # 30분 초과(⚠ 화자 분리하지 않음, diar_job.MAX_S)
        self.short = set()              # 30초 미만 짧은 통화(⚠ 화자 분리 오류가 늘어남, diar_job.SHORT_S)
        self.cur = -1                   # 보이는 파일 번호
        self.x = None                   # 보이는 파일의 8kHz 모노 신호
        self.meta = None                # 보이는 파일의 .diar.json
        self.segs = []                  # 보이는 파일의 화자 구간 (구간표에서 고치면 바뀜)
        self.names = {}                 # 화자 번호 → 이름
        self.dirty = False              # 구간표에서 화자를 바꿨는데 아직 다시 만들지 않음
        self.worker = None
        self.loader = None              # 음성 읽기 작업자
        self.total = self.done_n = 0
        self.results = {"ok": [], "failed": [], "stopped": False}
        self.player = Player(self)
        self.player.position.connect(self._on_play_pos)
        self.player.stopped.connect(self._on_play_stop)
        self.player.error.connect(self._on_play_error)
        self._filling = False
        self.name_edits = []
        self.setWindowTitle("화자 분리")
        self.setModal(True)
        self._build()

    # ================= 화면 구성 =================
    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)
        root.addWidget(QLabel("화자 분리", objectName="paneTitle"))
        hint = QLabel("한 채널(모노)에 섞인 목소리를 화자 A·B…로 나누고, 화자별 음성을 음성인식해 화자가 표시된 대화록을 만듭니다.",
                      objectName="hint")
        hint.setWordWrap(True)
        root.addWidget(hint)
        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.btn_run = QPushButton("▶ 분리")
        self.btn_run.setProperty("kind", "primary")
        self.btn_run.setMinimumHeight(40)
        self.btn_run.setToolTip("체크한 파일을 모두 차례로 화자 분리합니다 (F5)")
        self.btn_run.clicked.connect(self.run_checked)
        self.btn_stop = QPushButton("■ 중지")
        self.btn_stop.setProperty("kind", "danger")
        self.btn_stop.setMinimumHeight(40)
        self.btn_stop.setToolTip("처리 중인 파일을 멈춥니다. 그 파일의 결과는 완성되지 않습니다")
        self.btn_stop.clicked.connect(self.stop)
        for b in (self.btn_run, self.btn_stop):
            bar.addWidget(b)
        bar.addSpacing(12)
        bar.addWidget(QLabel("원본 음성 폴더"))
        self.lbl_folder = ElideLabel(objectName="paneSub", mode=Qt.TextElideMode.ElideMiddle)  # 긴 경로는 가운데를 …로
        self.lbl_folder.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_folder.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bar.addWidget(self.lbl_folder, 1)
        root.addLayout(bar)
        # 2줄: 화자별 음성 저장 위치
        self.lbl_out = QLabel(objectName="hint")  # 저장 위치: … (저장 폴더 설정의 '화자분리 음성 Wav')
        self.lbl_out.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_out.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(self.lbl_out)
        # 3줄: 전체 선택·해제, 화자 수 … 개수
        opt = QHBoxLayout()
        opt.setSpacing(8)
        self.btn_all = QPushButton("전체 선택")
        self.btn_all.clicked.connect(self.check_all)
        self.btn_none = QPushButton("전체 해제")
        self.btn_none.clicked.connect(self.check_none)
        opt.addWidget(self.btn_all)
        opt.addWidget(self.btn_none)
        opt.addSpacing(8)
        opt.addWidget(QLabel("화자 수"))
        self.cmb_n = QComboBox()
        self.cmb_n.addItem("자동", 0)
        for n in range(1, config.MAX_DIAR_SPEAKERS + 1):
            self.cmb_n.addItem(f"{n}명", n)
        opts = config.diar_options(self.main.cfg)
        self.cmb_n.setCurrentIndex(self.cmb_n.findData(opts["n_speakers"]))
        self.cmb_n.setToolTip("자동이면 목소리로 1~3명 중에서 정합니다. 4명 이상이거나 화자 수를 알면 지정하는 것이 더 정확합니다")
        self.cmb_n.currentIndexChanged.connect(self._save_opts)
        opt.addWidget(self.cmb_n)
        opt.addSpacing(8)
        self.chk_overlap = QCheckBox("겹친 대답도 표시")
        self.chk_overlap.setChecked(opts["overlap"])
        self.chk_overlap.setToolTip("켜면 상대방이 말하는 도중에 겹쳐 나온 짧은 대답(\"네\" 등)도 그 화자의 구간·음성에 넣습니다. "
                                    "겹친 곳은 두 화자 음성에 모두 들어가므로 대화록에 상대방 말 조각이 섞이거나 같은 말이 두 번 나올 수 있습니다")
        self.chk_overlap.toggled.connect(self._save_opts)
        opt.addWidget(self.chk_overlap)
        opt.addStretch(1)
        self.lbl_sum = QLabel(objectName="hint")
        opt.addWidget(self.lbl_sum)
        root.addLayout(opt)
        # 4줄: 분리 후 자동 음성인식 + 대화록(Text) 저장 위치
        sr = QHBoxLayout()
        sr.setSpacing(8)
        self.chk_stt = QCheckBox("분리 후 자동 음성인식")
        self.chk_stt.setChecked(opts["stt"])
        self.chk_stt.setToolTip("켜면 화자별 음성을 음성인식 서버로 보내 대화록을 만듭니다. 끄면 화자 구간과 화자별 WAV만 만듭니다")
        self.chk_stt.toggled.connect(self._save_opts)
        self.lbl_txt = QLabel(objectName="hint")  # Text 저장 위치: … (저장 폴더 설정의 '화자분리 음성인식 Text')
        self.lbl_txt.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_txt.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        sr.addWidget(self.chk_stt)
        sr.addSpacing(8)
        sr.addWidget(self.lbl_txt, 1)
        root.addLayout(sr)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        # 왼쪽: 파일 목록
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(4)
        self.ed_search = QLineEdit(placeholderText="파일 이름 검색")
        self.ed_search.textChanged.connect(self._filter)
        lv.addWidget(self.ed_search)
        self.list = QListWidget()
        self.list.setAccessibleName("화자 분리 파일 목록")
        self.list.currentRowChanged.connect(self._row_picked)
        self.list.itemChanged.connect(self._item_changed)
        lv.addWidget(self.list, 1)
        split.addWidget(left)
        # 오른쪽: 파형·화자띠·재생·화자·탭
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(4)
        self.lbl_file = QLabel()
        self.lbl_file.setStyleSheet("font-weight:700;")
        self.lbl_file.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        rv.addWidget(self.lbl_file)
        self.wave = WaveformView(self, selectable=False, mono_family=getattr(self.main, "mono_family", "Consolas"))
        # 구간 선택("시작"·"끝")은 쓰지 않는다: 파형을 누르면 재생 시작 위치만 옮긴다 (2026-12-20 사용자 결정)
        self.wave.setToolTip("파형을 누르면 그 위치부터 재생합니다.")
        self.wave.setMinimumHeight(120)
        self.wave.viewChanged.connect(self._on_view)
        self.wave.playheadMoved.connect(self._on_seek)
        rv.addWidget(self.wave, 2)
        self.band = SpeakerBand()
        self.band.setAccessibleName("화자띠")
        self.band.clicked.connect(self._on_band_click)
        rv.addWidget(self.band)
        play = QHBoxLayout()
        play.setSpacing(6)
        play.addWidget(QLabel("재생"))
        self.cmb_play = QComboBox()
        self.cmb_play.setToolTip("전체 원본 또는 한 화자의 음성만 들을 수 있습니다")
        # 항목 글자("화자 A만", 바꾼 이름)가 잘리지 않게 내용에 맞춰 넓힌다 (2026-12-20 사용자 보고: "화…만"으로 보임)
        self.cmb_play.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.cmb_play.setMinimumContentsLength(8)
        self.cmb_play.view().setTextElideMode(Qt.TextElideMode.ElideNone)
        play.addWidget(self.cmb_play)
        self.btn_play = QPushButton("▶ 재생 / ❚❚")
        self.btn_play.setToolTip("재생 / 일시정지 (Space)")
        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_pstop = QPushButton("■ 정지")
        self.btn_pstop.clicked.connect(self.stop_play)
        play.addWidget(self.btn_play)
        play.addWidget(self.btn_pstop)
        self.lbl_pos = QLabel()
        play.addWidget(self.lbl_pos)
        play.addStretch(1)
        # 파형 확대·축소 단추 (2026-12-20 사용자 요청: 휠 확대를 뺀 뒤 이 창에는 확대할 방법이 없었다)
        for text, slot, tip in (("＋ 확대", self.zoom_in, "파형 확대 (Shift+↑)"), ("－ 축소", self.zoom_out, "파형 축소 (Shift+↓)"),
                                ("⇔ 전체", self.zoom_all, "전체 보기 (Shift+A)")):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(slot)
            play.addWidget(b)
            self.zoom_buttons = getattr(self, "zoom_buttons", []) + [b]
        rv.addLayout(play)
        self.spk_row = QHBoxLayout()
        self.spk_row.setSpacing(6)
        self.spk_box = QWidget()
        self.spk_box.setLayout(self.spk_row)
        self.spk_row.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(self.spk_box)
        self.tabs = QTabWidget()
        self.txt = QPlainTextEdit(readOnly=True)
        self.txt.setAccessibleName("대화록 (읽기 전용)")
        self.txt.setPlaceholderText("화자 분리를 실행하면 대화록이 여기에 보입니다. 줄을 누르면 그 시각으로 이동합니다.")
        self.txt.cursorPositionChanged.connect(self._on_text_cursor)
        self.tabs.addTab(self.txt, "대화록")
        seg = QWidget()
        sv = QVBoxLayout(seg)
        sv.setContentsMargins(0, 4, 0, 0)
        self.table = QTableWidget(0, len(SEG_COLS))
        self.table.setHorizontalHeaderLabels(SEG_COLS)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.currentCellChanged.connect(self._seg_picked)
        sv.addWidget(self.table, 1)
        sb = QHBoxLayout()
        self.lbl_dirty = QLabel(objectName="hint")
        self.btn_redo = QPushButton("화자별 다시 만들기")
        self.btn_redo.setToolTip("구간표에서 바꾼 화자로 화자별 WAV와 음성인식·대화록을 다시 만듭니다(화자 분리는 다시 하지 않음)")
        self.btn_redo.clicked.connect(self.redo)
        sb.addWidget(self.lbl_dirty, 1)
        sb.addWidget(self.btn_redo)
        sv.addLayout(sb)
        self.tabs.addTab(seg, "구간표")
        rv.addWidget(self.tabs, 3)
        split.addWidget(right)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 3)
        split.setSizes([260, 780])
        root.addWidget(split, 1)
        self.prog = QProgressBar(textVisible=False)
        self.prog.setRange(0, 1000)
        root.addWidget(self.prog)
        foot = QHBoxLayout()
        self.lbl_step = QLabel()
        self.lbl_step.setStyleSheet("font-weight:700;")
        blinker().watch(self.lbl_step, lambda: self.worker is not None)  # 분리·인식 중에는 단계 글자를 깜박인다 (2026-12-20 사용자 요청)
        self.msg = QLabel(objectName="hint")
        self.msg.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.btn_close = QPushButton("닫기")
        self.btn_close.clicked.connect(self.reject)
        foot.addWidget(self.lbl_step)
        foot.addWidget(self.msg, 1)
        foot.addWidget(self.btn_close)
        root.addLayout(foot)
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
        self.sc_run = QShortcut(QKeySequence("F5"), self)
        self.sc_run.activated.connect(self.run_checked)
        self.sc_play = QShortcut(QKeySequence("Space"), self)
        self.sc_play.activated.connect(self.toggle_play)
        for key, slot in (("Shift+Up", self.zoom_in), ("Shift+Down", self.zoom_out), ("Shift+A", self.zoom_all)):
            QShortcut(QKeySequence(key), self).activated.connect(slot)

    # ================= 열기·목록 =================
    def open_for(self, folder):
        """메인 창이 부른다: 폴더의 .wav를 읽고 모달로 연다."""
        self.set_folder(folder)
        self._resize()
        self.open()

    def _resize(self):
        scr = (self.main.screen() or QGuiApplication.primaryScreen()).availableGeometry()
        w, h = min(1180, scr.width() - 48), min(800, scr.height() - 48)
        self.setMinimumSize(min(900, w), min(560, h))
        self.resize(max(w, self.minimumWidth()), max(h, self.minimumHeight()))

    def _dirs(self):
        f = self.main.folders
        try:
            return f.diar_wav_dir, f.diar_txt_dir
        except ValueError:
            return None, None

    def set_folder(self, folder):
        self.folder = str(folder or "")
        self.lbl_folder.setText(self.folder or "(폴더 없음)")
        self.lbl_folder.setToolTip(self.folder)
        wav, txt = self._dirs()
        f = self.main.folders
        for lbl, head, d, key in ((self.lbl_out, "저장 위치", wav, "diar_wav"), (self.lbl_txt, "Text 저장 위치", txt, "diar_txt")):
            shown = str(d) if d is not None else "-"
            lbl.setText(f"{head}: {shown}" + (" (기본값)" if d is not None and not getattr(f, key).strip() else ""))
            lbl.setToolTip(f"{shown}\n저장 폴더 설정(파일 › 저장 폴더 설정)의 '{paths.FOLDER_LABELS[key]}'에서 바꿉니다. "
                           "폴더가 없으면 저장할 때 만듭니다")
        self.files = paths.list_diar_sources(self.folder) if self.folder else []
        # 결과 파일 이름의 바탕이 겹치는 파일(x.mp3와 x.mp3.wav): 앞 파일만 처리한다 (P4 dm-7, 음성 변환 창과 같은 방식)
        self.conflict, seen = {}, {}
        for p in self.files:
            b = paths.diar_base(p).lower()
            if b in seen:
                self.conflict[p] = seen[b].name
            else:
                seen[b] = p
        self.state = {p: self._saved_state(p) for p in self.files}
        secs = {p: diar_job.wav_seconds(p) for p in self.files}
        self.short = {p for p in self.files if diar_job.is_short(secs[p])}
        self.long = {p for p in self.files if diar_job.is_long(secs[p])}
        self._fill()
        self.prog.setValue(0)
        self.lbl_step.setText("")
        if not self.folder or not Path(self.folder).is_dir():
            self.message("원본 음성 폴더가 없습니다. 파일 › 저장 폴더 설정에서 원본 음성 폴더를 지정하세요.", error=True)
        elif not self.files:
            self.message("이 폴더에 .wav 파일이 없습니다. mp3·m4a는 [음성 변환](F8)으로 .wav를 만든 뒤 쓰세요.")
        else:
            self.message("분리할 파일을 체크하고(여럿이면 [전체 선택]) [▶ 분리](F5)를 누르세요.")
        # 다시 열 때 이전 파일 번호가 남아 있으면 같은 번호(0)를 골라도 새 파일을 불러오지 않는다 (P4 DM-3)
        self.cur = -1
        self.dirty = False
        if self.files:
            self.list.setCurrentRow(0)
            if self.cur != 0:  # 목록의 현재 줄이 이미 0이면 신호가 오지 않는다
                self._show_file(0)
        else:
            self._show_file(-1)
        self._update_controls()

    def _saved_state(self, p):
        base = paths.diar_base(p)
        if paths.diar_done(self.main.folders, base):
            return "done"
        try:
            return "split" if paths.diar_json_path(self.main.folders, base).is_file() else ""
        except ValueError:
            return ""

    def _fill(self):
        self._filling = True
        self.list.clear()
        for p in self.files:
            it = QListWidgetItem()
            it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Unchecked)
            self.list.addItem(it)
        for i in range(len(self.files)):
            self._row_text(i)
        self._filling = False
        self._filter(self.ed_search.text())
        self._update_sum()

    def _row_text(self, i):
        p = self.files[i]
        st = self.state.get(p, "")
        if p in self.conflict:
            it = self.list.item(i)
            it.setText(f"⚠ {p.name}")
            it.setToolTip(f"{p}\n이름 겹침 · {self.conflict[p]}와 결과 파일 이름이 같아 처리하지 않습니다")
            it.setForeground(QColor(C["warning-60"]))
            it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
            it.setData(Qt.ItemDataRole.CheckStateRole, None)
            return
        mark, color = {"done": ("✔", C["success-60"]), "split": ("◐", C["info-60"]), "busy": ("●", C["primary-60"]),
                       "queued": ("…", C["gray-70"])}.get(st, ("✕", C["danger-60"]) if st.startswith("fail") else ("○", C["gray-90"]))
        it = self.list.item(i)
        note = diar_job.LONG_WARNING if p in self.long else diar_job.SHORT_WARNING if p in self.short else ""
        short = bool(note)  # 짧은 통화·너무 긴 파일: 상태 기호 뒤에 ⚠, 풍선 도움말에 이유
        it.setText(f"{mark} ⚠ {p.name}" if short else f"{mark} {p.name}")
        tip = {"done": "화자 분리·대화록 완료", "split": "화자 분리 완료 (음성인식 안 함)", "busy": "처리 중",
               "queued": "처리 대기", "": "미처리"}.get(st, st.replace("fail: ", "실패: "))
        it.setToolTip(f"{p}\n{tip}" + (f"\n⚠ {note}" if short else ""))
        it.setForeground(QColor(color))

    def _filter(self, text):
        t = (text or "").strip().lower()
        for i, p in enumerate(self.files):
            self.list.item(i).setHidden(bool(t) and t not in p.name.lower())

    def checked_rows(self):
        return [i for i in range(self.list.count()) if self.list.item(i).checkState() == Qt.CheckState.Checked]

    def _update_sum(self):
        n = len(self.files)
        done = sum(1 for p in self.files if self.state.get(p) == "done")
        self.lbl_sum.setText(f"{n:,}개 · 완료 {done:,}개 · 선택 {len(self.checked_rows()):,}개")

    def _item_changed(self, _):
        if not self._filling:
            self._update_sum()
            self._update_controls()

    def check_all(self):
        self._set_checks(True)

    def check_none(self):
        self._set_checks(False)

    def _set_checks(self, on):
        self._filling = True
        for i in range(self.list.count()):
            if not self.list.item(i).isHidden() or not on:
                self.list.item(i).setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        self._filling = False
        self._update_sum()
        self._update_controls()

    def _save_opts(self, *_):
        self.main.cfg["diar"] = {"n_speakers": int(self.cmb_n.currentData() or 0), "stt": self.chk_stt.isChecked(),
                                 "overlap": self.chk_overlap.isChecked()}
        if not config.save(self.main.cfg):  # 메인 창 상태줄은 이 모달 창 뒤라 보이지 않는다 (P4 dm-12)
            self.message("설정을 저장하지 못했습니다(쓰기 금지 폴더). 작업은 계속할 수 있습니다.", error=True)

    # ================= 보이는 파일 =================
    def _row_picked(self, i):
        if self._filling or i == self.cur:
            return
        if self.dirty and 0 <= self.cur < len(self.files) and not ask_yes_no(
                self, "고친 구간", "구간표에서 바꾼 화자를 아직 반영하지 않았습니다. 버리고 다른 파일로 갈까요?", "버리기"):
            self.list.blockSignals(True)
            self.list.setCurrentRow(self.cur)
            self.list.blockSignals(False)
            return
        self._show_file(i)

    def _show_file(self, i):
        self.stop_play()
        self.cur = i
        self.x = None
        self.dirty = False
        self.wave.set_audio(None, RATE)
        if not 0 <= i < len(self.files):
            self.lbl_file.setText("")
            self._show_result(None, None)
            return
        p = self.files[i]
        self.lbl_file.setText(f"{p.name} · 음성 읽는 중…")
        meta, text = diar_job.load_result(self.main.folders, paths.diar_base(p))
        self._show_result(meta, text)
        self._load_audio(i)

    def _load_audio(self, i):
        if self.loader is not None:
            self.loader.tag = None  # 늦게 오는 이전 파일 음성은 버린다
        # 실제 실행에서는 self.decode가 None이다: 처리 작업자(DiarWorker)와 같은 Qt 디코더를 쓴다 (P4 DM-1)
        w = self.loader = TaskWorker(partial(diar_job.load_audio, self.files[i], self.decode or qt_decode), self)
        w.tag = i
        w.result.connect(self._on_audio)
        w.start()

    def _on_audio(self, w, x, err):
        w.wait(2000)
        w.deleteLater()
        if w is self.loader:
            self.loader = None
        if w.tag != self.cur or not 0 <= self.cur < len(self.files):
            return
        p = self.files[self.cur]
        if x is None:
            self.lbl_file.setText(f"{p.name} · ✕ 음성을 읽을 수 없습니다: {err}")
            return
        self.x = x
        self.wave.set_audio(x, RATE)
        self._show_bands()
        sec = len(x) / RATE
        warn = f" · ⚠ {diar_job.LONG_WARNING}" if diar_job.is_long(sec) else f" · ⚠ {diar_job.SHORT_WARNING}" if diar_job.is_short(sec) else ""
        self.lbl_file.setText(f"{p.name} · {clock(len(x) / RATE)}{warn}")
        self.lbl_file.setToolTip(self.lbl_file.text())
        self._update_controls()

    def _show_result(self, meta, text):
        """저장된 결과(.diar.json·대화록)를 화자띠·화자 이름·구간표·대화록에 보인다."""
        self.meta = meta
        self.segs = diar_job.segments_from_json(meta.get("segments") or []) if meta else []
        k = int(meta.get("n_speakers") or 0) if meta else 0
        names = (meta or {}).get("names") or {}
        self.names = {i: names.get(str(i), diarize.speaker_name(i)) for i in range(k)}
        self.dirty = False
        self._fill_speakers()
        self._fill_segments()
        self._show_bands()
        self.txt.blockSignals(True)
        self.txt.setPlainText(text or "")
        self.txt.blockSignals(False)
        if meta and text is None:
            self.txt.setPlaceholderText("화자 분리만 했습니다(음성인식 안 함). [분리 후 자동 음성인식]을 켜고 다시 실행하면 대화록을 만듭니다.")
        else:
            self.txt.setPlaceholderText("화자 분리를 실행하면 대화록이 여기에 보입니다. 줄을 누르면 그 시각으로 이동합니다.")
        self.cmb_play.clear()
        self.cmb_play.addItem("전체", -1)
        for i in range(k):
            self.cmb_play.addItem(f"{self.names[i]}만", i)
        fm = self.cmb_play.fontMetrics()  # 펼친 목록도 가장 긴 항목만큼 넓게
        widest = max(fm.horizontalAdvance(self.cmb_play.itemText(i)) for i in range(self.cmb_play.count()))
        self.cmb_play.view().setMinimumWidth(widest + 48)
        self.cmb_play.setMinimumWidth(widest + 56)
        self._update_controls()

    def _show_bands(self):
        self.band.left = float(getattr(self.wave, "_plot_rect")().left()) if self.wave.width() else 0.0
        self.band.set_segments(self.segs)
        self.wave.set_bands([])

    def _fill_speakers(self):
        while self.spk_row.count():
            it = self.spk_row.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self.name_edits = []
        if not self.names:
            self.spk_row.addWidget(QLabel("화자: -", objectName="hint"))
            return
        talk = [0.0] * len(self.names)
        cnt = [0] * len(self.names)
        for s in self.segs:
            if s.speaker < len(talk):
                talk[s.speaker] += s.duration
                cnt[s.speaker] += 1
        self.spk_row.addWidget(QLabel("화자 이름"))
        for i, n in self.names.items():
            sw = QLabel(f" {diar_job.letter(i)} ")
            sw.setStyleSheet(f"background:{SPK_COLORS[i % len(SPK_COLORS)]}; color:#ffffff; font-weight:700; border-radius:3px;")
            ed = QLineEdit(n)
            ed.setMaximumWidth(120)
            ed.setToolTip(f"{diarize.speaker_name(i)} · 발화 {cnt[i]}개 · 말한 시간 {talk[i]:.1f}초")
            ed.setAccessibleName(f"{diarize.speaker_name(i)} 이름")
            ed.returnPressed.connect(self.apply_names)
            self.spk_row.addWidget(sw)
            self.spk_row.addWidget(ed)
            self.spk_row.addWidget(QLabel(f"{talk[i]:.0f}초", objectName="hint"))
            self.name_edits.append(ed)
        b = QPushButton("이름 적용")
        b.setAutoDefault(False)
        b.setToolTip("바꾼 이름으로 대화록을 다시 씁니다(다시 인식하지 않음)")
        b.clicked.connect(self.apply_names)
        self.btn_names = b
        self.spk_row.addWidget(b)
        self.spk_row.addStretch(1)

    def _fill_segments(self):
        self._filling = True
        t = self.table
        t.setRowCount(len(self.segs))
        k = len(self.names)
        for r, s in enumerate(self.segs):
            for c, v in enumerate((str(r + 1), clock(s.start), clock(s.end), f"{s.duration:.2f}초")):
                it = QTableWidgetItem(v)
                if c:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                t.setItem(r, c, it)
            cb = QComboBox()
            for i in range(max(k, s.speaker + 1)):
                cb.addItem(f"{diar_job.letter(i)} · {self.names.get(i, diarize.speaker_name(i))}", i)
            cb.setCurrentIndex(s.speaker)
            cb.setProperty("row", r)
            cb.currentIndexChanged.connect(self._seg_speaker_changed)
            t.setCellWidget(r, 4, cb)
        self._filling = False
        self._show_dirty()

    def _seg_speaker_changed(self, _):
        if self._filling:
            return
        cb = self.sender()
        r = cb.property("row")
        if r is None or not 0 <= r < len(self.segs):
            return
        self.segs[r].speaker = int(cb.currentData())
        self.dirty = True
        self.band.set_segments(self.segs, r)
        self._show_dirty()

    def _show_dirty(self):
        self.lbl_dirty.setText("✎ 바꾼 화자가 있습니다. [화자별 다시 만들기]를 누르면 반영됩니다." if self.dirty
                               else f"구간 {len(self.segs):,}개 · 화자 칸에서 구간의 화자를 바꿀 수 있습니다." if self.segs else "")
        self._update_controls()

    def _seg_picked(self, r, *_):
        if self._filling or not 0 <= r < len(self.segs):
            return
        s = self.segs[r]
        self.band.set_segments(self.segs, r)
        self.wave.reveal(s.start, s.end)
        self._seek(s.start)

    def apply_names(self):
        if not self.name_edits or not 0 <= self.cur < len(self.files) or self.busy:
            return
        names = {i: (ed.text().strip() or diarize.speaker_name(i)) for i, ed in enumerate(self.name_edits)}
        base = paths.diar_base(self.files[self.cur])
        try:
            text = diar_job.rename_speakers(self.main.folders, base, names)
        except OSError as e:
            self.message(f"이름을 저장하지 못했습니다: {e}", error=True)
            return
        self.names = names
        meta, text2 = diar_job.load_result(self.main.folders, base)
        segs, dirty = self.segs, self.dirty
        self._show_result(meta, text if text is not None else text2)
        if dirty:  # 고치던 구간은 그대로 둔다
            self.segs, self.dirty = segs, True
            self._fill_segments()
            self._show_bands()
        self.message("화자 이름을 바꿨습니다.")

    # ---------- 재생·이동 ----------
    def _on_view(self, a, b):
        self.band.left = float(self.wave._plot_rect().left())
        self.band.set_view(a, b)

    def _seek(self, t):
        self.wave.set_playhead(t)
        self.band.set_playhead(t)
        self.lbl_pos.setText(clock(t))
        if self.player.is_playing():
            self._play_from(t)

    def _on_seek(self, t):
        """파형을 눌러 재생 위치를 옮김. 재생 중이면 누른 자리부터 이어서 재생한다(화자띠·대화록을 누를 때와 같다)."""
        self.band.set_playhead(t)
        self.lbl_pos.setText(clock(t))
        if self.player.is_playing():
            self._play_from(t)

    def _on_band_click(self, t):
        i = next((k for k, s in enumerate(self.segs) if s.start <= t < s.end), None)
        self.band.set_segments(self.segs, i)
        if i is not None:
            self.table.blockSignals(True)
            self.table.setCurrentCell(i, 0)
            self.table.blockSignals(False)
        self._seek(t)

    def _on_text_cursor(self):
        t = diar_dialog.line_time(self.txt.textCursor().block().text())
        if t is not None and self.x is not None:
            self.wave.reveal(t, t + 1)
            self._seek(t)

    def zoom_in(self):
        if self.x is None:
            return
        a, b = self.wave.view
        t = self.wave.playhead
        self.wave.zoom_at(t if t is not None and a <= t <= b else (a + b) / 2, 0.6)

    def zoom_out(self):
        if self.x is None:
            return
        a, b = self.wave.view
        self.wave.zoom_at((a + b) / 2, 1 / 0.6)

    def zoom_all(self):
        if self.x is not None:
            self.wave.zoom_all()

    def _play_samples(self):
        i = self.cmb_play.currentData()
        if i is None or i < 0:
            return self.x
        return diarize.speaker_signal(self.x, RATE, self.segs, int(i))

    def _play_from(self, t):
        if self.x is None:
            return
        sig = self._play_samples()
        self.player.play("diar", sig[:, None], RATE, t, None)  # 구간 재생 없음: 누른 곳부터 끝까지 (2026-12-20 사용자 결정)

    def toggle_play(self):
        if self.x is None:
            return
        if self.player.is_playing():
            self.player.stop()
            return
        t = self.wave.playhead or 0.0
        if t >= len(self.x) / RATE - 0.05:
            t = 0.0
        self._play_from(t)

    def stop_play(self):
        self.player.stop()

    def _on_play_pos(self, tag, t):
        self.wave.set_playhead(t)
        self.band.set_playhead(t)
        self.lbl_pos.setText(clock(t))

    def _on_play_stop(self, tag, t):
        if t is not None:
            self._on_play_pos(tag, t)

    def _on_play_error(self, text):
        self.message(text, error=True)

    # ================= 실행 =================
    @property
    def busy(self):
        return self.worker is not None

    def _stt(self):
        """(stt 설정, 모델) 또는 None. 음성인식을 끄면 (None, None)."""
        if not self.chk_stt.isChecked():
            return (None, None), ""
        got, err = self.main._stt_config()
        if not got:
            return None, f"{err} 화자 분리만 하려면 [분리 후 자동 음성인식]을 끄세요."
        return got, ""

    def run_checked(self):
        """[▶ 분리](F5): 체크한 파일을 차례로 처리한다."""
        if self.busy:
            return
        rows = self.checked_rows()
        if not rows:
            self.message("분리할 파일을 체크하세요.", error=True)
            return
        self._start(rows)

    def _start(self, rows):
        skipped = [i for i in rows if self.files[i] in self.conflict]
        rows = [i for i in rows if self.files[i] not in self.conflict]
        if not rows:
            p = self.files[skipped[0]] if skipped else None
            self.message(f"{p.name}: 이름 겹침 · {self.conflict[p]}와 결과 파일 이름이 같아 처리하지 않습니다." if p
                         else "처리할 파일이 없습니다.", error=True)
            return
        if self._dirs()[0] is None:
            self.message("저장 폴더를 정할 수 없습니다. 파일 › 저장 폴더 설정에서 원본 음성 폴더를 지정하세요.", error=True)
            return
        got, err = self._stt()
        if got is None:
            self.message(err, error=True)
            return
        # 화면 상태(실패 ✕ 등)가 아니라 저장된 파일로 센다: 실패한 파일에도 이전 결과가 남아 있을 수 있다 (P4 dm-6)
        old = [i for i in rows if self._saved_state(self.files[i])]
        if old and not ask_yes_no(self, "덮어쓰기 확인",
                                  f"이미 화자 분리한 파일 {len(old)}개의 결과(화자별 WAV·대화록·화자 이름)를 새 결과로 바꿉니다. 계속할까요?",
                                  "덮어쓰기"):
            return
        if self.dirty and self.cur in rows:
            self.dirty = False
        n = int(self.cmb_n.currentData() or 0)
        params = diarize.Params(n_speakers=n, max_speakers=config.MAX_DIAR_SPEAKERS, nn_overlap=self.chk_overlap.isChecked())
        self._launch(DiarWorker([(i, self.files[i]) for i in rows], self.main.folders, got[0], got[1], params,
                                self.chk_stt.isChecked(), self.decode, self.transcribe, parent=self), rows)

    def redo(self):
        if self.busy or not self.segs or not 0 <= self.cur < len(self.files):
            return
        got, err = self._stt()
        if got is None:
            self.message(err, error=True)
            return
        segs = [diarize.Segment(s.start, s.end, s.speaker) for s in self.segs]
        item = (self.cur, self.files[self.cur], segs, dict(self.names))
        self._launch(DiarWorker([item], self.main.folders, got[0], got[1], None, self.chk_stt.isChecked(), self.decode,
                                self.transcribe, redo=True, parent=self), [self.cur])

    def _launch(self, w, rows):
        self.stop_play()
        self.worker = w
        self.total, self.done_n = len(rows), 0
        # 이번 작업에서 실제로 거치는 단계만 1/N…N/N으로 센다: 다시 만들기는 분리 단계가 없고, 음성인식을 끄면 인식 단계가 없다
        self._steps = [1] + ([] if w.redo else [2]) + [3] + ([4] if w.do_stt else [])
        self.results = {"ok": [], "failed": [], "stopped": False}
        for i in rows:
            self.state[self.files[i]] = "queued"
            self._row_text(i)
        w.fileStarted.connect(self._on_file_started)
        w.progressed.connect(self._on_progress)
        w.fileDone.connect(self._on_file_done)
        w.allDone.connect(self._on_all_done)
        self.main._workers.add(w)  # 메인 창을 닫을 때 기다린다
        self.prog.setValue(0)
        self.message(f"{len(rows)}개 처리를 시작합니다.")
        self._update_controls()
        w.start()

    def stop(self):
        if self.worker is None or self.worker.cancelled:
            return
        self.worker.cancel()
        self.message("중지하는 중입니다…")
        self._update_controls()

    def _on_file_started(self, w, idx):
        if w is not self.worker:
            return
        self.state[self.files[idx]] = "busy"
        self._row_text(idx)
        self.list.scrollToItem(self.list.item(idx))

    def _on_progress(self, w, idx, step, v, msg):
        if w is not self.worker:
            return
        name = self.files[idx].name
        steps = getattr(self, "_steps", [1, 2, 3, 4])
        n = len(steps)
        if step >= 5:  # 파일 하나 끝: 마지막 단계 번호에 '완료'
            text = f"단계 {n}/{n} 완료"
        else:
            i = steps.index(step) + 1 if step in steps else min(step, n)
            detail = f" · {msg}" if msg and msg not in (STEPS.get(step), "완료") else ""  # 설계 10.5: "단계 2/4 화자 분리 · 화자 특징 추출"
            text = f"단계 {i}/{n} {STEPS.get(step, '')}{detail}"
        self.lbl_step.setText(f"{self.done_n + 1} / {self.total} · {name} · {text}")
        # 파일마다 단계 가중치: 읽기 5%, 분리 55%, 저장 5%, 인식 35%
        base = {1: 0.0, 2: 0.05, 3: 0.60, 4: 0.65, 5: 1.0}[step]
        span = {1: 0.05, 2: 0.55, 3: 0.05, 4: 0.35, 5: 0.0}[step]
        frac = (self.done_n + base + span * max(0.0, min(1.0, v))) / max(1, self.total)
        self.prog.setValue(int(frac * 1000))

    def _on_file_done(self, w, idx, res, err):
        if w is not self.worker:
            return
        p = self.files[idx]
        self.done_n += 1
        if res is not None:
            self.state[p] = self._saved_state(p) or "split"
            self.results["ok"].append(idx)
        elif err == "중지":
            self.state[p] = self._saved_state(p)
            self.results["stopped"] = True
        else:
            self.state[p] = f"fail: {err}"
            self.results["failed"].append((idx, err))
        self._row_text(idx)
        self._filling = True
        self.list.item(idx).setCheckState(Qt.CheckState.Unchecked)
        self._filling = False
        if idx == self.cur:
            meta, text = diar_job.load_result(self.main.folders, paths.diar_base(p))
            self._show_result(meta, text)
            self.tabs.setCurrentIndex(0)

    def _on_all_done(self, w, stopped):
        if w is not self.worker:  # 창을 닫으며 놓아 준 작업자: 정리만 한다
            self.main._workers.discard(w)
            w.wait(2000)
            w.deleteLater()
            return
        self.main._workers.discard(w)
        w.wait(2000)
        w.deleteLater()
        self.worker = None
        for p in self.files:  # 중지로 시작하지 못한 파일은 원래 상태로
            if self.state.get(p) in ("queued", "busy"):
                self.state[p] = self._saved_state(p)
        for i in range(len(self.files)):
            self._row_text(i)
        r = self.results
        head = "중지했습니다" if stopped or r["stopped"] else "화자 분리를 마쳤습니다"
        self.lbl_step.setText(f"{head} · 완료 {len(r['ok'])}개 · 실패 {len(r['failed'])}개")
        if r["failed"]:
            i, e = r["failed"][0]
            self.message(f"{self.files[i].name}: {e}" + (f" 외 {len(r['failed']) - 1}개" if len(r["failed"]) > 1 else ""), error=True)
        elif r["ok"]:
            wav, txt = self._dirs()
            n_short = sum(self.files[i] in self.short for i in r["ok"])
            self.message((f"⚠ 30초 미만 짧은 통화 {n_short}개는 화자 분리 오류가 늘어납니다. 결과를 확인하세요. · " if n_short else "")
                         + f"화자별 음성은 {wav}, 대화록은 {txt}에 저장했습니다.")
        else:
            self.message(head)
        if not stopped and not r["failed"]:
            self.prog.setValue(1000)
        self._update_sum()
        self._update_controls()

    # ================= 상태 =================
    def _update_controls(self):
        busy = self.busy
        has = 0 <= self.cur < len(self.files)
        self.btn_run.setEnabled(not busy and bool(self.checked_rows()))
        self.btn_stop.setEnabled(busy and not self.worker.cancelled)
        for b in (self.cmb_n, self.chk_stt, self.chk_overlap, self.btn_all, self.btn_none):
            b.setEnabled(not busy)
        self.btn_redo.setEnabled(not busy and bool(self.segs) and has)
        self.table.setEnabled(not busy)
        for ed in self.name_edits:
            ed.setEnabled(not busy)
        if self.name_edits and getattr(self, "btn_names", None) is not None:
            self.btn_names.setEnabled(not busy and self.meta is not None)
        for b in (self.btn_play, self.btn_pstop, self.cmb_play):
            b.setEnabled(self.x is not None)

    def message(self, text, error=False):
        self.msg.setText(("✕ " if error else "") + text)
        self.msg.setStyleSheet(f"color:{C['danger-60']}; font-weight:700;" if error else "")
        self.msg.setToolTip(text)

    def reject(self):
        """[닫기]·[✕]·Esc: 처리 중이면 확인 후 중지하고 닫는다."""
        if self.busy:
            if not ask_yes_no(self, "화자 분리 중입니다", "화자 분리 중입니다. 중지하고 창을 닫을까요? "
                              "처리 중이던 파일은 처리 전 상태로 되돌리고, 이미 끝난 파일은 그대로 둡니다.", "중지하고 닫기"):
                return
            self.stop()
            w = self.worker
            if w is not None and not w.wait(1000):
                # 긴 계산 중이면 기다리지 않고 닫는다(화면 멈춤 방지, P4 dm-8). 작업자는 다음 중지 확인에서 끝나며,
                # 늦게 오는 신호는 무시하고 _on_all_done에서 정리한다. 메인 창을 닫을 때는 main._workers로 기다린다
                self.worker = None
        elif self.dirty and not ask_yes_no(self, "고친 구간", "구간표에서 바꾼 화자를 아직 반영하지 않았습니다. 버리고 닫을까요?", "버리기"):
            return
        self.stop_play()
        super().reject()
