"""음성 변환 창 (FR-49, 화면설계서 9장).

원본 음성 폴더 안의 mp3·m4a를 목록으로 보여 주고, 고른 파일을 [변환] 한 번으로
음성인식용 Wave PCM 16 bit, 8000 Hz, 128 kbps, mono .wav로 바꿔 저장 위치에 같은 이름으로 저장한다.
저장 위치는 저장 폴더 설정의 '코덱 변환 Wav'(비우면 원본 음성 폴더\\codec-wav)이다. 입력 폴더는 언제나 원본 음성 폴더이고
창에서 바꾸지 않는다(저장 폴더 설정과 엇갈려 헷갈리지 않게). 폴더가 없으면 변환할 때 만든다. 저장 위치에 같은 이름 .wav가 이미 있으면 '이미 있음'으로 표시하고 건너뛴다([이미 있는 .wav 덮어쓰기]를 켜면 다시 변환).
변환은 workers.ConvertWorker(작업 스레드)가 하고, 이 창은 진행 신호를 바운드 메서드로 받는다(람다 연결 금지).
[변환 후 자동 음성인식]을 켜면(FR-50) 변환이 끝난 파일부터 하나씩 음성인식해 '코덱 변환 Text' 폴더(비우면 원본\\codec-stt)에
이름.stt.txt·이름.stt.json으로 저장한다. 변환은 인식을 기다리지 않고 계속한다. 이미 있는 .wav는 Text가 없을 때 체크해 인식만 할 수 있다.
목록 아래 '인식 내용' 칸(읽기 전용)에 인식이 끝난 파일의 문장을 보인다. 줄을 누르면 그 파일로 고정한다.
창이 열려 있는 동안 메인 창은 쓸 수 없다(모달).
"""
from collections import deque
from functools import partial
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QGuiApplication
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QHBoxLayout, QHeaderView, QLabel, QPlainTextEdit,
                               QProgressBar, QPushButton, QSizePolicy, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from wavepro import config, paths
from wavepro.audio import transcode
from wavepro.ui import merge_window
from wavepro.ui.blink import blinker
from wavepro.ui.theme import C
from wavepro.ui.workers import ConvertWorker, TaskWorker, read_stt_pcm

COLS = ["파일 이름", "형식", "크기", "상태", "음성인식"]
COL_NAME, COL_KIND, COL_SIZE, COL_STATE, COL_STT = range(5)


def ask_yes_no(parent, title, text, yes_text):
    """덮어쓰기·중지 확인 (시험에서는 이 함수를 바꿔 끼운다). 기본 단추는 '아니요'."""
    return merge_window.ask_yes_no(parent, title, text, yes_text)


class Row:
    """목록 한 줄의 상태."""

    def __init__(self, target, has_text=False):
        self.t = target
        self.stt = "exists" if has_text else ""   # 음성인식: ""(없음)/exists/queued/busy/ok/keep/fail/stopped (FR-50)
        self.stt_msg = ""
        self.replace = False  # 덮어쓰기를 확인한 줄: 기존 Text도 새 결과로 바꾼다. 인식에 성공할 때까지 유지(실패 뒤 다시 인식)
        self.exists = target.exists
        self.state = "exists" if target.exists else "todo"   # todo/exists/clash/queued/busy/ok/skip/fail/stopped
        self.msg = ""
        if target.clash is not None:
            self.state = "clash"

    @property
    def clash(self):
        return self.t.clash is not None

    @property
    def has_text(self):
        return self.stt in ("exists", "ok", "keep")


class ConvertWindow(QDialog):
    def __init__(self, main, decode=None):
        super().__init__(main)
        self.main = main
        self.decode = decode          # None이면 ConvertWorker가 ui.decoder.qt_decode를 쓴다 (시험에서 가짜 주입)
        self.folder = ""
        self.out_dir = None           # 저장 위치(코덱 변환 Wav 폴더). 열 때·폴더를 바꿀 때 저장 폴더 설정에서 다시 정한다
        self.rows = []
        self.worker = None
        self.total = 0
        self.finished_n = 0
        self.written = []             # 이번 창에서 새로 쓴 .wav 경로
        self.last_result = None
        self._filling = False
        # 변환 후 자동 음성인식 (FR-50). 인식 작업은 한 번에 하나(PCM 읽기 → 서버 인식)이고 변환과 나란히 돈다
        self.txt_dir = None           # 코덱 변환 Text 폴더
        self.auto = False             # 이번 변환에 자동 음성인식을 쓰는지 (시작할 때 정한다)
        self.stt_got = None           # (stt 설정, 모델)
        self.stt_queue = deque()      # 인식을 기다리는 줄 번호
        self.stt_worker = None        # 지금 도는 인식 작업자(TaskWorker 또는 음성인식 작업자)
        self.stt_done = 0             # 인식 여부가 정해진 파일 수 (완료·실패·인식 안 함)
        self.stt_ratio = 0.0
        self.stt_res = {"ok": [], "failed": [], "stopped": []}
        self._conv_res = None         # 변환이 끝난 결과. 인식까지 끝나야 마무리한다
        self._step_conv = self._step_stt = ""
        self._follow = True           # 인식이 끝난 파일의 문장을 따라가며 보인다. 사용자가 줄을 고르면 끈다(시작할 때 다시 켬)
        self._moving = False          # 프로그램이 줄을 옮기는 중
        self._shown = None            # 인식 내용 칸에 보이는 (줄 번호, 음성인식 상태)
        self.setWindowTitle("음성 변환")
        self.setModal(True)
        self._build()

    # ================= 화면 구성 =================
    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)
        root.addWidget(QLabel("음성 변환", objectName="paneTitle"))
        hint = QLabel(f"mp3·m4a 원본을 음성인식용 {transcode.OUT_DESC} .wav로 바꿔 저장 위치에 같은 이름으로 저장합니다. "
                      "예: a_rx.mp3 → a_rx.wav", objectName="hint")
        hint.setWordWrap(True)
        root.addWidget(hint)
        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.btn_run = QPushButton("▶ 변환")
        self.btn_run.setProperty("kind", "primary")
        self.btn_run.setMinimumHeight(40)
        self.btn_run.setToolTip("체크한 파일을 모두 차례로 변환합니다")
        self.btn_run.clicked.connect(self.start)
        self.btn_stop = QPushButton("■ 중지")
        self.btn_stop.setProperty("kind", "danger")
        self.btn_stop.setMinimumHeight(40)
        self.btn_stop.setToolTip("변환 중인 파일을 멈춥니다. 쓰다 만 .wav는 남지 않습니다")
        self.btn_stop.clicked.connect(self.stop)
        bar.addWidget(self.btn_run)
        bar.addWidget(self.btn_stop)
        bar.addSpacing(12)
        bar.addWidget(QLabel("원본 음성 폴더"))
        self.lbl_folder = QLabel(objectName="paneSub")
        self.lbl_folder.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_folder.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bar.addWidget(self.lbl_folder, 1)
        root.addLayout(bar)
        self.lbl_out = QLabel(objectName="hint")  # 저장 위치: … (저장 폴더 설정의 '코덱 변환 Wav')
        self.lbl_out.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_out.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(self.lbl_out)
        opt = QHBoxLayout()
        opt.setSpacing(8)
        self.btn_all = QPushButton("전체 선택")
        self.btn_all.clicked.connect(self.check_all)
        self.btn_none = QPushButton("전체 해제")
        self.btn_none.clicked.connect(self.check_none)
        self.chk_over = QCheckBox("이미 있는 .wav 덮어쓰기")
        self.chk_over.setToolTip("켜면 '이미 있음' 파일도 다시 변환해 기존 .wav를 바꿉니다 (기본: 끔)")
        self.chk_over.toggled.connect(self._overwrite_toggled)
        opt.addWidget(self.btn_all)
        opt.addWidget(self.btn_none)
        opt.addSpacing(8)
        opt.addWidget(self.chk_over)
        opt.addStretch(1)
        self.lbl_sum = QLabel(objectName="hint")
        opt.addWidget(self.lbl_sum)
        root.addLayout(opt)
        sr = QHBoxLayout()
        sr.setSpacing(8)
        self.chk_stt = QCheckBox("변환 후 자동 음성인식")
        self.chk_stt.setChecked(config.convert_options(self.main.cfg)["auto_stt"])
        self.chk_stt.setToolTip("켜면 파일마다 변환이 끝나는 대로 음성인식 서버로 보내 문장을 Text로 저장합니다.\n"
                                "'이미 있음' 파일도 Text가 없으면 체크해 음성인식만 할 수 있습니다 (설정은 다음 실행에도 유지)")
        self.chk_stt.toggled.connect(self._auto_toggled)
        self.lbl_txt = QLabel(objectName="hint")  # Text 저장 위치: … (저장 폴더 설정의 '코덱 변환 Text')
        self.lbl_txt.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_txt.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        sr.addWidget(self.chk_stt)
        sr.addSpacing(8)
        sr.addWidget(self.lbl_txt, 1)
        root.addLayout(sr)
        t = self.table = QTableWidget(0, len(COLS))
        t.setHorizontalHeaderLabels(COLS)
        t.verticalHeader().hide()
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        h = t.horizontalHeader()
        h.setSectionResizeMode(COL_NAME, QHeaderView.ResizeMode.Stretch)
        h.setSectionResizeMode(COL_STATE, QHeaderView.ResizeMode.Stretch)
        h.setSectionResizeMode(COL_STT, QHeaderView.ResizeMode.Stretch)
        t.setColumnHidden(COL_STT, not self.chk_stt.isChecked())
        t.setColumnWidth(COL_KIND, 70)
        t.setColumnWidth(COL_SIZE, 100)
        t.itemChanged.connect(self._item_changed)
        t.currentCellChanged.connect(self._row_picked)
        t.cellClicked.connect(self._row_picked)  # 이미 보이던 줄을 눌러도 그 줄로 고정한다
        self.txt_pane = QWidget()     # 인식 내용 (FR-50): 자동 음성인식을 켰을 때만 보인다
        tv = QVBoxLayout(self.txt_pane)
        tv.setContentsMargins(0, 6, 0, 0)
        tv.setSpacing(4)
        self.lbl_text = QLabel()
        self.lbl_text.setStyleSheet("font-weight:700;")
        self.lbl_text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.text = QPlainTextEdit(readOnly=True)
        self.text.setAccessibleName("인식 내용 (읽기 전용)")
        self.text.setMinimumHeight(60)
        tv.addWidget(self.lbl_text)
        tv.addWidget(self.text, 1)
        self.txt_pane.setVisible(self.chk_stt.isChecked())
        sp = self.split = QSplitter(Qt.Orientation.Vertical)
        sp.setChildrenCollapsible(False)
        sp.addWidget(t)
        sp.addWidget(self.txt_pane)
        sp.setStretchFactor(0, 3)
        sp.setStretchFactor(1, 2)
        root.addWidget(sp, 1)
        self.prog = QProgressBar(textVisible=False)
        self.prog.setRange(0, 1000)
        root.addWidget(self.prog)
        foot = QHBoxLayout()
        self.lbl_step = QLabel()
        self.lbl_step.setStyleSheet("font-weight:700;")
        blinker().watch(self.lbl_step, lambda: self.worker is not None or self.stt_worker is not None)  # 변환·인식 중에는 단계 글자를 깜박인다 (2026-12-20 사용자 요청)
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

    # ================= 열기·목록 =================
    def open_for(self, folder):
        """메인 창이 부른다: 폴더의 mp3·m4a를 읽고 모달로 연다."""
        self.chk_over.blockSignals(True)
        self.chk_over.setChecked(False)  # 덮어쓰기는 열 때마다 끈 상태로 시작한다
        self.chk_over.blockSignals(False)
        self.written = []
        self.last_result = None
        self.set_folder(folder)
        self._resize()
        self.open()

    def _resize(self):
        scr = (self.main.screen() or QGuiApplication.primaryScreen()).availableGeometry()
        w, h = min(1040, scr.width() - 48), min(720, scr.height() - 48)
        self.setMinimumSize(min(820, w), min(520, h))
        self.resize(max(w, self.minimumWidth()), max(h, self.minimumHeight()))

    def _resolve_out_dir(self):
        """저장 위치와 기본값 여부: 저장 폴더 설정의 '코덱 변환 Wav', 비었으면 원본 음성 폴더\\codec-wav.
        원본 음성 폴더도 없으면 지금 고른 입력 폴더\\codec-wav."""
        f = self.main.folders
        try:
            return f.codec_wav_dir, not f.codec_wav.strip()
        except ValueError:
            return (Path(self.folder) / paths.DEFAULT_SUBDIRS["codec_wav"] if self.folder else None), True

    def set_folder(self, folder):
        self.folder = str(folder or "")
        self.lbl_folder.setText(self.folder or "(폴더 없음)")
        self.lbl_folder.setToolTip(self.folder)
        self.out_dir, default = self._resolve_out_dir()
        out = str(self.out_dir) if self.out_dir is not None else "-"
        self.lbl_out.setText(f"저장 위치: {out}" + (" (기본값)" if default and self.out_dir is not None else ""))
        self.lbl_out.setToolTip(f"{out}\n저장 폴더 설정(파일 › 저장 폴더 설정)의 '{paths.FOLDER_LABELS['codec_wav']}'에서 바꿉니다. "
                                "폴더가 없으면 변환할 때 만듭니다")
        try:
            self.txt_dir = self.main.folders.codec_txt_dir
        except ValueError:
            self.txt_dir = None
        txt = str(self.txt_dir) if self.txt_dir is not None else "-"
        self.lbl_txt.setText(f"Text 저장 위치: {txt}"
                             + (" (기본값)" if self.txt_dir is not None and not self.main.folders.codec_txt.strip() else ""))
        self.lbl_txt.setToolTip(f"{txt}\n저장 폴더 설정(파일 › 저장 폴더 설정)의 '{paths.FOLDER_LABELS['codec_txt']}'에서 바꿉니다. "
                                "폴더가 없으면 저장할 때 만듭니다")
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.rows = ([Row(t, self._text_exists(t)) for t in transcode.list_targets(self.folder, self.out_dir)]
                         if self.folder and self.out_dir is not None else [])
        finally:
            QGuiApplication.restoreOverrideCursor()
        self._fill()
        self.prog.setValue(0)
        self.lbl_step.setText("")
        if not self.folder or not Path(self.folder).is_dir():
            self.message("원본 음성 폴더가 없습니다. 파일 › 저장 폴더 설정에서 원본 음성 폴더를 지정하세요.", error=True)
        elif not self.rows:
            self.message("이 폴더에 mp3·m4a 파일이 없습니다.")
        else:
            n_exists = sum(1 for r in self.rows if r.exists)
            self.message(f"변환할 파일을 체크하고 [변환]을 누르세요."
                         + (f" 저장 위치에 같은 이름 .wav가 있는 {n_exists}개는 '이미 있음'으로 건너뜁니다." if n_exists else ""))
        self._update_controls()

    def _text_exists(self, target):
        return self.txt_dir is not None and paths.codec_txt_path(self.main.folders, target.dst.stem).is_file()

    def _checkable(self, r):
        """이미 있는 .wav는 덮어쓰기를 켰거나, 자동 음성인식을 켰는데 Text가 없을 때만(인식만 한다) 고를 수 있다."""
        return not r.clash and (not r.exists or self.chk_over.isChecked() or (self.chk_stt.isChecked() and not r.has_text))

    def _fill(self):
        self._filling = True
        self.table.setRowCount(len(self.rows))
        for i, r in enumerate(self.rows):
            name = QTableWidgetItem(r.t.src.name)
            name.setToolTip(f"원본: {r.t.src}\n저장: {r.t.dst}")
            self.table.setItem(i, COL_NAME, name)
            self.table.setItem(i, COL_KIND, QTableWidgetItem(r.t.kind))
            size = QTableWidgetItem(transcode.fmt_size(r.t.size))
            size.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table.setItem(i, COL_SIZE, size)
            self.table.setItem(i, COL_STATE, QTableWidgetItem())
            self.table.setItem(i, COL_STT, QTableWidgetItem())
            self._set_check(i, self._checkable(r) and not r.exists)
            self._row_text(i)
        self._filling = False
        self._follow = True
        self._move_to(-1)
        self._shown = None
        self._show_text()
        self._update_sum()

    # ---------- 인식 내용 (FR-50) ----------
    def _move_to(self, i):
        self._moving = True
        self.table.setCurrentCell(i, COL_NAME if i >= 0 else -1)
        self._moving = False

    def _row_picked(self, *_):
        """목록에서 줄을 고름: 사용자가 골랐으면 그 파일의 문장에 머문다(다음 인식이 끝나도 바꾸지 않음)."""
        if self._moving or self._filling:
            return
        self._follow = False
        self._show_text()

    def _show_text(self):
        """고른 줄의 저장된 Text를 보인다. 인식 전·중·실패면 그 상태를 알린다."""
        i = self.table.currentRow()
        if not 0 <= i < len(self.rows):
            self._shown = None
            self.lbl_text.setText("인식 내용")
            self.text.setPlainText("")
            self.text.setPlaceholderText("인식이 끝나면 문장이 여기에 보입니다. 목록에서 파일을 누르면 그 파일의 문장을 봅니다.")
            return
        r = self.rows[i]
        if self._shown == (i, r.stt):
            return
        self._shown = (i, r.stt)
        text = None
        if r.stt not in ("queued", "busy") and not r.clash and self.txt_dir is not None:
            try:
                text = paths.read_text(paths.codec_txt_path(self.main.folders, r.t.dst.stem))
            except OSError as e:
                self.lbl_text.setText(f"인식 내용 · {r.t.src.name}")
                self.text.setPlainText("")
                self.text.setPlaceholderText(f"Text를 읽을 수 없습니다: {e}")
                return
        head = f"인식 내용 · {r.t.src.name}"
        if text is not None and text.strip():
            head += f" · {len(text.strip()):,}자" + (" · 이전에 저장한 Text" if r.stt in ("fail", "stopped") else "")
        self.lbl_text.setText(head)
        self.text.setPlainText(text or "")
        self.text.setPlaceholderText("인식된 문장이 없습니다." if text is not None else
                                     {"queued": "음성인식 차례를 기다리는 중입니다.", "busy": "음성인식 중입니다…",
                                      "fail": f"음성인식 실패: {r.stt_msg}", "stopped": "음성인식을 중지했습니다."}
                                     .get(r.stt, "아직 음성인식한 Text가 없습니다."))

    def _set_check(self, i, on):
        it = self.table.item(i, COL_NAME)
        r = self.rows[i]
        flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if self._checkable(r):
            flags |= Qt.ItemFlag.ItemIsUserCheckable
        it.setFlags(flags)
        it.setCheckState(Qt.CheckState.Checked if on and self._checkable(r) else Qt.CheckState.Unchecked)

    def _row_text(self, i):
        r = self.rows[i]
        it = self.table.item(i, COL_STATE)
        st = r.state
        if st == "clash":
            text, color = f"⚠ 이름 겹침 · {r.t.clash.name}와 같은 {r.t.dst.name}", C["warning-60"]
        elif st == "exists":
            text, color = "✔ 이미 있음", C["gray-60"]
        elif st == "queued":
            text, color = "… 대기", C["gray-70"]
        elif st == "busy":
            text, color = "● 변환 중" + (f" · {r.msg}" if r.msg else ""), C["primary-60"]
        elif st == "ok":
            text, color = f"✔ 변환 완료 · {r.msg}", C["success-60"]
        elif st == "skip":
            text, color = "✔ 이미 있음 · 건너뜀", C["gray-60"]
        elif st == "fail":
            text, color = f"✕ 실패: {r.msg}", C["danger-60"]
        elif st == "stopped":
            text, color = "■ 중지됨 · 저장하지 않음", C["warning-60"]
        else:
            text, color = "○ 변환 전", C["gray-90"]
        it.setText(text)
        it.setToolTip(text + (f"\n저장: {r.t.dst}" if st != "clash" else "\n앞 파일만 변환합니다. 이름을 바꾸면 따로 변환할 수 있습니다"))
        it.setForeground(QColor(color))
        text, color = {"": ("-", C["gray-60"]),
                       "exists": ("✔ Text 있음", C["gray-60"]),
                       "queued": ("… 인식 대기", C["gray-70"]),
                       "busy": ("● 인식 중" + (f" · {r.stt_msg}" if r.stt_msg else ""), C["primary-60"]),
                       "ok": (f"✔ 인식 완료 · {r.stt_msg}", C["success-60"]),
                       "keep": ("✔ Text 있음 · 인식 안 함", C["gray-60"]),
                       "fail": (f"✕ 인식 실패: {r.stt_msg}", C["danger-60"]),
                       "stopped": ("■ 인식 중지됨", C["warning-60"])}[r.stt]
        it = self.table.item(i, COL_STT)
        it.setText(text)
        it.setToolTip(text + (f"\n저장: {paths.codec_txt_path(self.main.folders, r.t.dst.stem)}" if self.txt_dir is not None and not r.clash else ""))
        it.setForeground(QColor(color))
        if i == self.table.currentRow() and not self._filling:
            self._show_text()

    def checked_rows(self):
        return [i for i in range(len(self.rows))
                if self.table.item(i, COL_NAME).checkState() == Qt.CheckState.Checked and self._checkable(self.rows[i])]

    def _update_sum(self):
        n = len(self.rows)
        sel = len(self.checked_rows())
        ex = sum(1 for r in self.rows if r.exists)
        cl = sum(1 for r in self.rows if r.clash)
        self.lbl_sum.setText(f"mp3·m4a {n:,}개 · 선택 {sel:,}개 · 이미 있음 {ex:,}개" + (f" · 이름 겹침 {cl:,}개" if cl else ""))

    def _item_changed(self, it):
        if not self._filling and it.column() == COL_NAME:
            self._update_sum()
            self._update_controls()

    def check_all(self):
        self._filling = True
        for i, r in enumerate(self.rows):
            self._set_check(i, True)
        self._filling = False
        self._update_sum()
        self._update_controls()

    def check_none(self):
        self._filling = True
        for i in range(len(self.rows)):
            self._set_check(i, False)
        self._filling = False
        self._update_sum()
        self._update_controls()

    def _overwrite_toggled(self, on):
        """덮어쓰기를 켜면 '이미 있음' 줄도 체크해 다시 변환하고, 끄면 그 줄의 체크를 푼다."""
        # 확인을 거쳐 .wav를 바꾸는 줄은 자동 음성인식을 켰으면 Text도 새로 만든다 (FR-50)
        self._filling = True
        for i, r in enumerate(self.rows):
            if r.exists and not r.clash:
                self._set_check(i, on)
        self._filling = False
        self._update_sum()
        self._update_controls()

    def _auto_toggled(self, on):
        """자동 음성인식 켜기·끄기: 설정에 저장하고, 고를 수 없게 된 줄의 체크만 푼다 (FR-50)."""
        self.main.cfg["convert"] = {"auto_stt": bool(on)}
        self.main._save_cfg()
        self.table.setColumnHidden(COL_STT, not on)
        self.txt_pane.setVisible(on)
        self._filling = True
        for i in range(len(self.rows)):
            self._set_check(i, self.table.item(i, COL_NAME).checkState() == Qt.CheckState.Checked)
        self._filling = False
        self._update_sum()
        self._update_controls()

    # ================= 변환 =================
    @property
    def busy(self):
        """변환 또는 자동 음성인식이 진행 중."""
        return self.worker is not None or self._conv_res is not None

    def start(self):
        if self.busy:
            return
        rows = self.checked_rows()
        if not rows:
            self.message("변환할 파일을 체크하세요.", error=True)
            return
        auto, got = self.chk_stt.isChecked(), None
        if auto:
            got, err = self.main._stt_config()
            if not got:
                self.message(f"{err} 변환만 하려면 [변환 후 자동 음성인식]을 끄세요.", error=True)
                return
        over = self.chk_over.isChecked()
        replace = {i for i in rows if over and self.rows[i].exists}
        n_over = len(replace)
        if over and n_over and not ask_yes_no(
                self, "덮어쓰기 확인",
                f"이미 있는 .wav {n_over}개를 새로 변환한 파일로 바꿉니다. "
                + ("코덱 변환 Text도 새 음성인식 결과로 바꿉니다(고친 문장도 바뀜). 학습용 파일은 그대로 남습니다. " if auto
                   else "그 .wav로 만든 인식 결과·학습용 파일은 그대로 남습니다. ")
                + "계속할까요?", "덮어쓰기"):
            return
        self.auto, self.stt_got = auto, got
        if auto:
            for i in replace:
                self.rows[i].replace = True
        self._follow = True
        self.stt_queue.clear()
        self.stt_done, self.stt_ratio = 0, 0.0
        self.stt_res = {"ok": [], "failed": [], "stopped": []}
        self._step_conv = self._step_stt = ""
        for i in rows:
            self.rows[i].state, self.rows[i].msg = "queued", ""
            self._row_text(i)
        self.total = len(rows)
        self.finished_n = 0
        self.prog.setValue(0)
        w = self.worker = ConvertWorker([(i, self.rows[i].t.src, self.rows[i].t.dst) for i in rows], overwrite=over, decode=self.decode, parent=self)
        w.fileStarted.connect(self._on_file_started)
        w.progressed.connect(self._on_progress)
        w.fileDone.connect(self._on_file_done)
        w.allDone.connect(self._on_all_done)
        self.main._workers.add(w)  # 메인 창을 닫을 때 기다린다
        self.message(f"{self.total}개 변환을 시작합니다." + (" 변환이 끝난 파일부터 음성인식합니다." if auto else ""))
        self._update_controls()
        w.start()

    def stop(self):
        """변환과 자동 음성인식을 함께 멈춘다. 인식 작업자는 기다리지 않고 늦게 오는 결과를 버린다(저장하지 않음)."""
        if not self.busy or (self.worker is not None and self.worker.cancelled):
            return
        self.message("중지하는 중입니다…")
        if self.worker is not None:
            self.worker.cancel()
        w, self.stt_worker = self.stt_worker, None
        if w is not None:
            w.cancel()
        self.stt_queue.clear()
        for i, r in enumerate(self.rows):
            if r.stt in ("queued", "busy"):
                r.stt, r.stt_msg = "stopped", ""
                self.stt_res["stopped"].append(i)
                self._row_text(i)
        self._step_stt = ""
        self._update_controls()
        if self._conv_res is not None:  # 변환은 이미 끝났고 인식만 남아 있었다
            self._finish()

    def _show_step(self):
        self.lbl_step.setText(" | ".join(s for s in (self._step_conv, self._step_stt) if s))

    def _show_progress(self):
        """끝난 파일 수 / 전체. 자동 음성인식을 켰으면 파일마다 변환 1칸 + 인식 1칸."""
        if self.auto:
            self.prog.setValue(int((self.finished_n + self.stt_done + self.stt_ratio) * 500 / max(1, self.total)))
        else:
            self.prog.setValue(self.finished_n * 1000 // max(1, self.total))

    def _on_file_started(self, w, idx):
        if w is not self.worker:
            return
        r = self.rows[idx]
        r.state, r.msg = "busy", ""
        self._row_text(idx)
        self.table.scrollToItem(self.table.item(idx, COL_NAME))
        self._step_conv = f"{self.finished_n + 1} / {self.total} · {r.t.src.name}"
        self._show_step()

    def _on_progress(self, w, idx, seconds):
        if w is not self.worker or w.cancelled:
            return
        r = self.rows[idx]
        r.msg = f"음성 {transcode.clock(seconds)}까지 읽음"
        self._row_text(idx)
        self._step_conv = f"{self.finished_n + 1} / {self.total} · {r.t.src.name} · {r.msg}"
        self._show_step()

    def _on_file_done(self, w, idx, state, msg):
        if w is not self.worker:
            return
        r = self.rows[idx]
        r.msg = msg
        if state == "ok":
            r.state, r.exists = "ok", True
            self.written.append(r.t.dst)
        elif state == "exists":
            r.state, r.exists = "skip", True
        elif state == "stopped":
            r.state = "stopped"
        else:
            r.state = "fail"
        if self.auto:
            self._queue_stt(idx, state, w.cancelled)
        self._filling = True
        self._set_check(idx, False)  # 끝난 줄은 체크를 푼다 (다시 누르면 남은 것만 변환)
        self._filling = False
        self._row_text(idx)
        self.finished_n += 1
        self._show_progress()

    # ---------- 변환 후 자동 음성인식 (FR-50) ----------
    def _queue_stt(self, idx, state, stopping):
        """변환이 끝난 줄을 인식 대기열에 넣는다. 이미 있는 Text는 덮어쓰기를 확인한 줄만 새로 만든다."""
        r = self.rows[idx]
        if state not in ("ok", "exists"):
            r.replace = False  # .wav를 바꾸지 못했으므로 기존 Text도 그대로 둔다
            self.stt_done += 1
            return
        if stopping:
            r.stt = "stopped"
            self.stt_res["stopped"].append(idx)
            return
        if self._text_exists(r.t) and not r.replace:
            r.stt = "keep"
            self.stt_done += 1
            return
        r.stt, r.stt_msg = "queued", ""
        self.stt_queue.append(idx)
        self._next_stt()

    def _track_stt(self, w, idx):
        w.tag = idx
        self.stt_worker = w
        self.main._workers.add(w)  # 메인 창을 닫을 때 기다린다

    def _release_stt(self, w):
        """끝난 작업자를 정리하고, 지금 기다리던 작업자인지 돌려준다(중지한 뒤 늦게 온 결과는 False)."""
        mine = w is self.stt_worker
        self.main._workers.discard(w)
        w.wait(2000)
        w.deleteLater()
        if mine:
            self.stt_worker = None
        return mine

    def _next_stt(self):
        if self.stt_worker is not None or not self.stt_queue:
            return
        idx = self.stt_queue.popleft()
        r = self.rows[idx]
        r.stt, r.stt_msg = "busy", ""
        self.stt_ratio = 0.0
        self._row_text(idx)
        self._step_stt = f"음성인식 · {r.t.dst.name}"
        self._show_step()
        w = TaskWorker(partial(read_stt_pcm, r.t.dst), self.main)
        w.result.connect(self._on_stt_pcm)
        self._track_stt(w, idx)
        w.start()

    def _on_stt_pcm(self, w, res, err):
        idx = w.tag
        if not self._release_stt(w):
            return
        pcm, why = res if res is not None else (None, err)
        if pcm is None:
            self._stt_end(idx, why)
            return
        stt = config.masked(self.stt_got[0])
        stt["result"] = dict(stt.get("result") or {}, word_alignment=True)  # 단어 시간도 남긴다 (.stt.json)
        w = self.main.stt_factory(pcm, stt, self.stt_got[1], self.main)
        w.progressed.connect(self._on_stt_progress)
        w.result.connect(self._on_stt_result)
        self._track_stt(w, idx)
        w.start()

    def _on_stt_progress(self, w, ratio):
        if w is not self.stt_worker:
            return
        r = self.rows[w.tag]
        self.stt_ratio = min(1.0, max(0.0, float(ratio)))
        r.stt_msg = "결과 기다리는 중" if self.stt_ratio >= 1.0 else f"{int(self.stt_ratio * 100)}%"
        self._row_text(w.tag)
        self._step_stt = f"음성인식 · {r.t.dst.name} · {r.stt_msg}"
        self._show_step()
        self._show_progress()

    def _on_stt_result(self, w, res, err):
        idx = w.tag
        if not self._release_stt(w):
            return
        if not isinstance(res, dict):
            self._stt_end(idx, err or "결과 없음")
            return
        text, words = res.get("transcript", "") or "", res.get("words") or []
        try:
            paths.save_codec_result(self.main.folders, self.rows[idx].t.dst.stem, text, words)
        except OSError as e:
            self._stt_end(idx, f"파일 저장 실패: {e}")
            return
        self._stt_end(idx, "", f"{len(text.strip()):,}자" if text.strip() else "인식된 문장 없음")

    def _stt_end(self, idx, why, note=""):
        """한 파일의 인식이 끝났다(why가 있으면 실패). 실패해도 다음 파일을 계속한다."""
        r = self.rows[idx]
        r.stt, r.stt_msg = ("fail", why) if why else ("ok", note)
        if not why:
            r.replace = False
        self.stt_res["failed" if why else "ok"].append(idx)
        self.stt_done += 1
        self.stt_ratio = 0.0
        self._step_stt = ""
        self._row_text(idx)
        if self._follow and not why:  # 방금 인식한 문장을 보인다
            self._move_to(idx)
            self._show_text()
        self._show_step()
        self._show_progress()
        self._next_stt()
        if self._conv_res is not None and self.stt_worker is None:
            self._finish()

    def _on_all_done(self, w, res):
        if w is not self.worker:
            return
        self.main._workers.discard(w)
        w.wait(2000)
        w.deleteLater()
        self.worker = None
        self.last_result = res
        for idx in res.get("not_done") or []:  # 중지로 시작하지 못한 줄은 변환 전 상태로 되돌린다
            r = self.rows[idx]
            r.replace = False
            if r.state in ("queued", "busy"):
                r.state, r.msg = ("exists" if r.exists else "todo"), ""
                self._row_text(idx)
        self._conv_res = res
        self._step_conv = "변환 끝"
        if self.stt_worker is None and not self.stt_queue:
            self._finish()
        else:  # 인식이 남았다: 인식까지 끝나면 마무리한다
            self._show_step()
            self._update_controls()

    def _finish(self):
        """변환과 (켰으면) 자동 음성인식이 모두 끝났다: 요약·메인 목록 갱신."""
        res, self._conv_res = self._conv_res, None
        stt = self.stt_res
        stopped = res["stopped"] or bool(stt["stopped"])
        ok, ex, fail = len(res["ok"]), len(res["exists"]), len(res["failed"])
        head = "중지했습니다" if stopped else "변환을 마쳤습니다"
        text = f"{head} · 완료 {ok}개 · 이미 있음 {ex}개 · 실패 {fail}개"
        if res["stopped"]:
            text += f" · 남은 {len(res['not_done'])}개는 변환하지 않음"
        if self.auto:
            text += f" | 음성인식 완료 {len(stt['ok'])}개 · 실패 {len(stt['failed'])}개"
            if stt["stopped"]:
                text += f" · 중지 {len(stt['stopped'])}개"
        self.lbl_step.setText(text)
        notes = []
        changed = list(res["ok"])
        if self.auto and paths.same_dir(self.txt_dir, self.main.folders.full_dir):  # 메인 ②가 보는 결과 파일도 바뀌었다
            changed += [i for i in stt["ok"] if i not in changed]
        if changed:
            if self.main.sources_converted(self.out_dir, [self.rows[i].t.dst for i in changed]):
                notes.append("파일 목록을 새로 읽었습니다")
            elif res["ok"]:  # 저장 위치가 원본 음성 폴더가 아니면 메인 목록에는 나타나지 않는다
                notes.append(f"변환한 Wav는 {self.out_dir}에 저장했습니다. 작업하려면 원본 음성 폴더를 이 폴더로 바꾸세요")
        if stt["ok"]:
            notes.append(f"인식 Text는 {self.txt_dir}에 저장했습니다")
        if fail:
            notes.append(f"실패 {fail}개는 상태 칸에서 이유를 확인하세요")
        if stt["failed"]:
            notes.insert(0, f"음성인식 실패 {len(stt['failed'])}개는 다시 체크해 [변환]을 누르면 인식만 다시 합니다")
        self.message(" · ".join(notes), error=bool(fail or stt["failed"]))
        if not stopped:
            self.prog.setValue(1000)
        self._update_sum()
        self._update_controls()

    # ================= 상태 =================
    def _update_controls(self):
        busy = self.busy
        self.btn_run.setEnabled(not busy and bool(self.checked_rows()))
        self.btn_stop.setEnabled(busy and not (self.worker is not None and self.worker.cancelled))
        for b in (self.btn_all, self.btn_none, self.chk_over, self.chk_stt):
            b.setEnabled(not busy)  # 진행 중에도 목록은 볼 수 있다(체크를 바꿔도 이번 변환에는 영향 없음)

    def message(self, text, error=False):
        self.msg.setText(("✕ " if error else "") + text)
        self.msg.setStyleSheet(f"color:{C['danger-60']}; font-weight:700;" if error else "")
        self.msg.setToolTip(text)

    def reject(self):
        """[닫기]·[✕]·Esc: 변환 중이면 확인 후 중지하고 닫는다. 쓰다 만 .wav는 남지 않는다."""
        if self.busy:
            if not ask_yes_no(self, "변환 중입니다", ("음성 변환·음성인식" if self.auto else "음성 변환") + " 중입니다. 중지하고 창을 닫을까요? "
                              + ("처리" if self.auto else "변환") + " 중이던 파일은 저장하지 않고, "
                              "이미 끝난 파일은 그대로 둡니다.", "중지하고 닫기"):
                return
            self.stop()
            if self.worker is not None:
                self.worker.wait(5000)
        super().reject()
