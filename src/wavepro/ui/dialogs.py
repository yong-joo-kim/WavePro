"""대화상자: 저장 폴더 설정(FR-01, FR-02, 코덱 변환 Wav FR-49, 코덱 변환 Text FR-50), 음성인식 설정(FR-20), 단축키 안내(FR-21)."""
import os
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QIntValidator
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFrame, QGridLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QPushButton, QScrollArea, QStyle, QTableWidget,
                               QTableWidgetItem, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from wavepro import config, paths
from wavepro.paths import DEFAULT_SUBDIRS, FOLDER_KEYS, Folders
from wavepro.ui.workers import HealthWorker

SRC_HINT = "필수 입력입니다. 아래 폴더를 비워 두면 이 폴더 아래에 만듭니다."


def drive_offline(path):
    """path가 연결이 끊긴 네트워크 드라이브(예: W:\\) 위에 있으면 True. 드라이브에 접속하지 않고 윈도우에 상태만 묻는다(0.002초).
    윈도우가 아니거나 상태를 알 수 없으면 False(평소처럼 읽는다)."""
    text = str(path)
    if os.name != "nt" or len(text) < 2 or text[1] != ":" or not text[0].isalpha():
        return False
    try:
        import ctypes
        from ctypes import wintypes

        class UseInfo1(ctypes.Structure):
            _fields_ = [("local", wintypes.LPWSTR), ("remote", wintypes.LPWSTR), ("password", wintypes.LPWSTR),
                        ("status", wintypes.DWORD), ("asg_type", wintypes.DWORD), ("refcount", wintypes.DWORD),
                        ("usecount", wintypes.DWORD)]
        kernel, net = ctypes.windll.kernel32, ctypes.windll.netapi32
        kernel.GetDriveTypeW.argtypes = [wintypes.LPCWSTR]
        if kernel.GetDriveTypeW(text[0] + ":\\") != 4:  # DRIVE_REMOTE
            return False
        net.NetUseGetInfo.argtypes = [wintypes.LPWSTR, wintypes.LPWSTR, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)]
        buf = ctypes.c_void_p()
        if net.NetUseGetInfo(None, text[0] + ":", 1, ctypes.byref(buf)) != 0:
            return False
        status = ctypes.cast(buf, ctypes.POINTER(UseInfo1)).contents.status
        net.NetApiBufferFree(buf)
        return status != 0  # 0 = 연결됨(USE_OK)
    except Exception:
        return False


class FolderPicker(QDialog):
    """폴더 선택 창. 폴더와 함께 폴더 안 파일도 보여 준다(파일은 고를 수 없다).

    Qt 기본 폴더 창은 목록을 다른 스레드에서 읽어 오는데, 윈도우에서(연결이 끊긴 네트워크 드라이브가 있을 때 등)
    그 결과가 오지 않아 목록이 빈 채로 열리는 일이 있었다(2026-12-19·20 사용자 보고). 그래서 목록을 이 창이
    바로 읽어 채운다: 창이 뜨면 목록은 이미 차 있다."""

    MAX_ROWS = 5000  # 파일이 아주 많은 폴더는 여기까지만 보여 준다(폴더는 모두 보여 준다)

    def __init__(self, parent, title, start):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(960, 560)
        self._dir = ""
        self.drives = QComboBox()
        self.drives.setAccessibleName("드라이브")
        self.drives.setMinimumWidth(90)
        for root in self._drive_roots():
            self.drives.addItem(root)
        self.drives.activated.connect(self._drive_chosen)
        self.path = QLineEdit()
        self.path.setAccessibleName("찾는 위치")
        self.path.returnPressed.connect(self._path_entered)
        self.up = QPushButton("↑ 위로")
        self.up.clicked.connect(self.go_up)
        top = QHBoxLayout()
        top.addWidget(QLabel("찾는 위치"))
        top.addWidget(self.drives)
        top.addWidget(self.path, 1)
        top.addWidget(self.up)
        self.tree = QTreeWidget()
        self.tree.setObjectName("folderList")
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setHeaderLabels(["이름", "크기", "형식", "수정한 날짜"])
        for col, width in enumerate((440, 100, 130, 190)):
            self.tree.header().resizeSection(col, width)
        self.tree.itemActivated.connect(self._activated)
        self.tree.itemSelectionChanged.connect(self._show_target)
        self.note = QLabel("")
        self.note.setObjectName("hint")
        self.target = QLineEdit()
        self.target.setReadOnly(True)
        self.target.setAccessibleName("선택할 폴더")
        bottom = QHBoxLayout()
        bottom.addWidget(QLabel("폴더"))
        bottom.addWidget(self.target, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.ok.setText("선택")
        self.ok.setProperty("kind", "primary")
        self.ok.setAutoDefault(False)  # 경로 칸·목록에서 Enter를 눌러도 창이 닫히지 않게
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("취소")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setAutoDefault(False)
        self.up.setAutoDefault(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        v = QVBoxLayout(self)
        v.setContentsMargins(16, 14, 16, 12)
        v.setSpacing(8)
        v.addLayout(top)
        v.addWidget(self.tree, 1)
        v.addWidget(self.note)
        v.addLayout(bottom)
        v.addWidget(buttons)
        self.set_directory(self._first_existing(start))
        self.tree.setFocus()

    @staticmethod
    def _drive_roots():
        return [r for r in FolderPicker._all_drive_roots() if not drive_offline(r)]

    @staticmethod
    def _all_drive_roots():
        """드라이브 글자 목록. 드라이브를 건드리지 않고 글자만 얻는다.

        Qt의 드라이브 조회(QStorageInfo.mountedVolumes, Qt 기본 폴더 창도 같은 길)는 연결이 끊긴 네트워크 드라이브가
        있으면 20초 넘게 멈춘다(2026-12-20 이 PC에서 21초, 창이 '응답 없음'이 됨). 윈도우 GetLogicalDrives는 바로 끝난다.
        네트워크 드라이브는 사용자가 직접 고를 때만 읽는다. 연결이 끊긴 네트워크 드라이브는 목록에서 뺀다
        (사용자 결정 2026-12-20, drive_offline)."""
        if os.name == "nt":
            import ctypes
            import string
            mask = ctypes.windll.kernel32.GetLogicalDrives()
            roots = [f"{c}:\\" for i, c in enumerate(string.ascii_uppercase) if mask >> i & 1]
            if roots:
                return roots
        return [str(Path.home().anchor)]

    @staticmethod
    def _first_existing(start):
        """시작 폴더가 없으면 있는 윗폴더, 그것도 없으면 사용자 폴더."""
        try:
            if start and drive_offline(start):  # 끊긴 네트워크 드라이브의 폴더는 확인하려고만 해도 멈춘다
                return str(Path.home())
            p = Path(start) if start else Path.home()
            for q in (p, *p.parents):
                if q.is_dir():
                    return str(q)
        except OSError:
            pass
        return str(Path.home())

    def directory(self):
        return self._dir

    def names(self):
        """지금 목록에 보이는 이름들(시험·확인용)."""
        return [self.tree.topLevelItem(i).text(0) for i in range(self.tree.topLevelItemCount())]

    def set_directory(self, folder):
        """폴더로 옮겨 목록을 바로 채운다. 읽지 못하면 옮기지 않고 까닭을 보여 준다."""
        folder = str(Path(folder))
        if drive_offline(folder):  # 읽으려 하면 윈도우가 20초 넘게 멈춘다
            self.note.setText(f"연결이 끊긴 네트워크 드라이브입니다: {folder}")
            self.path.setText(self._dir)
            return False
        try:
            with os.scandir(folder) as it:
                entries = list(it)
        except OSError as e:
            self.note.setText(f"폴더를 열 수 없습니다: {folder} ({e.strerror or type(e).__name__})")
            self.path.setText(self._dir)
            return False
        dirs, files = [], []
        for e in entries:
            try:
                (dirs if e.is_dir() else files).append(e)
            except OSError:
                continue
        dirs.sort(key=lambda e: e.name.lower())
        files.sort(key=lambda e: e.name.lower())
        shown = files[:max(0, self.MAX_ROWS - len(dirs))]
        style = self.style()
        dir_icon = style.standardIcon(QStyle.StandardPixmap.SP_DirIcon)
        file_icon = style.standardIcon(QStyle.StandardPixmap.SP_FileIcon)
        self.tree.setUpdatesEnabled(False)
        self.tree.clear()
        items = []
        for e in dirs:
            it = QTreeWidgetItem([e.name, "", "파일 폴더", self._mtime(e)])
            it.setIcon(0, dir_icon)
            it.setData(0, Qt.ItemDataRole.UserRole, e.path)
            items.append(it)
        for e in shown:
            ext = Path(e.name).suffix.lstrip(".")
            it = QTreeWidgetItem([e.name, self._size(e), f"{ext} 파일" if ext else "파일", self._mtime(e)])
            it.setIcon(0, file_icon)
            it.setTextAlignment(1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            items.append(it)
        self.tree.addTopLevelItems(items)
        self.tree.setUpdatesEnabled(True)
        self.tree.scrollToTop()
        self._dir = folder
        self.path.setText(folder)
        anchor = str(Path(Path(folder).anchor)) if Path(folder).anchor else ""
        i = self.drives.findText(anchor, Qt.MatchFlag.MatchFixedString)
        if i < 0 and anchor:
            self.drives.addItem(anchor)
            i = self.drives.count() - 1
        self.drives.setCurrentIndex(i)
        self.up.setEnabled(Path(folder).parent != Path(folder))
        text = f"폴더 {len(dirs)}개 · 파일 {len(files)}개"
        if len(shown) < len(files):
            text += f" (파일은 {len(shown)}개까지만 보여 줍니다)"
        self.note.setText(text)
        self._show_target()
        return True

    @staticmethod
    def _size(entry):
        try:
            n = entry.stat().st_size
        except OSError:
            return ""
        for unit in ("바이트", "KB", "MB", "GB"):
            if n < 1024 or unit == "GB":
                return f"{n:,.0f} {unit}" if unit == "바이트" else f"{n:,.1f} {unit}"
            n /= 1024

    @staticmethod
    def _mtime(entry):
        try:
            return datetime.fromtimestamp(entry.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        except (OSError, ValueError, OverflowError):
            return ""

    def selected_folder(self):
        """[선택]을 누르면 돌려줄 폴더: 목록에서 고른 폴더가 있으면 그 폴더, 없으면 지금 보고 있는 폴더."""
        for it in self.tree.selectedItems():
            p = it.data(0, Qt.ItemDataRole.UserRole)
            if p:
                return str(Path(p))
        return self._dir

    def _show_target(self):
        self.target.setText(self.selected_folder())

    def _activated(self, item, _col=0):
        p = item.data(0, Qt.ItemDataRole.UserRole)
        if p:  # 폴더를 두 번 누르면(또는 Enter) 그 안으로 들어간다. 파일은 아무 일도 하지 않는다
            self.set_directory(p)

    def go_up(self):
        parent = Path(self._dir).parent
        if parent != Path(self._dir):
            self.set_directory(str(parent))

    def _drive_chosen(self, index):
        if not self.set_directory(self.drives.itemText(index)):
            i = self.drives.findText(str(Path(Path(self._dir).anchor)), Qt.MatchFlag.MatchFixedString)
            self.drives.setCurrentIndex(i)

    def _path_entered(self):
        text = self.path.text().strip().strip('"')
        if len(text) == 2 and text[1] == ":":
            text += "\\"  # "C:" → "C:\"
        if text and not os.path.isabs(text):  # 상대 경로는 받지 않는다(실행 폴더 기준으로 엉뚱한 곳이 골라진다)
            self.note.setText(f"전체 경로를 입력하세요(예: D:\\녹취): {text}")
            self.path.setText(self._dir)
            return
        if text:
            self.set_directory(text)

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key.Key_Backspace and not self.path.hasFocus():
            self.go_up()
            return
        if ev.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            return  # Enter는 경로 칸·목록이 쓴다(창을 닫지 않는다)
        super().keyPressEvent(ev)


def make_folder_dialog(parent, title, start):
    """폴더 선택 창을 만든다(폴더 안 파일도 함께 보인다)."""
    return FolderPicker(parent, title, start)


def pick_folder(parent, title, start):
    """폴더를 고르게 하고 경로를 돌려준다. 취소하면 빈 문자열."""
    dlg = make_folder_dialog(parent, title, start)
    if dlg.exec() == QDialog.DialogCode.Accepted and dlg.selected_folder():
        return dlg.selected_folder()
    return ""


def _set_prop(w, name, value):
    w.setProperty(name, value)
    w.style().unpolish(w)
    w.style().polish(w)


class FolderDialog(QDialog):
    """저장 폴더 설정. 원본 음성 폴더는 필수, 나머지는 비우면 원본 아래 기본 폴더."""

    ROWS = [
        ("full", "원본 음성인식 Text", "원본 전체 음성인식 결과 <b>원본이름.stt.txt</b>, 단어 시간·구간 기록 <b>.stt.json</b>·<b>.split.json</b> (사용자·자동 분할 공용)"),
        ("wav", "사용자 분할 음성 Wav", "직접 선택해 자른 음성파일 <b>원본이름.part-1.wav</b>, part-2.wav …"),
        ("part_txt", "사용자 분할 음성인식 Text", "직접 선택해 자른 음성파일의 문장 <b>원본이름.stt-1.txt</b>, stt-2.txt …"),
        ("auto_wav", "자동 분할 음성 Wav", "자동분할생성으로 저장한 음성파일 <b>원본이름.part-1.wav</b>, part-2.wav …"),
        ("auto_txt", "자동 분할 음성인식 Text", "자동분할생성으로 저장한 문장 <b>원본이름.stt-1.txt</b>, stt-2.txt …"),
        ("merge_wav", "병합 음성 Wav", "대화 병합 음성 <b>원본이름.merge.wav</b> (원본이름 = _rx·_tx를 뺀 이름 · 모노: 고객+상담사, 스테레오: L=고객, R=상담사 · 기본 rx=고객, tx=상담사)"),
        ("merge_txt", "병합 음성인식 Text", "대화록 <b>원본이름.merge.stt.txt</b>, 단어·화자·병합 시각·보정값 <b>원본이름.merge.stt.json</b>"),
        ("codec_wav", "코덱 변환 Wav", "음성 변환(F8)으로 mp3·m4a를 바꾼 음성파일 <b>원본이름.wav</b> (PCM 16 bit, 8000 Hz, mono)"),
        ("codec_txt", "코덱 변환 Text", "음성 변환(F8)의 자동 음성인식 결과 <b>원본이름.stt.txt</b>, 단어 시간 <b>원본이름.stt.json</b>"),
        ("diar_wav", "화자분리 음성 Wav", "화자 분리(F9)한 화자별 음성 <b>원본이름.spk-A.wav</b>, spk-B.wav … (원본과 같은 길이, 다른 화자 구간은 무음)"),
        ("diar_txt", "화자분리 음성인식 Text", "화자 분리 대화록 <b>원본이름.diar.stt.txt</b>, 단어·화자 <b>.diar.stt.json</b>, 화자 구간 <b>.diar.json</b>"),
    ]

    def __init__(self, folders, parent=None):
        super().__init__(parent)
        self.setWindowTitle("저장 폴더 설정")
        self.setMinimumWidth(920)
        g = QGridLayout()
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(4)
        g.setColumnMinimumWidth(0, 170)
        lab = QLabel('원본 음성 폴더 <span style="color:#bd2c0f">*</span>')
        self.src = QLineEdit(folders.src)
        self.src.setAccessibleName("원본 음성 폴더 (필수)")
        self.src_hint = QLabel(SRC_HINT)
        self.src_hint.setObjectName("hint")
        g.addWidget(lab, 0, 0)
        g.addWidget(self.src, 0, 1)
        g.addWidget(self._browse(self.src), 0, 2)
        g.addWidget(self.src_hint, 1, 1, 1, 2)
        self.edits = {}
        self.hints = {}
        row = 2
        for key, label, hint in self.ROWS:
            e = QLineEdit(getattr(folders, key))
            self.edits[key] = e
            h = QLabel(hint)
            h.setObjectName("hint")
            self.hints[key] = (h, hint)
            g.addWidget(QLabel(label), row, 0)
            g.addWidget(e, row, 1)
            g.addWidget(self._browse(e), row, 2)
            g.addWidget(h, row + 1, 1, 1, 2)
            row += 2
        self.src.textChanged.connect(self._refresh)
        for e in self.edits.values():  # 고치면 폴더 겹침 표시를 지운다
            e.textChanged.connect(self._refresh)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("확인")
        buttons.button(QDialogButtonBox.StandardButton.Ok).setProperty("kind", "primary")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("취소")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        title = QLabel("저장 폴더 설정")
        title.setStyleSheet("font-size:19px; font-weight:700;")
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 20, 24, 16)
        v.setSpacing(12)
        v.addWidget(title)
        # 칸이 12개라 1366×768에서는 화면보다 높다: 입력칸 묶음만 세로 스크롤, [확인]·[취소]는 아래에 고정
        body = QWidget()
        body.setLayout(g)
        g.setContentsMargins(0, 0, 8, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidget(body)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        body.setObjectName("folderBody")
        body.setStyleSheet("#folderBody { background: transparent; }")
        self.scroll.viewport().setStyleSheet("background: transparent;")
        v.addWidget(self.scroll, 1)
        v.addWidget(buttons)
        self._refresh()
        self._fit_height(body)

    def _fit_height(self, body):
        """내용이 다 보이는 높이로 열되, 사용 가능한 화면 높이(제목줄 몫 40px 제외)를 넘지 않게 한다(넘치면 스크롤)."""
        scr = (self.parent().screen() if self.parent() is not None else None) or QGuiApplication.primaryScreen()
        avail = scr.availableGeometry().height() - 40 if scr is not None else 10 ** 6
        full = body.sizeHint().height()
        rest = self.sizeHint().height() - self.scroll.sizeHint().height()  # 제목·단추·여백
        self.scroll.setMinimumHeight(max(160, min(full, avail - rest)))
        # 스크롤 영역은 내용 너비를 알리지 않으므로 직접 맞춘다(안내 글이 잘리지 않게, 화면 너비 안에서)
        aw = scr.availableGeometry().width() - 80 if scr is not None else 10 ** 6
        self.scroll.setMinimumWidth(min(body.sizeHint().width() + self.scroll.verticalScrollBar().sizeHint().width(), aw))
        self.resize(self.sizeHint().width(), min(full + rest, avail))

    def _browse(self, edit):
        b = QPushButton("찾아보기…")
        b.clicked.connect(lambda: self._pick(edit))
        return b

    def _pick(self, edit):
        start = edit.text() or self.src.text() or str(Path.home())
        d = pick_folder(self, "폴더 선택", start)
        if d:
            edit.setText(d)

    def _refresh(self):
        s = self.src.text().strip().rstrip("\\/") or "원본 음성 폴더"
        for key, e in self.edits.items():
            e.setPlaceholderText(f"비우면: {s}\\{DEFAULT_SUBDIRS[key]}")
        self._show_error(None)

    def _show_error(self, msg, on_src=True):
        _set_prop(self.src, "error", bool(msg) and on_src)
        _set_prop(self.src_hint, "error", bool(msg))
        self.src_hint.setText(msg or SRC_HINT)
        for e in self.edits.values():
            if e.property("error"):
                _set_prop(e, "error", False)
        for h, text in self.hints.values():
            if h.property("error"):
                _set_prop(h, "error", False)
                h.setText(text)

    def folders(self):
        return Folders(src=self.src.text().strip().rstrip("\\/"), **{k: self.edits[k].text().strip() for k in FOLDER_KEYS})

    def accept(self):
        src = self.src.text().strip()
        if not src:
            self._show_error("원본 음성 폴더를 입력하세요. (필수)")
            self.src.setFocus()
            return
        if not Path(src).is_dir():
            self._show_error("원본 음성 폴더가 없습니다. 경로를 확인하세요.")
            self.src.setFocus()
            return
        f = self.folders()
        clash = paths.folder_conflict(f)
        if clash:
            self._show_error(paths.folder_conflict_message(f), on_src=False)
            for k in clash:
                _set_prop(self.edits[k], "error", True)
            self.edits[clash[1]].setFocus()
            return
        merged = paths.merge_folder_conflicts(f)
        if merged:  # 병합 폴더 ↔ 사용자·자동 분할 폴더 겹침 (FR-02)
            self._show_error(None)
            for m, o in merged:
                _set_prop(self.edits[m], "error", True)
                _set_prop(self.edits[o], "error", True)
            h = self.hints["merge_txt"][0]
            h.setText(paths.MERGE_CONFLICT_MESSAGE)
            _set_prop(h, "error", True)
            self.edits[merged[0][0]].setFocus()
            return
        super().accept()


class SettingsDialog(QDialog):
    """음성인식 서버 설정 (FR-20): 서버 주소, 포트, 접속 방식(ws/wss), API 키(변경할 때만 입력), 모델, [연결 확인].
    값은 WavePro 설정(config.local.json)에만 저장한다."""

    MODELS = ["model_v2", "model_v1", "model_v3"]

    def __init__(self, cfg, parent=None):
        super().__init__(parent)
        self.setWindowTitle("음성인식 서버 설정")
        self.setMinimumWidth(640)
        self.cfg = cfg
        self._worker = None
        srv = config.server_of(cfg)
        self._cur_key = (cfg.get("stt") or {}).get("api_key", "")
        self.host = QLineEdit(srv.get("host", ""))
        self.host.setPlaceholderText("음성인식 서버 주소 (예: 10.0.0.10)")
        # QSpinBox는 PySide6 6.12에서 화살표를 없애고 스타일을 입히면 숫자가 가려지므로 숫자 입력칸을 쓴다
        self.port = QLineEdit(str(int(srv.get("port") or 8081)))
        self.port.setValidator(QIntValidator(1, 65535, self))
        self.scheme = QComboBox()
        self.scheme.addItems(["ws", "wss"])
        self.scheme.setCurrentText(srv.get("scheme") or "ws")
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.key.setPlaceholderText("변경할 때만 입력" if self._cur_key else "API 키를 입력하세요 (필수)")
        self.keyinfo = QLabel(f"({config.mask(self._cur_key)} 저장됨)" if self._cur_key else "(미설정)")
        self.keyinfo.setObjectName("hint")
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.addItems(list(dict.fromkeys(([cfg["model"]] if cfg.get("model") else []) + self.MODELS)))
        self.check = QPushButton("연결 확인")
        self.check.clicked.connect(self._health)
        self.status = QLabel("")
        g = QGridLayout()
        g.setHorizontalSpacing(12)
        g.setVerticalSpacing(8)
        g.addWidget(QLabel("서버 주소"), 0, 0)
        g.addWidget(self.host, 0, 1)
        g.addWidget(QLabel("포트"), 1, 0)
        g.addWidget(self.port, 1, 1)
        g.addWidget(QLabel("접속 방식"), 2, 0)
        g.addWidget(self.scheme, 2, 1)
        kl = QHBoxLayout()
        kl.addWidget(QLabel("API 키"))
        kl.addWidget(self.keyinfo)
        kl.addStretch(1)
        g.addLayout(kl, 3, 0)
        g.addWidget(self.key, 3, 1)
        g.addWidget(QLabel("모델"), 4, 0)
        g.addWidget(self.model, 4, 1)
        g.setColumnStretch(1, 1)
        h = QHBoxLayout()
        h.addWidget(self.check)
        h.addWidget(self.status, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("저장")
        buttons.button(QDialogButtonBox.StandardButton.Ok).setProperty("kind", "primary")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("취소")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        title = QLabel("서버·모델")
        title.setStyleSheet("font-size:19px; font-weight:700;")
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 20, 24, 16)
        v.setSpacing(12)
        v.addWidget(title)
        v.addLayout(g)
        v.addLayout(h)
        v.addWidget(buttons)

    def server(self):
        return {"scheme": self.scheme.currentText(), "host": self.host.text().strip(), "port": int(self.port.text() or 8081)}

    def _health(self):
        if not self.host.text().strip():
            self.status.setText("✕ 서버 주소를 입력하세요")
            return
        self.check.setEnabled(False)
        self.status.setText("확인 중…")
        self._worker = HealthWorker(self.server(), self)
        self._worker.done.connect(self._health_done)
        self._worker.start()

    def _health_done(self, ok, msg):
        self.check.setEnabled(True)
        self.status.setText(("✓ 연결됨 " if ok else "✕ 연결 실패 ") + msg)

    def accept(self):
        if not self.host.text().strip():
            self.status.setText("✕ 서버 주소를 입력하세요")
            self.host.setFocus()
            return
        if self._worker is not None:
            self._worker.wait(6000)
        super().accept()

    def values(self):
        """저장할 값. API 키는 새로 입력했을 때만 바꾸고, 아니면 저장된 키를 유지한다."""
        key = self.key.text().strip() or self._cur_key
        pacing = (self.cfg.get("stt") or {}).get("realtime_pacing", False)  # 도구 모음에서 고른 값을 유지한다
        return {"stt": {"server": self.server(), "api_key": key, "realtime_pacing": pacing}, "model": self.model.currentText().strip()}


SHORTCUTS = [
    ("Space", "원본 재생 / 일시정지"), ("Shift+Space", "선택 구간 재생"), ("Ctrl+Space", "학습용 파일 재생"),
    ("[  /  ]", "재생 위치를 시작 / 끝 마크로"), ("← →  (Shift)", "재생 위치 0.1초 이동 (1초)"), ("Esc", "마크 해제"),
    ("Ctrl+A", "전체 선택"), ("Ctrl+Enter", "학습용 파일 생성하기"), ("F5 / Shift+F5", "원본 음성인식 / 선택 구간만 인식"), ("Ctrl+F5", "학습용 파일 다시 인식"),
    ("Ctrl+S", "편집 중인 텍스트 저장"), ("PgUp / PgDn", "이전 / 다음 파일"), ("Shift+↑ / ↓", "확대 / 축소"),
    ("Shift+S / Shift+A", "구간 맞춤 / 전체 보기"), ("Ctrl+↑ / ↓", "세로 확대 / 축소"), ("Del", "선택한 학습용 파일 쌍 삭제"),
    ("F6", "자동분할생성 창 열기"), ("Ctrl+Shift+↑ / ↓", "자동 분할 구간을 앞 / 뒤 구간과 합치기"), ("F7", "대화 병합 창 열기"),
    ("F8", "음성 변환 창 열기 (mp3·m4a → .wav)"), ("F9", "화자 분리 창 열기"), ("Ctrl+L", "파일 목록"), ("Ctrl+O", "저장 폴더 설정"), ("F1", "단축키 안내"),
]

# 대화 병합 창 안의 단축키 (화면설계서 8.7, FR-21)
MERGE_SHORTCUTS = [
    ("F5", "대화병합 실행 (처리 중에는 인식 중지)"), ("Ctrl+F5", "다시 인식"), ("Ctrl+Shift+F5", "전체 쌍 일괄 처리"),
    ("Ctrl+S", "대화록 저장"), ("Space", "재생 / 일시정지"), ("Ctrl+1 / 2 / 3", "재생 대상: 양쪽 / 고객만 / 상담사만"),
    ("← →  (Shift)", "재생 위치 0.1초 이동 (1초)"), ("Shift+↑ / ↓", "두 파형 함께 확대 / 축소"), ("Shift+A", "전체 보기"),
    ("Shift+S", "고른 발화 맞춤"), ("Ctrl+↑ / ↓", "두 파형 세로 확대 / 축소"), ("PgUp / PgDn", "이전 / 다음 쌍"),
    ("Ctrl+Tab / Ctrl+Shift+Tab", "결과 탭 다음 / 이전"), ("Esc", "창 닫기"), ("F1", "단축키 안내"),
]

# 화자 분리 창 안의 단축키 (화면설계서 10.6, FR-21)
DIAR_SHORTCUTS = [("F5", "분리 (체크한 파일)"), ("Space", "재생 / 일시정지"), ("Esc", "창 닫기 (처리 중이면 확인)")]


class HelpDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("단축키 안내")
        self.resize(560, 720)
        rows = SHORTCUTS + [("", "")] + [("[대화 병합] " + k, d) for k, d in MERGE_SHORTCUTS] \
            + [("", "")] + [("[화자 분리] " + k, d) for k, d in DIAR_SHORTCUTS]
        t = QTableWidget(len(rows), 2)
        t.setHorizontalHeaderLabels(["키", "동작"])
        t.verticalHeader().hide()
        t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        t.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        t.setColumnWidth(0, 250)
        for i, (k, d) in enumerate(rows):
            t.setItem(i, 0, QTableWidgetItem(k))
            t.setItem(i, 1, QTableWidgetItem(d))
        close = QPushButton("닫기")
        close.clicked.connect(self.accept)
        v = QVBoxLayout(self)
        v.addWidget(t)
        v.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)
