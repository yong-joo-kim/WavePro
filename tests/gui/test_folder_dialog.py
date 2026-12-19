"""폴더 선택 창: 폴더와 함께 폴더 안 파일도 보인다."""
import os
import time

import pytest
from PySide6.QtCore import QDir, QRect
from PySide6.QtWidgets import QFileDialog, QListView, QTreeView

from wavepro.ui.dialogs import make_folder_dialog

# 폴더 창(Qt)은 목록을 채우기 전에 드라이브 정보를 읽는다. 연결이 끊긴 네트워크 드라이브가 있으면 Windows가
# 그 드라이브를 확인하는 동안(때에 따라 0.1초 ~ 60초 넘게) 목록이 늦게 찬다. 프로그램 결함이 아니라 PC 환경이므로
# 기다릴 시간은 환경 변수로 정하고, 넘기면 실패가 아니라 이유를 밝혀 건너뛴다 (P4 dm-11).
FS_WAIT_S = float(os.environ.get("WAVEPRO_FS_WAIT_S", "120"))


def _visible_names(dlg, qtbot):
    view = dlg.findChild(QTreeView, "treeView") or dlg.findChild(QListView, "listView")
    model = view.model()
    root = view.rootIndex()
    t0 = time.monotonic()
    while model.rowCount(root) < 2 and time.monotonic() - t0 < FS_WAIT_S:
        qtbot.wait(50)
    if model.rowCount(root) < 2:
        pytest.skip(f"폴더 목록이 {FS_WAIT_S:.0f}초 안에 차지 않음: 드라이브(연결 끊긴 네트워크 드라이브 등) 응답 대기. "
                    "WAVEPRO_FS_WAIT_S로 대기 시간을 늘릴 수 있다")
    return {model.index(r, 0, root).data() for r in range(model.rowCount(root))}


def test_folder_dialog_shows_folders_and_files(tmp_path, qtbot):
    (tmp_path / "하위폴더").mkdir()
    (tmp_path / "녹취1.wav").write_bytes(b"RIFF")
    dlg = make_folder_dialog(None, "원본 음성 폴더 선택", str(tmp_path))
    qtbot.addWidget(dlg)
    dlg.show()

    # 파일도 보이게 하는 설정은 드라이브 응답과 관계없이 바로 확인한다
    assert dlg.fileMode() == QFileDialog.FileMode.Directory
    assert dlg.testOption(QFileDialog.Option.DontUseNativeDialog)
    assert not dlg.testOption(QFileDialog.Option.ShowDirsOnly)
    assert dlg.filter() & QDir.Filter.Files
    assert QDir(dlg.directory()).absolutePath() == QDir(str(tmp_path)).absolutePath()
    assert {"하위폴더", "녹취1.wav"} <= _visible_names(dlg, qtbot)
    dlg.grab().save(str(tmp_path / "folder_dialog.png"))


def test_folder_dialog_fits_small_screen(qtbot, monkeypatch):
    """저장 폴더 칸이 12개라도 창은 사용 가능한 화면 높이를 넘지 않고, 입력칸 묶음이 스크롤된다(화면설계서 5장).
    화면 높이를 500px로 흉내 내 내용이 반드시 넘치게 한다 (P4 dm-11)."""
    from wavepro.paths import Folders
    from wavepro.ui import dialogs

    class SmallScreen:
        @staticmethod
        def availableGeometry():
            return QRect(0, 0, 1366, 500)

    class FakeApp:
        @staticmethod
        def primaryScreen():
            return SmallScreen()
    monkeypatch.setattr(dialogs, "QGuiApplication", FakeApp)
    dlg = dialogs.FolderDialog(Folders(src="D:/녹취"), None)
    qtbot.addWidget(dlg)
    dlg.show()
    qtbot.waitExposed(dlg)
    assert dlg.height() <= 500 - 40
    assert set(dlg.edits) >= {"diar_wav", "diar_txt"}
    body = dlg.scroll.widget()
    assert body.sizeHint().height() > dlg.scroll.viewport().height()
    bar = dlg.scroll.verticalScrollBar()
    assert bar.maximum() > 0  # 입력칸 묶음이 실제로 스크롤된다
    bar.setValue(bar.maximum())
    last = dlg.edits["diar_txt"]
    assert dlg.scroll.viewport().rect().contains(last.mapTo(dlg.scroll.viewport(), last.rect().center()))  # 끝 칸까지 닿는다
