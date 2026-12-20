"""폴더 선택 창: 폴더와 함께 폴더 안 파일도 보인다. 목록은 창이 직접 읽어 채우므로 기다리지 않아도 차 있다."""
from pathlib import Path

from PySide6.QtCore import QRect, Qt
from PySide6.QtWidgets import QDialog

from wavepro.ui import dialogs
from wavepro.ui.dialogs import make_folder_dialog, pick_folder


def _tree(tmp_path):
    (tmp_path / "하위폴더").mkdir()
    (tmp_path / "하위폴더" / "안쪽.wav").write_bytes(b"RIFF")
    (tmp_path / "녹취1.wav").write_bytes(b"RIFF" * 300)
    (tmp_path / "가나다.mp3").write_bytes(b"x")


def test_folder_dialog_shows_folders_and_files_at_once(tmp_path, qtbot):
    """2026-12-20 사용자 보고: 폴더 창 목록이 비어 나와 폴더를 고를 수 없었다. 창을 만들자마자 목록이 차 있어야 한다."""
    _tree(tmp_path)
    dlg = make_folder_dialog(None, "원본 음성 폴더 선택", str(tmp_path))
    qtbot.addWidget(dlg)
    assert dlg.names() == ["하위폴더", "가나다.mp3", "녹취1.wav"]  # 이벤트를 돌리기 전에도 차 있다(폴더 먼저)
    assert Path(dlg.directory()) == tmp_path
    assert Path(dlg.selected_folder()) == tmp_path  # 아무것도 고르지 않으면 지금 폴더
    dlg.show()
    qtbot.waitExposed(dlg)
    assert "폴더 1개 · 파일 2개" in dlg.note.text()
    dlg.grab().save(str(tmp_path / "folder_dialog.png"))


def test_folder_dialog_opens_many_times_never_empty(tmp_path, qtbot):
    """예전 창은 열 때마다 약 30%로 비어 나왔다. 여러 번 열어도 늘 차 있다."""
    _tree(tmp_path)
    for _ in range(30):
        dlg = make_folder_dialog(None, "폴더 선택", str(tmp_path))
        qtbot.addWidget(dlg)
        assert len(dlg.names()) == 3


def test_folder_dialog_navigation_and_selection(tmp_path, qtbot):
    _tree(tmp_path)
    dlg = make_folder_dialog(None, "폴더 선택", str(tmp_path))
    qtbot.addWidget(dlg)
    sub = dlg.tree.topLevelItem(0)
    dlg.tree.setCurrentItem(sub)  # 폴더를 한 번 누르면 그 폴더가 선택 대상
    assert Path(dlg.selected_folder()) == tmp_path / "하위폴더"
    assert Path(dlg.target.text()) == tmp_path / "하위폴더"
    dlg.tree.setCurrentItem(dlg.tree.topLevelItem(2))  # 파일은 고를 수 없다 → 지금 폴더
    assert Path(dlg.selected_folder()) == tmp_path
    dlg._activated(sub)  # 두 번 누르면 들어간다
    assert Path(dlg.directory()) == tmp_path / "하위폴더" and dlg.names() == ["안쪽.wav"]
    dlg.go_up()
    assert Path(dlg.directory()) == tmp_path
    dlg.path.setText(str(tmp_path / "하위폴더"))  # 경로를 직접 적고 Enter
    qtbot.keyClick(dlg.path, Qt.Key.Key_Return)
    assert Path(dlg.directory()) == tmp_path / "하위폴더"
    assert dlg.isHidden() or dlg.result() == 0  # Enter로 창이 닫히지 않는다


def test_folder_dialog_bad_folder_keeps_current(tmp_path, qtbot):
    _tree(tmp_path)
    dlg = make_folder_dialog(None, "폴더 선택", str(tmp_path / "없는폴더" / "더없는"))  # 없는 시작 폴더 → 있는 윗폴더
    qtbot.addWidget(dlg)
    assert Path(dlg.directory()) == tmp_path
    assert not dlg.set_directory(str(tmp_path / "없는폴더"))
    assert Path(dlg.directory()) == tmp_path and len(dlg.names()) == 3
    assert "열 수 없습니다" in dlg.note.text()
    assert Path(dlg.path.text()) == tmp_path


def test_folder_dialog_limits_rows_in_huge_folder(tmp_path, qtbot, monkeypatch):
    monkeypatch.setattr(dialogs.FolderPicker, "MAX_ROWS", 5)
    (tmp_path / "폴더").mkdir()
    for i in range(20):
        (tmp_path / f"f{i:02d}.wav").write_bytes(b"")
    dlg = make_folder_dialog(None, "폴더 선택", str(tmp_path))
    qtbot.addWidget(dlg)
    assert len(dlg.names()) == 5 and dlg.names()[0] == "폴더"
    assert "파일 20개" in dlg.note.text() and "4개까지만" in dlg.note.text()


def test_pick_folder_returns_selection_or_empty(tmp_path, monkeypatch):
    _tree(tmp_path)
    monkeypatch.setattr(dialogs.FolderPicker, "exec", lambda self: QDialog.DialogCode.Accepted)
    assert Path(pick_folder(None, "폴더 선택", str(tmp_path))) == tmp_path
    monkeypatch.setattr(dialogs.FolderPicker, "exec", lambda self: QDialog.DialogCode.Rejected)
    assert pick_folder(None, "폴더 선택", str(tmp_path)) == ""


def test_folder_dialog_fits_small_screen(qtbot, monkeypatch):
    """저장 폴더 칸이 12개라도 창은 사용 가능한 화면 높이를 넘지 않고, 입력칸 묶음이 스크롤된다(화면설계서 5장).
    화면 높이를 500px로 흉내 내 내용이 반드시 넘치게 한다 (P4 dm-11)."""
    from wavepro.paths import Folders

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


def test_folder_dialog_refuses_relative_path(tmp_path, qtbot):
    """P4 qm-3: 경로 칸에 상대 경로를 넣으면 옮기지 않고 전체 경로를 요구한다. 'C:'는 드라이브 맨 위로 본다."""
    (tmp_path / "sub").mkdir()
    dlg = make_folder_dialog(None, "폴더 선택", str(tmp_path))
    qtbot.addWidget(dlg)
    for text in (".", "..", "sub"):
        dlg.path.setText(text)
        dlg._path_entered()
        assert dlg.directory() == str(tmp_path) and "전체 경로" in dlg.note.text()
        assert dlg.path.text() == str(tmp_path)
    drive = Path(str(tmp_path)).anchor
    dlg.path.setText(drive.rstrip("\\/"))
    dlg._path_entered()
    assert dlg.directory() == str(Path(drive))


def test_offline_network_drive_is_hidden_and_never_read(tmp_path, qtbot, monkeypatch):
    """사용자 결정(2026-12-20): 연결이 끊긴 네트워크 드라이브는 드라이브 목록에서 빼고, 경로로 넣어도 읽지 않는다."""
    monkeypatch.setattr(dialogs.FolderPicker, "_all_drive_roots", staticmethod(lambda: [Path(str(tmp_path)).anchor, "W:\\"]))
    monkeypatch.setattr(dialogs, "drive_offline", lambda p: str(p).upper().startswith("W:"))
    dlg = make_folder_dialog(None, "폴더 선택", "W:\\녹취")   # 끊긴 드라이브의 시작 폴더 → 사용자 폴더
    qtbot.addWidget(dlg)
    assert dlg.directory() == str(Path.home())
    assert "W:\\" not in [dlg.drives.itemText(i) for i in range(dlg.drives.count())]
    assert not dlg.set_directory("W:\\녹취") and "연결이 끊긴" in dlg.note.text()
    assert dlg.directory() == str(Path.home())


def test_drive_offline_is_false_for_local_paths(tmp_path):
    assert dialogs.drive_offline(str(tmp_path)) is False
    assert dialogs.drive_offline("") is False and dialogs.drive_offline("상대경로") is False
