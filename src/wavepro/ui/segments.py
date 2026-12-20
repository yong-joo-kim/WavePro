"""자동 분할 구간 목록: 쌍마다 저장 선택, 재생, 문장 수정."""
from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QTextCursor
from PySide6.QtWidgets import (QAbstractItemDelegate, QAbstractItemView, QFrame, QHeaderView, QPlainTextEdit, QStyle,
                               QStyledItemDelegate, QStyleOptionViewItem, QTableWidget, QTableWidgetItem)

from wavepro.audio import segment
from wavepro.ui.theme import C

COL_SAVE, COL_NO, COL_PLAY, COL_SPAN, COL_LEN, COL_STATE, COL_TEXT = range(7)
HEADERS = ["저장", "번호", "재생", "구간", "길이", "상태", "문장 (눌러서 수정)"]
WIDTHS = {COL_SAVE: 56, COL_NO: 56, COL_PLAY: 56, COL_SPAN: 170, COL_LEN: 72, COL_STATE: 190}
# 길이 경고: 자동 분할 목표(4~15초)를 벗어난 구간. "김"처럼 줄이면 뜻을 알기 어려워 기준을 그대로 적는다 (2026-12-20 사용자 지적)
FLAG_NAMES = {"short": "⚠ 4초 미만", "long": "⚠ 15초 초과"}


def fmt_t(t):
    t = round(t, 1)
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def seg_state(s):
    """상태 글자: 저장 여부와 길이 경고를 기호와 함께 쓴다 (NFR-06)."""
    parts = [FLAG_NAMES[s.flag]] if s.flag else []
    if s.saved_text is not None:
        same = " ".join(s.text.split()) == s.saved_text and not s.wav_stale
        parts.append("✓ 저장됨" if same else "✎ 수정됨")
    return " · ".join(parts) or "저장 전"


class CheckDelegate(QStyledItemDelegate):
    """저장 체크: 흰 네모 바탕에 파란 체크. 윈도우 기본(파란 바탕에 흰 체크)보다 잘 보인다.
    이미지 파일 없이 그린다(폐쇄망 배포판에 SVG 모듈을 넣지 않음). 누르는 영역은 기본 동작 그대로다."""

    def paint(self, p, option, index):
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        style = opt.widget.style()
        box = QRectF(style.subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator, opt, opt.widget))
        checkable = bool(opt.features & QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator)
        checked = opt.checkState == Qt.CheckState.Checked
        opt.features &= ~QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, p, opt.widget)  # 행 선택 바탕
        if not checkable:
            return
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        side = min(box.width(), box.height(), 18.0)
        r = QRectF(0, 0, side, side)
        r.moveCenter(box.center())
        blue = QColor(C["primary-50"])
        p.setPen(QPen(blue if checked else QColor(C["gray-50"]), 1.5))
        p.setBrush(QColor(C["gray-0"]))
        p.drawRoundedRect(r.adjusted(0.75, 0.75, -0.75, -0.75), 3, 3)
        if checked:
            pen = QPen(blue, 2.4)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            x, y, s = r.left(), r.top(), r.width()
            p.drawPolyline([QPointF(x + s * 0.24, y + s * 0.52), QPointF(x + s * 0.43, y + s * 0.70), QPointF(x + s * 0.76, y + s * 0.30)])
        p.restore()


class WrapEdit(QPlainTextEdit):
    """문장 편집칸: 표에 보이던 대로 줄바꿈해 보여 준다. Enter로 확정, Esc로 취소(표의 위임자가 처리)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)  # 줄바꿈하므로 가로 스크롤은 필요 없다
        self.setTabChangesFocus(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.document().setDocumentMargin(2)
        # 아래 행 위로 펼쳐지므로 바탕을 채워 아래 글자가 비치지 않게 한다
        self.setStyleSheet(f"QPlainTextEdit {{ background: {C['gray-0']}; border: 2px solid {C['primary-50']}; }}")
        self._anchor = None   # 편집하는 칸의 자리 (표 안쪽 좌표)
        self._min_h = 0
        self.textChanged.connect(self._fit)

    def place(self, rect, min_h):
        """칸 자리에 놓되, 글 전체가 스크롤 없이 보이게 높이를 늘리고 표 아래로 넘치면 위로 올린다 (V32R-2·3)."""
        self._anchor = QRect(rect)
        self._min_h = min_h
        self._fit()

    def _needed_height(self, width):
        frame = self.frameWidth() * 2
        margin = int(self.document().documentMargin() * 2)
        text_w = max(10, width - frame - margin - 4)
        fm = self.fontMetrics()
        box = fm.boundingRect(QRect(0, 0, text_w, 1_000_000), Qt.TextFlag.TextWordWrap, self.toPlainText() or " ")
        return box.height() + frame + margin + fm.lineSpacing() // 2

    def _fit(self):
        if self._anchor is None:
            return
        r = QRect(self._anchor)
        h = max(r.height(), self._min_h, self._needed_height(r.width()))
        area = self.parentWidget()
        if area is not None:
            h = min(h, area.height())
            if r.top() + h > area.height():
                r.moveTop(max(0, area.height() - h))
        r.setHeight(h)
        self.setGeometry(r)

    def text(self):
        return self.toPlainText()

    def setText(self, text):
        self.setPlainText(text)


class TextDelegate(QStyledItemDelegate):
    """문장 칸 편집기(V32-2). 전사는 한 줄이므로 확정할 때 줄바꿈·연속 공백을 공백 하나로 바꾼다."""

    MIN_LINES = 3

    def createEditor(self, parent, option, index):
        return WrapEdit(parent)

    def setEditorData(self, editor, index):
        editor.setPlainText(index.data() or "")
        editor.moveCursor(QTextCursor.MoveOperation.End)

    def setModelData(self, editor, model, index):
        model.setData(index, " ".join(editor.toPlainText().split()))

    def updateEditorGeometry(self, editor, option, index):
        lines = editor.fontMetrics().lineSpacing() * self.MIN_LINES + 8  # 짧은 행에서도 몇 줄은 보이게 펼친다
        editor.place(option.rect, lines)

    def eventFilter(self, editor, event):
        if (isinstance(editor, WrapEdit) and event.type() == QEvent.Type.KeyPress
                and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)):
            self.commitData.emit(editor)
            self.closeEditor.emit(editor, QAbstractItemDelegate.EndEditHint.NoHint)
            return True
        return super().eventFilter(editor, event)


class SegmentTable(QTableWidget):
    picked = Signal(int)        # 사용자가 행을 골랐다
    playClicked = Signal(int)
    edited = Signal()           # 저장 선택이나 문장이 바뀌었다

    def __init__(self, parent=None):
        super().__init__(0, len(HEADERS), parent)
        self.segs = []
        self.setHorizontalHeaderLabels(HEADERS)
        self.setItemDelegateForColumn(COL_SAVE, CheckDelegate(self))
        self.setItemDelegateForColumn(COL_TEXT, TextDelegate(self))
        self.verticalHeader().hide()
        self.setAlternatingRowColors(False)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.CurrentChanged | QAbstractItemView.EditTrigger.SelectedClicked
                             | QAbstractItemView.EditTrigger.EditKeyPressed)
        head = self.horizontalHeader()
        for col, w in WIDTHS.items():
            self.setColumnWidth(col, w)
        head.setSectionResizeMode(COL_TEXT, QHeaderView.ResizeMode.Stretch)
        # 긴 문장은 "…"로 줄이지 않고 아래 줄로 이어 보여 준다. 창을 넓히면 문장 칸이 넓어진 만큼 옆으로 더 보인다.
        # 행 높이는 칸마다 자동으로 다시 재지 않고(구간 수의 제곱만큼 느려짐, V32-1) 필요한 때만 직접 맞춘다:
        # 표를 다 채운 뒤, 문장 칸 폭이 바뀔 때, 한 행의 문장이 바뀔 때.
        self.setWordWrap(True)
        self.setTextElideMode(Qt.TextElideMode.ElideNone)
        self._fitted_width = -1
        self._fit_timer = QTimer(self)  # 창 크기를 끄는 동안 여러 번 재지 않고, 끝난 뒤 한 번 잰다
        self._fit_timer.setSingleShot(True)
        self._fit_timer.setInterval(0)
        self._fit_timer.timeout.connect(self._fit_rows_now)
        head.sectionResized.connect(self._fit_rows)
        self.itemChanged.connect(self._item_changed)
        self.currentCellChanged.connect(self._cell_changed)
        self.cellClicked.connect(self._cell_clicked)

    def _fit_rows(self, col, _old, _new):
        if col == COL_TEXT:  # 문장 칸 폭이 바뀌면 줄 수가 달라지므로 행 높이를 다시 맞춘다
            self._fit_timer.start()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit_timer.start()  # 남는 폭을 채우는 문장 칸은 표 크기를 따라 바뀐다

    def _fit_rows_now(self):
        w = self.columnWidth(COL_TEXT)
        if w != self._fitted_width:
            self._fitted_width = w
            self.resizeRowsToContents()

    def set_segs(self, segs):
        self.blockSignals(True)
        self.segs = segs
        self.setRowCount(len(segs))
        for row, s in enumerate(segs):
            self._fill_row(row, s)
        self.setCurrentCell(-1, -1)
        self.blockSignals(False)
        self.resizeRowsToContents()  # 다 채운 뒤 한 번만 높이를 맞춘다
        self._fitted_width = self.columnWidth(COL_TEXT)

    @staticmethod
    def _set_check(check, s):
        ro = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if segment.selection_ok(s.t0, s.t1):  # 30초를 넘는 구간은 저장할 수 없다 (FR-08)
            check.setFlags(ro | Qt.ItemFlag.ItemIsUserCheckable)
            check.setCheckState(Qt.CheckState.Checked if s.selected else Qt.CheckState.Unchecked)
            check.setToolTip("")
        else:
            check.setFlags(ro)
            check.setToolTip("30초를 넘어 저장할 수 없습니다")

    def _fill_row(self, row, s):
        ro = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        check = QTableWidgetItem()
        self._set_check(check, s)
        self.setItem(row, COL_SAVE, check)
        cells = {COL_NO: str(s.n), COL_PLAY: "▶", COL_SPAN: f"{fmt_t(s.t0)} ~ {fmt_t(s.t1)}",
                 COL_LEN: f"{s.duration:.1f}초", COL_STATE: seg_state(s)}
        for col, text in cells.items():
            it = QTableWidgetItem(text)
            it.setFlags(ro)
            if col in (COL_NO, COL_PLAY):
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.setItem(row, col, it)
        self.item(row, COL_PLAY).setToolTip("이 구간 재생 (Ctrl+Space)")
        self.item(row, COL_SPAN).setToolTip("파형에서 이 구간의 \"시작\"/\"끝\"을 끌어 고칩니다")
        text = QTableWidgetItem(s.text)
        text.setFlags(ro | Qt.ItemFlag.ItemIsEditable)
        self.setItem(row, COL_TEXT, text)

    def refresh_states(self):
        self.blockSignals(True)
        for row, s in enumerate(self.segs):
            self.item(row, COL_STATE).setText(seg_state(s))
            check = self.item(row, COL_SAVE)
            if check.flags() & Qt.ItemFlag.ItemIsUserCheckable:
                check.setCheckState(Qt.CheckState.Checked if s.selected else Qt.CheckState.Unchecked)
        self.blockSignals(False)

    def update_row(self, row):
        """시작·끝을 고친 행의 구간·길이·상태·문장을 다시 쓴다."""
        s = self.segs[row]
        self.blockSignals(True)
        self._set_check(self.item(row, COL_SAVE), s)
        self.item(row, COL_SPAN).setText(f"{fmt_t(s.t0)} ~ {fmt_t(s.t1)}")
        self.item(row, COL_LEN).setText(f"{s.duration:.1f}초")
        self.item(row, COL_STATE).setText(seg_state(s))
        self.item(row, COL_TEXT).setText(s.text)
        self.blockSignals(False)
        self.resizeRowToContents(row)

    def select_row(self, row):
        """코드에서 행을 고른다: 편집칸을 열지 않고 picked도 보내지 않는다."""
        self.commit()
        self.blockSignals(True)
        self.setCurrentCell(row, COL_NO)
        self.blockSignals(False)
        self.scrollToItem(self.item(row, COL_NO), QAbstractItemView.ScrollHint.PositionAtCenter)

    def set_playing(self, row):
        self.blockSignals(True)
        for i in range(self.rowCount()):
            self.item(i, COL_PLAY).setText("■" if i == row else "▶")
        self.blockSignals(False)

    def edit_row(self, row):
        self.setCurrentCell(row, COL_TEXT)

    def commit(self):
        """열려 있는 문장 편집칸의 내용을 확정한다."""
        if self.state() != QAbstractItemView.State.EditingState:
            return
        editor = self.indexWidget(self.currentIndex())
        if editor is not None:
            self.commitData(editor)
            self.closeEditor(editor, QAbstractItemDelegate.EndEditHint.NoHint)

    def _item_changed(self, it):
        s = self.segs[it.row()]
        if it.column() == COL_SAVE:
            s.selected = it.checkState() == Qt.CheckState.Checked
        elif it.column() == COL_TEXT:
            s.text = it.text().strip()
            self.blockSignals(True)
            self.item(it.row(), COL_STATE).setText(seg_state(s))
            self.blockSignals(False)
            self.resizeRowToContents(it.row())  # 고친 문장 길이에 맞춰 이 행만 다시 잰다
        else:
            return
        self.edited.emit()

    def _cell_changed(self, row, _col, prev_row, _prev_col):
        if row >= 0 and row != prev_row:
            self.picked.emit(row)

    def _cell_clicked(self, row, col):
        if col == COL_PLAY:
            self.playClicked.emit(row)
