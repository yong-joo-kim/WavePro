"""작업 중 표시 깜박임 (2026-12-20 사용자 요청).

음성인식처럼 오래 걸리는 작업은 진행 막대가 다 찬 뒤에도 서버 응답을 기다린다. 그동안 "인식 중" 글자를
천천히 흐려졌다 진해지게 해서 프로그램이 일하고 있음을 알린다. 글자는 지우지 않고 진하기만 바꾸며,
한 번 바뀌는 간격은 0.6초(초당 1회 미만)라 번쩍임 기준(초당 3회)을 넘지 않는다.
"""
from PySide6.QtCore import QObject, QTimer
from PySide6.QtWidgets import QApplication, QGraphicsOpacityEffect

INTERVAL_MS = 600
DIM = 0.3


class Blinker(QObject):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._on = {}      # 위젯 → 깜박임 여부를 돌려주는 함수(없으면 언제나 깜박임)
        self._dim = False
        self._timer = QTimer(self, interval=INTERVAL_MS)
        self._timer.timeout.connect(self.tick)

    def set(self, widget, on):
        """widget을 지금부터 깜박이게(on) 하거나 멈춘다."""
        if on:
            self._on[widget] = None
            self._start()
        elif widget in self._on:
            del self._on[widget]
            self._apply(widget, False)

    def watch(self, widget, busy):
        """busy()가 참인 동안만 widget을 깜박인다(창이 살아 있는 동안 계속 살핀다)."""
        self._on[widget] = busy
        self._start()

    def active(self, widget):
        """지금 깜박이는 중인지(시험·확인용)."""
        if widget not in self._on:
            return False
        busy = self._on[widget]
        return True if busy is None else bool(busy())

    def _start(self):
        if not self._timer.isActive():
            self._timer.start()

    @staticmethod
    def _apply(widget, dim):
        try:
            eff = widget.graphicsEffect()
            if not dim:
                if eff is not None:
                    widget.setGraphicsEffect(None)
                return
            if not isinstance(eff, QGraphicsOpacityEffect):
                eff = QGraphicsOpacityEffect(widget)
                widget.setGraphicsEffect(eff)
            eff.setOpacity(DIM)
        except RuntimeError:  # 이미 지워진 위젯
            pass

    def tick(self):
        self._dim = not self._dim
        gone = []
        for w, busy in self._on.items():
            try:
                w.isVisible()
            except RuntimeError:
                gone.append(w)
                continue
            self._apply(w, self._dim and (busy is None or bool(busy())))
        for w in gone:
            del self._on[w]
        if not self._on:
            self._timer.stop()
            self._dim = False


_blinker = None


def blinker():
    global _blinker
    app = QApplication.instance()
    if _blinker is None or _blinker.parent() is not app:
        _blinker = Blinker(app)
    return _blinker
