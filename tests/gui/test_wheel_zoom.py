"""파형 위에서 휠을 굴려도 확대·축소하지 않는다 (사용자 결정 2026-12-20: 휠 기능을 뺀다)."""
import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication

from wavepro.ui.waveform import WaveformView


def test_wheel_does_not_zoom(qtbot):
    w = WaveformView()
    qtbot.addWidget(w)
    w.resize(900, 300)
    w.show()
    w.set_audio(np.zeros(8000 * 200, np.float32), 8000)
    w.zoom_at(100.0, 0.5)          # 단추·단축키가 쓰는 확대는 그대로 된다
    view = w.view
    assert view[1] - view[0] < 200
    for dy in (120, -120, 15, 0):
        e = QWheelEvent(QPointF(450, 100), QPointF(450, 100), QPoint(0, 0), QPoint(0, dy), Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        QApplication.sendEvent(w, e)
        assert w.view == view
