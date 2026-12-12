"""Reusable Qt widgets: image view with ROI drag, swatch dialog, settings form."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


def bgr_to_qimage(image: np.ndarray) -> QImage:
    """numpy BGR (or grey) uint8 -> independent QImage copy."""
    img = np.ascontiguousarray(image)
    h, w = img.shape[:2]
    if img.ndim == 2:
        return QImage(img.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
    return QImage(img.data, w, h, 3 * w, QImage.Format.Format_BGR888).copy()


class ImageView(QLabel):
    """Shows an image scaled to fit; optionally lets the user drag a rectangle.

    roi_selected emits (x, y, w, h) in *image* pixel coordinates.
    """

    roi_selected = Signal(tuple)

    def __init__(self, placeholder: str = "", parent: QWidget | None = None) -> None:
        super().__init__(placeholder, parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(240, 135)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background: #1e1e1e; color: #aaa;")
        self._image: QImage | None = None
        self._selecting = False
        self._drag: tuple[QPoint, QPoint] | None = None

    def set_image(self, image: np.ndarray | None) -> None:
        self._image = None if image is None else bgr_to_qimage(image)
        self._render()

    def set_selecting(self, on: bool) -> None:
        self._selecting = on
        self._drag = None
        self.setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.ArrowCursor)
        self._render()

    # geometry helpers --------------------------------------------------
    def _target(self) -> QRect | None:
        if self._image is None:
            return None
        size = self._image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        x = (self.width() - size.width()) // 2
        y = (self.height() - size.height()) // 2
        return QRect(x, y, size.width(), size.height())

    def _to_image(self, p: QPoint) -> tuple[int, int] | None:
        t = self._target()
        if t is None or t.width() == 0:
            return None
        sx = self._image.width() / t.width()
        x = int(np.clip((p.x() - t.x()) * sx, 0, self._image.width() - 1))
        y = int(np.clip((p.y() - t.y()) * sx, 0, self._image.height() - 1))
        return x, y

    # painting ----------------------------------------------------------
    def _render(self) -> None:
        t = self._target()
        if t is None:
            self.setPixmap(QPixmap())
            return
        pix = QPixmap.fromImage(self._image).scaled(
            t.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        if self._drag is not None:
            painter = QPainter(pix)
            painter.setPen(QPen(QColor(255, 200, 0), 2))
            a, b = self._drag
            painter.drawRect(QRect(a - t.topLeft(), b - t.topLeft()).normalized())
            painter.end()
        self.setPixmap(pix)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._render()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._selecting and event.button() == Qt.MouseButton.LeftButton:
            p = event.position().toPoint()
            self._drag = (p, p)
            self._render()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._selecting and self._drag is not None:
            self._drag = (self._drag[0], event.position().toPoint())
            self._render()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if not (self._selecting and self._drag is not None):
            return
        a, b = self._to_image(self._drag[0]), self._to_image(event.position().toPoint())
        if a and b:
            x0, x1 = sorted((a[0], b[0]))
            y0, y1 = sorted((a[1], b[1]))
            self.roi_selected.emit((x0, y0, x1 - x0, y1 - y0))


class SwatchDialog(QDialog):
    """Drag a box on the black PLA swatch; `validate` returns a list of problems."""

    def __init__(
        self,
        image: np.ndarray,
        validate: Callable[[tuple[int, int, int, int]], list[str]],
        parent: QWidget | None = None,
        title: str = "Select black PLA swatch",
        help_html: str = (
            "Drag a box <b>inside</b> the glued black PLA swatch, above the 100 mm line, "
            "away from its edges, markers and any shiny spot."
        ),
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1000, 640)
        self.roi: tuple[int, int, int, int] | None = None
        self._validate = validate
        help_text = QLabel(help_html)
        help_text.setWordWrap(True)
        self.view = ImageView()
        self.view.set_image(image)
        self.view.set_selecting(True)
        self.view.roi_selected.connect(self._on_roi)
        self.status = QLabel("No selection yet.")
        self.status.setWordWrap(True)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        for w in (help_text, self.view, self.status, self.buttons):
            layout.addWidget(w)

    def _on_roi(self, roi: tuple[int, int, int, int]) -> None:
        problems = self._validate(roi)
        ok = not problems
        self.roi = roi if ok else None
        self.status.setText(
            f"Selection {roi[2]}x{roi[3]} px: OK" if ok else "Rejected: " + "; ".join(problems)
        )
        self.status.setStyleSheet("color: #2e7d32;" if ok else "color: #c62828;")
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ok)


class RectangleDialog(SwatchDialog):
    """Drag the rectangle the analysis is limited to, on a frozen frame. `validate`
    returns the reasons the mat is not found inside a rectangle (none: accepted).
    `roi` is (x, y, width, height) in image pixels, or None."""

    def __init__(
        self,
        image: np.ndarray,
        validate: Callable[[tuple[int, int, int, int]], list[str]],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            image,
            validate,
            parent,
            title="Adjust the analysed rectangle",
            help_html=(
                "Drag a rectangle around the <b>whole calibration mat</b>, with a little "
                "room to spare. Only what is inside it is analysed, so keep other "
                "markers, hands and the arm outside. OK is offered once the mat is found "
                "inside the rectangle."
            ),
        )


class SettingsForm(QWidget):
    """Edits the numeric/bool fields of a (mutable) settings dataclass in place."""

    changed = Signal()

    def __init__(self, settings: object, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self._editors: dict[str, QWidget] = {}
        form = QFormLayout(self)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        for f in fields(settings):
            value = getattr(settings, f.name)
            if isinstance(value, bool):
                editor = QCheckBox()
                editor.setChecked(value)
                editor.toggled.connect(self._commit)
            elif isinstance(value, int):
                editor = QSpinBox()
                editor.setRange(-100000, 100000)
                editor.setValue(value)
                editor.valueChanged.connect(self._commit)
            elif isinstance(value, float):
                editor = QDoubleSpinBox()
                editor.setRange(-100000.0, 100000.0)
                editor.setDecimals(2)
                editor.setSingleStep(0.5)
                editor.setValue(value)
                editor.valueChanged.connect(self._commit)
            else:
                continue
            self._editors[f.name] = editor
            form.addRow(f.name.replace("_", " "), editor)

    def _commit(self, *_args) -> None:
        for name, editor in self._editors.items():
            if isinstance(editor, QCheckBox):
                setattr(self.settings, name, editor.isChecked())
            else:
                setattr(self.settings, name, type(getattr(self.settings, name))(editor.value()))
        self.changed.emit()

    def reload(self, settings: object) -> None:
        """Point the form at a new settings object and refresh the editors."""
        self.settings = settings
        for name, editor in self._editors.items():
            editor.blockSignals(True)
            value = getattr(settings, name)
            if isinstance(editor, QCheckBox):
                editor.setChecked(value)
            else:
                editor.setValue(value)
            editor.blockSignals(False)
