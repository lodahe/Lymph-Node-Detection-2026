"""One 2D slice view (transverse, coronal or sagittal) of the CT with mask and candidate overlays.

Mouse
    wheel              next / previous slice (Shift: 5 slices)
    Ctrl + wheel       zoom
    left click / drag  move the cross-hair; a click on a candidate selects it
    right drag         window / level
    middle drag        pan
    double click       reset zoom and pan
"""
import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

# Array axis that is fixed in each view, and (row axis, column axis) of the displayed image.
VIEWS = {
    "transverse": {"axis": 0, "rows": 1, "cols": 2, "labels": ("R", "L", "A", "P")},
    "coronal": {"axis": 1, "rows": 0, "cols": 2, "labels": ("R", "L", "S", "I")},
    "sagittal": {"axis": 2, "rows": 0, "cols": 1, "labels": ("A", "P", "S", "I")},
}
# +x patient left, +y posterior, +z inferior -> with rows/cols above, images come out in the
# usual radiological layout (patient right on screen left, anterior / superior on top).

AXIS_COLORS = {0: QtGui.QColor(255, 200, 0), 1: QtGui.QColor(0, 200, 255), 2: QtGui.QColor(255, 80, 255)}


def _edges(m):
    """Outline (4-neighbourhood) of a 2D boolean mask."""
    e = np.zeros_like(m)
    e[1:, :] |= m[1:, :] != m[:-1, :]
    e[:-1, :] |= m[1:, :] != m[:-1, :]
    e[:, 1:] |= m[:, 1:] != m[:, :-1]
    e[:, :-1] |= m[:, 1:] != m[:, :-1]
    return e & m


class SliceView(QtWidgets.QWidget):
    cursorMoved = QtCore.Signal(tuple)          # (z, y, x) new cross-hair position
    candidateClicked = QtCore.Signal(int)       # candidate id
    windowChanged = QtCore.Signal(float, float)  # width, level
    hoverInfo = QtCore.Signal(tuple)            # (z, y, x) under the mouse

    def __init__(self, view, viewer, parent=None):
        super().__init__(parent)
        self.view = view
        self.spec = VIEWS[view]
        self.viewer = viewer                    # MainWindow: provides case, cursor, window, styles
        self.setMinimumSize(200, 200)
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.ClickFocus)
        self.zoom = 1.0
        self.pan = QtCore.QPointF(0, 0)
        self._img = None
        self._buf = None
        self._drag = None
        self._last = None
        self.setAutoFillBackground(True)
        pal = self.palette()
        pal.setColor(QtGui.QPalette.Window, QtCore.Qt.black)
        self.setPalette(pal)

    # ------------------------------------------------------------------ geometry
    @property
    def axis(self):
        return self.spec["axis"]

    def _shape2d(self):
        sh = self.viewer.case.shape
        return sh[self.spec["rows"]], sh[self.spec["cols"]]

    def _spacing2d(self):
        spz = self.viewer.case.ct.spacing_zyx
        return spz[self.spec["rows"]], spz[self.spec["cols"]]

    def _image_rect(self):
        """Where the slice is drawn in widget coordinates (keeps the physical aspect ratio)."""
        nr, nc = self._shape2d()
        sr, sc = self._spacing2d()
        h_mm, w_mm = nr * sr, nc * sc
        W, H = self.width(), self.height()
        s = min(W / w_mm, H / h_mm) * self.zoom
        w, h = w_mm * s, h_mm * s
        x0 = (W - w) / 2 + self.pan.x()
        y0 = (H - h) / 2 + self.pan.y()
        return QtCore.QRectF(x0, y0, w, h)

    def _to_index(self, pos):
        """Widget position -> (row, col) voxel indices, or None outside the image."""
        r = self._image_rect()
        nr, nc = self._shape2d()
        if r.width() <= 0 or r.height() <= 0:
            return None
        col = int(np.floor((pos.x() - r.x()) / r.width() * nc))
        row = int(np.floor((pos.y() - r.y()) / r.height() * nr))
        if 0 <= row < nr and 0 <= col < nc:
            return row, col
        return None

    def _zyx(self, row, col):
        p = list(self.viewer.cursor)
        p[self.spec["rows"]] = row
        p[self.spec["cols"]] = col
        return tuple(p)

    # ------------------------------------------------------------------ rendering
    def refresh(self):
        if self.viewer.case is None:
            self._img = None
            self.update()
            return
        case = self.viewer.case
        idx = self.viewer.cursor[self.axis]
        ct = np.take(case.ct.array, idx, axis=self.axis)
        w, l = self.viewer.window
        lo = l - w / 2.0
        g = np.clip((ct.astype(np.float32) - lo) / max(w, 1e-3) * 255.0, 0, 255).astype(np.uint8)
        rgb = np.repeat(g[:, :, None], 3, axis=2).astype(np.float32)

        # mask layers
        a = self.viewer.cfg["mask_alpha"]
        for layer in case.layers.values():
            if not layer.visible or layer.empty:
                continue
            m = layer.slice2d(self.axis, idx, case.shape)
            if m is None or not m.any():
                continue
            col = np.asarray(layer.color, np.float32)
            rgb[m] = rgb[m] * (1 - a) + col * a
            e = _edges(m)
            rgb[e] = col

        # candidates
        if case.cand_labels is not None and self.viewer.show_candidates:
            lab = np.take(case.cand_labels, idx, axis=self.axis)
            if lab.any():
                lut, show = self.viewer.candidate_lut()
                ca = self.viewer.cfg["candidate_alpha"]
                vis = show[lab]
                if vis.any():
                    c = lut[lab]
                    rgb[vis] = rgb[vis] * (1 - ca) + c[vis] * ca
                    # outline of every visible candidate
                    edge = np.zeros(lab.shape, bool)
                    edge[1:, :] |= lab[1:, :] != lab[:-1, :]
                    edge[:-1, :] |= lab[1:, :] != lab[:-1, :]
                    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
                    edge[:, :-1] |= lab[:, 1:] != lab[:, :-1]
                    edge &= vis
                    rgb[edge] = c[edge]
                sel = self.viewer.selected
                sel_c = case.cand_by_id(sel) if sel else None
                if sel and (sel_c is None or sel_c.kind != "box"):
                    ms = lab == sel
                    if ms.any():
                        e = _edges(ms)
                        rgb[e] = np.asarray(self.viewer.cfg["selected_color"], np.float32)
            self._draw_boxes(rgb, idx)

        buf = np.ascontiguousarray(np.clip(rgb, 0, 255).astype(np.uint8))
        h, w_ = buf.shape[:2]
        self._buf = buf
        self._img = QtGui.QImage(buf.data, w_, h, 3 * w_, QtGui.QImage.Format_RGB888)
        self.update()

    def _draw_boxes(self, rgb, idx):
        """Bounding-box candidates: rectangle outline + light fill where the box crosses this slice.
        Drawn per box (not from the label volume) so overlapping boxes all stay visible."""
        case = self.viewer.case
        boxes = [c for c in case.cands if c.kind == "box"]
        if not boxes:
            return
        cols = self.viewer.cfg["status_colors"]
        sel_col = np.asarray(self.viewer.cfg["selected_color"], np.float32)
        fa = self.viewer.cfg.get("box_fill_alpha", 0.12)
        ax, ra, ca = self.axis, self.spec["rows"], self.spec["cols"]
        selected = None
        for c in boxes:
            b = c.bbox_zyx
            if not (b[2 * ax] <= idx < b[2 * ax + 1]):
                continue
            r0, r1, c0, c1 = b[2 * ra], b[2 * ra + 1], b[2 * ca], b[2 * ca + 1]
            if c.cid == self.viewer.selected:
                selected = (r0, r1, c0, c1)
                continue
            col = np.asarray(cols[c.status], np.float32)
            blk = rgb[r0:r1, c0:c1]
            blk[:] = blk * (1 - fa) + col * fa
            self._rect(rgb, r0, r1, c0, c1, col)
        if selected:
            self._rect(rgb, *selected, sel_col, width=2)

    @staticmethod
    def _rect(rgb, r0, r1, c0, c1, col, width=1):
        for w in range(width):
            a0, a1, b0, b1 = r0 - w, r1 - 1 + w, c0 - w, c1 - 1 + w
            a0, b0 = max(a0, 0), max(b0, 0)
            a1, b1 = min(a1, rgb.shape[0] - 1), min(b1, rgb.shape[1] - 1)
            rgb[a0, b0:b1 + 1] = col
            rgb[a1, b0:b1 + 1] = col
            rgb[a0:a1 + 1, b0] = col
            rgb[a0:a1 + 1, b1] = col

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtCore.Qt.black)
        if self._img is None or self.viewer.case is None:
            p.setPen(QtGui.QColor(150, 150, 150))
            p.drawText(self.rect(), QtCore.Qt.AlignCenter,
                       "%s\n\nFile → Open CT… (Ctrl+O)" % self.view.capitalize())
            return
        r = self._image_rect()
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, self.viewer.smooth)
        p.drawImage(r, self._img)

        # cross-hair (lines show where the other two views cut this one)
        nr, nc = self._shape2d()
        cur = self.viewer.cursor
        row, col = cur[self.spec["rows"]], cur[self.spec["cols"]]
        x = r.x() + (col + 0.5) / nc * r.width()
        y = r.y() + (row + 0.5) / nr * r.height()
        if self.viewer.show_crosshair:
            pen = QtGui.QPen(AXIS_COLORS[self.spec["cols"]], 1)
            p.setPen(pen)
            p.drawLine(QtCore.QPointF(x, r.top()), QtCore.QPointF(x, r.bottom()))
            pen = QtGui.QPen(AXIS_COLORS[self.spec["rows"]], 1)
            p.setPen(pen)
            p.drawLine(QtCore.QPointF(r.left(), y), QtCore.QPointF(r.right(), y))

        # labels
        p.setPen(AXIS_COLORS[self.axis])
        f = p.font()
        f.setPointSize(9)
        p.setFont(f)
        n = self.viewer.case.shape[self.axis]
        p.drawText(8, 16, "%s  %d / %d" % (self.view.capitalize(), cur[self.axis] + 1, n))
        p.setPen(QtGui.QColor(200, 200, 200))
        L, R, T, B = self.spec["labels"]
        W, H = self.width(), self.height()
        p.drawText(QtCore.QRectF(4, H / 2 - 10, 20, 20), QtCore.Qt.AlignCenter, L)
        p.drawText(QtCore.QRectF(W - 24, H / 2 - 10, 20, 20), QtCore.Qt.AlignCenter, R)
        p.drawText(QtCore.QRectF(W / 2 - 10, 20, 20, 20), QtCore.Qt.AlignCenter, T)
        p.drawText(QtCore.QRectF(W / 2 - 10, H - 22, 20, 20), QtCore.Qt.AlignCenter, B)
        w, l = self.viewer.window
        p.drawText(8, H - 8, "W %d  L %d" % (w, l))

    # ------------------------------------------------------------------ interaction
    def wheelEvent(self, ev):
        if self.viewer.case is None:
            return
        d = ev.angleDelta().y()
        if d == 0:
            return
        step = 1 if d > 0 else -1
        if ev.modifiers() & QtCore.Qt.ControlModifier:
            self.zoom = float(np.clip(self.zoom * (1.15 if step > 0 else 1 / 1.15), 0.5, 20.0))
            self.update()
            return
        if ev.modifiers() & QtCore.Qt.ShiftModifier:
            step *= 5
        # wheel up = towards the start of the axis (superior / anterior / patient right)
        self.viewer.move_slice(self.axis, -step)

    def mousePressEvent(self, ev):
        if self.viewer.case is None:
            return
        self._last = ev.pos()
        if ev.button() == QtCore.Qt.LeftButton:
            self._drag = "cursor"
            rc = self._to_index(ev.pos())
            if rc is not None:
                zyx = self._zyx(*rc)
                cid = self.viewer.candidate_at(zyx)
                self.cursorMoved.emit(zyx)
                if cid:
                    self.candidateClicked.emit(cid)
        elif ev.button() == QtCore.Qt.RightButton:
            self._drag = "window"
        elif ev.button() == QtCore.Qt.MiddleButton:
            self._drag = "pan"

    def mouseMoveEvent(self, ev):
        if self.viewer.case is None:
            return
        rc = self._to_index(ev.pos())
        if rc is not None:
            self.hoverInfo.emit(self._zyx(*rc))
        if self._drag is None or self._last is None:
            return
        d = ev.pos() - self._last
        self._last = ev.pos()
        if self._drag == "cursor" and rc is not None:
            self.cursorMoved.emit(self._zyx(*rc))
        elif self._drag == "window":
            w, l = self.viewer.window
            w = max(1.0, w + d.x() * 4.0)
            l = l - d.y() * 2.0
            self.windowChanged.emit(w, l)
        elif self._drag == "pan":
            self.pan += QtCore.QPointF(d.x(), d.y())
            self.update()

    def mouseReleaseEvent(self, ev):
        self._drag = None
        self._last = None

    def mouseDoubleClickEvent(self, ev):
        self.zoom = 1.0
        self.pan = QtCore.QPointF(0, 0)
        self.update()

    def center_on(self, zyx):
        """Pan so that a voxel is in the middle of the view (used when jumping to a candidate)."""
        if self.zoom <= 1.0:
            self.pan = QtCore.QPointF(0, 0)
            return
        self.pan = QtCore.QPointF(0, 0)
        r = self._image_rect()
        nr, nc = self._shape2d()
        x = r.x() + (zyx[self.spec["cols"]] + 0.5) / nc * r.width()
        y = r.y() + (zyx[self.spec["rows"]] + 0.5) / nr * r.height()
        self.pan = QtCore.QPointF(self.width() / 2 - x, self.height() / 2 - y)
