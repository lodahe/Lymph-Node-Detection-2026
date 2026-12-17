"""Side panels: mask layers, candidate list, candidate extraction settings."""
from qtpy import QtCore, QtGui, QtWidgets

from ..core.candidates import PENDING, ACCEPTED, REJECTED


def _swatch(rgb):
    pm = QtGui.QPixmap(14, 14)
    pm.fill(QtGui.QColor(*rgb))
    return QtGui.QIcon(pm)


class LayerPanel(QtWidgets.QWidget):
    """Mask layers: 2D overlay on/off, 3D surface on/off, colour, remove."""
    changed2d = QtCore.Signal()
    changed3d = QtCore.Signal()
    removed = QtCore.Signal(str)

    COLS = ["2D", "3D", "Layer", "Voxels"]

    def __init__(self, viewer, parent=None):
        super().__init__(parent)
        self.viewer = viewer
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        h = self.table.horizontalHeader()
        h.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        h.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        h.setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        h.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeToContents)
        self.table.itemChanged.connect(self._item_changed)
        self.table.cellDoubleClicked.connect(self._double_clicked)
        lay.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        b_color = QtWidgets.QPushButton("Colour…")
        b_color.clicked.connect(self._pick_color)
        b_rm = QtWidgets.QPushButton("Remove")
        b_rm.clicked.connect(self._remove)
        row.addWidget(b_color)
        row.addWidget(b_rm)
        lay.addLayout(row)
        self._updating = False

    def rebuild(self):
        self._updating = True
        self.table.setRowCount(0)
        case = self.viewer.case
        if case is None:
            self._updating = False
            return
        for name, layer in case.layers.items():
            r = self.table.rowCount()
            self.table.insertRow(r)
            for col, flag in ((0, layer.visible), (1, layer.show_3d)):
                it = QtWidgets.QTableWidgetItem()
                it.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
                it.setCheckState(QtCore.Qt.Checked if flag else QtCore.Qt.Unchecked)
                self.table.setItem(r, col, it)
            it = QtWidgets.QTableWidgetItem(_swatch(layer.color), name)
            it.setData(QtCore.Qt.UserRole, name)
            it.setToolTip(layer.source)
            self.table.setItem(r, 2, it)
            self.table.setItem(r, 3, QtWidgets.QTableWidgetItem("empty" if layer.empty else str(layer.n_vox)))
        self._updating = False

    def _name(self, row):
        it = self.table.item(row, 2)
        return it.data(QtCore.Qt.UserRole) if it else None

    def _item_changed(self, it):
        if self._updating or it.column() not in (0, 1):
            return
        layer = self.viewer.case.layers.get(self._name(it.row()))
        if layer is None:
            return
        on = it.checkState() == QtCore.Qt.Checked
        if it.column() == 0:
            layer.visible = on
            self.changed2d.emit()
        else:
            layer.show_3d = on
            self.changed3d.emit()

    def _double_clicked(self, row, col):
        if col == 2:
            self._pick_color()

    def _pick_color(self):
        row = self.table.currentRow()
        if row < 0:
            return
        layer = self.viewer.case.layers.get(self._name(row))
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(*layer.color), self, "Layer colour")
        if c.isValid():
            layer.color = (c.red(), c.green(), c.blue())
            self.rebuild()
            self.changed2d.emit()
            self.viewer.view3d.forget_layer(layer.name)
            self.changed3d.emit()

    def _remove(self):
        row = self.table.currentRow()
        if row >= 0:
            self.removed.emit(self._name(row))


class CandidatePanel(QtWidgets.QWidget):
    """Candidate list with review actions."""
    selected = QtCore.Signal(int)
    setStatus = QtCore.Signal(list, str)      # cids, status
    undo = QtCore.Signal()
    loadRequested = QtCore.Signal()

    COLS = ["ID", "Status", "Type", "Score", "Vol mm³", "Size mm (x×y×z)", "Slice z", "Note"]

    def __init__(self, viewer, parent=None):
        super().__init__(parent)
        self.viewer = viewer
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)

        b_load = QtWidgets.QPushButton("Load candidates… (mask / boxes / .iroi)")
        b_load.setToolTip("LN mask, label map or probability map (.nii.gz .nii .mha .mhd .nrrd .hdr .npy .npz),\n"
                          "a box table (.csv .json) or a VNS .iroi. Replaces the current list.")
        b_load.clicked.connect(self.loadRequested.emit)
        lay.addWidget(b_load)
        top = QtWidgets.QHBoxLayout()
        self.cb_filter = QtWidgets.QComboBox()
        self.cb_filter.addItems(["all", PENDING, ACCEPTED, REJECTED])
        self.cb_filter.currentIndexChanged.connect(lambda _i: self.rebuild())
        self.cb_sort = QtWidgets.QComboBox()
        self.cb_sort.addItems(["score", "volume", "z (top→bottom)"])
        self.cb_sort.currentIndexChanged.connect(lambda _i: self.rebuild())
        top.addWidget(QtWidgets.QLabel("Show"))
        top.addWidget(self.cb_filter)
        top.addWidget(QtWidgets.QLabel("Sort"))
        top.addWidget(self.cb_sort)
        top.addStretch(1)
        lay.addLayout(top)

        self.lbl_count = QtWidgets.QLabel("")
        lay.addWidget(self.lbl_count)

        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._sel_changed)
        lay.addWidget(self.table, 1)

        g = QtWidgets.QGridLayout()
        buttons = [
            ("Accept  [A]", lambda: self._set(ACCEPTED)),
            ("Reject  [D / Del]", lambda: self._set(REJECTED)),
            ("Reset to pending  [U]", lambda: self._set(PENDING)),
            ("Undo  [Ctrl+Z]", self.undo.emit),
            ("◀ Previous  [P]", lambda: self.step(-1)),
            ("Next ▶  [N]", lambda: self.step(1)),
        ]
        for i, (t, f) in enumerate(buttons):
            b = QtWidgets.QPushButton(t)
            b.clicked.connect(f)
            g.addWidget(b, i // 2, i % 2)
        b = QtWidgets.QPushButton("Reject all pending…")
        b.clicked.connect(self._reject_all_pending)
        g.addWidget(b, 3, 0)
        b = QtWidgets.QPushButton("Accept all pending…")
        b.clicked.connect(self._accept_all_pending)
        g.addWidget(b, 3, 1)
        lay.addLayout(g)
        self._updating = False
        self._rows = []

    def _visible_cands(self):
        case = self.viewer.case
        if case is None:
            return []
        f = self.cb_filter.currentText()
        cs = [c for c in case.cands if f == "all" or c.status == f]
        s = self.cb_sort.currentText()
        if s == "volume":
            cs.sort(key=lambda c: -c.volume_mm3)
        elif s.startswith("z"):
            cs.sort(key=lambda c: c.centroid_zyx[0])
        else:
            cs.sort(key=lambda c: (-c.score, -c.volume_mm3))
        return cs

    def rebuild(self):
        self._updating = True
        cs = self._visible_cands()
        self._rows = [c.cid for c in cs]
        self.table.setRowCount(len(cs))
        colors = self.viewer.cfg["status_colors"]
        for r, c in enumerate(cs):
            vals = [c.name, c.status, c.kind, "%.3f" % c.score, "%.0f" % c.volume_mm3,
                    "%.1f × %.1f × %.1f" % c.extent_mm, str(c.center_voxel[0]), c.note]
            for col, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(v)
                if col == 1:
                    it.setIcon(_swatch(colors[c.status]))
                self.table.setItem(r, col, it)
        self.update_count()
        self._select_row_of(self.viewer.selected)
        self._updating = False

    def update_count(self):
        case = self.viewer.case
        if case is None:
            self.lbl_count.setText("")
            return
        n = {s: 0 for s in (PENDING, ACCEPTED, REJECTED)}
        for c in case.cands:
            n[c.status] += 1
        self.lbl_count.setText("%d candidates: %d pending, %d accepted, %d rejected"
                               % (len(case.cands), n[PENDING], n[ACCEPTED], n[REJECTED]))

    def _select_row_of(self, cid):
        if cid in self._rows:
            r = self._rows.index(cid)
            self.table.selectRow(r)
            self.table.scrollToItem(self.table.item(r, 0))
        else:
            self.table.clearSelection()

    def select(self, cid):
        self._updating = True
        self._select_row_of(cid)
        self._updating = False

    def selected_cids(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self._rows[r] for r in rows if r < len(self._rows)]

    def _sel_changed(self):
        if self._updating:
            return
        cids = self.selected_cids()
        if cids:
            self.selected.emit(cids[0])

    def _set(self, status):
        cids = self.selected_cids() or ([self.viewer.selected] if self.viewer.selected else [])
        if cids:
            self.setStatus.emit(cids, status)

    def step(self, d):
        if not self._rows:
            return
        cur = self.viewer.selected
        i = self._rows.index(cur) + d if cur in self._rows else (0 if d > 0 else len(self._rows) - 1)
        i = max(0, min(len(self._rows) - 1, i))
        self.selected.emit(self._rows[i])

    def _reject_all_pending(self):
        self._all_pending(REJECTED)

    def _accept_all_pending(self):
        self._all_pending(ACCEPTED)

    def _all_pending(self, status):
        case = self.viewer.case
        if case is None:
            return
        cids = [c.cid for c in case.cands if c.status == PENDING]
        if not cids:
            return
        if QtWidgets.QMessageBox.question(self, "Confirm", "Set %d pending candidates to '%s'?"
                                          % (len(cids), status)) == QtWidgets.QMessageBox.Yes:
            self.setStatus.emit(cids, status)


class ExtractPanel(QtWidgets.QGroupBox):
    """Thresholds used to turn the model output into candidates."""
    apply = QtCore.Signal(dict)

    def __init__(self, cfg, parent=None):
        super().__init__("Candidate extraction", parent)
        f = QtWidgets.QFormLayout(self)
        self.sp_hi = QtWidgets.QDoubleSpinBox()
        self.sp_hi.setRange(0.01, 1.0)
        self.sp_hi.setSingleStep(0.05)
        self.sp_hi.setValue(cfg["thr_hi"])
        self.sp_lo = QtWidgets.QDoubleSpinBox()
        self.sp_lo.setRange(0.0, 1.0)
        self.sp_lo.setSingleStep(0.05)
        self.sp_lo.setValue(cfg["thr_lo"])
        self.sp_vol = QtWidgets.QDoubleSpinBox()
        self.sp_vol.setRange(0, 100000)
        self.sp_vol.setDecimals(0)
        self.sp_vol.setSuffix(" mm³")
        self.sp_vol.setValue(cfg["min_volume_mm3"])
        self.chk_roi = QtWidgets.QCheckBox("Only inside TS thoracic cavity ∪ mediastinum")
        self.chk_roi.setChecked(cfg["restrict_to_ts_roi"])
        f.addRow("High threshold", self.sp_hi)
        f.addRow("Low threshold", self.sp_lo)
        f.addRow("Min volume", self.sp_vol)
        f.addRow(self.chk_roi)
        b = QtWidgets.QPushButton("Re-extract candidates")
        b.setToolTip("Rebuilds the candidate list from the loaded model output. Review statuses are reset.")
        b.clicked.connect(lambda: self.apply.emit(self.params()))
        f.addRow(b)

    def params(self):
        return {"thr_hi": self.sp_hi.value(), "thr_lo": self.sp_lo.value(),
                "min_volume_mm3": self.sp_vol.value(), "restrict_to_ts_roi": self.chk_roi.isChecked()}
