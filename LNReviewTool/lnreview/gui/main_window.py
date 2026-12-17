"""Main window: three slice views + 3D view, layer panel, candidate review, session and export."""
import csv
import os
import traceback

import numpy as np
import SimpleITK as sitk
from qtpy import QtCore, QtGui, QtWidgets

from .. import __version__
from ..core import candidates as C
from ..core.case import (load_ct, mask_layer_from_file, roi_layers_from_file, ts_files,
                         union_layer)
from ..io.iroi import roi_from_mask, write_iroi
from ..io.volume import read_mask, write_like
from .panels import CandidatePanel, ExtractPanel, LayerPanel
from .slice_view import SliceView
from .view3d import View3D

try:
    from qtpy.QtGui import QShortcut          # Qt 6
except ImportError:                           # Qt 5
    from qtpy.QtWidgets import QShortcut

CT_FILTER = ("VNS Analyze CT (*.hdr);;All CT images (*.hdr *.nii.gz *.nii *.mha *.mhd);;"
             "NIfTI (*.nii.gz *.nii);;All files (*)")
MASK_FILTER = "Masks (*.nii.gz *.nii *.hdr *.mha *.mhd *.nrrd *.npy *.npz);;All files (*)"
CAND_FILTER = ("All candidate files (*.nii.gz *.nii *.hdr *.mha *.mhd *.nrrd *.npy *.npz *.csv *.tsv *.txt *.json *.iroi);;"
               "Masks / label maps / probability maps (*.nii.gz *.nii *.hdr *.mha *.mhd *.nrrd *.npy *.npz);;"
               "Bounding-box tables (*.csv *.tsv *.txt *.json);;VNS ROI (*.iroi);;All files (*)")
BOX_EXT = (".csv", ".tsv", ".txt", ".json")
ROI_FILTER = "VNS ROI files (*.iroi *.roi);;All files (*)"

HELP = """<b>Slice views</b><br>
Wheel: next/previous slice (Shift: ×5) &nbsp; Ctrl+wheel: zoom &nbsp; Double click: reset zoom<br>
Left click/drag: move the cross-hair; click on a candidate to select it<br>
Right drag: window/level &nbsp; Middle drag: pan<br><br>
<b>3D view</b><br>
Left drag: rotate &nbsp; Wheel / right drag: zoom &nbsp; Shift+left or middle drag: pan<br>
Right click on a candidate: select it<br><br>
<b>Review keys</b><br>
A accept &nbsp; D or Delete reject &nbsp; U back to pending &nbsp; N / P next / previous<br>
Ctrl+Z undo &nbsp; C candidate overlay on/off &nbsp; X cross-hair on/off<br>
Ctrl+S save review session &nbsp; Ctrl+E export to LNSPlanner (.iroi)<br><br>
<b>Coordinates</b><br>
VNS voxel index (x, y, z) = column, row, slice of the CT as stored (+x patient left, +y posterior, +z inferior).
"""


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.case = None
        self.cursor = (0, 0, 0)
        self.window = tuple(cfg["window_presets"][cfg["default_window"]])
        self.selected = 0
        self.show_candidates = True
        self.show_crosshair = True
        self.smooth = False
        self._lut = None
        self._undo = []
        self.session_path = ""
        self.sources = {}          # what was loaded, for the session file
        self.dirty = False
        self.setWindowTitle("LN Review Tool %s" % __version__)
        self.resize(1600, 1000)
        self._build_ui()
        self._build_menus()
        self._build_shortcuts()

    # ================================================================== UI
    def _build_ui(self):
        self.views = {v: SliceView(v, self) for v in ("transverse", "coronal", "sagittal")}
        for v in self.views.values():
            v.cursorMoved.connect(self.set_cursor)
            v.candidateClicked.connect(lambda cid: self.select_candidate(cid, jump=False))
            v.windowChanged.connect(self.set_window)
            v.hoverInfo.connect(self._hover)
        self.view3d = View3D(self)
        self.view3d.candidatePicked.connect(lambda cid: self.select_candidate(cid, jump=True))

        top = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        top.addWidget(self.views["transverse"])
        top.addWidget(self.views["coronal"])
        bot = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        bot.addWidget(self.views["sagittal"])
        bot.addWidget(self.view3d)
        main = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        main.addWidget(top)
        main.addWidget(bot)
        for s in (top, bot, main):
            s.setSizes([1000, 1000])
        self.setCentralWidget(main)

        # left dock: layers + extraction settings
        self.layer_panel = LayerPanel(self)
        self.layer_panel.changed2d.connect(self.refresh_views)
        self.layer_panel.changed3d.connect(self._sync3d)
        self.layer_panel.removed.connect(self.remove_layer)
        self.extract_panel = ExtractPanel(self.cfg)
        self.extract_panel.apply.connect(self.reextract)
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(QtWidgets.QLabel("  Mask layers (2D overlay / 3D surface)"))
        ll.addWidget(self.layer_panel, 1)
        ll.addWidget(self.extract_panel)
        d = QtWidgets.QDockWidget("Layers", self)
        d.setObjectName("dock_layers")
        d.setWidget(left)
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, d)
        self.dock_layers = d

        # right dock: candidates
        self.cand_panel = CandidatePanel(self)
        self.cand_panel.selected.connect(lambda cid: self.select_candidate(cid, jump=True))
        self.cand_panel.setStatus.connect(self.set_status)
        self.cand_panel.undo.connect(self.undo)
        self.cand_panel.loadRequested.connect(lambda: self._guard(self.load_candidates))
        d = QtWidgets.QDockWidget("Candidates", self)
        d.setObjectName("dock_cands")
        d.setWidget(self.cand_panel)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, d)
        self.dock_cands = d

        # toolbar
        tb = self.addToolBar("View")
        tb.setObjectName("tb_view")
        a = tb.addAction("Open CT…")
        a.triggered.connect(lambda _=False: self._guard(self.open_ct))
        tb.addSeparator()
        tb.addWidget(QtWidgets.QLabel(" Window "))
        self.cb_window = QtWidgets.QComboBox()
        self.cb_window.addItems(list(self.cfg["window_presets"]))
        self.cb_window.setCurrentText(self.cfg["default_window"])
        self.cb_window.activated.connect(
            lambda _i: self.set_window(*self.cfg["window_presets"][self.cb_window.currentText()]))
        tb.addWidget(self.cb_window)
        tb.addSeparator()
        self.act_cands = tb.addAction("Candidate overlay")
        self.act_cands.setCheckable(True)
        self.act_cands.setChecked(True)
        self.act_cands.toggled.connect(self._toggle_cands)
        self.act_cross = tb.addAction("Cross-hair")
        self.act_cross.setCheckable(True)
        self.act_cross.setChecked(True)
        self.act_cross.toggled.connect(self._toggle_cross)
        self.act_smooth = tb.addAction("Smooth")
        self.act_smooth.setCheckable(True)
        self.act_smooth.toggled.connect(self._toggle_smooth)
        tb.addSeparator()
        a = tb.addAction("Export .iroi")
        a.triggered.connect(self.export_iroi)

        self.status = self.statusBar()
        self.lbl_pos = QtWidgets.QLabel("")
        self.status.addPermanentWidget(self.lbl_pos)

    def _build_menus(self):
        m = self.menuBar().addMenu("&File")
        self._act(m, "Open project case…", self.open_project_case, "Ctrl+Shift+O")
        self._act(m, "Open CT…", self.open_ct, "Ctrl+O")
        m.addSeparator()
        self._act(m, "Load TotalSegmentator folder…", self.load_ts_dir)
        self._act(m, "Load mask…", self.load_mask)
        self._act(m, "Load airway (mask or VNS .roi)…", self.load_airway)
        self._act(m, "Import VNS ROI file (.iroi / .roi)…", self.import_roi_file)
        m.addSeparator()
        self._act(m, "Load candidates (LN mask / prob map / boxes / .iroi)…", self.load_candidates, "Ctrl+M")
        m.addSeparator()
        self._act(m, "Open review session…", self.open_session)
        self._act(m, "Save review session", self.save_session, "Ctrl+S")
        self._act(m, "Save review session as…", lambda: self.save_session(ask=True))
        self._act(m, "Export to LNSPlanner (.iroi)…", self.export_iroi, "Ctrl+E")
        m.addSeparator()
        self._act(m, "Quit", self.close, "Ctrl+Q")

        v = self.menuBar().addMenu("&View")
        for name, (w, l) in self.cfg["window_presets"].items():
            self._act(v, "Window: %s (W %d, L %d)" % (name, w, l), lambda _=False, w=w, l=l: self.set_window(w, l))
        v.addSeparator()
        self._act(v, "Reset zoom in all slice views", self._reset_zoom)
        self._act(v, "3D: anterior view", lambda: self.view3d.set_view("Anterior"))
        v.addSeparator()
        v.addAction(self.dock_layers.toggleViewAction())
        v.addAction(self.dock_cands.toggleViewAction())

        h = self.menuBar().addMenu("&Help")
        self._act(h, "Controls", lambda: QtWidgets.QMessageBox.information(self, "Controls", HELP))

    def _act(self, menu, text, fn, shortcut=None):
        a = menu.addAction(text)
        a.triggered.connect(lambda _=False: self._guard(fn))
        if shortcut:
            a.setShortcut(QtGui.QKeySequence(shortcut))
        return a

    def _build_shortcuts(self):
        keys = [("A", lambda: self.set_status(self._targets(), C.ACCEPTED)),
                ("D", lambda: self.set_status(self._targets(), C.REJECTED)),
                ("Delete", lambda: self.set_status(self._targets(), C.REJECTED)),
                ("U", lambda: self.set_status(self._targets(), C.PENDING)),
                ("N", lambda: self.cand_panel.step(1)),
                ("P", lambda: self.cand_panel.step(-1)),
                ("Ctrl+Z", self.undo),
                ("C", lambda: self.act_cands.toggle()),
                ("X", lambda: self.act_cross.toggle())]
        for k, fn in keys:
            # window-level shortcuts: typing in a dialog (e.g. the export file name) does not trigger them
            s = QShortcut(QtGui.QKeySequence(k), self)
            s.activated.connect(fn)

    def _targets(self):
        cids = self.cand_panel.selected_cids()
        if self.selected and self.selected not in cids:
            cids = [self.selected]
        return cids

    def _guard(self, fn):
        """Run a menu action; show errors in a dialog instead of crashing."""
        try:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            fn()
        except Exception as e:
            QtWidgets.QApplication.restoreOverrideCursor()
            traceback.print_exc()
            QtWidgets.QMessageBox.critical(self, "Error", "%s: %s" % (type(e).__name__, e))
            return
        QtWidgets.QApplication.restoreOverrideCursor()

    def _msg(self, text):
        self.status.showMessage(text, 8000)
        QtWidgets.QApplication.processEvents()

    # ================================================================== state + drawing
    def refresh_views(self):
        for v in self.views.values():
            v.refresh()

    def candidate_lut(self):
        """Colour (N+1, 3) and visibility (N+1,) per candidate label, cached until a status changes."""
        if self._lut is None:
            case = self.case
            n = int(case.cand_labels.max()) if case.cand_labels is not None and case.cand_labels.size else 0
            n = max(n, max((c.cid for c in case.cands), default=0))
            lut = np.zeros((n + 1, 3), np.float32)
            show = np.zeros(n + 1, bool)
            cols = self.cfg["status_colors"]
            for c in case.cands:
                lut[c.cid] = cols[c.status]
                show[c.cid] = c.kind != "box"       # boxes are drawn as rectangles by the slice views
            self._lut = (lut, show)
        return self._lut

    def candidate_at(self, zyx):
        if self.case is None or self.case.cand_labels is None:
            return 0
        z, y, x = zyx
        cid = int(self.case.cand_labels[z, y, x])
        return cid if self.case.cand_by_id(cid) else 0

    def set_cursor(self, zyx):
        if self.case is None:
            return
        sh = self.case.shape
        self.cursor = tuple(int(np.clip(v, 0, sh[i] - 1)) for i, v in enumerate(zyx))
        self.refresh_views()
        self.view3d.set_cursor(self.cursor)
        self._hover(self.cursor)

    def move_slice(self, axis, step):
        p = list(self.cursor)
        p[axis] += step
        self.set_cursor(tuple(p))

    def set_window(self, w, l):
        self.window = (float(w), float(l))
        self.refresh_views()

    def _toggle_cands(self, on):
        self.show_candidates = on
        self.refresh_views()

    def _toggle_cross(self, on):
        self.show_crosshair = on
        for v in self.views.values():
            v.update()

    def _toggle_smooth(self, on):
        self.smooth = on
        for v in self.views.values():
            v.update()

    def _reset_zoom(self):
        for v in self.views.values():
            v.zoom = 1.0
            v.pan = QtCore.QPointF(0, 0)
            v.update()

    def _hover(self, zyx):
        if self.case is None:
            return
        z, y, x = zyx
        sx, sy, sz = self.case.spacing
        hu = int(self.case.ct.array[z, y, x])
        names = [n for n, l in self.case.layers.items() if l.contains(z, y, x)]
        cid = self.candidate_at(zyx)
        c = self.case.cand_by_id(cid) if cid else None
        txt = "VNS voxel (x %d, y %d, z %d) | %d HU | (%.1f, %.1f, %.1f) mm" % (x, y, z, hu, x * sx, y * sy, z * sz)
        if names:
            txt += " | " + ", ".join(names[:4])
        if c:
            txt += " | %s (%s, score %.2f)" % (c.name, c.status, c.score)
        self.lbl_pos.setText(txt)

    def _sync3d(self):
        self.view3d.sync_layers()

    # ================================================================== loading
    def _reset_case(self, case):
        self.case = case
        sh = case.shape
        self.cursor = (sh[0] // 2, sh[1] // 2, sh[2] // 2)
        self.selected = 0
        self._lut = None
        self._undo = []
        self.session_path = ""
        self.sources = {"ct": case.ct.path, "ts_dir": "", "layers": [], "model_output": None}
        self.dirty = False
        self.view3d.clear()
        self.layer_panel.rebuild()
        self.cand_panel.rebuild()
        self.refresh_views()
        self.view3d.set_cursor(self.cursor)
        sx, sy, sz = case.spacing
        self.setWindowTitle("LN Review Tool %s — %s  [%d × %d × %d, %.3f × %.3f × %.3f mm]"
                            % (__version__, case.case_id, sh[2], sh[1], sh[0], sx, sy, sz))

    def _confirm_discard(self):
        if not self.dirty:
            return True
        r = QtWidgets.QMessageBox.question(
            self, "Unsaved review", "The current review has unsaved changes. Discard them?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
        return r == QtWidgets.QMessageBox.Yes

    def open_ct(self, path=None):
        if not self._confirm_discard():
            return
        if path is None:
            settings = QtCore.QSettings("MIPL", "LNReviewTool")
            start = settings.value("last_ct_dir", "") or ""
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open CT (VNS .hdr)", start, CT_FILTER)
            if not path:
                return
            settings.setValue("last_ct_dir", os.path.dirname(path))
        self._msg("Reading %s…" % path)
        self._reset_case(load_ct(path))
        self._msg("Loaded CT %s" % os.path.basename(path))

    def open_project_case(self, case_id=None, load_pred=True):
        raw = self.cfg["raw_dir"]
        if case_id is None:
            if not os.path.isdir(raw):
                raise FileNotFoundError("raw_dir not found: %s (check configs/default.json)" % raw)
            cases = sorted(d for d in os.listdir(raw) if os.path.exists(os.path.join(raw, d, "ct.nii.gz")))
            case_id, ok = QtWidgets.QInputDialog.getItem(self, "Open project case", "Case:", cases, 0, False)
            if not ok:
                return
        self.open_ct(os.path.join(raw, case_id, "ct.nii.gz"))
        if self.case is None:
            return
        self.case.case_id = case_id
        ts = os.path.join(self.cfg["totalseg_dir"], case_id)
        if os.path.isdir(ts):
            self.load_ts_dir(ts)
        if load_pred and self.case is not None and QtWidgets.QMessageBox.question(
                self, "Model output", "Load a model output (probability map / prediction) now?") \
                == QtWidgets.QMessageBox.Yes:
            self.load_model_output()

    def load_ts_dir(self, ts_dir=None):
        self._need_case()
        if ts_dir is None:
            start = os.path.join(self.cfg["totalseg_dir"], self.case.case_id)
            ts_dir = QtWidgets.QFileDialog.getExistingDirectory(self, "TotalSegmentator output folder",
                                                                start if os.path.isdir(start) else "")
            if not ts_dir:
                return
        files = ts_files(ts_dir)
        if not files:
            raise FileNotFoundError("No .nii.gz masks in %s" % ts_dir)
        shape = self.case.shape
        n = 0
        for name, st in self.cfg["ts_layers"].items():
            if name in files and name not in self.case.layers:
                self._msg("Reading TS mask %s…" % name)
                self.case.add_layer(mask_layer_from_file(files[name], shape, name=name, color=st["color"],
                                                         visible=st.get("visible", False),
                                                         show_3d=st.get("show_3d", False), kind="ts"))
                n += 1
        aw = [files[m] for m in self.cfg["airway_masks"] if m in files] or \
             [files[m] for m in self.cfg["airway_fallback_masks"] if m in files]
        if aw and "Airway tree (TS)" not in self.case.layers:
            self._msg("Building airway tree layer…")
            lay = union_layer(aw, shape, "Airway tree (TS)", self.cfg["airway_color"],
                              visible=False, show_3d=True, kind="airway")
            if lay is not None:
                self.case.add_layer(lay)
                n += 1
        self.sources["ts_dir"] = ts_dir
        self.layer_panel.rebuild()
        self.refresh_views()
        self._msg("Building 3D surfaces…")
        self.view3d.sync_layers()
        self.view3d.set_view("Anterior")
        self._msg("Loaded %d layers from %s" % (n, ts_dir))

    def load_mask(self, path=None, name=None, color=None, kind="mask", show_3d=False):
        self._need_case()
        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load mask", self.sources.get("ts_dir", ""),
                                                            MASK_FILTER)
            if not path:
                return
        rng = np.random.default_rng(len(self.case.layers) + 7)
        color = color or tuple(int(v) for v in rng.integers(60, 255, 3))
        lay = self.case.add_layer(mask_layer_from_file(path, self.case.shape, name=name, color=color,
                                                       kind=kind, show_3d=show_3d))
        self.sources["layers"].append({"path": path, "name": lay.name, "color": list(lay.color), "kind": kind})
        self.layer_panel.rebuild()
        self.refresh_views()
        self.view3d.sync_layers()
        return lay

    def load_airway(self, path=None):
        self._need_case()
        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Load airway tree", "", "Airway (*.nii.gz *.nii *.hdr *.roi *.iroi);;All files (*)")
            if not path:
                return
        if path.lower().endswith((".roi", ".iroi")):
            self._import_roi_layers(path, airway_only=True)
        else:
            self.load_mask(path, name="Airway tree", color=tuple(self.cfg["airway_color"]), kind="airway",
                           show_3d=True)

    def import_roi_file(self, path=None):
        self._need_case()
        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import VNS ROI file", "", ROI_FILTER)
            if not path:
                return
        self._import_roi_layers(path)

    def _import_roi_layers(self, path, airway_only=False):
        layers = roi_layers_from_file(path, self.case.shape)
        if airway_only:
            layers = [l for l in layers if l.kind == "airway"]
            if not layers:
                raise ValueError("No airway tree found in %s" % path)
        for l in layers:
            l.visible = l.kind != "airway"
            self.case.add_layer(l)
        self.sources["layers"].append({"path": path, "roi_file": True, "airway_only": airway_only})
        self.layer_panel.rebuild()
        self.refresh_views()
        self.view3d.sync_layers()
        self._msg("Imported %d ROI layer(s) from %s" % (len(layers), os.path.basename(path)))

    def remove_layer(self, name):
        if self.case and name in self.case.layers:
            self.case.layers.pop(name)
            self.view3d.forget_layer(name)
            self.layer_panel.rebuild()
            self.refresh_views()
            self.view3d.sync_layers()

    def _need_case(self):
        if self.case is None:
            raise RuntimeError("Open a CT first.")

    # ------------------------------------------------------------------ model output
    def load_candidates(self, path=None, representation=None):
        """Candidates from any supported file. The file type decides what they are:
        masks / label maps / probability maps -> mask candidates (or their boxes if chosen),
        box tables (.csv/.json) -> box candidates, VNS .iroi -> one candidate per ROI."""
        self._need_case()
        if path is None:            # interactive: ask before throwing away review decisions
            if not self._confirm_replace_candidates():
                return
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Load candidates", os.path.join(self.cfg["project_root"], "experiments"), CAND_FILTER)
            if not path:
                return
        low = path.lower()
        sp, shape = self.case.spacing, self.case.shape
        if low.endswith(BOX_EXT):
            rows = C.read_box_file(path)
            lab, cands, skipped = C.boxes_from_rows(rows, sp, shape)
            if not cands:
                raise ValueError("No usable boxes in %s (%d rows). See README for the column names." % (path, len(rows)))
            self._set_static_candidates(lab, cands, "box", {"file": path, "type": "boxes"})
            self._msg("%d box candidates from %s%s" % (len(cands), os.path.basename(path),
                                                       (", %d rows skipped" % skipped) if skipped else ""))
        elif low.endswith(".iroi"):
            from ..io.iroi import read_iroi
            if representation is None:
                representation = self._ask_repr("mask")
                if representation is None:
                    return
            lab, cands = C.candidates_from_rois(read_iroi(path), shape, sp)
            if representation == "box":
                lab, cands = C.to_boxes(lab, cands, sp)
            self._set_static_candidates(lab, cands, representation, {"file": path, "type": "iroi"})
            self._msg("%d candidates from %s" % (len(cands), os.path.basename(path)))
        else:
            self.load_model_output(path, representation=representation, _confirmed=True)

    def _confirm_replace_candidates(self):
        if self.case is None or not any(c.status != C.PENDING for c in self.case.cands):
            return True
        return QtWidgets.QMessageBox.question(
            self, "Replace candidates", "The current candidates have review decisions. Replace them?") \
            == QtWidgets.QMessageBox.Yes

    def _set_static_candidates(self, lab, cands, representation, source):
        """Candidates that do not come from a re-thresholdable model output (box table, .iroi)."""
        case = self.case
        case.model_output = None
        case.model_output_kind = ""
        case.cand_repr = representation
        case.cand_labels, case.cands = lab, cands
        case.cand_source = dict(source, representation=representation)
        self.sources["model_output"] = None
        self.sources["candidates_file"] = source
        self._after_candidates_changed()

    def _ask_repr(self, default="mask"):
        items = ["Mask (candidate voxels)", "Bounding box (minimum box around each candidate)"]
        item, ok = QtWidgets.QInputDialog.getItem(self, "Candidate type", "Show and export candidates as:",
                                                  items, 0 if default == "mask" else 1, False)
        return ("mask" if item == items[0] else "box") if ok else None

    def load_model_output(self, path=None, kind=None, crop_json=None, representation=None, _confirmed=False):
        self._need_case()
        if path is None:
            if not _confirmed and not self._confirm_replace_candidates():
                return
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Load model output", os.path.join(self.cfg["project_root"], "experiments"), MASK_FILTER)
            if not path:
                return
        self._msg("Reading %s…" % path)
        arr = read_mask(path)
        offset = (0, 0, 0)
        if arr.shape != self.case.shape:
            offset, crop_json = self._crop_offset(arr, path, crop_json)
            if offset is None:
                return
        if kind is None:
            dlg = VolumeLoadDialog(self, arr, path)
            if dlg.exec_() != QtWidgets.QDialog.Accepted:
                return
            kind, rep = dlg.values()
            representation = representation or rep
        self._set_model_output(arr, kind, offset)
        self.case.cand_repr = representation or "mask"
        self.sources["model_output"] = {"path": path, "kind": kind, "crop_json": crop_json,
                                        "representation": self.case.cand_repr}
        self.sources.pop("candidates_file", None)
        self.reextract(self.extract_panel.params(), confirm=False)

    def _set_model_output(self, arr, kind, offset):
        case = self.case
        case.model_output_offset = tuple(int(v) for v in offset)
        case.model_output_scale = 1000.0 if kind == "prob1000" else 1.0
        if kind == "prob":
            case.model_output = arr.astype(np.float32, copy=False)
        elif kind == "prob1000":
            case.model_output = arr                       # kept as uint16; thresholds are scaled instead
        elif kind == "labels":
            case.model_output = arr.astype(np.int32, copy=False)
        else:
            case.model_output = (arr > 0).astype(np.uint8)
        case.model_output_kind = "prob" if kind.startswith("prob") else kind

    def _crop_offset(self, arr, path, crop_json):
        """Predictions from the training pipeline are on the cropped grid; crop.json says where they sit."""
        if crop_json is None:
            guess = [os.path.join(self.cfg["crop_dir"], self.case.case_id, "crop.json"),
                     os.path.join(os.path.dirname(path), "crop.json")]
            crop_json = next((g for g in guess if os.path.exists(g)), None)
            if crop_json is None:
                crop_json, _ = QtWidgets.QFileDialog.getOpenFileName(
                    self, "Output is %s (z,y,x), CT is %s: choose its crop.json" % (arr.shape, self.case.shape),
                    self.cfg["crop_dir"], "crop.json (*.json)")
                if not crop_json:
                    return None, None
        bbox, full = C.load_crop_json(crop_json)
        if tuple(full) != tuple(self.case.shape):
            raise ValueError("crop.json full size %s does not match the CT %s" % (full, self.case.shape))
        crop_shape = tuple(b - a for a, b in bbox)
        if crop_shape != tuple(arr.shape):
            raise ValueError("Output shape %s does not match the crop in %s (%s)" % (arr.shape, crop_json, crop_shape))
        self._msg("Placing the output with %s" % crop_json)
        return tuple(a for a, _ in bbox), crop_json

    def _roi_mask(self):
        names = ["thoracic_cavity", "mediastinum"]
        if not all(n in self.case.layers for n in names):
            return None
        m = np.zeros(self.case.shape, bool)
        for n in names:
            l = self.case.layers[n]
            if not l.empty:
                b = l.bbox
                m[b[0]:b[1], b[2]:b[3], b[4]:b[5]] |= l.sub
        return m

    def reextract(self, params, confirm=True):
        self._need_case()
        case = self.case
        if case.model_output is None:
            raise RuntimeError("Re-extraction needs a mask or probability map (Load candidates…). "
                               "Candidates from a box table or .iroi cannot be re-thresholded.")
        if confirm and any(c.status != C.PENDING for c in case.cands):
            if QtWidgets.QMessageBox.question(self, "Re-extract", "This resets all review decisions. Continue?") \
                    != QtWidgets.QMessageBox.Yes:
                return
        roi = None
        if params.get("restrict_to_ts_roi"):
            roi = self._roi_mask()
            if roi is None:
                self._msg("TS thoracic_cavity / mediastinum not loaded: candidates are not restricted.")
        self._msg("Extracting candidates…")
        sp = case.spacing
        kw = dict(roi_mask=roi, offset_zyx=case.model_output_offset, full_shape=case.shape)
        if case.model_output_kind == "prob":
            lab, cands = C.extract_from_prob(case.model_output, sp, params["thr_hi"], params["thr_lo"],
                                             params["min_volume_mm3"], scale=case.model_output_scale, **kw)
        else:
            lab, cands = C.extract_from_mask(case.model_output, sp, params["min_volume_mm3"],
                                             is_label_map=case.model_output_kind == "labels", **kw)
        if case.cand_repr == "box":
            lab, cands = C.to_boxes(lab, cands, sp)
        case.cand_labels, case.cands = lab, cands
        case.cand_source = dict(params, kind=case.model_output_kind, representation=case.cand_repr)
        self._after_candidates_changed()
        self._msg("%d candidates" % len(cands))

    def _after_candidates_changed(self):
        self.selected = 0
        self._lut = None
        self._undo = []
        self.dirty = True
        self.cand_panel.rebuild()
        self.refresh_views()
        self._msg("Building candidate surfaces…")
        self.view3d.build_candidates()

    # ================================================================== review
    def select_candidate(self, cid, jump=True):
        c = self.case.cand_by_id(cid) if self.case else None
        if c is None:
            return
        self.selected = cid
        self.cand_panel.select(cid)
        if jump:
            self.cursor = c.center_voxel
            # make sure the cross-hair is on the candidate (centroid can fall outside a curved node)
            if c.kind != "box" and self.case.cand_labels[self.cursor] != cid:
                sub, off = C.candidate_mask(self.case.cand_labels, c)
                pts = np.argwhere(sub) + np.asarray(off)
                d = ((pts - np.asarray(c.centroid_zyx)) ** 2).sum(1)
                self.cursor = tuple(int(v) for v in pts[d.argmin()])
            for v in self.views.values():
                v.center_on(self.cursor)
            self.view3d.set_cursor(self.cursor)
        self.refresh_views()
        self.view3d.update_candidates()
        self._hover(self.cursor)

    def set_status(self, cids, status):
        if self.case is None or not cids:
            return
        changes = []
        for cid in cids:
            c = self.case.cand_by_id(cid)
            if c is not None and c.status != status:
                changes.append((cid, c.status))
                c.status = status
        if not changes:
            return
        self._undo.append(changes)
        self._status_changed()
        # after a single decision, move on to the next pending candidate in the list
        if len(cids) == 1 and status != C.PENDING:
            self._next_pending()

    def _next_pending(self):
        rows = self.cand_panel._rows
        if not rows:
            return
        start = rows.index(self.selected) if self.selected in rows else -1
        for i in list(range(start + 1, len(rows))) + list(range(0, start + 1)):
            c = self.case.cand_by_id(rows[i])
            if c and c.status == C.PENDING:
                self.select_candidate(c.cid, jump=True)
                return

    def undo(self):
        if not self._undo:
            return
        for cid, old in self._undo.pop():
            c = self.case.cand_by_id(cid)
            if c:
                c.status = old
        self._status_changed()

    def _status_changed(self):
        self._lut = None
        self.dirty = True
        self.cand_panel.rebuild()
        self.refresh_views()
        self.view3d.update_candidates()

    # ================================================================== session + export
    def save_session(self, ask=False):
        self._need_case()
        if not self.case.cands:
            raise RuntimeError("No candidates to save.")
        path = self.session_path
        if ask or not path:
            start = os.path.join(os.path.dirname(self.case.ct.path), "%s_review.json" % self.case.case_id)
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save review session", start, "Review (*.json)")
            if not path:
                return
        lab_path = os.path.splitext(path)[0] + "_candidates.nii.gz"
        write_like(self.case.cand_labels, self.case.spacing, lab_path,
                   sitk.sitkUInt16 if self.case.cand_labels.dtype == np.uint16 else sitk.sitkUInt32)
        meta = {"tool_version": __version__, "case_id": self.case.case_id, "sources": self.sources,
                "candidate_labels": os.path.basename(lab_path), "extraction": self.case.cand_source,
                "cursor_zyx": list(self.cursor), "window": list(self.window)}
        C.save_review(path, self.case.cands, meta)
        self.session_path = path
        self.dirty = False
        self._msg("Saved review session %s" % path)

    def open_session(self, path=None):
        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open review session", "", "Review (*.json)")
            if not path:
                return
        cands, meta = C.load_review(path)
        src = meta.get("sources", {})
        if not self._confirm_discard():
            return
        self.dirty = False
        self.open_ct(src["ct"])
        self.case.case_id = meta.get("case_id", self.case.case_id)
        if src.get("ts_dir") and os.path.isdir(src["ts_dir"]):
            self.load_ts_dir(src["ts_dir"])
        for l in src.get("layers", []):
            if not os.path.exists(l["path"]):
                self._msg("Missing layer file %s" % l["path"])
                continue
            if l.get("roi_file"):
                self._import_roi_layers(l["path"], airway_only=l.get("airway_only", False))
            else:
                self.load_mask(l["path"], name=l.get("name"), color=tuple(l.get("color", (255, 128, 0))),
                               kind=l.get("kind", "mask"), show_3d=l.get("kind") == "airway")
        mo = src.get("model_output")
        if mo and os.path.exists(mo["path"]):
            try:
                arr = read_mask(mo["path"])
                offset = (0, 0, 0)
                if arr.shape != self.case.shape:
                    offset, _ = self._crop_offset(arr, mo["path"], mo.get("crop_json"))
                self._set_model_output(arr, mo["kind"], offset)
                self.case.cand_repr = mo.get("representation", "mask")
                self.sources["model_output"] = mo
            except Exception as e:  # session still opens; re-extraction is just unavailable
                self._msg("Could not reload model output: %s" % e)
        lab_path = os.path.join(os.path.dirname(path), meta["candidate_labels"])
        lab = read_mask(lab_path, self.case.shape)
        self.case.cand_labels = lab.astype(np.uint16 if lab.max() < 65535 else np.uint32)
        self.case.cands = cands
        self.case.cand_source = meta.get("extraction", {})
        self.case.cand_repr = self.case.cand_source.get("representation", "mask")
        self._after_candidates_changed()
        self.dirty = False
        self.session_path = path
        if "cursor_zyx" in meta:
            self.set_cursor(tuple(meta["cursor_zyx"]))
        self._msg("Opened review session %s" % path)

    def export_iroi(self, path=None, statuses=None):
        self._need_case()
        case = self.case
        if not case.cands:
            raise RuntimeError("No candidates to export.")
        statuses = statuses or self.cfg["export_statuses"]
        interactive = path is None
        if path is None:
            dlg = ExportDialog(self, statuses)
            if dlg.exec_() != QtWidgets.QDialog.Accepted:
                return
            statuses, path = dlg.values()
        sel = [c for c in case.cands if c.status in statuses]
        if not sel:
            raise RuntimeError("No candidates with status %s." % ", ".join(statuses))
        sel.sort(key=lambda c: (c.centroid_zyx[0], c.centroid_zyx[1], c.centroid_zyx[2]))   # top to bottom
        prefix = self.cfg["export_name_prefix"]
        rois, rows = [], []
        for i, c in enumerate(sel, 1):
            sub, off = C.candidate_mask(case.cand_labels, c)
            name = "%s-%02d" % (prefix, i)
            r = roi_from_mask(sub, name, color=tuple(self.cfg["export_color"]),
                              opacity=self.cfg["export_opacity"], offset_zyx=off)
            rois.append(r)
            z, y, x = c.centroid_zyx
            mn, mx = r.bounds()
            rows.append({"roi_name": name, "candidate": c.name, "type": c.kind, "status": c.status, "score": round(c.score, 4),
                         "n_voxels": c.n_vox, "volume_mm3": round(c.volume_mm3, 1),
                         "centroid_x": round(x, 1), "centroid_y": round(y, 1), "centroid_z": round(z, 1),
                         "min_x": mn[0], "min_y": mn[1], "min_z": mn[2], "max_x": mx[0], "max_y": mx[1],
                         "max_z": mx[2], "note": c.note})
        write_iroi(path, rois)
        csv_path = os.path.splitext(path)[0] + "_summary.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        n_pending = sum(c.status == C.PENDING for c in case.cands)
        msg = "Exported %d ROI(s) to\n%s\n\nSummary: %s" % (len(rois), path, csv_path)
        if n_pending and C.PENDING in statuses:
            msg += "\n\nNote: %d candidate(s) were still pending and are included." % n_pending
        self._msg("Exported %d ROIs to %s" % (len(rois), path))
        if interactive:
            QtWidgets.QMessageBox.information(self, "Export", msg)
        return path

    def closeEvent(self, ev):
        if not self._confirm_discard():
            ev.ignore()
            return
        self.view3d.close_plotter()
        ev.accept()


class ExportDialog(QtWidgets.QDialog):
    def __init__(self, mw, statuses):
        super().__init__(mw)
        self.setWindowTitle("Export to LNSPlanner (.iroi)")
        self.mw = mw
        f = QtWidgets.QFormLayout(self)
        self.chk = {}
        row = QtWidgets.QHBoxLayout()
        for s in (C.PENDING, C.ACCEPTED, C.REJECTED):
            n = sum(c.status == s for c in mw.case.cands)
            b = QtWidgets.QCheckBox("%s (%d)" % (s, n))
            b.setChecked(s in statuses)
            self.chk[s] = b
            row.addWidget(b)
        f.addRow("Export candidates that are", row)
        start = os.path.join(os.path.dirname(mw.case.ct.path), "%s_LN_ROIs.iroi" % mw.case.case_id)
        self.ed = QtWidgets.QLineEdit(start)
        b = QtWidgets.QPushButton("…")
        b.clicked.connect(self._browse)
        r2 = QtWidgets.QHBoxLayout()
        r2.addWidget(self.ed, 1)
        r2.addWidget(b)
        f.addRow("File", r2)
        f.addRow(QtWidgets.QLabel("ROIs are named %s-01, %s-02, … from top to bottom. A _summary.csv is written next "
                                  "to the file.\nImport in LNSPlanner with the ROI tool's biopsy import."
                                  % (mw.cfg["export_name_prefix"], mw.cfg["export_name_prefix"])))
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _browse(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export .iroi", self.ed.text(), "VNS ROI (*.iroi)")
        if p:
            self.ed.setText(p if p.lower().endswith(".iroi") else p + ".iroi")

    def values(self):
        return [s for s, b in self.chk.items() if b.isChecked()], self.ed.text()


class VolumeLoadDialog(QtWidgets.QDialog):
    """How to read a volume of candidates: what the values mean, and mask vs bounding box."""
    KINDS = [("prob", "Probability map (0–1)"), ("prob1000", "Probability ×1000 (uint16, as the pipeline saves it)"),
             ("mask", "Binary mask (each connected component = one candidate)"),
             ("labels", "Label map (each label value = one candidate, e.g. ln_instances)")]

    def __init__(self, mw, arr, path):
        super().__init__(mw)
        self.setWindowTitle("Load candidates")
        f = QtWidgets.QFormLayout(self)
        mx = float(arr.max()) if arr.size else 0.0
        n_vals = len(np.unique(arr[::4, ::4, ::4])) if arr.size else 0
        f.addRow(QtWidgets.QLabel("%s\nshape (z,y,x) %s, %s, max %.3g"
                                  % (os.path.basename(path), arr.shape, arr.dtype, mx)))
        self.cb_kind = QtWidgets.QComboBox()
        for _k, t in self.KINDS:
            self.cb_kind.addItem(t)
        if np.issubdtype(arr.dtype, np.floating) and mx <= 1.0 and n_vals > 2:
            guess = 0
        elif "prob" in os.path.basename(path).lower() and mx > 1:
            guess = 1
        elif mx <= 1:
            guess = 2
        else:
            guess = 3
        self.cb_kind.setCurrentIndex(guess)
        f.addRow("Values are", self.cb_kind)
        self.cb_rep = QtWidgets.QComboBox()
        self.cb_rep.addItems(["Mask (candidate voxels)", "Bounding box (minimum box around each candidate)"])
        f.addRow("Candidates as", self.cb_rep)
        f.addRow(QtWidgets.QLabel("Probability maps use the thresholds in 'Candidate extraction'.\n"
                                  "The export to .iroi writes the mask voxels or the full box."))
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def values(self):
        return self.KINDS[self.cb_kind.currentIndex()][0], ("mask" if self.cb_rep.currentIndex() == 0 else "box")
