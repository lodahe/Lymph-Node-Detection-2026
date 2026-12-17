"""3D surface view: airway tree, selected masks and candidates, with rotate / zoom / pick.

Mouse (VTK trackball): left drag rotate, right drag or wheel zoom, middle drag (or Shift+left) pan.
Right click (no drag) on a candidate surface selects it. 'r' resets the camera.
"""
import numpy as np
from qtpy import QtCore, QtWidgets

from ..core.mesh import mask_to_mesh, auto_step, voxel_to_world
from ..core.candidates import candidate_mask, REJECTED

try:
    import pyvista as pv
    from pyvistaqt import QtInteractor
    _ERR = None
except Exception as e:  # pragma: no cover - shown in the GUI instead
    pv, QtInteractor, _ERR = None, None, e

VIEWS = {  # name: (camera direction from the focal point, view-up), LPS world with Z superior
    "Anterior": ((0, -1, 0), (0, 0, 1)),
    "Posterior": ((0, 1, 0), (0, 0, 1)),
    "Right": ((-1, 0, 0), (0, 0, 1)),
    "Left": ((1, 0, 0), (0, 0, 1)),
    "Superior": ((0, 0, 1), (0, -1, 0)),
    "Inferior": ((0, 0, -1), (0, -1, 0)),
}


def _rgb(c):
    return tuple(v / 255.0 for v in c)


def _polydata(verts, faces):
    f = np.hstack([np.full((len(faces), 1), 3, np.int64), faces]).ravel()
    return pv.PolyData(verts, f)


class View3D(QtWidgets.QWidget):
    candidatePicked = QtCore.Signal(int)

    def __init__(self, viewer, parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self.layer_meshes = {}      # name -> PolyData (cache)
        self.layer_actors = {}      # name -> actor
        self.cand_actors = {}       # cid -> actor
        self.actor_cid = {}         # id(actor) -> cid
        self.cursor_actor = None
        self.enabled = _ERR is None

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(4, 2, 4, 0)
        self.cb_view = QtWidgets.QComboBox()
        self.cb_view.addItems(list(VIEWS))
        self.cb_view.activated.connect(lambda _i: self.set_view(self.cb_view.currentText()))
        bar.addWidget(QtWidgets.QLabel("3D"))
        bar.addWidget(self.cb_view)
        self.chk_cands = QtWidgets.QCheckBox("Candidates")
        self.chk_cands.setChecked(True)
        self.chk_rej = QtWidgets.QCheckBox("Rejected")
        self.chk_rej.setChecked(not viewer.cfg.get("hide_rejected_3d", True))
        self.chk_cursor = QtWidgets.QCheckBox("Cursor")
        self.chk_cursor.setChecked(True)
        for c in (self.chk_cands, self.chk_rej, self.chk_cursor):
            c.toggled.connect(self.update_candidates)
            bar.addWidget(c)
        self.chk_cursor.toggled.connect(lambda _b: self.set_cursor(self.viewer.cursor))
        bar.addStretch(1)
        self.btn_focus = QtWidgets.QPushButton("Focus selected")
        self.btn_focus.clicked.connect(self.focus_selected)
        bar.addWidget(self.btn_focus)
        lay.addLayout(bar)

        if not self.enabled:
            lbl = QtWidgets.QLabel("3D view unavailable:\n%s\n(install pyvista and pyvistaqt)" % _ERR)
            lbl.setAlignment(QtCore.Qt.AlignCenter)
            lay.addWidget(lbl, 1)
            self.plotter = None
            return
        self.plotter = QtInteractor(self)
        self.plotter.set_background("black")
        self.plotter.add_axes(interactive=False, line_width=2, labels_off=False,
                              xlabel="L", ylabel="P", zlabel="S")
        lay.addWidget(self.plotter.interactor, 1)
        try:
            self.plotter.enable_mesh_picking(callback=self._picked, use_actor=True, show=False,
                                             show_message=False, left_clicking=False)
        except TypeError:  # older pyvista signature
            self.plotter.enable_mesh_picking(callback=self._picked, use_actor=True, show=False,
                                             show_message=False)

    # ---------------------------------------------------------------- building
    def clear(self):
        if not self.enabled:
            return
        self.plotter.clear_actors() if hasattr(self.plotter, "clear_actors") else self.plotter.clear()
        self.layer_meshes.clear()
        self.layer_actors.clear()
        self.cand_actors.clear()
        self.actor_cid.clear()
        self.cursor_actor = None

    def sync_layers(self):
        """Add / remove layer surfaces so they match each layer's show_3d flag."""
        if not self.enabled or self.viewer.case is None:
            return
        case = self.viewer.case
        sp = case.spacing
        for name in list(self.layer_actors):
            if name not in case.layers or not case.layers[name].show_3d:
                self.plotter.remove_actor(self.layer_actors.pop(name), render=False)
        for name, layer in case.layers.items():
            if not layer.show_3d or layer.empty or name in self.layer_actors:
                continue
            mesh = self.layer_meshes.get(name)
            if mesh is None:
                step = auto_step(layer.sub)
                r = mask_to_mesh(layer.sub, layer.bbox[0::2], sp, step=step, smooth_sigma=1.0)
                if r is None:
                    continue
                mesh = _polydata(*r)
                self.layer_meshes[name] = mesh
            opacity = 1.0 if layer.kind == "airway" else 0.35
            a = self.plotter.add_mesh(mesh, color=_rgb(layer.color), opacity=opacity, smooth_shading=True,
                                      pickable=False, name="layer:" + name, render=False)
            self.layer_actors[name] = a
        self.plotter.render()

    def forget_layer(self, name):
        self.layer_meshes.pop(name, None)
        if self.enabled and name in self.layer_actors:
            self.plotter.remove_actor(self.layer_actors.pop(name), render=False)

    def build_candidates(self):
        """(Re)build one surface per candidate."""
        if not self.enabled:
            return
        for a in self.cand_actors.values():
            self.plotter.remove_actor(a, render=False)
        self.cand_actors.clear()
        self.actor_cid.clear()
        case = self.viewer.case
        if case is None or case.cand_labels is None:
            self.plotter.render()
            return
        sx, sy, sz = case.spacing
        for c in case.cands:
            if c.kind == "box":
                z0, z1, y0, y1, x0, x1 = c.bbox_zyx
                # voxel edges, world frame of mask_to_mesh (Z = -z * sz)
                bounds = ((x0 - 0.5) * sx, (x1 - 0.5) * sx, (y0 - 0.5) * sy, (y1 - 0.5) * sy,
                          -(z1 - 0.5) * sz, -(z0 - 0.5) * sz)
                a = self.plotter.add_mesh(pv.Box(bounds=bounds), color="yellow", pickable=True,
                                          show_edges=True, line_width=2, name="cand:%d" % c.cid, render=False)
                self.cand_actors[c.cid] = a
                self.actor_cid[id(a)] = c.cid
                continue
            sub, off = candidate_mask(case.cand_labels, c)
            r = mask_to_mesh(sub, off, case.spacing, step=1, smooth_sigma=0.6)
            if r is None:
                continue
            a = self.plotter.add_mesh(_polydata(*r), color="yellow", smooth_shading=True, pickable=True,
                                      name="cand:%d" % c.cid, render=False)
            self.cand_actors[c.cid] = a
            self.actor_cid[id(a)] = c.cid
        self.update_candidates()

    def update_candidates(self, *_):
        if not self.enabled or self.viewer.case is None:
            return
        cfg = self.viewer.cfg
        show = self.chk_cands.isChecked()
        show_rej = self.chk_rej.isChecked()
        for cid, a in self.cand_actors.items():
            c = self.viewer.case.cand_by_id(cid)
            if c is None:
                a.SetVisibility(False)
                continue
            vis = show and (show_rej or c.status != REJECTED)
            a.SetVisibility(bool(vis))
            col = cfg["selected_color"] if cid == self.viewer.selected else cfg["status_colors"][c.status]
            a.GetProperty().SetColor(*_rgb(col))
            if c.kind == "box":
                a.GetProperty().SetOpacity(0.15 if c.status == REJECTED else 0.35)
                a.GetProperty().SetEdgeColor(*_rgb(col))
            else:
                a.GetProperty().SetOpacity(0.5 if c.status == REJECTED else 1.0)
        self.plotter.render()

    def set_cursor(self, zyx):
        if not self.enabled or self.viewer.case is None:
            return
        if self.cursor_actor is not None:
            self.plotter.remove_actor(self.cursor_actor, render=False)
            self.cursor_actor = None
        if self.chk_cursor.isChecked():
            p = voxel_to_world(zyx, self.viewer.case.spacing)
            self.cursor_actor = self.plotter.add_mesh(pv.Sphere(radius=2.0, center=p), color="white",
                                                      pickable=False, name="cursor", render=False)
        self.plotter.render()

    # ---------------------------------------------------------------- camera
    def set_view(self, name="Anterior"):
        if not self.enabled:
            return
        d, up = VIEWS[name]
        self.plotter.view_vector(d, viewup=up)
        self.plotter.reset_camera()
        self.plotter.render()

    def focus_selected(self):
        if not self.enabled or not self.viewer.selected:
            return
        c = self.viewer.case.cand_by_id(self.viewer.selected)
        if c is None:
            return
        p = voxel_to_world(c.centroid_zyx, self.viewer.case.spacing)
        self.plotter.set_focus(p)
        self.plotter.render()

    def _picked(self, actor, *args):
        if actor is None:
            return
        cid = self.actor_cid.get(id(actor))
        if cid:
            self.candidatePicked.emit(cid)

    def close_plotter(self):
        if self.enabled and self.plotter is not None:
            self.plotter.close()
