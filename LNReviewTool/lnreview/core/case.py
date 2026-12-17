"""Everything loaded for one case: the CT, mask layers (TS masks, airway, imported ROIs) and candidates.

Mask layers are stored as a bounding box + boolean sub-block, so many full-size masks
(TotalSegmentator gives one file per structure) stay cheap in memory.
"""
import glob
import os
from dataclasses import dataclass, field

import numpy as np

from ..io.volume import read_mask, read_volume
from ..io.iroi import read_iroi, read_roi_y2005, roi_to_mask


@dataclass
class MaskLayer:
    name: str
    color: tuple                       # RGB 0-255
    bbox: tuple = None                 # (z0, z1, y0, y1, x0, x1) or None when empty
    sub: np.ndarray = None             # bool, shape of bbox
    visible: bool = True
    show_3d: bool = False
    kind: str = "mask"                 # mask | airway | roi
    source: str = ""                   # file the layer came from

    @classmethod
    def from_full(cls, name, full_mask, color, **kw):
        m = np.asarray(full_mask) > 0
        idx = [np.nonzero(m.any(axis=tuple(a for a in range(3) if a != ax)))[0] for ax in range(3)]
        if any(len(i) == 0 for i in idx):
            return cls(name=name, color=tuple(color), bbox=None, sub=None, **kw)
        bb = (idx[0][0], idx[0][-1] + 1, idx[1][0], idx[1][-1] + 1, idx[2][0], idx[2][-1] + 1)
        bb = tuple(int(v) for v in bb)
        sub = m[bb[0]:bb[1], bb[2]:bb[3], bb[4]:bb[5]].copy()
        return cls(name=name, color=tuple(color), bbox=bb, sub=sub, **kw)

    @property
    def empty(self):
        return self.sub is None

    @property
    def n_vox(self):
        return 0 if self.sub is None else int(self.sub.sum())

    def slice2d(self, axis, index, shape_zyx):
        """2D bool slice of the full volume along array axis (0=z, 1=y, 2=x), or None if empty there."""
        if self.sub is None:
            return None
        b = self.bbox
        lo, hi = b[2 * axis], b[2 * axis + 1]
        if index < lo or index >= hi:
            return None
        s = np.take(self.sub, index - lo, axis=axis)
        out_shape = [shape_zyx[a] for a in range(3) if a != axis]
        out = np.zeros(out_shape, bool)
        r = [(b[2 * a], b[2 * a + 1]) for a in range(3) if a != axis]
        out[r[0][0]:r[0][1], r[1][0]:r[1][1]] = s
        return out

    def contains(self, z, y, x):
        if self.sub is None:
            return False
        b = self.bbox
        if b[0] <= z < b[1] and b[2] <= y < b[3] and b[4] <= x < b[5]:
            return bool(self.sub[z - b[0], y - b[2], x - b[4]])
        return False


@dataclass
class CaseData:
    ct: object = None                              # io.volume.Volume
    layers: dict = field(default_factory=dict)     # name -> MaskLayer (insertion order = draw order)
    cand_labels: np.ndarray = None                 # uint16/uint32 zyx, 0 = none
    cands: list = field(default_factory=list)      # list[Candidate]
    cand_source: dict = field(default_factory=dict)   # how candidates were made (for the session file)
    model_output: np.ndarray = None                # model output as loaded (may be a sub-block), for re-thresholding
    model_output_kind: str = ""                    # prob | mask | labels
    model_output_offset: tuple = (0, 0, 0)         # (z, y, x) of model_output[0, 0, 0] in the CT grid
    model_output_scale: float = 1.0                # prob = value / scale (1000 for uint16 maps)
    cand_repr: str = "mask"                        # candidates shown/exported as their mask or their box
    case_id: str = ""

    @property
    def shape(self):
        return self.ct.array.shape

    @property
    def spacing(self):
        return self.ct.spacing

    def cand_by_id(self, cid):
        for c in self.cands:
            if c.cid == cid:
                return c
        return None

    def add_layer(self, layer):
        # keep names unique
        base, k = layer.name, 2
        while layer.name in self.layers:
            layer.name = "%s (%d)" % (base, k)
            k += 1
        self.layers[layer.name] = layer
        return layer


def load_ct(path):
    vol = read_volume(path)
    if vol.array.dtype != np.int16 and np.issubdtype(vol.array.dtype, np.integer):
        if vol.array.min() >= -32768 and vol.array.max() <= 32767:
            vol.array = vol.array.astype(np.int16)
    return CaseData(ct=vol, case_id=_guess_case_id(path))


def _guess_case_id(path):
    base = os.path.basename(path)
    for ext in (".nii.gz", ".nii", ".hdr", ".img", ".mha", ".mhd"):
        if base.lower().endswith(ext):
            base = base[: -len(ext)]
    if base.lower() in ("ct", "image", "img"):
        base = os.path.basename(os.path.dirname(os.path.abspath(path)))
    return base


def mask_layer_from_file(path, shape, name=None, color=(255, 128, 0), **kw):
    arr = read_mask(path, shape)
    nm = name or os.path.basename(path).split(".")[0]
    return MaskLayer.from_full(nm, arr > 0, color, source=path, **kw)


def ts_files(ts_dir):
    """structure name -> path for every mask in a TotalSegmentator output folder."""
    out = {}
    for p in sorted(glob.glob(os.path.join(ts_dir, "*.nii.gz")) + glob.glob(os.path.join(ts_dir, "*.nii"))):
        out[os.path.basename(p).split(".")[0]] = p
    return out


def union_layer(paths, shape, name, color, **kw):
    """One layer from the union of several mask files (e.g. trachea + lung_airways)."""
    m = None
    for p in paths:
        a = read_mask(p, shape) > 0
        m = a if m is None else (m | a)
    if m is None:
        return None
    return MaskLayer.from_full(name, m, color, source=";".join(paths), **kw)


def roi_layers_from_file(path, shape, kind="roi"):
    """Layers from a VNS .iroi (one per ROI) or .roi (airway tree first, then planning ROIs)."""
    layers = []
    if path.lower().endswith(".iroi"):
        for i, r in enumerate(read_iroi(path)):
            nm = r.name or "ROI-%d" % (i + 1)
            layers.append(MaskLayer.from_full(nm, roi_to_mask(r, shape), r.color, kind=kind, source=path))
    else:
        tree, _ext, rois = read_roi_y2005(path)
        if len(tree.voxels):
            layers.append(MaskLayer.from_full("VNS airway tree", roi_to_mask(tree, shape), (230, 200, 150),
                                              kind="airway", show_3d=True, source=path))
        for i, r in enumerate(rois):
            nm = r.name or "ROI-%d" % (i + 1)
            layers.append(MaskLayer.from_full(nm, roi_to_mask(r, shape), r.color, kind=kind, source=path))
    return layers
