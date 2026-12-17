"""VNS ROI files: .iroi (read/write) and .roi (read; used for the airway tree).

Format, from Modules/mvnKernel/mvnROITools.cpp (_ReadROIY2005 / _WriteROIY2005), little-endian:

.iroi file = int16 n_rois, then n_rois ROI records
.roi  file = TREE record, EXTTREE record, int16 n_rois, then n_rois ROI records

ROI record
    int32   name_length      polygon-file name length (incl. '\\0'); +1024 when the record has
                             a name/description block (always set for planning ROIs)
    bytes   polygon file name (name_length bytes, '\\0'-terminated), usually empty
    int16x3 min index (x, y, z)
    int16x3 max index (x, y, z)
    int32   n_voxels
    int16x3 voxel index (x, y, z), n_voxels times
    int16   flags            bit0 visible, bit1 solid, bit2 pickable, bit3 obstacle, bit4 confirmed, ...
    uint8x3 color (R, G, B)
    float32 opacity
    [if description block]
    int32   roi name length, int32 description length, name bytes, description bytes

Voxel indices are VNS voxel indices: x = column, y = row, z = slice, i.e. array[z, y, x].
"""
import struct
from dataclasses import dataclass, field

import numpy as np

FLAG_VISIBLE = 1
FLAG_SOLID = 2
FLAG_PICKABLE = 4
FLAG_OBSTACLE = 8
FLAG_CONFIRMED = 16

DEFAULT_COLOR = (0, 170, 255)   # as in the LNSPlanner sample file
DEFAULT_OPACITY = 0.5
_DESC_BIT = 1024


@dataclass
class RoiRecord:
    name: str = ""
    voxels: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.int32))   # (N, 3) as (x, y, z)
    color: tuple = DEFAULT_COLOR
    opacity: float = DEFAULT_OPACITY
    flags: int = FLAG_VISIBLE
    description: str = ""
    poly_filename: str = ""
    has_description: bool = True
    min_index: tuple = None      # (x, y, z); computed from voxels when None
    max_index: tuple = None

    def bounds(self):
        if self.min_index is not None and self.max_index is not None:
            return tuple(self.min_index), tuple(self.max_index)
        if len(self.voxels) == 0:
            return (0, 0, 0), (0, 0, 0)
        return tuple(int(v) for v in self.voxels.min(0)), tuple(int(v) for v in self.voxels.max(0))


class _Reader(object):
    def __init__(self, data):
        self.d, self.p = data, 0

    def take(self, fmt):
        v = struct.unpack_from("<" + fmt, self.d, self.p)
        self.p += struct.calcsize("<" + fmt)
        return v if len(v) > 1 else v[0]

    def raw(self, n):
        b = self.d[self.p:self.p + n]
        if len(b) != n:
            raise ValueError("Unexpected end of ROI file")
        self.p += n
        return b

    def eof(self):
        return self.p >= len(self.d)


def _text(b):
    return b.split(b"\0", 1)[0].decode("latin-1")


def _read_record(r):
    name_len = r.take("i")
    has_desc = (name_len & _DESC_BIT) > 0
    if name_len >= _DESC_BIT:
        name_len -= _DESC_BIT
    poly = _text(r.raw(name_len)) if name_len > 0 else ""
    mn = r.take("3h")
    mx = r.take("3h")
    n = r.take("i")
    vox = np.frombuffer(r.raw(6 * n), dtype="<i2").reshape(n, 3).astype(np.int32)
    flags = r.take("h")
    color = r.take("3B")
    opacity = r.take("f")
    name, desc = "", ""
    if has_desc:
        nl, dl = r.take("i"), r.take("i")
        name = _text(r.raw(nl)) if nl > 0 else ""
        desc = _text(r.raw(dl)) if dl > 0 else ""
    return RoiRecord(name=name, voxels=vox, color=tuple(color), opacity=float(opacity), flags=int(flags),
                     description=desc, poly_filename=poly, has_description=has_desc,
                     min_index=tuple(mn), max_index=tuple(mx))


def _write_record(out, roi, force_tree=False):
    has_desc = roi.has_description and not force_tree
    poly = roi.poly_filename.encode("latin-1")
    name_len = len(poly) + 1 if poly else 0
    if has_desc:
        name_len += _DESC_BIT
    out += struct.pack("<i", name_len)
    if poly:
        out += poly + b"\0"
    mn, mx = roi.bounds()
    vox = np.asarray(roi.voxels)
    if vox.size and (vox.min() < -32768 or vox.max() > 32767):
        raise ValueError("Voxel index out of int16 range in ROI %r" % roi.name)
    out += struct.pack("<3h", *mn) + struct.pack("<3h", *mx)
    out += struct.pack("<i", len(vox))
    out += np.ascontiguousarray(vox, dtype="<i2").tobytes()
    out += struct.pack("<h", int(roi.flags))
    out += struct.pack("<3B", *(int(c) for c in roi.color))
    out += struct.pack("<f", float(roi.opacity))
    if has_desc:
        nm, ds = roi.name.encode("latin-1"), roi.description.encode("latin-1")
        out += struct.pack("<ii", len(nm), len(ds)) + nm + ds


def read_iroi(path):
    """Read a .iroi file -> list of RoiRecord."""
    with open(path, "rb") as f:
        r = _Reader(f.read())
    n = r.take("h")
    rois = [_read_record(r) for _ in range(n)]
    if not r.eof():
        raise ValueError("%d trailing bytes after %d ROIs in %s" % (len(r.d) - r.p, n, path))
    return rois


def write_iroi(path, rois):
    """Write ROIs to a .iroi file (the format LNSPlanner's ROI tool imports)."""
    if len(rois) > 32767:
        raise ValueError("Too many ROIs for one .iroi file")
    out = bytearray(struct.pack("<h", len(rois)))
    for roi in rois:
        _write_record(out, roi)
    with open(path, "wb") as f:
        f.write(out)


def read_roi_y2005(path):
    """Read an old-style .roi file -> (tree, exttree, [planning ROIs]). The tree is the airway tree."""
    with open(path, "rb") as f:
        r = _Reader(f.read())
    tree, ext = _read_record(r), _read_record(r)
    rois = []
    if not r.eof():
        n = r.take("h")
        rois = [_read_record(r) for _ in range(n)]
    return tree, ext, rois


def roi_from_mask(mask_zyx, name, color=DEFAULT_COLOR, opacity=DEFAULT_OPACITY, flags=FLAG_VISIBLE,
                  description="", offset_zyx=(0, 0, 0)):
    """Build a RoiRecord from a boolean mask (optionally a sub-block starting at offset_zyx).
    Voxels are written in slice-row-column order (x fastest), as VNS does."""
    idx = np.argwhere(mask_zyx) + np.asarray(offset_zyx)        # (z, y, x), lexicographic order
    vox = idx[:, ::-1].astype(np.int32)                           # -> (x, y, z)
    return RoiRecord(name=name, voxels=vox, color=tuple(color), opacity=opacity, flags=flags,
                     description=description)


def roi_to_mask(roi, shape_zyx):
    """Rasterize a RoiRecord onto a (z, y, x) grid. Voxels outside the grid are dropped."""
    m = np.zeros(shape_zyx, bool)
    v = np.asarray(roi.voxels)
    if len(v) == 0:
        return m
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    ok = (x >= 0) & (y >= 0) & (z >= 0) & (z < shape_zyx[0]) & (y < shape_zyx[1]) & (x < shape_zyx[2])
    m[z[ok], y[ok], x[ok]] = True
    return m
