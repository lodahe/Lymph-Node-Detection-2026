"""Read CT volumes and masks without changing the voxel order.

Supported inputs
- NIfTI / MetaImage (.nii, .nii.gz, .mha, .mhd) through SimpleITK. The voxel array is taken
  as stored; the direction matrix is NOT applied. The project's raw NIfTIs (identity direction,
  origin 0) and the TotalSegmentator masks put back on that geometry are already in VNS order.
- Analyze 7.5 (.hdr + .img), the format VNS uses, read directly from the header so that no
  library can flip an axis on the way in.

Arrays are returned as numpy (z, y, x); spacing as (x, y, z) mm.
"""
import os
import struct
import warnings
from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk

# Analyze 7.5 datatype codes -> numpy dtype (byte order added at read time)
_ANALYZE_DTYPES = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8", 256: "i1", 512: "u2", 768: "u4"}

_IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
_VNS_DIR = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0)   # used only for the TotalSegmentator input copy


@dataclass
class Volume:
    array: np.ndarray        # (z, y, x)
    spacing: tuple           # (x, y, z) mm
    path: str = ""

    @property
    def shape(self):
        return self.array.shape

    @property
    def spacing_zyx(self):
        return (self.spacing[2], self.spacing[1], self.spacing[0])


def _is_analyze(path):
    p = path.lower()
    return p.endswith(".hdr") or p.endswith(".img")


def read_analyze(path):
    """Read an Analyze 7.5 .hdr/.img pair -> (array zyx, spacing xyz)."""
    base = path[:-4]
    hdr, img = base + ".hdr", base + ".img"
    with open(hdr, "rb") as f:
        h = f.read(348)
    if len(h) < 348:
        raise ValueError("Header too short: %s" % hdr)
    endian = "<" if struct.unpack("<i", h[0:4])[0] == 348 else ">"
    if struct.unpack(endian + "i", h[0:4])[0] != 348:
        raise ValueError("Not an Analyze header (sizeof_hdr != 348): %s" % hdr)
    dim = struct.unpack(endian + "8h", h[40:56])
    datatype = struct.unpack(endian + "h", h[70:72])[0]
    pixdim = struct.unpack(endian + "8f", h[76:108])
    vox_offset = int(struct.unpack(endian + "f", h[108:112])[0])
    nx, ny, nz = dim[1], dim[2], max(1, dim[3])
    if datatype not in _ANALYZE_DTYPES:
        raise ValueError("Unsupported Analyze datatype %d in %s" % (datatype, hdr))
    dt = np.dtype(endian + _ANALYZE_DTYPES[datatype])
    arr = np.fromfile(img, dtype=dt, count=nx * ny * nz, offset=vox_offset)
    if arr.size != nx * ny * nz:
        raise ValueError("Image file %s is shorter than the header says" % img)
    arr = arr.reshape(nz, ny, nx).astype(dt.newbyteorder("="), copy=False)
    spacing = tuple(float(abs(s)) if s else 1.0 for s in pixdim[1:4])
    return arr, spacing


def _read_sitk(path):
    img = sitk.ReadImage(path)
    d = tuple(round(v, 6) for v in img.GetDirection())
    if d not in (_IDENTITY, _VNS_DIR):
        warnings.warn("%s has a non-identity direction %s; the voxel array is used as stored "
                      "(no reorientation)." % (os.path.basename(path), d))
    return sitk.GetArrayFromImage(img), tuple(float(s) for s in img.GetSpacing())


def read_volume(path):
    """Read a CT (or any scalar volume) -> Volume."""
    arr, sp = read_analyze(path) if _is_analyze(path) else _read_sitk(path)
    if arr.ndim != 3:
        raise ValueError("%s is not a 3D volume (shape %s)" % (path, arr.shape))
    return Volume(arr, sp, path)


def _read_numpy(path):
    """.npy / .npz (first array, or the one named 'mask' / 'label' / 'prob'), assumed (z, y, x)."""
    if path.lower().endswith(".npy"):
        return np.load(path, allow_pickle=False)
    with np.load(path, allow_pickle=False) as z:
        for k in ("mask", "label", "labels", "prob", "seg"):
            if k in z.files:
                return z[k]
        return z[z.files[0]]


def read_mask(path, ref_shape=None):
    """Read a mask/label/probability volume -> array zyx (dtype kept). Checks the grid matches ref_shape.
    Formats: NIfTI, MetaImage, NRRD and other SimpleITK formats, Analyze .hdr, NumPy .npy/.npz (z, y, x)."""
    if path.lower().endswith((".npy", ".npz")):
        arr = _read_numpy(path)
    else:
        arr, _ = read_analyze(path) if _is_analyze(path) else _read_sitk(path)
    if arr.ndim > 3:
        arr = np.squeeze(arr)          # e.g. (1, z, y, x) from a network output
    if arr.ndim != 3:
        raise ValueError("%s is not a 3D volume (shape %s)" % (os.path.basename(path), arr.shape))
    if ref_shape is not None and tuple(arr.shape) != tuple(ref_shape):
        raise ValueError("%s has shape %s (z,y,x) but the CT is %s. Masks must be on the CT voxel grid."
                         % (os.path.basename(path), arr.shape, tuple(ref_shape)))
    return arr


def write_like(arr_zyx, spacing_xyz, path, pixel_type=None):
    """Write a zyx array with the given spacing, origin 0 and identity direction (project convention)."""
    img = sitk.GetImageFromArray(arr_zyx)
    if pixel_type is not None:
        img = sitk.Cast(img, pixel_type)
    img.SetSpacing(tuple(float(s) for s in spacing_xyz))
    img.SetOrigin((0.0, 0.0, 0.0))
    img.SetDirection(_IDENTITY)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sitk.WriteImage(img, path, True)
