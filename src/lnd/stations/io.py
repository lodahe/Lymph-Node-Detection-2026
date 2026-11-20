"""Load the CT and the TotalSegmentator masks of one case, cropped to the thorax."""
import os

import numpy as np
import SimpleITK as sitk

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RAW = os.path.join(ROOT, "data", "raw", "mipl_hr")
TS = os.path.join(ROOT, "data", "processed", "totalseg")

# masks the station rules read (name in data/processed/totalseg/<case>/)
NEEDED = [
    "thoracic_cavity", "mediastinum", "pericardium",
    "trachea", "lung_airways", "esophagus", "aorta", "superior_vena_cava",
    "brachiocephalic_vein_left", "brachiocephalic_vein_right", "pulmonary_vein", "lung_arteries",
    "sternum",
    "lung_upper_lobe_left", "lung_lower_lobe_left",
    "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right",
] + ["vertebrae_T%d" % i for i in range(1, 13)]


class Case(object):
    """Arrays are zyx, cropped to `bbox` (in full-volume voxel indices)."""

    def __init__(self, case_id, ct, masks, spacing, bbox, full_shape, ref_image):
        self.case_id = case_id
        self.ct = ct
        self.m = masks
        self.sp = spacing            # (x, y, z) mm
        self.bbox = bbox             # ((z0,z1),(y0,y1),(x0,x1))
        self.full_shape = full_shape
        self.ref = ref_image         # SimpleITK image of the full CT (geometry only)

    @property
    def spz(self):
        """spacing in array order (z, y, x)"""
        return (self.sp[2], self.sp[1], self.sp[0])

    def mm(self, n_mm, axis):
        """mm -> voxels along array axis 0=z, 1=y, 2=x"""
        return int(round(n_mm / self.spz[axis]))

    def get(self, name):
        m = self.m.get(name)
        return m if m is not None else np.zeros(self.ct.shape, bool)

    def uncrop(self, arr, fill=0):
        out = np.full(self.full_shape, fill, arr.dtype)
        (z0, z1), (y0, y1), (x0, x1) = self.bbox
        out[z0:z1, y0:y1, x0:x1] = arr
        return out


def _read(path):
    return sitk.GetArrayFromImage(sitk.ReadImage(path)) > 0


def load_case(case_id, raw_dir=RAW, ts_dir=TS, margin_mm=15, with_ln=True):
    """CT + TS masks cropped to the bbox of thoracic_cavity | mediastinum (+ margin)."""
    img = sitk.ReadImage(os.path.join(raw_dir, case_id, "ct.nii.gz"))
    sp = img.GetSpacing()
    full = sitk.GetArrayFromImage(img)
    shape = full.shape
    d = os.path.join(ts_dir, case_id)
    roi = _read(os.path.join(d, "thoracic_cavity.nii.gz")) | _read(os.path.join(d, "mediastinum.nii.gz"))
    idx = np.nonzero(roi)
    spz = (sp[2], sp[1], sp[0])
    bbox = []
    for a in range(3):
        mg = int(round(margin_mm / spz[a]))
        bbox.append((max(0, int(idx[a].min()) - mg), min(shape[a], int(idx[a].max()) + 1 + mg)))
    del roi, idx
    sl = tuple(slice(a, b) for a, b in bbox)
    ct = full[sl].astype(np.int16)
    del full
    masks = {}
    for n in NEEDED:
        p = os.path.join(d, n + ".nii.gz")
        if os.path.exists(p):
            a = _read(p)
            assert a.shape == shape, (n, a.shape, shape)
            masks[n] = a[sl].copy()
            del a
    if with_ln:
        p = os.path.join(raw_dir, case_id, "ln_mask.nii.gz")
        if os.path.exists(p):
            masks["ln"] = _read(p)[sl].copy()
    return Case(case_id, ct, masks, sp, tuple(bbox), shape, img)
