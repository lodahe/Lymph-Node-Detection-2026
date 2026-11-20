"""Case loading for LNDetection_2026.

Reads data/raw/mipl_hr/<case>/ when it has been built. Until then it falls back to
the legacy LND-code masks and attaches the true spacing from data/meta/spacing.csv,
so the statistics are always computed in mm.

Arrays are returned in SimpleITK order (z, y, x); spacing is returned as (x, y, z).
"""
import csv
import os

import numpy as np
import SimpleITK as sitk

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "data", "raw", "mipl_hr")
META = os.path.join(ROOT, "data", "meta")
DEFAULT_LEGACY = "E:/Users/yzh5474/LND-code"

# Same CT scanned once, annotated twice -> one patient.
PATIENT_GROUPS = {"20349_3_29": "P_20349_3_29", "21405_66": "P_20349_3_29"}


def patient_group(case):
    return PATIENT_GROUPS.get(case, "P_" + case)


def load_spacing_table():
    sp = {}
    for fn in ("spacing.csv", "spacing_manual.csv"):
        p = os.path.join(META, fn)
        if not os.path.exists(p):
            continue
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                if all((r.get(k) or "").strip() for k in ("sx_mm", "sy_mm", "sz_mm")):
                    sp[r["case_id"]] = (float(r["sx_mm"]), float(r["sy_mm"]), float(r["sz_mm"]))
    return sp


def list_cases(legacy=DEFAULT_LEGACY):
    """Cases with known spacing. Uses data/raw when present, else the spacing table."""
    built = sorted(d for d in os.listdir(RAW)
                   if os.path.isdir(os.path.join(RAW, d))) if os.path.isdir(RAW) else []
    return built if built else sorted(load_spacing_table())


def _legacy_paths(legacy, case):
    d = os.path.join(legacy, "LND", "dataset", case)
    if os.path.isdir(d):
        return {"ct": os.path.join(d, "img.nii.gz"), "ln": os.path.join(d, "mask.nii.gz"),
                "thorax": os.path.join(d, "thor.nii.gz")}
    d = os.path.join(legacy, "LNDatabase", case)
    return {"ct": os.path.join(d, "Image", case + ".nii.gz"),
            "ln": os.path.join(d, "ROI", case + "_mask.nii.gz"),
            "thorax": os.path.join(d, "Thoracic", case + "_thoracic.nii.gz")}


def case_paths(case, legacy=DEFAULT_LEGACY):
    """Return file paths and where they come from ('raw' or 'legacy')."""
    d = os.path.join(RAW, case)
    raw = {"ct": os.path.join(d, "ct.nii.gz"), "ln": os.path.join(d, "ln_mask.nii.gz"),
           "thorax": os.path.join(d, "thorax_mask.nii.gz")}
    if all(os.path.exists(p) for p in raw.values()):
        return raw, "raw"
    return _legacy_paths(legacy, case), "legacy"


def read(path, spacing=None, binary=False):
    """Read an image -> (array zyx, spacing xyz). spacing overrides a wrong legacy header."""
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img)
    if binary:
        arr = arr > 0
    return arr, tuple(spacing) if spacing is not None else img.GetSpacing()


def load_masks(case, legacy=DEFAULT_LEGACY, spacing_table=None):
    """LN mask, thorax mask (bool, zyx) and spacing (xyz) for one case."""
    paths, src = case_paths(case, legacy)
    sp = None
    if src == "legacy":
        spacing_table = spacing_table or load_spacing_table()
        if case not in spacing_table:
            raise KeyError("no spacing for %s" % case)
        sp = spacing_table[case]
    ln, sp = read(paths["ln"], sp, binary=True)
    th, _ = read(paths["thorax"], sp, binary=True)
    return ln, th, sp, src


def write_like(arr, spacing, path, pixel_type, origin=(0.0, 0.0, 0.0)):
    """Write a zyx array with the given (x,y,z) spacing and origin, identity direction."""
    img = sitk.Cast(sitk.GetImageFromArray(arr), pixel_type)
    img.SetSpacing(tuple(float(s) for s in spacing))
    img.SetOrigin(tuple(float(o) for o in origin))
    img.SetDirection((1, 0, 0, 0, 1, 0, 0, 0, 1))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sitk.WriteImage(img, path, True)
