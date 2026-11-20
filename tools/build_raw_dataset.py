"""Build data/raw/mipl_hr from the legacy LND-code folder, with correct voxel spacing.

For each case, on the ORIGINAL voxel grid:
    ct.nii.gz           int16  full CT
    thorax_mask.nii.gz  uint8  thoracic-cavity mask (0/1)
    ct_thorax.nii.gz    int16  CT inside the thorax, -1024 HU outside
    ln_mask.nii.gz      uint8  lymph-node mask (0/1)

The legacy NIfTIs have correct voxel values but a wrong 1x1x1 mm header.
This script re-attaches the true spacing from data/meta/spacing.csv
(+ data/meta/spacing_manual.csv). Cases without spacing are skipped and
marked 'pending_spacing' in data/meta/cases.csv -- never written with a guess.

Geometry: origin (0,0,0), identity direction, raw Analyze voxel order (as VNS).

The legacy folder is only READ. Everything is written under this project's data/.

Usage (run from LNDetection_2026, in your conda env):
    python tools/build_raw_dataset.py
    python tools/build_raw_dataset.py --legacy E:/Users/yzh5474/LND-code
    python tools/build_raw_dataset.py --cases 20349_3_11 21405_3 --overwrite
"""
import argparse
import csv
import datetime
import os
import sys

import numpy as np
import SimpleITK as sitk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "raw", "mipl_hr")
META = os.path.join(ROOT, "data", "meta")
DEFAULT_LEGACY = "E:/Users/yzh5474/LND-code"

# Same CT, two different LN annotations -> one patient (keep in the same fold).
PATIENT_GROUPS = {"20349_3_29": "P_20349_3_29", "21405_66": "P_20349_3_29"}
AIR = -1024


def source_paths(legacy, case):
    """Prefer LND/dataset (newest masks); fall back to LNDatabase."""
    d = os.path.join(legacy, "LND", "dataset", case)
    if os.path.isdir(d):
        return {"ct": os.path.join(d, "img.nii.gz"),
                "ln": os.path.join(d, "mask.nii.gz"),
                "thorax": os.path.join(d, "thor.nii.gz"),
                "src": "LND-code/LND/dataset"}
    d = os.path.join(legacy, "LNDatabase", case)
    if os.path.isdir(d):
        return {"ct": os.path.join(d, "Image", case + ".nii.gz"),
                "ln": os.path.join(d, "ROI", case + "_mask.nii.gz"),
                "thorax": os.path.join(d, "Thoracic", case + "_thoracic.nii.gz"),
                "src": "LND-code/LNDatabase"}
    return None


def all_cases(legacy):
    names = set()
    for sub in (("LND", "dataset"), ("LNDatabase",)):
        base = os.path.join(legacy, *sub)
        if os.path.isdir(base):
            names.update(n for n in os.listdir(base)
                         if os.path.isdir(os.path.join(base, n)) and not n.startswith("."))
    return sorted(names)


def load_spacing():
    sp = {}
    for fn in ("spacing.csv", "spacing_manual.csv"):  # manual entries override
        p = os.path.join(META, fn)
        if not os.path.exists(p):
            continue
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                if not all((r.get(k) or "").strip() for k in ("sx_mm", "sy_mm", "sz_mm")):
                    continue  # not filled in yet
                sp[r["case_id"]] = {
                    "size": (int(r["nx"]), int(r["ny"]), int(r["nz"])),
                    "spacing": (float(r["sx_mm"]), float(r["sy_mm"]), float(r["sz_mm"])),
                    "source": r.get("source") or fn,
                }
    return sp


def with_geometry(arr, spacing, pixel_type):
    img = sitk.Cast(sitk.GetImageFromArray(arr), pixel_type)
    img.SetSpacing(spacing)
    img.SetOrigin((0.0, 0.0, 0.0))
    img.SetDirection((1, 0, 0, 0, 1, 0, 0, 0, 1))
    return img


def build_case(paths, case, sp, overwrite):
    out_dir = os.path.join(OUT, case)
    outs = {k: os.path.join(out_dir, k + ".nii.gz")
            for k in ("ct", "thorax_mask", "ct_thorax", "ln_mask")}
    spacing = sp["spacing"]
    if not overwrite and all(os.path.exists(p) for p in outs.values()):
        # already built: just (re)compute the stats from the outputs
        ln_img = sitk.ReadImage(outs["ln_mask"])
        ln = sitk.GetArrayFromImage(ln_img) > 0
        th = sitk.GetArrayFromImage(sitk.ReadImage(outs["thorax_mask"])) > 0
        status = "exists"
    else:
        for k in ("ct", "ln", "thorax"):
            if not os.path.exists(paths[k]):
                raise FileNotFoundError(paths[k])
        ct_img = sitk.ReadImage(paths["ct"])
        if tuple(ct_img.GetSize()) != sp["size"]:
            raise ValueError("grid mismatch: source %s vs spacing table %s" % (ct_img.GetSize(), sp["size"]))
        ct = sitk.GetArrayFromImage(ct_img).astype(np.int16)  # (z, y, x)
        ln = sitk.GetArrayFromImage(sitk.ReadImage(paths["ln"])) > 0
        th = sitk.GetArrayFromImage(sitk.ReadImage(paths["thorax"])) > 0
        if ln.shape != ct.shape or th.shape != ct.shape:
            raise ValueError("shape mismatch ct %s ln %s thorax %s" % (ct.shape, ln.shape, th.shape))

        os.makedirs(out_dir, exist_ok=True)
        sitk.WriteImage(with_geometry(ct, spacing, sitk.sitkInt16), outs["ct"], True)
        sitk.WriteImage(with_geometry(th.astype(np.uint8), spacing, sitk.sitkUInt8), outs["thorax_mask"], True)
        sitk.WriteImage(with_geometry(np.where(th, ct, AIR).astype(np.int16), spacing, sitk.sitkInt16),
                        outs["ct_thorax"], True)
        ln_img = with_geometry(ln.astype(np.uint8), spacing, sitk.sitkUInt8)
        sitk.WriteImage(ln_img, outs["ln_mask"], True)
        status = "built"

    cc = sitk.ConnectedComponent(ln_img, True)  # 26-connectivity
    n_cc = int(sitk.GetArrayFromImage(cc).max())
    zz, yy, xx = np.nonzero(th)
    n_ln = int(ln.sum())
    n_out = int((ln & ~th).sum())
    return status, {
        "n_ln_components": n_cc,
        "ln_volume_mm3": round(n_ln * spacing[0] * spacing[1] * spacing[2], 1),
        "ln_frac_outside_thorax": round(n_out / n_ln, 4) if n_ln else 0,
        "thorax_bbox_xyz": " ".join(map(str, [xx.min(), yy.min(), zz.min(), xx.max(), yy.max(), zz.max()])),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--legacy", default=DEFAULT_LEGACY, help="path to the old LND-code folder (read-only)")
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if not os.path.isdir(args.legacy):
        sys.exit("Legacy folder not found: %s" % args.legacy)

    spacing = load_spacing()
    cases = args.cases or all_cases(args.legacy)
    os.makedirs(OUT, exist_ok=True)
    table_path = os.path.join(META, "cases.csv")
    table = {}
    if os.path.exists(table_path):
        with open(table_path, newline="") as f:
            table = {r["case_id"]: r for r in csv.DictReader(f)}

    log = open(os.path.join(META, "build_log.txt"), "a")
    log.write("\n=== %s  legacy=%s  cases=%d\n" % (datetime.datetime.now().isoformat(timespec="seconds"),
                                                   args.legacy, len(cases)))
    for i, case in enumerate(cases, 1):
        paths = source_paths(args.legacy, case)
        row = dict(table.get(case, {}))
        row.update({"case_id": case,
                    "patient_group": PATIENT_GROUPS.get(case, "P_" + case),
                    "source": paths["src"] if paths else ""})
        if paths is None:
            row["status"] = "missing_source"
        elif case not in spacing:
            row["status"] = "pending_spacing"
        else:
            sp = spacing[case]
            row.update({"nx": sp["size"][0], "ny": sp["size"][1], "nz": sp["size"][2],
                        "sx_mm": sp["spacing"][0], "sy_mm": sp["spacing"][1], "sz_mm": sp["spacing"][2],
                        "spacing_source": sp["source"]})
            try:
                status, stats = build_case(paths, case, sp, args.overwrite)
                row.update(stats)
                if status == "built" or not row.get("status", "").startswith("ok"):
                    row["status"] = "ok"
            except Exception as e:
                row["status"] = "error: %s" % e
        table[case] = row
        msg = "[%d/%d] %s -> %s" % (i, len(cases), case, row["status"])
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    cols = ["case_id", "status", "patient_group", "source", "nx", "ny", "nz", "sx_mm", "sy_mm", "sz_mm",
            "spacing_source", "n_ln_components", "ln_volume_mm3", "ln_frac_outside_thorax", "thorax_bbox_xyz"]
    with open(table_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for c in sorted(table):
            w.writerow(table[c])
    log.close()
    print("Wrote", table_path)


if __name__ == "__main__":
    main()
