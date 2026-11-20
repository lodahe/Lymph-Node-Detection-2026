"""Station rules: split the candidate node tissue into IASLC stations.

Candidate tissue = (TS mediastinum + a 15 mm shell around the main / lobar bronchi)
                   with HU > -500, minus airways, great vessels, central PA, pulmonary veins,
                   oesophagus, pericardium, sternum and vertebrae.
Each tissue voxel gets at most one station; the first rule that matches wins (order below).
Stations 1, 9 and 12-14 are not made (no reliable landmark / tissue mask from TS yet); see SKIPPED.
"""
import json
import os

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

from . import io
from .landmarks import find_landmarks

STATIONS = ["1R", "1L", "2R", "2L", "3a", "3p", "4R", "4L", "5", "6", "7", "8", "10R", "10L", "11R", "11L"]
STATION_IDS = {s: i + 1 for i, s in enumerate(STATIONS)}
SKIPPED = {"1R/1L": "low cervical: TS mediastinum stops at the lung apex; neck tissue cannot be told from muscle/thyroid with the current TS structures",
           "9": "pulmonary ligament: no TS landmark for the inferior pulmonary ligament",
           "12-14": "lobar/segmental/subsegmental: intrapulmonary, not reliable from TS"}
EXCLUDE = ["aorta", "superior_vena_cava", "brachiocephalic_vein_left", "brachiocephalic_vein_right",
           "pulmonary_vein", "esophagus", "pericardium", "sternum"] + ["vertebrae_T%d" % i for i in range(1, 13)]
HILAR_MM = 15.0       # shell around main / lobar bronchi used for 10 and 11
PARAOESO_MM = 15.0    # station 8: within this distance of the oesophagus
AP_LATERAL_MM = 15.0  # station 5 (AP window) starts this far left of the left tracheal / LMB wall


def _near(points, shape, spz, r_mm):
    """bool mask of voxels within r_mm of a set of (z,y,x) points (EDT in a sub-box)."""
    out = np.zeros(shape, bool)
    if points is None or len(points) == 0:
        return out
    p = np.asarray(points, int)
    pad = [int(np.ceil(r_mm / s)) + 1 for s in spz]
    lo = np.maximum(p.min(0) - pad, 0)
    hi = np.minimum(p.max(0) + pad + 1, shape)
    sub = np.ones(tuple(hi - lo), bool)
    q = p - lo
    sub[tuple(q.T)] = False
    d = ndi.distance_transform_edt(sub, sampling=spz)
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = d <= r_mm
    return out


def _near_mask(mask, spz, r_mm):
    idx = np.argwhere(mask)
    return _near(idx, mask.shape, spz, r_mm) if len(idx) else np.zeros(mask.shape, bool)


def _x_of_path(path, z):
    """x (and y) of a centreline path at slice z (nearest point in z)."""
    i = int(np.argmin(np.abs(path[:, 0] - z)))
    return int(path[i, 2]), int(path[i, 1])


def build_station_map(case_id, raw_dir=io.RAW, ts_dir=io.TS, case=None):
    c = case if case is not None else io.load_case(case_id, raw_dir, ts_dir)
    L, tree, paths = find_landmarks(c)
    shp, spz = c.ct.shape, c.spz

    airway = ndi.binary_dilation(c.get("lung_airways") | c.get("trachea"), iterations=1)
    excl = airway | L["_pa"] | c.get("lung_arteries") & ndi.binary_dilation(c.get("mediastinum"), iterations=3)
    for n in EXCLUDE:
        excl |= c.get(n)
    med = c.get("mediastinum")
    cav = c.get("thoracic_cavity") | med
    bron = [paths[k] for k in ("RMB", "BI", "LMB", "RUL", "RML", "RLL", "LUL", "LLL") if k in paths]
    bron = np.concatenate(bron) if bron else None
    hilar = _near(bron, shp, spz, HILAR_MM) & cav
    tissue = (med | hilar) & (c.ct > -500) & ~excl
    near_eso = _near_mask(c.get("esophagus"), spz, PARAOESO_MM)
    near = {k: _near(paths[k], shp, spz, HILAR_MM) for k in ("RMB", "BI", "LMB") if k in paths}
    for side, ks in (("R_lobar", ("RUL", "RML", "RLL")), ("L_lobar", ("LUL", "LLL"))):
        pts = [paths[k] for k in ks if k in paths]
        near[side] = _near(np.concatenate(pts), shp, spz, HILAR_MM) if pts else np.zeros(shp, bool)

    vessels_front = c.get("aorta") | c.get("superior_vena_cava") | c.get("brachiocephalic_vein_left") | c.get("brachiocephalic_vein_right")
    ao = c.get("aorta")
    W = L["_trachea_walls"]
    lab = np.zeros(shp, np.uint8)
    Y, X = np.mgrid[0:shp[1], 0:shp[2]]
    zc, z4r, z4l = L["z_carina"], L["z_4R_bottom"], L["z_4L_bottom"]
    z2r, zat, zab = L["z_2R_bottom"], L["z_arch_top"], L["z_arch_bottom"] or L["z_arch_top"]
    z7b = L["z_7_bottom"]
    # station 8 stops at the diaphragm ~ lowest slice of the pericardium
    zp = np.nonzero(c.get("pericardium").any(axis=(1, 2)))[0]
    z8b = int(zp.max()) if zp.size else L["z_last_lung"]
    L["z_8_bottom"] = z8b
    case_skipped = {}
    have_r, have_l = "RMB" in paths, "LMB" in paths
    if not (have_r and have_l):
        for s_ in ("7", "10R", "11R", "10L", "11L"):
            case_skipped[s_] = "main bronchus not found in the airway tree"
    ap_mm = c.mm(AP_LATERAL_MM, 2)
    S = STATION_IDS
    wall_z = sorted(W)
    for z in range(shp[0]):
        t = tissue[z]
        if not t.any():
            continue
        out = lab[z]

        def put(m, s):
            m = m & t & (out == 0)
            out[m] = S[s]

        if z <= zc:
            # tracheal walls at this level (above the trachea top: nearest known slice)
            wz = W[min(wall_z, key=lambda k: abs(k - z))]
            xr, xl, ya, yp, xc, yc = wz
            if z < L["z_apex"]:
                continue        # station 1 skipped (see SKIPPED)
            vf = np.nonzero(vessels_front[z].any(axis=1))[0]
            y_vf = int(vf.min()) if vf.size else ya - c.mm(20, 1)
            left = X > xl
            # 6: left of the ascending aorta / arch, between arch top and bottom
            if zat is not None and zat <= z <= zab and ao[z].any():
                xa = int(np.nonzero(ao[z].any(axis=0))[0].max())
                put(left & (X >= xa - c.mm(5, 2)) & (Y <= yp), "6")
            put(Y > yp, "3p")                                   # behind the trachea
            put(Y < min(y_vf, ya), "3a")                        # in front of the great vessels
            if z < z2r:
                put(~left, "2R")
            elif z <= z4r:
                put(~left, "4R")
            if zat is None or z < zat:
                put(left, "2L")
            elif z <= z4l:
                if z >= zab:
                    put(left & (X > xl + ap_mm), "5")
                put(left, "4L")
        elif have_r and have_l:
            xr_b, yr_b = _x_of_path(paths["BI"] if "BI" in paths and z > L.get("z_rul_takeoff", zc) else paths["RMB"], z)
            xl_b, yl_b = _x_of_path(paths["LMB"], z)
            if z <= z7b:
                put((X > xr_b) & (X < xl_b) & (Y >= min(yr_b, yl_b) - c.mm(5, 1)), "7")
            if z <= z4r:
                put((X <= xr_b) & ~near.get("RMB", np.zeros(shp, bool))[z] & med[z], "4R")
            if z <= z4l:
                if z >= zab:
                    put((X > xl_b + ap_mm) & med[z], "5")
                put((X >= xl_b) & ~near["LMB"][z] & med[z], "4L")
            if "RMB" in near:
                put(near["RMB"][z] & (X <= xr_b + c.mm(5, 2)), "10R")
            put((near.get("BI", np.zeros(shp, bool))[z] | near["R_lobar"][z]) & (X <= xr_b + c.mm(5, 2)), "11R")
            put(near["LMB"][z] & (X >= xl_b - c.mm(5, 2)), "10L")
            put(near["L_lobar"][z] & (X >= xl_b - c.mm(5, 2)), "11L")
            if z7b < z <= z8b:
                put(near_eso[z] & med[z], "8")
        elif zc < z <= z8b:
            put(near_eso[z] & med[z], "8")

    landmarks = {k: v for k, v in L.items() if not k.startswith("_")}
    landmarks["x_trachea_left_wall"] = int(np.median([w[1] for w in W.values()]))
    off = [b[0] for b in c.bbox]
    landmarks["crop_offset_zyx"] = off
    return {"case": c, "labels": lab, "landmarks": landmarks, "paths": paths, "tissue": tissue,
            "skipped": dict(SKIPPED, **case_skipped), "stations": STATIONS}


def save_station_map(res, out_dir):
    """labels.nii.gz (full grid, uint8, ids in stations.json) + stations.json."""
    c = res["case"]
    os.makedirs(out_dir, exist_ok=True)
    full = c.uncrop(res["labels"])
    img = sitk.GetImageFromArray(full)
    img.CopyInformation(c.ref)
    sitk.WriteImage(img, os.path.join(out_dir, "stations.nii.gz"), useCompression=True)
    vv = float(np.prod(c.sp)) / 1000.0
    vol = {s: round(float((res["labels"] == i).sum()) * vv, 1) for s, i in STATION_IDS.items()}
    meta = {"case": c.case_id, "ids": STATION_IDS, "volume_ml": vol, "skipped": res["skipped"],
            "landmarks": res["landmarks"], "axes": "array zyx; +x patient left, +y posterior, +z inferior"}
    with open(os.path.join(out_dir, "stations.json"), "w") as f:
        json.dump(meta, f, indent=1, default=int)
    return meta
