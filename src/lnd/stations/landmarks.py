"""Landmarks for the station rules (all indices in the case's cropped zyx grid)."""
import numpy as np
from scipy import ndimage as ndi

from .airway import AirwayTree

LOBE_MASKS = ["lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right",
              "lung_upper_lobe_left", "lung_lower_lobe_left"]


def _zrange(m):
    z = np.nonzero(m.any(axis=(1, 2)))[0]
    return (int(z.min()), int(z.max())) if z.size else (None, None)


def _largest_cc(m):
    lab, n = ndi.label(m)
    if n == 0:
        return m
    s = np.bincount(lab.ravel()); s[0] = 0
    return lab == s.argmax()


def find_landmarks(c):
    """c: io.Case. Returns (landmarks dict, AirwayTree, labelled airway paths)."""
    L = {}
    notes = []
    lob = np.zeros(c.ct.shape, np.uint8)
    for i, n in enumerate(LOBE_MASKS, 1):
        lob[c.get(n)] = i
    rl = c.get(LOBE_MASKS[0]) | c.get(LOBE_MASKS[1]) | c.get(LOBE_MASKS[2])
    ll = c.get(LOBE_MASKS[3]) | c.get(LOBE_MASKS[4])
    L["z_apex_R"], L["z_last_R"] = _zrange(rl)
    L["z_apex_L"], L["z_last_L"] = _zrange(ll)
    L["z_apex"] = min(L["z_apex_R"], L["z_apex_L"])
    L["z_last_lung"] = max(L["z_last_R"], L["z_last_L"])
    L["z_sternum_top"] = _zrange(c.get("sternum"))[0]

    # airway tree
    tree = AirwayTree(c.get("lung_airways") | c.get("trachea"), lob, c.spz)
    P = tree.label()
    paths = {k: tree.xyz(v) for k, v in P.items() if isinstance(v, list)}
    L["carina"] = tree.pts[P["carina"]].tolist()
    L["z_carina"] = int(L["carina"][0])
    for k, key in (("RMB", "z_rul_takeoff"), ("BI", "z_bi_end"), ("LMB", "z_lmb_end")):
        if k in paths:
            L[key] = int(paths[k][-1][0])
        else:
            notes.append("airway: %s not found" % k)
    L["z_trachea_top"] = int(paths["trachea_path"][:, 0].min())
    for k in P.get("fallback", ()):
        notes.append("airway: %s from fallback length (lobar split not found)" % k)

    # aortic arch: top = highest aorta voxel; bottom = first slice where ascending and
    # descending aorta are separate (2 components of at least 1 cm^2)
    ao = c.get("aorta")
    za0, _ = _zrange(ao)
    L["z_arch_top"] = za0
    px = c.sp[0] * c.sp[1]
    L["z_arch_bottom"] = None
    if za0 is not None:
        for z in range(za0, min(za0 + c.mm(60, 0), ao.shape[0])):
            lab, n = ndi.label(ao[z])
            if n >= 2 and (np.sort(np.bincount(lab.ravel())[1:])[-2] * px) >= 100:
                L["z_arch_bottom"] = z
                break
    if L["z_arch_bottom"] is None:
        notes.append("aortic arch bottom not found")

    # trachea walls per slice (above the carina): x_left_wall = max x, anterior = min y, posterior = max y
    tr = c.get("trachea") | c.get("lung_airways")
    walls = {}
    tp = paths["trachea_path"]
    centre = {int(p[0]): p for p in tp}
    for z in range(L["z_trachea_top"], L["z_carina"] + 1):
        if z not in centre:
            continue
        lab, n = ndi.label(tr[z])
        if n == 0:
            continue
        cz = centre[z]
        k = lab[cz[1], cz[2]]
        if k == 0:
            continue
        yy, xx = np.nonzero(lab == k)
        walls[z] = (int(xx.min()), int(xx.max()), int(yy.min()), int(yy.max()), int(cz[2]), int(cz[1]))
    L["_trachea_walls"] = walls        # z -> (x_right_wall, x_left_wall, y_ant, y_post, x_c, y_c)

    # 2R lower border: lowest slice where the left brachiocephalic vein crosses in front of the trachea
    bcv = c.get("brachiocephalic_vein_left")
    L["z_2R_bottom"] = None
    for z in sorted(walls, reverse=True):
        xr, xl = walls[z][0], walls[z][1]
        if bcv[z, :, xr:xl + 1].any():
            L["z_2R_bottom"] = z
            break
    if L["z_2R_bottom"] is None:
        L["z_2R_bottom"] = L["z_arch_top"]
        notes.append("2R bottom: left brachiocephalic vein does not cross the trachea, used arch top")

    # central pulmonary artery = lung_arteries inside the (slightly grown) mediastinum, largest part
    med = c.get("mediastinum")
    med_g = ndi.binary_dilation(med, iterations=3)
    pa = _largest_cc(c.get("lung_arteries") & med_g)
    L["z_pa_top"] = _zrange(pa)[0]
    xc = int(L["carina"][2])
    L["z_pa_top_L"] = _zrange(pa[:, :, xc:])[0]
    if L["z_pa_top"] is None:
        notes.append("central PA not found in lung_arteries")
    L["_pa"] = pa

    # 4R lower border ~ lower border of the azygos vein ~ origin of the RUL bronchus
    L["z_4R_bottom"] = L.get("z_rul_takeoff", L["z_carina"] + c.mm(15, 0))
    # 4L lower border = upper rim of the left main PA (never above the arch bottom)
    z4l = L["z_pa_top_L"] if L["z_pa_top_L"] is not None else L["z_carina"]
    L["z_4L_bottom"] = max(z4l, L["z_arch_bottom"] or z4l)
    # 7 lower border: lower end of the bronchus intermedius (R) / upper border of the LLL bronchus (L)
    cand = [L.get("z_bi_end"), int(paths["LLL"][0][0]) if "LLL" in paths else None]
    cand = [v for v in cand if v is not None]
    L["z_7_bottom"] = max(cand) if cand else L["z_carina"] + c.mm(30, 0)
    L["notes"] = notes
    return L, tree, paths
