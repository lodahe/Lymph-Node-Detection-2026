"""Detection-oriented node labels: one ID per node, a per-node attribute table, target/ignore rules.

Node = one 26-connected component of the LN mask (touching nodes stay merged; they are only flagged).
Arrays are SimpleITK order (z, y, x); spacing is (x, y, z) in mm.

Size measures
  sa_mm / la_mm        axial short / long axis, RECIST-like: on every axial slice take the longest
                       in-plane diameter (LA) and the width perpendicular to it (SA); report the
                       largest over all slices. Measured on pixel centres + half a pixel (a voxelized sphere of diameter D measures ~D).
  sa3d_mm / la3d_mm    3D axes of the best-fitting uniform ellipsoid (PCA), for reference.
  solidity             volume / convex-hull volume (low = irregular or several nodes merged).
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull

try:
    from scipy.spatial import QhullError
except ImportError:  # older scipy (Python 3.7 envs)
    from scipy.spatial.qhull import QhullError

CONN26 = np.ones((3, 3, 3), dtype=bool)

# Default rules (agreed 2026-11-18). Change in the notebook, not here.
RULES = {
    "min_sa_mm": 5.0,          # axial short axis below this -> ignore
    "giant_mm3": 30000.0,      # volume above this -> ignore (implausible as one node, e.g. 20349_3_32)
    "suspect_la_mm": 40.0,     # flags only (no effect on labels)
    "suspect_mm3": 10000.0,
    "suspect_solidity": 0.45,   # annotated single nodes are ~0.5-0.7; spheres ~0.75-0.9
}


def label_instances(node_mask):
    inst, n = ndi.label(node_mask, structure=CONN26, output=np.int32)
    return inst, n


def _hull_points_2d(m, sy, sx):
    ys, xs = np.nonzero(m)
    c = np.stack([xs * sx, ys * sy], 1).astype(float)
    h = .25  # half-pixel total extent: calibrated so a voxelized sphere measures its true diameter
    off = np.array([[-h * sx, -h * sy], [h * sx, -h * sy], [-h * sx, h * sy], [h * sx, h * sy]])
    pts = np.unique((c[:, None, :] + off[None]).reshape(-1, 2), axis=0)
    try:
        return pts[ConvexHull(pts).vertices]
    except (QhullError, ValueError):
        return pts


def axial_diameters(m2d, sy, sx):
    """(long, short) axis in mm of one axial cross-section."""
    h = _hull_points_2d(m2d, sy, sx)
    d = np.linalg.norm(h[:, None] - h[None], axis=-1)
    i, j = np.unravel_index(d.argmax(), d.shape)
    la = float(d[i, j])
    u = (h[j] - h[i]) / la
    p = h @ np.array([-u[1], u[0]])
    return la, float(p.max() - p.min())


def _solidity(m, spacing_zyx, vol_mm3):
    if m.sum() < 30:
        return np.nan
    edge = m & ~ndi.binary_erosion(m)
    zz, yy, xx = np.nonzero(edge)
    c = np.stack([zz, yy, xx], 1).astype(float)
    off = np.array([[a, b, d] for a in (-.5, .5) for b in (-.5, .5) for d in (-.5, .5)])
    pts = np.unique((c[:, None, :] + off[None]).reshape(-1, 3), axis=0) * np.asarray(spacing_zyx)
    try:
        return float(min(1.0, vol_mm3 / ConvexHull(pts).volume))
    except (QhullError, ValueError):
        return np.nan


def node_table(case, inst, label, thorax, spacing_xyz, bbox_start_zyx=(0, 0, 0)):
    """One dict per instance. `label` is the 0/1/2 label from notebook 03 (2 = partly outside thorax)."""
    sx, sy, sz = spacing_xyz
    sp_zyx = np.array([sz, sy, sx])
    vox = sx * sy * sz
    rows = []
    for k, sl in enumerate(ndi.find_objects(inst), 1):
        if sl is None:
            continue
        m = inst[sl] == k
        zz, yy, xx = np.nonzero(m)
        off = np.array([s.start for s in sl])
        c_crop = np.array([zz.mean(), yy.mean(), xx.mean()]) + off            # zyx voxel, cropped grid
        c_full = c_crop + np.asarray(bbox_start_zyx)
        vol = len(zz) * vox

        la_ax = sa_ax = 0.0
        z_best = int(zz[0])
        for z in np.unique(zz):
            la, sa = axial_diameters(m[z], sy, sx)
            la_ax = max(la_ax, la)
            if sa > sa_ax:
                sa_ax, z_best = sa, int(z)

        pts = np.stack([zz, yy, xx], 1) * sp_zyx
        if len(pts) >= 4:
            ev = np.clip(np.linalg.eigvalsh(np.cov((pts - pts.mean(0)).T)), 0, None)
            ax3 = 2 * np.sqrt(5 * ev)
            sa3, la3 = float(ax3[0]), float(ax3[-1])
        else:
            sa3 = la3 = float(min(spacing_xyz))

        lab = label[sl][m]
        rows.append({
            "case_id": case, "node_id": k, "n_voxels": int(len(zz)), "volume_mm3": round(vol, 1),
            "sa_mm": round(sa_ax, 2), "la_mm": round(la_ax, 2), "sa_slice_z": z_best + int(off[0]),
            "sa3d_mm": round(sa3, 2), "la3d_mm": round(la3, 2),
            "elongation": round(la_ax / sa_ax, 2) if sa_ax else np.nan,
            "solidity": round(_solidity(m, sp_zyx, vol), 3),
            "cz_crop": round(c_crop[0], 1), "cy_crop": round(c_crop[1], 1), "cx_crop": round(c_crop[2], 1),
            "cz_full": round(c_full[0], 1), "cy_full": round(c_full[1], 1), "cx_full": round(c_full[2], 1),
            # mm in the full CT frame (origin 0): x, y, z
            "x_mm": round(c_full[2] * sx, 2), "y_mm": round(c_full[1] * sy, 2), "z_mm": round(c_full[0] * sz, 2),
            "bbox_crop_zyx": "%d:%d,%d:%d,%d:%d" % tuple(v for s in sl for v in (s.start, s.stop)),
            "frac_in_thorax": round(float((thorax[sl][m] > 0).mean()), 3),
            "partly_outside": bool((lab == 2).any()),
            "touches_crop_edge": any(s.start == 0 or s.stop == n for s, n in zip(sl, inst.shape)),
            "station": "",   # filled once station masks exist
        })
    return rows


def assign_targets(df, rules=RULES):
    """Adds target (bool), ignore_reason, suspect_merge columns. Returns df (modified copy)."""
    df = df.copy()
    reasons = []
    for _, r in df.iterrows():
        why = []
        if r.partly_outside:
            why.append("partly_outside")
        if r.sa_mm < rules["min_sa_mm"]:
            why.append("sa<%gmm" % rules["min_sa_mm"])
        if r.volume_mm3 > rules["giant_mm3"]:
            why.append("giant")
        reasons.append(";".join(why))
    df["ignore_reason"] = reasons
    df["target"] = df["ignore_reason"] == ""
    sol = df["solidity"].fillna(1.0)
    df["suspect_merge"] = ((df.la_mm > rules["suspect_la_mm"]) | (df.volume_mm3 > rules["suspect_mm3"])
                           | ((sol < rules["suspect_solidity"]) & (df.volume_mm3 > 500)))
    return df


def label_v2(inst, target_ids):
    """0 background, 1 target node, 2 ignore node."""
    lut = np.full(int(inst.max()) + 1, 2, dtype=np.uint8)
    lut[0] = 0
    lut[np.asarray(list(target_ids), dtype=int)] = 1
    return lut[inst]


def load_node_info(nodes_csv):
    """{case: {node_id: {"target": bool, "sa_mm": float}}} from data/meta/nodes.csv."""
    import pandas as pd
    df = pd.read_csv(nodes_csv)
    out = {}
    for r in df.itertuples():
        out.setdefault(r.case_id, {})[int(r.node_id)] = {"target": bool(r.target), "sa_mm": float(r.sa_mm)}
    return out
