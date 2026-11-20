"""Per-node statistics: one lymph node = one 26-connected component of the LN mask."""
import numpy as np
from scipy import ndimage as ndi

CONN26 = np.ones((3, 3, 3), dtype=bool)


def label_nodes(ln):
    lab, n = ndi.label(ln, structure=CONN26, output=np.int32)
    return lab, n


def node_table(case, ln, th, spacing_xyz, margin_mm=30.0):
    """One dict per node.

    sa_mm / la_mm: short / long axis of the best-fitting ellipsoid (PCA, uniform
      ellipsoid: full axis = 2*sqrt(5*eigenvalue)). Approximate.
    frac_inside: fraction of node voxels inside the thorax mask.
    min_dist_mm / max_dist_mm: distance of the closest / farthest node voxel to the
      thorax mask (0 = inside). A node is fully covered by a mask dilated by r mm
      iff max_dist_mm <= r.
    Distances are computed in a local box (node + margin_mm); nodes farther than
    the margin from the mask get inf.
    """
    sz = np.array(spacing_xyz[::-1], dtype=float)  # spacing in zyx array order
    lab, n = label_nodes(ln)
    rows = []
    for i, o in enumerate(ndi.find_objects(lab), 1):
        comp_full = lab[o] == i
        nv = int(comp_full.sum())
        pts = np.argwhere(comp_full).astype(float)
        cz, cy, cx = (pts.mean(0) + [s.start for s in o]) * sz
        if nv >= 4:
            ev = np.sort(np.linalg.eigvalsh(np.cov((pts * sz).T)))
            axes = 2 * np.sqrt(5 * np.clip(ev, 0, None))
            sa, la = float(axes[0]), float(axes[2])
        else:
            sa = la = 0.0
        box = tuple(slice(max(s.start - int(margin_mm / v) - 1, 0), min(s.stop + int(margin_mm / v) + 1, d))
                    for s, v, d in zip(o, sz, lab.shape))
        comp = lab[box] == i
        t = th[box]
        frac = float(t[comp].mean())
        if frac == 1.0:
            dmin = dmax = 0.0
        elif t.any():
            d = ndi.distance_transform_edt(~t, sampling=sz)[comp]
            dmin, dmax = float(d.min()), float(d.max())
        else:
            dmin = dmax = float("inf")
        rows.append({
            "case_id": case, "node_id": i, "voxels": nv,
            "volume_mm3": nv * float(np.prod(sz)), "sa_mm": sa, "la_mm": la,
            "centroid_x_mm": cx, "centroid_y_mm": cy, "centroid_z_mm": cz,
            "frac_inside_thorax": frac, "min_dist_mm": dmin, "max_dist_mm": dmax,
        })
    return rows


def inside_category(frac):
    if frac >= 0.999:
        return "fully inside"
    if frac >= 0.5:
        return "mostly inside (50-99%)"
    if frac > 0:
        return "mostly outside (1-49%)"
    return "fully outside"


def size_bin(sa_mm):
    if sa_mm < 5:
        return "<5 mm"
    if sa_mm < 10:
        return "5-10 mm"
    return ">=10 mm"


def dilate_mm(mask, spacing_xyz, radius_mm):
    """Dilate a binary zyx mask by radius_mm (true Euclidean distance in mm)."""
    import SimpleITK as sitk
    img = sitk.GetImageFromArray(mask.astype(np.uint8))
    img.SetSpacing(tuple(float(s) for s in spacing_xyz))
    dm = sitk.SignedMaurerDistanceMap(img, insideIsPositive=False, squaredDistance=False,
                                      useImageSpacing=True)
    return sitk.GetArrayFromImage(dm) <= radius_mm  # copy, not a view of the temporary dm
