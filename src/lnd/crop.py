"""Mask CT outside the (expanded) thorax and crop everything to the thorax bounding box.

Label convention for ln_label:
    0 = background, 1 = lymph node, 2 = ignore
A node with ANY voxel outside the expanded thorax mask is labeled 2 as a whole
(training: neither positive nor negative; evaluation: not counted).

Geometry: the cropped image keeps the original spacing; its origin is
bbox_start * spacing, so it overlays the full-size image exactly in physical space.
"""
import json
import os

import numpy as np
from scipy import ndimage as ndi

AIR = -1024
CONN26 = np.ones((3, 3, 3), dtype=bool)


def bbox_zyx(mask):
    """(start, stop) per axis (z, y, x) of the nonzero region."""
    out = []
    for ax in range(3):
        idx = np.nonzero(mask.any(axis=tuple(i for i in range(3) if i != ax)))[0]
        out.append((int(idx[0]), int(idx[-1]) + 1))
    return out


def make_ln_label(ln, thorax):
    """Return uint8 label (0/1/2) and counts (n_nodes, n_kept, n_ignored)."""
    lab, n = ndi.label(ln, structure=CONN26, output=np.int32)
    if n == 0:
        return np.zeros(ln.shape, np.uint8), (0, 0, 0)
    # nodes that have at least one voxel outside the thorax mask
    outside = np.zeros(n + 1, bool)
    outside[np.unique(lab[ln & ~thorax])] = True
    outside[0] = False
    label = np.zeros(ln.shape, np.uint8)
    keep = ~outside
    keep[0] = False
    label[keep[lab]] = 1
    label[outside[lab]] = 2
    return label, (n, int(keep.sum()), int(outside.sum()))


def crop_case(ct, ln, thorax, fill=AIR):
    """ct (int16), ln (bool), thorax (bool, already expanded), all zyx on the same grid."""
    bb = bbox_zyx(thorax)
    sl = tuple(slice(a, b) for a, b in bb)
    label, counts = make_ln_label(ln, thorax)
    ct_c = np.where(thorax[sl], ct[sl], fill).astype(np.int16)
    return {"ct": ct_c, "ln_label": label[sl], "thorax": thorax[sl].astype(np.uint8),
            "bbox_zyx": bb, "counts": counts}


def origin_for(bbox_zyx, spacing_xyz, base_origin=(0.0, 0.0, 0.0)):
    z0, y0, x0 = (a for a, _ in bbox_zyx)
    sx, sy, sz = spacing_xyz
    return (base_origin[0] + x0 * sx, base_origin[1] + y0 * sy, base_origin[2] + z0 * sz)


def save_crop_json(path, case, bbox_zyx, full_shape_zyx, spacing_xyz, radius_mm, counts, fill):
    info = {
        "case_id": case,
        "bbox_zyx": [list(b) for b in bbox_zyx],          # [start, stop) in the full volume
        "bbox_xyz_start": [bbox_zyx[2][0], bbox_zyx[1][0], bbox_zyx[0][0]],
        "full_size_xyz": [full_shape_zyx[2], full_shape_zyx[1], full_shape_zyx[0]],
        "crop_size_xyz": [bbox_zyx[2][1] - bbox_zyx[2][0], bbox_zyx[1][1] - bbox_zyx[1][0],
                          bbox_zyx[0][1] - bbox_zyx[0][0]],
        "spacing_xyz_mm": list(spacing_xyz),
        "thorax_dilation_mm": radius_mm,
        "fill_value_outside_thorax": fill,
        "ln_label": {"0": "background", "1": "lymph node", "2": "ignore (node partly outside thorax mask)"},
        "n_nodes": counts[0], "n_label1": counts[1], "n_ignored": counts[2],
    }
    info["volume_fraction_kept"] = float(np.prod(info["crop_size_xyz"]) / np.prod(info["full_size_xyz"]))
    with open(path, "w") as f:
        json.dump(info, f, indent=2)
    return info


def uncrop(arr, bbox_zyx, full_shape_zyx, fill=0):
    """Put a cropped array back into the full grid (for checks / mapping predictions back)."""
    out = np.full(full_shape_zyx, fill, dtype=arr.dtype)
    out[tuple(slice(a, b) for a, b in bbox_zyx)] = arr
    return out
