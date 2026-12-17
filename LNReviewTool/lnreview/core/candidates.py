"""Lymph-node candidates: extraction from a model output and the review state.

Extraction follows the project's detection rule (src/lnd/seg/metrics.py):
    candidates = 26-connected components of prob >= thr_hi, plus components of prob >= thr_lo
    that contain no voxel >= thr_hi; score = max prob in the component.
A binary mask (or a label map) is also accepted: each component / label becomes a candidate.
"""
import json
import os
from dataclasses import dataclass, asdict

import numpy as np
from scipy import ndimage as ndi

CONN26 = np.ones((3, 3, 3), bool)

PENDING, ACCEPTED, REJECTED = "pending", "accepted", "rejected"
STATUSES = (PENDING, ACCEPTED, REJECTED)


@dataclass
class Candidate:
    cid: int                 # label value in the candidate label volume (1..N)
    name: str
    score: float             # max probability (1.0 for a binary mask)
    n_vox: int
    volume_mm3: float
    centroid_zyx: tuple      # voxel units
    bbox_zyx: tuple          # (z0, z1, y0, y1, x0, x1), half-open
    extent_mm: tuple         # bbox size (x, y, z) in mm
    status: str = PENDING
    note: str = ""
    kind: str = "mask"       # mask: the candidate is its voxels | box: the candidate is its bounding box

    @property
    def center_voxel(self):
        return tuple(int(round(c)) for c in self.centroid_zyx)


def _components(binary):
    lab, n = ndi.label(binary, structure=CONN26, output=np.int32)
    return lab, n


def _nonzero_bbox(m):
    """(z0, z1, y0, y1, x0, x1) of the True voxels, or None."""
    out = []
    for ax in range(3):
        idx = np.nonzero(m.any(axis=tuple(a for a in range(3) if a != ax)))[0]
        if len(idx) == 0:
            return None
        out += [int(idx[0]), int(idx[-1]) + 1]
    return tuple(out)


def _block(arr, offset, full_shape, keep, roi_mask):
    """Crop to where `keep` is True (saves memory on 512x512x700 volumes).
    Returns (array block, its offset in the full grid, roi block) or None if nothing is kept."""
    bb = _nonzero_bbox(keep)
    if bb is None:
        return None
    sl = (slice(bb[0], bb[1]), slice(bb[2], bb[3]), slice(bb[4], bb[5]))
    off = (offset[0] + bb[0], offset[1] + bb[2], offset[2] + bb[4])
    roi = None
    if roi_mask is not None:
        roi = roi_mask[off[0]:off[0] + bb[1] - bb[0], off[1]:off[1] + bb[3] - bb[2], off[2]:off[2] + bb[5] - bb[4]]
    return arr[sl], off, roi


def extract_from_prob(prob, spacing_xyz, thr_hi=0.5, thr_lo=0.1, min_volume_mm3=0.0, roi_mask=None,
                      scale=1.0, offset_zyx=(0, 0, 0), full_shape=None):
    """prob: zyx array of probability x `scale` (scale=1000 for the uint16 maps the pipeline saves).
    prob may be a sub-block of the CT grid starting at offset_zyx (full_shape = CT shape).
    Returns (label volume on the full grid, list[Candidate])."""
    full_shape = tuple(full_shape or prob.shape)
    lo_thr = thr_lo if (thr_lo is not None and thr_lo < thr_hi) else thr_hi
    b = _block(prob, offset_zyx, full_shape, prob >= lo_thr * scale, roi_mask)
    if b is None:
        return np.zeros(full_shape, np.uint16), []
    p, off, roi = b
    if roi is not None:
        p = np.where(roi > 0, p, 0)
    hi_lab, n_hi = _components(p >= thr_hi * scale)
    lab = hi_lab
    if lo_thr < thr_hi:
        lo_lab, n_lo = _components(p >= lo_thr * scale)
        if n_lo:
            has_hi = np.zeros(n_lo + 1, bool)
            has_hi[np.unique(lo_lab[hi_lab > 0])] = True
            has_hi[0] = True
            lo_only = np.where(~has_hi[lo_lab], lo_lab, 0)
            del lo_lab
            ids = np.unique(lo_only)
            ids = ids[ids > 0]
            remap = np.zeros(n_lo + 1, np.int32)
            remap[ids] = np.arange(n_hi + 1, n_hi + 1 + len(ids))
            lab = np.maximum(hi_lab, remap[lo_only])
    return _finalize(lab, p, spacing_xyz, min_volume_mm3, off, full_shape, scale)


def extract_from_mask(mask, spacing_xyz, min_volume_mm3=0.0, is_label_map=False, roi_mask=None,
                      offset_zyx=(0, 0, 0), full_shape=None):
    """Binary mask -> components; label map (is_label_map=True) -> one candidate per label."""
    full_shape = tuple(full_shape or mask.shape)
    b = _block(mask, offset_zyx, full_shape, mask > 0, roi_mask)
    if b is None:
        return np.zeros(full_shape, np.uint16), []
    m, off, roi = b
    if roi is not None:
        m = np.where(roi > 0, m, 0)
    if is_label_map:
        lab = m.astype(np.int32)
    else:
        lab, _ = _components(m > 0)
    return _finalize(lab, None, spacing_xyz, min_volume_mm3, off, full_shape, 1.0)


def _finalize(lab, prob, spacing_xyz, min_volume_mm3, off, full_shape, scale):
    """Measure components, drop small ones, renumber 1..N by descending score then volume,
    and paste the labels into a full-size volume."""
    sx, sy, sz = spacing_xyz
    vox_mm3 = sx * sy * sz
    ids = np.unique(lab)
    ids = ids[ids > 0]
    empty = np.zeros(full_shape, np.uint16)
    if len(ids) == 0:
        return empty, []
    counts = np.asarray(ndi.sum_labels(np.ones(lab.shape, np.uint8), lab, ids)).astype(np.int64)
    if prob is not None:
        scores = np.asarray(ndi.maximum(prob, lab, ids), float) / scale
    else:
        scores = np.ones(len(ids))
    keep = counts * vox_mm3 >= min_volume_mm3
    ids, counts, scores = ids[keep], counts[keep], scores[keep]
    if len(ids) == 0:
        return empty, []
    order = np.lexsort((-counts, -scores))
    ids, counts, scores = ids[order], counts[order], scores[order]
    n = len(ids)
    dtype = np.uint16 if n < 65535 else np.uint32
    remap = np.zeros(int(lab.max()) + 1, dtype)
    remap[ids] = np.arange(1, n + 1)
    block = remap[lab]
    out = np.zeros(full_shape, dtype)
    oz, oy, ox = off
    out[oz:oz + block.shape[0], oy:oy + block.shape[1], ox:ox + block.shape[2]] = block
    objs = ndi.find_objects(block)
    cents = ndi.center_of_mass(np.ones(block.shape, np.uint8), block, np.arange(1, n + 1))
    cands = []
    for i in range(n):
        sl = objs[i]
        bb = (sl[0].start + oz, sl[0].stop + oz, sl[1].start + oy, sl[1].stop + oy,
              sl[2].start + ox, sl[2].stop + ox)
        ext = ((bb[5] - bb[4]) * sx, (bb[3] - bb[2]) * sy, (bb[1] - bb[0]) * sz)
        cz, cy, cx = cents[i]
        cands.append(Candidate(cid=i + 1, name="LN-%03d" % (i + 1), score=float(scores[i]),
                               n_vox=int(counts[i]), volume_mm3=float(counts[i] * vox_mm3),
                               centroid_zyx=(float(cz + oz), float(cy + oy), float(cx + ox)), bbox_zyx=bb,
                               extent_mm=tuple(round(e, 1) for e in ext)))
    return out, cands


def candidate_mask(label_vol, cand):
    """Boolean sub-block of one candidate and its offset (z0, y0, x0). A box candidate is its whole box."""
    z0, z1, y0, y1, x0, x1 = cand.bbox_zyx
    if cand.kind == "box":
        return np.ones((z1 - z0, y1 - y0, x1 - x0), bool), (z0, y0, x0)
    return label_vol[z0:z1, y0:y1, x0:x1] == cand.cid, (z0, y0, x0)


# ---------------------------------------------------------------- bounding-box candidates

def _box_label_volume(cands, shape):
    """Label volume for picking: larger boxes first so smaller (overlapping) ones stay clickable."""
    n = max((c.cid for c in cands), default=0)
    lab = np.zeros(shape, np.uint16 if n < 65535 else np.uint32)
    for c in sorted(cands, key=lambda c: -c.n_vox):
        z0, z1, y0, y1, x0, x1 = c.bbox_zyx
        lab[z0:z1, y0:y1, x0:x1] = c.cid
    return lab


def _box_candidate(cid, bb, spacing_xyz, score=1.0, name=None, status=PENDING, note=""):
    sx, sy, sz = spacing_xyz
    z0, z1, y0, y1, x0, x1 = bb
    n = (z1 - z0) * (y1 - y0) * (x1 - x0)
    return Candidate(cid=cid, name=name or "LN-%03d" % cid, score=float(score), n_vox=int(n),
                     volume_mm3=float(n * sx * sy * sz),
                     centroid_zyx=((z0 + z1 - 1) / 2.0, (y0 + y1 - 1) / 2.0, (x0 + x1 - 1) / 2.0),
                     bbox_zyx=tuple(int(v) for v in bb),
                     extent_mm=(round((x1 - x0) * sx, 1), round((y1 - y0) * sy, 1), round((z1 - z0) * sz, 1)),
                     status=status if status in STATUSES else PENDING, note=note, kind="box")


def to_boxes(label_vol, cands, spacing_xyz):
    """Turn mask candidates into their minimum bounding boxes (ids, names, scores, statuses kept)."""
    out = []
    for c in cands:
        b = _box_candidate(c.cid, c.bbox_zyx, spacing_xyz, c.score, c.name, c.status, c.note)
        b.note = c.note or "mask %d vox" % c.n_vox
        out.append(b)
    return _box_label_volume(out, label_vol.shape), out


# Column names accepted in box tables (case-insensitive). Indices are VNS voxel indices (x col, y row,
# z slice), min/max inclusive. Columns ending in _mm are in mm (index = mm / spacing).
_MIN_MAX = [("x_min", "y_min", "z_min", "x_max", "y_max", "z_max"),
            ("min_x", "min_y", "min_z", "max_x", "max_y", "max_z"),
            ("xmin", "ymin", "zmin", "xmax", "ymax", "zmax"),
            ("x0", "y0", "z0", "x1", "y1", "z1")]
_CENTER_SIZE = [("center_x", "center_y", "center_z", "size_x", "size_y", "size_z"),
                ("cx", "cy", "cz", "w", "h", "d")]


def read_box_file(path):
    """CSV / TSV / JSON box table -> list of dict rows (keys lower-case)."""
    p = path.lower()
    if p.endswith(".json"):
        with open(path) as f:
            d = json.load(f)
        if isinstance(d, dict):
            d = d.get("boxes") or d.get("candidates") or d.get("detections") or []
        rows = []
        for r in d:
            if isinstance(r, (list, tuple)):
                r = {"box": list(r)}
            rows.append({str(k).lower(): v for k, v in r.items()})
        return rows
    import csv
    with open(path, newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t") if sample else csv.excel
        return [{(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
                for r in csv.DictReader(f, dialect=dialect)]


def _num(v):
    return float(v) if v not in (None, "") else None


def _row_box(r, spacing_xyz):
    """One table row -> inclusive (x0, y0, z0, x1, y1, z1) in voxels, or None."""
    sp = spacing_xyz
    if "box" in r and r["box"] not in (None, ""):
        b = r["box"]
        if isinstance(b, str):
            b = [float(v) for v in b.replace("[", " ").replace("]", " ").replace(",", " ").split()]
        if len(b) == 6:
            return tuple(float(v) for v in b)
    for keys in _MIN_MAX:
        for suf, scale in (("", None), ("_mm", sp)):
            k = [kk + suf for kk in keys]
            if all(kk in r for kk in k):
                v = [_num(r[kk]) for kk in k]
                if scale:
                    v = [v[i] / scale[i % 3] for i in range(6)]
                return tuple(v)
    for keys in _CENTER_SIZE:
        for suf, scale in (("", None), ("_mm", sp)):
            k = [kk + suf for kk in keys]
            if all(kk in r for kk in k):
                v = [_num(r[kk]) for kk in k]
                if scale:
                    v = [v[i] / scale[i % 3] for i in range(6)]
                c, s = v[:3], v[3:]
                return (c[0] - (s[0] - 1) / 2, c[1] - (s[1] - 1) / 2, c[2] - (s[2] - 1) / 2,
                        c[0] + (s[0] - 1) / 2, c[1] + (s[1] - 1) / 2, c[2] + (s[2] - 1) / 2)
    return None


def boxes_from_rows(rows, spacing_xyz, shape_zyx, min_score=None):
    """Box table rows -> (label volume, list[Candidate] of kind 'box'), sorted by score."""
    items = []
    skipped = 0
    for i, r in enumerate(rows):
        b = _row_box(r, spacing_xyz)
        if b is None:
            skipped += 1
            continue
        x0, y0, z0, x1, y1, z1 = b
        lo = [int(np.floor(min(x0, x1) + 0.5)), int(np.floor(min(y0, y1) + 0.5)), int(np.floor(min(z0, z1) + 0.5))]
        hi = [int(np.floor(max(x0, x1) + 0.5)), int(np.floor(max(y0, y1) + 0.5)), int(np.floor(max(z0, z1) + 0.5))]
        dims = (shape_zyx[2], shape_zyx[1], shape_zyx[0])
        lo = [max(0, v) for v in lo]
        hi = [min(dims[a] - 1, v) for a, v in enumerate(hi)]
        if any(hi[a] < lo[a] for a in range(3)):
            skipped += 1
            continue
        score = _num(r.get("score", r.get("prob", r.get("confidence", 1.0))))
        score = 1.0 if score is None else score
        if min_score is not None and score < min_score:
            continue
        name = str(r.get("name", r.get("roi_name", r.get("id", ""))) or "")
        status = str(r.get("status", PENDING) or PENDING).lower()
        bb = (lo[2], hi[2] + 1, lo[1], hi[1] + 1, lo[0], hi[0] + 1)
        items.append((score, bb, name, status, str(r.get("note", "") or "")))
    items.sort(key=lambda t: -t[0])
    cands = [_box_candidate(i + 1, bb, spacing_xyz, sc, nm or None, st, nt)
             for i, (sc, bb, nm, st, nt) in enumerate(items)]
    return _box_label_volume(cands, shape_zyx), cands, skipped


def candidates_from_rois(rois, shape_zyx, spacing_xyz):
    """VNS .iroi ROIs -> mask candidates (one per ROI, names kept)."""
    from ..io.iroi import roi_to_mask
    lab = np.zeros(shape_zyx, np.int32)
    names = {}
    for i, r in enumerate(rois, 1):
        lab[roi_to_mask(r, shape_zyx)] = i
        names[i] = r.name or "ROI-%d" % i
    out, cands = extract_from_mask(lab, spacing_xyz, is_label_map=True)
    for c in cands:
        sub, off = candidate_mask(out, c)
        z, y, x = np.argwhere(sub)[0] + np.asarray(off)
        c.name = names.get(int(lab[z, y, x]), c.name)
    return out, cands


def uncrop(arr, bbox_zyx, full_shape_zyx, fill=0):
    out = np.full(full_shape_zyx, fill, dtype=arr.dtype)
    out[tuple(slice(a, b) for a, b in bbox_zyx)] = arr
    return out


def load_crop_json(path):
    """crop.json written by the training pipeline -> (bbox_zyx, full_shape_zyx)."""
    with open(path) as f:
        info = json.load(f)
    bbox = [tuple(b) for b in info["bbox_zyx"]]
    full = tuple(info["full_size_xyz"][::-1])
    return bbox, full


# ---------------------------------------------------------------- review state (session file)

def save_review(path, cands, meta):
    """Statuses and notes of all candidates + how they were made (meta)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"meta": meta, "candidates": [asdict(c) for c in cands]}, f, indent=2)


def load_review(path):
    with open(path) as f:
        d = json.load(f)
    cands = []
    for c in d["candidates"]:
        c.setdefault("kind", "mask")
        c["centroid_zyx"] = tuple(c["centroid_zyx"])
        c["bbox_zyx"] = tuple(c["bbox_zyx"])
        c["extent_mm"] = tuple(c["extent_mm"])
        cands.append(Candidate(**c))
    return cands, d.get("meta", {})
