"""Voxel and node-level metrics. Label 2 (ignore) never counts as a miss or a false positive.

Node-level detection (2026-11-20)
---------------------------------
Candidates (hierarchical):
  * every connected component of prob >= thr_hi (0.5)            -> "hi" candidates
  * plus every component of prob >= thr_lo (0.1) that contains no
    prob >= thr_hi voxel                                          -> "lo" candidates
  Score = max probability in the component. Low-probability halos therefore never merge
  confident detections; weak detections still enter the FROC.
  The operating point (score >= thr_hi) is exactly the set of prob >= 0.5 components.

Hit rules (a candidate P vs. a GT node G; G can be a target or an ignore node):
  strict : (a) |c_P - c_G| < max(SA_G / 2, 5 mm); if several G qualify, the nearest one.
  relaxed: (a), or
           (b) c_P lies inside G's mask dilated by `dilate_mm` (2 mm)          -> one G (nearest)
           (c) c_G lies inside P and P covers >= `cover_frac` (50%) of G's voxels -> every such G,
               only if P is mostly node: node voxels (any node) >= `cover_purity` (20%) of P's voxels
               (stops one huge blob from "hitting" every node it happens to cover)
           P hits {nearest G from (a)/(b)} U {all G from (c)}.
  The relaxed rule credits a detection anywhere on an irregular or merged GT blob (b),
  and a single prediction that covers several adjacent nodes (c).
Candidates are processed by score, highest first:
  tp       hits >= 1 target node that was not hit before (relaxed: can hit several -> n_hit)
  dup      hits only target nodes already hit (not an FP)
  ignored  hits only ignore nodes, or hits nothing but >= cover_purity of its voxels are ignore-node voxels (not an FP)
  fp       everything else
Also per target: overlap_hit = touched by any candidate voxel (loosest possible rule).
"""
import numpy as np
from scipy import ndimage

STRUCT26 = np.ones((3, 3, 3), dtype=bool)
HIT_MIN_RADIUS_MM = 5.0
FROC_FPS = (1, 2, 4, 8)
RULES = ("relaxed", "strict")


# ---------------------------------------------------------------------------
# voxel level
# ---------------------------------------------------------------------------
def remove_small(pred, spacing, min_volume_mm3):
    if not min_volume_mm3:
        return pred
    cc, n = ndimage.label(pred, structure=STRUCT26)
    if n == 0:
        return pred
    sizes = np.bincount(cc.ravel())
    keep = sizes * float(np.prod(spacing)) >= min_volume_mm3
    keep[0] = False
    return keep[cc]


def dice_ignore(pred, label):
    """Voxel Dice of the node class; label-2 voxels are excluded."""
    gt = label == 1
    p_valid = pred.astype(bool) & (label != 2)
    denom = p_valid.sum() + gt.sum()
    return float(2.0 * (p_valid & gt).sum() / denom) if denom else 1.0


def evaluate_case(pred, label, spacing, min_volume_mm3=0.0):
    """Kept for backward compatibility: voxel Dice only (node counting is in evaluate_detection)."""
    return {"dice": dice_ignore(remove_small(pred.astype(bool), spacing, min_volume_mm3), label)}


# ---------------------------------------------------------------------------
# node level
# ---------------------------------------------------------------------------
def gt_nodes(inst, spacing, info):
    """inst: instance map; info: {node_id: {"target", "sa_mm"}}. Spacing in the same axis order as inst."""
    sp = np.asarray(spacing, float)
    objs = ndimage.find_objects(inst)
    out = {}
    for k, sl in enumerate(objs, 1):
        if sl is None:
            continue
        m = inst[sl] == k
        idx = np.argwhere(m) + np.array([s.start for s in sl])
        meta = info.get(int(k), {"target": True, "sa_mm": 0.0})
        out[int(k)] = {"c_mm": idx.mean(0) * sp, "c_vox": np.round(idx.mean(0)).astype(int),
                       "pts_mm": idx * sp, "lo_mm": idx.min(0) * sp, "hi_mm": idx.max(0) * sp,
                       "n_vox": len(idx), "target": bool(meta["target"]),
                       "radius": max(float(meta["sa_mm"]) / 2.0, HIT_MIN_RADIUS_MM)}
    return out


def candidates(prob, spacing, thorax=None, thr_hi=0.5, thr_lo=0.1, min_volume_mm3=0.0):
    """Hierarchical candidates -> (label map, list of candidate dicts)."""
    roi = np.ones(prob.shape, bool) if thorax is None else (np.asarray(thorax) > 0)
    hi = (prob >= thr_hi) & roi
    lo = (prob >= thr_lo) & roi
    cc_hi, n_hi = ndimage.label(hi, structure=STRUCT26)
    cc_lo, n_lo = ndimage.label(lo, structure=STRUCT26)
    # lo components that contain no hi voxel
    lo_with_hi = np.unique(cc_lo[hi])
    keep_lo = np.setdiff1d(np.arange(1, n_lo + 1), lo_with_hi)
    lut = np.zeros(n_lo + 1, np.int32)
    lut[keep_lo] = np.arange(n_hi + 1, n_hi + 1 + len(keep_lo))
    cc = cc_hi.astype(np.int32, copy=False)
    del hi, lo, cc_hi
    lo_only = lut[cc_lo]                 # full-size int32; freed right after use (host RAM)
    del cc_lo
    sel = lo_only > 0
    cc[sel] = lo_only[sel]
    del lo_only, sel
    n = n_hi + len(keep_lo)
    if n == 0:
        return cc, []
    ids = np.arange(1, n + 1)
    mask = cc > 0
    score = ndimage.maximum(prob, cc, ids)
    size = ndimage.sum(mask, cc, ids)
    com = ndimage.center_of_mass(mask, cc, ids)
    sp = np.asarray(spacing, float)
    vv = float(np.prod(sp))
    comps = [{"id": int(i), "score": float(s), "volume_mm3": float(v * vv), "n_vox": int(v), "c_mm": np.asarray(c) * sp,
              "level": "hi" if i <= n_hi else "lo"}
             for i, s, v, c in zip(ids, score, size, com) if v * vv >= min_volume_mm3]
    return cc, comps


def _overlap_table(cc, inst):
    """{(cand_id, node_id): n_voxels} for all overlapping pairs."""
    both = (cc > 0) & (inst > 0)
    if not both.any():
        return {}
    pairs, counts = np.unique(np.stack([cc[both], inst[both]], 1), axis=0, return_counts=True)
    return {(int(a), int(b)): int(n) for (a, b), n in zip(pairs, counts)}


def match_case(cc, comps, inst, gts, rule="relaxed", dilate_mm=2.0, cover_frac=0.5, cover_purity=0.2):
    """Assign a status to every candidate; returns (records, per-target dict)."""
    hit = {k: False for k, g in gts.items() if g["target"]}
    ignore_ids = {k for k, g in gts.items() if not g["target"]}
    ov = _overlap_table(cc, inst)
    ov_cands = {}
    for (p, g), n in ov.items():
        ov_cands.setdefault(p, {})[g] = n
    gk = list(gts)
    gc = np.array([gts[k]["c_mm"] for k in gk]) if gk else np.zeros((0, 3))
    gr = np.array([gts[k]["radius"] for k in gk])
    shape = np.array(cc.shape)
    recs = []
    for p in sorted(comps, key=lambda q: -q["score"]):
        got = set()
        if gk:
            d = np.linalg.norm(gc - p["c_mm"], axis=1)
            near = [i for i in np.where(d < gr)[0]]                                     # (a)
            if rule == "relaxed":                                                         # (b)
                for i, k in enumerate(gk):
                    g = gts[k]
                    if np.any(p["c_mm"] < g["lo_mm"] - dilate_mm) or np.any(p["c_mm"] > g["hi_mm"] + dilate_mm):
                        continue                                    # outside the node's box: cannot be within 2 mm
                    if np.min(np.linalg.norm(g["pts_mm"] - p["c_mm"], axis=1)) <= dilate_mm:
                        near.append(i)
            if near:
                got.add(gk[min(near, key=lambda i: d[i])])
            node_vox = sum(ov_cands.get(p["id"], {}).values())
            if rule == "relaxed" and node_vox >= cover_purity * p["n_vox"]:                # (c)
                for g_id, n in ov_cands.get(p["id"], {}).items():
                    g = gts.get(g_id)
                    if g is None:
                        continue
                    cv = np.clip(g["c_vox"], 0, shape - 1)
                    if cc[tuple(cv)] == p["id"] and n >= cover_frac * g["n_vox"]:
                        got.add(g_id)
        new_t = [g for g in got if g in hit and not hit[g]]
        old_t = [g for g in got if g in hit and hit[g]]
        if new_t:
            status = "tp"
            for g in new_t:
                hit[g] = True
        elif old_t:
            status = "dup"
        elif got:                                   # only ignore nodes
            status = "ignored"
        elif sum(n for g, n in ov_cands.get(p["id"], {}).items() if g in ignore_ids) >= cover_purity * p["n_vox"]:
            status = "ignored"          # mostly on an ignore node (a big blob merely touching one stays an FP)
        else:
            status = "fp"
        recs.append({"score": p["score"], "volume_mm3": p["volume_mm3"], "level": p["level"],
                     "status": status, "n_hit": len(new_t), "gt": sorted(got)})
    touched = {g for (_, g) in ov}
    per_gt = {k: {"hit": hit[k], "overlap_hit": k in touched} for k in hit}
    return recs, per_gt


def evaluate_detection(prob, inst, info, spacing, thorax=None, thr_hi=0.5, thr_lo=0.1, min_volume_mm3=0.0,
                       rules=RULES, dilate_mm=2.0, cover_frac=0.5, cover_purity=0.2):
    """One case -> {rule: (records, per_target)} for froc() / detection_summary()."""
    cc, comps = candidates(prob, spacing, thorax, thr_hi, thr_lo, min_volume_mm3)
    gts = gt_nodes(inst, spacing, info)
    return {r: match_case(cc, comps, inst, gts, r, dilate_mm, cover_frac, cover_purity) for r in rules}


def froc(case_results, fps=FROC_FPS):
    """case_results: list of (records, per_target) for ONE rule. Sensitivity at each FP/case + CPM."""
    n_cases = len(case_results)
    n_tgt = sum(len(g) for _, g in case_results)
    recs = sorted((r for c, _ in case_results for r in c if r["status"] in ("tp", "fp")), key=lambda r: -r["score"])
    tp = np.cumsum([r["n_hit"] if r["status"] == "tp" else 0 for r in recs]) if recs else np.array([0])
    fp = np.cumsum([r["status"] == "fp" for r in recs]) if recs else np.array([0])
    sens, fpr = tp / max(n_tgt, 1), fp / max(n_cases, 1)
    out = {}
    for f in fps:
        ok = fpr <= f
        out["sens@%g" % f] = float(sens[ok].max()) if ok.any() else 0.0
    out["cpm"] = float(np.mean([out["sens@%g" % f] for f in fps]))
    out["max_sens"] = float(sens.max()) if len(sens) else 0.0
    out["fp_per_case_at_max"] = float(fpr[-1]) if len(fpr) else 0.0
    return out


def detection_summary(case_results, score_threshold=0.5):
    """Operating point (candidates with score >= threshold, i.e. the prob >= 0.5 components) for ONE rule."""
    n_cases = len(case_results)
    n_tgt = tp = fp = ov = 0
    for recs, per_gt in case_results:
        n_tgt += len(per_gt)
        tp += sum(r["n_hit"] for r in recs if r["status"] == "tp" and r["score"] >= score_threshold)
        fp += sum(r["status"] == "fp" and r["score"] >= score_threshold for r in recs)
        ov += sum(g["overlap_hit"] for g in per_gt.values())
    return {"n_targets": n_tgt, "recall@thr": tp / max(n_tgt, 1), "fp_per_case@thr": fp / max(n_cases, 1),
            "overlap_recall": ov / max(n_tgt, 1)}


def case_row(det, score_threshold=0.5):
    """Per-case numbers for tables: targets, hits and FPs at the threshold, for every rule."""
    row = {}
    for rule, (recs, per_gt) in det.items():
        row["n_targets"] = len(per_gt)
        row["hit_" + rule] = sum(r["n_hit"] for r in recs if r["status"] == "tp" and r["score"] >= score_threshold)
        row["fp_" + rule] = sum(r["status"] == "fp" and r["score"] >= score_threshold for r in recs)
        row["overlap_hit"] = sum(g["overlap_hit"] for g in per_gt.values())
    return row


def summarize_detection(dets, dices, score_threshold=0.5):
    """dets: list of per-case {rule: (records, per_target)}. Flat dict: dice_mean, <rule>_cpm, <rule>_sens@k, ..."""
    out = {"dice_mean": float(np.mean(dices)) if len(dices) else float("nan")}
    for rule in dets[0] if dets else ():
        cr = [d[rule] for d in dets]
        for k, v in {**froc(cr), **detection_summary(cr, score_threshold)}.items():
            if k == "n_targets":
                out["n_targets"] = v
            elif k == "overlap_recall":
                out["overlap_recall"] = v
            else:
                out["%s_%s" % (rule, k)] = v
    return out


def summarize(rows):
    """Old summary (mean Dice) kept for compatibility."""
    return {"dice_mean": float(np.mean([r["dice"] for r in rows]))} if rows else {}
