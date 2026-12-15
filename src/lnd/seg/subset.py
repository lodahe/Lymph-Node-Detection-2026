"""Re-score cached detection results for a subset of the target nodes (e.g. enlarged nodes only, SA >= 10 mm).

The cached per-case result of lnd.seg.metrics.evaluate_detection is {rule: (records, per_target)}.
restrict_det() keeps only the targets in keep_ids; every other target becomes an ignore node:
  - a candidate whose first hit on a kept node comes first (by score) is tp,
  - a candidate that only hits kept nodes already found is dup,
  - a candidate that only hits removed nodes (or was ignored before) is ignored, i.e. neither TP nor FP,
  - a candidate that hit nothing stays fp.
So the false positives on background are unchanged and only the target set shrinks. The output has the same
format, so froc(), detection_summary() and summarize_detection() work on it unchanged.
"""
from .metrics import froc


def restrict_case(recs, per_gt, keep_ids):
    keep = {k for k in per_gt if k in keep_ids}
    hit = {k: False for k in keep}
    out = []
    for r in sorted(recs, key=lambda q: -q["score"]):
        got = set(r["gt"])
        new = [g for g in got if g in hit and not hit[g]]
        old = [g for g in got if g in hit and hit[g]]
        if new:
            st = "tp"
            for g in new:
                hit[g] = True
        elif old:
            st = "dup"
        elif got or r["status"] == "ignored":
            st = "ignored"
        else:
            st = "fp"
        out.append({**r, "status": st, "n_hit": len(new)})
    return out, {k: {"hit": hit[k], "overlap_hit": per_gt[k]["overlap_hit"]} for k in keep}


def restrict_det(det, keep_ids):
    """det = {rule: (records, per_target)} -> same format with only keep_ids as targets."""
    keep_ids = set(int(k) for k in keep_ids)
    return {rule: restrict_case(recs, per_gt, keep_ids) for rule, (recs, per_gt) in det.items()}


def keep_ids_by_size(node_info_case, min_sa_mm=None, max_sa_mm=None):
    """node_info_case: {node_id: {"sa_mm": ..., ...}} (lnd.nodes.load_node_info()[case]). Half-open [min, max)."""
    out = set()
    for k, v in node_info_case.items():
        sa = v.get("sa_mm")
        if sa is None:
            continue
        if (min_sa_mm is None or sa >= min_sa_mm) and (max_sa_mm is None or sa < max_sa_mm):
            out.add(int(k))
    return out


def sens_at(dets, rule="relaxed", fps=(1, 2, 3, 4, 6, 8)):
    """FROC sensitivity at arbitrary FP/case values (e.g. 3 and 6 to compare with the literature)."""
    return froc([d[rule] for d in dets], fps=fps)
