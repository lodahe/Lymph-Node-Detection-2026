"""Patient-level splits: a locked test set + K-fold cross-validation on the rest.

* Cases are grouped by `patient_group` (data/meta/cases.csv): the two annotations of the
  same CT (20349_3_29, 21405_66) always go to the same side of every split.
* Balance is on the number of TARGET nodes per patient (data/meta/nodes.csv from notebook 07,
  if it was made from the same crop folder; otherwise label-1 counts from crop.json).
  For a patient with two annotations of one CT, the mean over its cases is used.
* Test patients: patients sorted by node count, cut into n_test equal bins, one random patient
  per bin; redrawn until every scanner series (case-id prefix) present in the data is also in
  the test set (when n_test allows). Or give the list yourself (test_patients=...).
* CV folds on the remaining patients: sorted by node count and dealt out in blocks of
  n_folds with a random fold order per block.

The same file is used by Swin UNETR and nnU-Net (the _nnunet.json has the CV folds only;
test cases must not go into nnU-Net's imagesTr).
"""
import csv
import json
import os
import random
from collections import defaultdict

import numpy as np

from .data import META, ROOT


def series_of(case):
    """Scanner series / batch = case-id prefix: '20349_3_11' -> '20349_3', '21405_13' -> '21405'."""
    return case.rsplit("_", 1)[0]


def _patient_groups():
    """case -> patient group. cases.csv (written by tools/build_raw_dataset.py) covers every case;
    ln_cases.csv (notebook 01) only the first 30 and is used as a fallback."""
    groups = {}
    for fn in ("ln_cases.csv", "cases.csv"):          # later file wins
        p = os.path.join(META, fn)
        if os.path.exists(p):
            with open(p, newline="") as f:
                for r in csv.DictReader(f):
                    if r.get("patient_group"):
                        groups[r["case_id"]] = r["patient_group"]
    return groups


def node_counts(processed_dir, cases):
    """Target nodes per case + where the numbers came from."""
    rules_p, nodes_p = os.path.join(META, "node_rules.json"), os.path.join(META, "nodes.csv")
    proc_name = os.path.basename(os.path.normpath(processed_dir))
    if os.path.exists(rules_p) and os.path.exists(nodes_p) \
            and json.load(open(rules_p)).get("processed_dir") == proc_name:
        cnt = defaultdict(int)
        with open(nodes_p, newline="") as f:
            for r in csv.DictReader(f):
                if r["target"] in ("True", "true", "1"):
                    cnt[r["case_id"]] += 1
        return {c: cnt.get(c, 0) for c in cases}, "target nodes (data/meta/nodes.csv, notebook 07)"
    out = {}
    for c in cases:
        out[c] = int(json.load(open(os.path.join(processed_dir, c, "crop.json")))["n_label1"])
    return out, "label-1 nodes from crop.json (run notebook 07 for target counts)"


def make_splits(processed_dir, n_test=5, n_folds=5, seed=0, test_patients=None, balance_series=True):
    groups = _patient_groups()
    cases = sorted(c for c in os.listdir(processed_dir)
                   if os.path.isfile(os.path.join(processed_dir, c, "crop.json")))
    missing = [c for c in cases if c not in groups]
    if missing:
        raise KeyError("cases missing from cases.csv / ln_cases.csv: %s" % missing)
    counts, source = node_counts(processed_dir, cases)

    members = defaultdict(list)
    for c in cases:
        members[groups[c]].append(c)
    pnodes = {g: float(np.mean([counts[c] for c in cs])) for g, cs in members.items()}
    pseries = {g: {series_of(c) for c in cs} for g, cs in members.items()}
    all_series = set().union(*pseries.values())
    rng = random.Random(seed)

    # ---- locked test set ----
    if test_patients is not None:
        test = list(test_patients)
        bad = [g for g in test if g not in members]
        if bad:
            raise KeyError("unknown patient groups: %s" % bad)
    elif n_test:
        order = sorted(members, key=lambda g: (pnodes[g], rng.random()))
        bins = [[order[i] for i in b] for b in np.array_split(np.arange(len(order)), n_test)]
        for _ in range(1000):
            test = [rng.choice(b) for b in bins]
            covered = set().union(*(pseries[g] for g in test))
            if not balance_series or covered == all_series or n_test < len(all_series):
                break
    else:
        test = []
    rest = [g for g in members if g not in test]

    # ---- CV folds on the rest ----
    order = sorted(rest, key=lambda g: (pnodes[g], rng.random()))
    fold_of = {}
    for i in range(0, len(order), n_folds):
        ks = list(range(n_folds))
        rng.shuffle(ks)
        for g, k in zip(order[i:i + n_folds], ks):
            fold_of[g] = k

    def cs(gs):
        return sorted(c for g in gs for c in members[g])

    folds = []
    for k in range(n_folds):
        vg = [g for g in rest if fold_of[g] == k]
        folds.append({"fold": k, "train": cs([g for g in rest if fold_of[g] != k]), "val": cs(vg),
                      "n_val_patients": len(vg), "n_val_nodes": int(sum(counts[c] for c in cs(vg)))})
    return {
        "description": "locked test (%d patients) + %d-fold patient-level CV, seed %d, balanced on node count"
                       % (len(test), n_folds, seed),
        "processed_dir": os.path.relpath(processed_dir, ROOT).replace("\\", "/"),
        "count_source": source,
        "n_cases": len(cases), "n_patients": len(members),
        "patient_group": {c: groups[c] for c in cases},
        "nodes_per_case": counts,
        "test_patients": sorted(test),
        "test": cs(test),
        "n_test_nodes": int(sum(counts[c] for c in cs(test))),
        "folds": folds,
    }


def check_splits(sp):
    """No patient on both sides of any split; every non-test case in exactly one val fold."""
    g = sp["patient_group"]
    test_g = {g[c] for c in sp["test"]}
    val_seen = []
    for f in sp["folds"]:
        tr, va = {g[c] for c in f["train"]}, {g[c] for c in f["val"]}
        assert not tr & va, "fold %d: patient in train and val" % f["fold"]
        assert not (tr | va) & test_g, "fold %d: test patient in CV" % f["fold"]
        val_seen += f["val"]
    rest = sorted(c for c in g if c not in sp["test"])
    assert sorted(val_seen) == rest, "val folds do not partition the non-test cases"
    return True


def write_splits(splits, name):
    out_dir = os.path.join(ROOT, "data", "splits")
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name + ".json")
    with open(p, "w") as f:
        json.dump(splits, f, indent=2)
    p2 = os.path.join(out_dir, name + "_nnunet.json")   # nnU-Net splits_final.json format (CV only)
    with open(p2, "w") as f:
        json.dump([{"train": s["train"], "val": s["val"]} for s in splits["folds"]], f, indent=2)
    return p, p2
