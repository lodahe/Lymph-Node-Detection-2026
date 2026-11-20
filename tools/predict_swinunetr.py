"""Command-line version of notebooks/06_predict_swinunetr.ipynb (same code path: lnd.seg.infer).

    python tools/predict_swinunetr.py --run experiments/swinunetr/ctonly_ssl/fold0 [--cases ... | --cases test] [--full]
"""
import argparse
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from lnd.seg import infer as I, pipeline as P  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

from lnd.seg.metrics import summarize_detection  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--splits", default=None, help="split file to use instead of the one stored in the checkpoint")
    a = ap.parse_args()
    os.chdir(P.ROOT)
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU visible to PyTorch.")
    device = torch.device("cuda")
    model, cfg = I.load_run(os.path.join(a.run, a.ckpt), device)
    if a.splits:
        cfg["data"]["splits"] = a.splits
    fold = int(os.path.basename(os.path.normpath(a.run)).replace("fold", ""))
    if a.cases == ["test"]:
        cases = json.load(open(P.abspath(cfg["data"]["splits"])))["test"]
    else:
        cases = a.cases or [d["case"] for d in P.load_fold(cfg, fold)[1]]
    out = os.path.join(a.run, "predictions")
    rows, dets = [], []
    for c in cases:
        r = I.predict_case(model, cfg, c, device, a.threshold)
        I.save_case(r, cfg, out, full=a.full)
        rows.append(r["metrics"])
        dets.append(r["det"])
        m = r["metrics"]
        print("%s: dice %.3f | relaxed hit %d/%d, FP %d | strict hit %d, FP %d" % (c, m["dice"], m["hit_relaxed"],
              m["n_targets"], m["fp_relaxed"], m["hit_strict"], m["fp_strict"]))
    pd.DataFrame(rows).to_csv(os.path.join(out, "metrics.csv"), index=False)
    thr = a.threshold if a.threshold is not None else cfg["val"].get("threshold", 0.5)
    s = summarize_detection(dets, [m["dice"] for m in rows], thr)
    json.dump(s, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print(s)


if __name__ == "__main__":
    main()
