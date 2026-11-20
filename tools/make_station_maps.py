"""Build LN station maps from the TotalSegmentator masks.

Usage (LNDetection_2026 folder, env `totalseg` - it has SimpleITK, scipy, scikit-image, matplotlib):
    python tools/make_station_maps.py --cases 20349_3_11 --qc
    python tools/make_station_maps.py --all --qc

Needs: data/raw/mipl_hr/<case>/ct.nii.gz and data/processed/totalseg/<case>/ (tasks total, lung_vessels, trunk_cavities).
Writes data/processed/stations/<case>/:
    stations.nii.gz  uint8 on the raw CT grid, ids in stations.json ("ids")
    stations.json    ids, volume per station (ml), landmarks, skipped stations and why
    nodes.json       station of every LN component (majority vote) and share of its voxels inside a station
    qc_axial.png, qc_coronal.png   with --qc
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from lnd.stations import pipeline as P, qc  # noqa: E402

TS = os.path.join(ROOT, "data", "processed", "totalseg")
OUT = os.path.join(ROOT, "data", "processed", "stations")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--cases", nargs="+")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--qc", action="store_true", help="save QC figures")
    args = ap.parse_args()
    cases = args.cases or sorted(c for c in os.listdir(TS) if os.path.exists(os.path.join(TS, c, ".done_trunk_cavities")))
    os.makedirs(OUT, exist_ok=True)
    summary = []
    for i, case in enumerate(cases, 1):
        t0 = time.time()
        tag = "[%2d/%d] %-12s" % (i, len(cases), case)
        try:
            res = P.build_station_map(case)
            od = os.path.join(OUT, case)
            meta = P.save_station_map(res, od)
            rows = qc.node_table(res) if "ln" in res["case"].m else []
            with open(os.path.join(od, "nodes.json"), "w") as f:
                json.dump(rows, f, indent=1, default=float)
            if args.qc:
                plt.close(qc.axial_figure(res, path=os.path.join(od, "qc_axial.png")))
                plt.close(qc.coronal_sagittal_figure(res, path=os.path.join(od, "qc_coronal.png")))
            ln = res["case"].get("ln")
            cov = float((ln & (res["labels"] > 0)).sum()) / max(1, int(ln.sum()))
            made = [s for s, v in meta["volume_ml"].items() if v > 0]
            extra = sorted(set(res["skipped"]) - set(P.SKIPPED))
            print("%s OK  %4.0f s  %2d stations  LN voxels in a station %3.0f%%  nodes %d%s" % (
                tag, time.time() - t0, len(made), 100 * cov, len(rows),
                ("  skipped here: " + ", ".join(extra)) if extra else ""), flush=True)
            summary.append({"case": case, "ok": True, "ln_voxel_cov": round(cov, 3), "n_stations": len(made),
                            "case_skipped": extra, "notes": res["landmarks"].get("notes", [])})
            del res
        except Exception as e:  # keep going; report at the end
            print("%s FAILED %s: %s" % (tag, type(e).__name__, e), flush=True)
            summary.append({"case": case, "ok": False, "error": "%s: %s" % (type(e).__name__, e)})
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    ok = [s for s in summary if s["ok"]]
    print("=== %d OK, %d failed" % (len(ok), len(summary) - len(ok)))
    if ok:
        print("    mean LN voxel coverage %.1f%%" % (100 * np.mean([s["ln_voxel_cov"] for s in ok])))


if __name__ == "__main__":
    main()
