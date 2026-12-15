"""Run TotalSegmentator on MIPL cases to get the structures needed for LN station priors.

Usage (from the LNDetection_2026 folder, in the `totalseg` conda env; no output redirect needed):
    python tools/run_totalseg.py --all                      # default tasks: total lung_vessels trunk_cavities
    python tools/run_totalseg.py --cases 20349_3_11 20349_3_13
    python tools/run_totalseg.py --all --tasks heartchambers_highres   # after the licence is set
    python tools/run_totalseg.py --all --tasks total_prior             # extra structures for the anatomy prior
    python tools/run_totalseg.py --all --tasks trunk_cavities --raw_dir data/raw/nih --out_dir data/processed/totalseg_nih

Screen: one line per task (OK / FAILED, seconds, progress, ETA); same lines in run_progress.txt.
Full TotalSegmentator output of every task: data/processed/totalseg/logs/<case>_<task>.log
Re-running the same command skips finished tasks (.done_<task> markers) and retries failed ones.

Input : data/raw/mipl_hr/<case>/ct.nii.gz   (true spacing, origin 0, identity direction = VNS voxel order)
Output: data/processed/totalseg/<case>/<structure>.nii.gz  (uint8 masks on the SAME voxel grid/geometry as ct.nii.gz)
        data/processed/totalseg/run_log.csv, run_progress.txt, logs/

Orientation
-----------
VNS / Analyze voxel order (verified from LNStationInfo.cpp):
    +x -> patient left, +y -> posterior, +z -> inferior.
In ITK (LPS) that is direction = diag(1, 1, -1). The raw NIfTIs carry identity direction, so
TotalSegmentator would see the body upside down. We therefore write a temporary copy with the
correct direction for TotalSegmentator, then put every output mask back on the raw geometry.
The voxel array is never resampled or flipped by us, so masks index exactly like the raw CT.
"""
import argparse
import csv
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "mipl_hr"
OUT = ROOT / "data" / "processed" / "totalseg"

VNS_DIRECTION = (1.0, 0.0, 0.0,
                 0.0, 1.0, 0.0,
                 0.0, 0.0, -1.0)

# Only what we use. Each entry: why it is needed.
#   crop mask      : thoracic_cavity + mediastinum (+ pericardium, open question)
#   station rules  : see LNStationInfo.cpp (Trevor) and IASLC borders
TOTAL_ROI = [
    # part "organs"
    "lung_upper_lobe_left", "lung_lower_lobe_left",            # lung apex/extent, L/R hilum, lobe of each bronchus
    "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right",
    "trachea",                                                  # stations 1-4 (tracheal walls), 2/4 L-R split
    "esophagus",                                                # station 8 (para-oesophageal)
    # part "cardiac"
    "aorta",                                                    # arch top/bottom: 2L/4L border, stations 5, 6
    "brachiocephalic_vein_left", "brachiocephalic_vein_right",  # 2R/4R border (IASLC: left brachiocephalic vein x trachea)
    "superior_vena_cava",                                       # 3a posterior border, 4R anterior side
    "pulmonary_vein",                                           # station 9 upper border (inferior pulmonary vein)
    # part "vertebrae"
] + [f"vertebrae_T{i}" for i in range(1, 13)] + [               # posterior bounds (vertebral body), level reference
    # part "ribs"
    "sternum",                                                  # anterior bounds, station 3a
]
# Not requested any more (and why): clavicles (only part "muscles" -> skipping it saves one model;
# Trevor uses the lung apex instead), heart (pericardium from trunk_cavities covers it), thyroid,
# carotid / subclavian arteries, brachiocephalic trunk, C6/C7.

# Extra structures for the anatomy prior (2026-12-04). Not needed by the station rules, so they were left out of
# TOTAL_ROI; a separate task keeps .done_total valid and only adds these masks to the case folders.
PRIOR_ROI = ["heart", "brachiocephalic_trunk", "common_carotid_artery_left", "common_carotid_artery_right",
             "subclavian_artery_left", "subclavian_artery_right", "thyroid_gland", "inferior_vena_cava"]

TASKS = {
    # task: (roi_subset, needs licence, masks kept on disk)
    "total": (TOTAL_ROI, False, None),                                        # None = keep all it returns
    "total_prior": (PRIOR_ROI, False, None),                                  # anatomy prior extras (run on demand)
    "lung_vessels": (None, False, ["lung_airways", "lung_arteries"]),       # airway tree; arteries = PA stand-in
    "trunk_cavities": (None, False, ["thoracic_cavity", "mediastinum", "pericardium"]),
    "heartchambers_highres": (None, True, ["pulmonary_artery"]),            # optional, needs free academic licence
}


def find_ts_cli():
    exe = shutil.which("TotalSegmentator")
    if exe is None:
        sys.exit("TotalSegmentator CLI not found. Activate the `totalseg` env first.")
    return exe


def make_ts_input(ct_path: Path, tmp_dir: Path) -> Path:
    img = sitk.ReadImage(str(ct_path))
    sp = img.GetSpacing()
    if np.allclose(sp, (1.0, 1.0, 1.0)):
        raise ValueError(f"{ct_path} has 1x1x1 mm spacing: geometry was probably lost. Rebuild raw data.")
    nz = img.GetSize()[2]
    img.SetDirection(VNS_DIRECTION)
    # Keep the volume's physical position consistent with a downward z axis.
    img.SetOrigin((0.0, 0.0, (nz - 1) * sp[2]))
    out = tmp_dir / "ct_ts.nii.gz"
    sitk.WriteImage(img, str(out))
    return out


def run_task(exe, ts_input: Path, out_dir: Path, task: str, roi, fast: bool, device: str,
             n_save: int, log_file: Path):
    """Run one TS task. Its full stdout/stderr goes to log_file, not to the screen."""
    # -ns 1: one saving worker. TS defaults to several, and each holds a full-resolution
    # volume in RAM; on 512x512x700+ scans that ran out of memory (MemoryError while saving).
    cmd = [exe, "-i", str(ts_input), "-o", str(out_dir), "-ta", task, "-d", device,
           "-ns", str(n_save), "-nr", "1"]
    if roi:
        cmd += ["-rs", *roi]
    if fast:
        cmd += ["--fast"]
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    dt = time.time() - t0
    text = (res.stdout or "") + "\n" + (res.stderr or "")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_text(" ".join(cmd) + "\n\n" + text, encoding="utf-8", errors="replace")
    return res.returncode == 0, dt, text


def restore_geometry(ts_out_dir: Path, ref: sitk.Image, case_out: Path, keep=None):
    """Copy the kept TS masks onto the raw CT geometry (array untouched), save as uint8."""
    saved = []
    for f in sorted(ts_out_dir.glob("*.nii.gz")):
        if keep is not None and f.name.replace(".nii.gz", "") not in keep:
            continue
        m = sitk.ReadImage(str(f))
        arr = sitk.GetArrayFromImage(m)
        if arr.shape != sitk.GetArrayFromImage(ref).shape:
            raise RuntimeError(f"{f.name}: shape {arr.shape} != CT shape")
        out = sitk.GetImageFromArray((arr > 0).astype(np.uint8))
        out.CopyInformation(ref)
        sitk.WriteImage(out, str(case_out / f.name), useCompression=True)
        saved.append(f.name.replace(".nii.gz", ""))
    return saved


def centroid(path: Path):
    if not path.exists():
        return None
    a = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))  # z, y, x
    idx = np.argwhere(a > 0)
    return None if idx.size == 0 else idx.mean(0)  # (z, y, x)


def orientation_check(case_out: Path):
    """Expect: left lung at larger x, T1 above (smaller z) T12, sternum anterior (smaller y) to spine."""
    msgs = []
    lul, rul = centroid(case_out / "lung_upper_lobe_left.nii.gz"), centroid(case_out / "lung_upper_lobe_right.nii.gz")
    t1, t12 = centroid(case_out / "vertebrae_T1.nii.gz"), centroid(case_out / "vertebrae_T12.nii.gz")
    st, t6 = centroid(case_out / "sternum.nii.gz"), centroid(case_out / "vertebrae_T6.nii.gz")
    ok = True
    if lul is not None and rul is not None:
        good = lul[2] > rul[2]; ok &= good
        msgs.append(f"L/R: left-lung x={lul[2]:.0f} right-lung x={rul[2]:.0f} -> {'OK' if good else 'FLIPPED'}")
    if t1 is not None and t12 is not None:
        good = t1[0] < t12[0]; ok &= good
        msgs.append(f"S/I: T1 z={t1[0]:.0f} T12 z={t12[0]:.0f} -> {'OK' if good else 'FLIPPED'}")
    if st is not None and t6 is not None:
        good = st[1] < t6[1]; ok &= good
        msgs.append(f"A/P: sternum y={st[1]:.0f} T6 y={t6[1]:.0f} -> {'OK' if good else 'FLIPPED'}")
    return ok, "; ".join(msgs)


def hms(sec):
    sec = int(round(sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def failure_reason(text, needs_lic):
    if "MemoryError" in text:
        return "out of RAM (close other programs; keep --nr_thr_saving 1)"
    if "CUDA out of memory" in text or "OutOfMemoryError" in text:
        return "GPU out of memory"
    if needs_lic and "licen" in text.lower():
        return "licence missing: totalseg_set_license -l <key>"
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    errs = [l for l in lines if "Error" in l or "error" in l]
    return (errs[-1] if errs else (lines[-1] if lines else "failed"))[:150]


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--cases", nargs="+")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--tasks", nargs="+", default=["total", "lung_vessels", "trunk_cavities"], choices=list(TASKS))
    ap.add_argument("--fast", action="store_true", help="3 mm model, for quick tests only")
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--nr_thr_saving", type=int, default=1, help="TS saving workers (more = faster but more RAM)")
    ap.add_argument("--raw_dir", default=None, help="input root with <case>/ct.nii.gz (default data/raw/mipl_hr); "
                                                    "relative paths are relative to the project folder")
    ap.add_argument("--out_dir", default=None, help="output root (default data/processed/totalseg)")
    args = ap.parse_args()
    global RAW, OUT
    if args.raw_dir:
        RAW = Path(args.raw_dir) if Path(args.raw_dir).is_absolute() else ROOT / args.raw_dir
    if args.out_dir:
        OUT = Path(args.out_dir) if Path(args.out_dir).is_absolute() else ROOT / args.out_dir

    exe = find_ts_cli()
    cases = sorted(p.name for p in RAW.iterdir() if (p / "ct.nii.gz").exists()) if args.all else args.cases
    if not cases:
        sys.exit(f"No cases found in {RAW}. Run tools/build_raw_dataset.py first.")
    OUT.mkdir(parents=True, exist_ok=True)
    log_dir = OUT / "logs"
    log_path = OUT / "run_log.csv"
    progress_path = OUT / "run_progress.txt"
    new_log = not log_path.exists()

    def say(msg):
        """Print to the screen and append to run_progress.txt."""
        print(msg, flush=True)
        with open(progress_path, "a", encoding="utf-8") as pf:
            pf.write(msg + "\n")

    # work list: (case, task) still to do
    todo = [(c, t) for c in cases for t in args.tasks
            if args.overwrite or not (OUT / c / f".done_{t}").exists()]
    n_case = len(cases)
    say(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')}  {n_case} cases, tasks {' '.join(args.tasks)}, "
        f"{len(todo)} task runs to do (rest already done)")
    say(f"    full TotalSegmentator output per task: {log_dir}")

    t_start = time.time()
    durations = {t: [] for t in args.tasks}
    n_ok = n_fail = 0
    failed = []
    remaining = len(todo)

    def eta():
        est = 0.0
        left = {}
        for _, t in todo[len(todo) - remaining:]:
            left[t] = left.get(t, 0) + 1
        for t, k in left.items():
            d = durations.get(t) or [x for v in durations.values() for x in v]
            if not d:
                return "?"
            est += k * sum(d) / len(d)
        return hms(est)

    with open(log_path, "a", newline="") as fh:
        log = csv.writer(fh)
        if new_log:
            log.writerow(["case", "task", "ok", "seconds", "n_masks", "orientation", "note"])
        for ci, case in enumerate(cases, 1):
            tag = f"[{ci:>2}/{n_case}] {case:<12}"
            case_tasks = [t for t in args.tasks if (case, t) in todo]
            if not case_tasks:
                say(f"{tag} all tasks already done")
                continue
            ct_path = RAW / case / "ct.nii.gz"
            case_out = OUT / case
            case_out.mkdir(parents=True, exist_ok=True)
            try:
                ref = sitk.ReadImage(str(ct_path))
                td_obj = tempfile.TemporaryDirectory()
                td = Path(td_obj.name)
                ts_in = make_ts_input(ct_path, td)
            except Exception as e:
                for t in case_tasks:
                    remaining -= 1; n_fail += 1; failed.append((case, t, str(e)[:150]))
                    log.writerow([case, t, False, 0, 0, "", f"input error: {e}"[:200]])
                say(f"{tag} INPUT ERROR: {e}")
                continue
            for task in case_tasks:
                roi, needs_lic, keep = TASKS[task]
                say(f"{tag} {task:<15} running   (started {time.strftime('%H:%M:%S')})")
                ok, dt, text = run_task(exe, ts_in, td / task, task, roi, args.fast, args.device,
                                        args.nr_thr_saving, log_dir / f"{case}_{task}.log")
                n, note, orient = 0, "", ""
                if ok:
                    try:
                        n = len(restore_geometry(td / task, ref, case_out, keep))
                        (case_out / f".done_{task}").touch()
                    except Exception as e:
                        ok, note = False, f"saving masks failed: {e}"[:150]
                else:
                    note = failure_reason(text, needs_lic)
                remaining -= 1
                if ok:
                    n_ok += 1
                    durations[task].append(dt)
                    line = f"{tag} {task:<15} OK      {dt:6.0f} s  {n:2d} masks"
                    if task == "total":
                        o_ok, orient = orientation_check(case_out)
                        line += "  orientation " + ("OK" if o_ok else "FLIPPED -> stop and check!")
                else:
                    n_fail += 1
                    failed.append((case, task, note))
                    line = f"{tag} {task:<15} FAILED  {dt:6.0f} s  {note}  (log: logs/{case}_{task}.log)"
                say(f"{line}   | done {len(todo) - remaining}/{len(todo)}, elapsed {hms(time.time() - t_start)}, ETA {eta()}")
                log.writerow([case, task, ok, f"{dt:.1f}", n, orient, note])
                fh.flush()
            try:
                td_obj.cleanup()
            except Exception:
                pass  # Windows sometimes keeps a temp file locked; harmless

    say(f"=== finished {time.strftime('%H:%M:%S')}: {n_ok} OK, {n_fail} failed, total time {hms(time.time() - t_start)}")
    for t, d in durations.items():
        if d:
            say(f"    {t:<15} mean {sum(d) / len(d):.0f} s over {len(d)} runs")
    for c, t, why in failed:
        say(f"    FAILED {c} {t}: {why}")
    if failed:
        say("    Re-run the same command to retry only the failed tasks.")


if __name__ == "__main__":  # required on Windows (nnU-Net uses multiprocessing)
    main()
