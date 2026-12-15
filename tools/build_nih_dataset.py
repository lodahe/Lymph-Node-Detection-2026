"""NIH CT Lymph Nodes (mediastinal, MED_LYMPH_*) with the Bouget et al. refined labels -> our raw / crop format.

Run from the LNDetection_2026 folder (env: lndnnunet, or any env with SimpleITK, numpy, scipy, pandas):

    python tools/build_nih_dataset.py convert      # step 1: DICOM -> data/raw/nih/<case>/  (+ move excluded cases)
    python tools/run_totalseg.py --all --tasks trunk_cavities --raw_dir data/raw/nih --out_dir data/processed/totalseg_nih
                                                   # step 2 (env totalseg): thoracic_cavity + mediastinum
    python tools/build_nih_dataset.py crop         # step 3: same crop as notebook 03c + node table (07) + coverage

Inputs
  data/raw/nih_ctln/dicom/MED_LYMPH_NNN/*.dcm               (one CT series per patient, from IDC / TCIA)
  data/raw/nih_ctln/bouget_labels/CT_NIH_Annotations.zip    (NIH/PatN/patN_labels_LymphNodes.nii.gz + stations_nih.csv)
    Bouget labels are INSTANCE maps (one value per node; touching nodes keep different values), on the DICOM grid.

Excluded (moved, not deleted, to data/raw/nih_ctln/excluded/):
  MED_LYMPH_021, MED_LYMPH_073: 5 mm slices.   MED_LYMPH_043: no Bouget label (wrong field of view).

Outputs
  data/raw/nih/nih_NNN/{ct, ln_instances, ln_mask}.nii.gz, source.json
      same convention as data/raw/mipl_hr: VNS voxel order (+x patient left, +y posterior, +z INFERIOR),
      identity direction, origin 0, true spacing. DICOM/ITK (LPS, +z superior) is flipped along z once.
  data/processed/nih_ts_cavity_crop/nih_NNN/{ct, thorax_mask, ln_label, ln_instances, ln_label_v2}.nii.gz, crop.json
      ROI = TS thoracic_cavity | mediastinum, CT -1024 outside, cropped to the ROI bounding box (as notebook 03c).
      Nodes = Bouget instances (NOT re-labelled by connectivity). A node with any voxel outside the ROI -> ignore.
      ln_label_v2: 0 background / 1 target / 2 ignore with the same rules as notebook 07 (SA < 5 mm, > 30,000 mm3).
  data/meta/nih/{cases.csv, crop_summary.csv, nodes_raw.csv, nodes.csv, node_rules.json, coverage.txt}
"""
import argparse
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lnd import crop as C          # noqa: E402
from lnd import data as D          # noqa: E402
from lnd import nodes as N         # noqa: E402

SRC = ROOT / "data/raw/nih_ctln"
DICOM = SRC / "dicom"
LABEL_ZIP = SRC / "bouget_labels/CT_NIH_Annotations.zip"
LABEL_DIR = SRC / "bouget_labels"          # zip is extracted here (NIH/PatN/...)
EXCL = SRC / "excluded"
RAW = ROOT / "data/raw/nih"
TS = ROOT / "data/processed/totalseg_nih"
CROP = ROOT / "data/processed/nih_ts_cavity_crop"
META = ROOT / "data/meta/nih"

EXCLUDE = {21: "5 mm slices", 73: "5 mm slices", 43: "no Bouget label"}
TS_PARTS = ["thoracic_cavity", "mediastinum"]
FILL = -1024


def case_id(k):
    return f"nih_{k:03d}"


def read_dicom_series(folder):
    r = sitk.ImageSeriesReader()
    ids = r.GetGDCMSeriesIDs(str(folder))
    if not ids:
        raise RuntimeError(f"no DICOM series in {folder}")
    files = max((r.GetGDCMSeriesFileNames(str(folder), s) for s in ids), key=len)
    r.SetFileNames(files)
    img = r.Execute()
    return img, len(ids), len(files)


def convert(args):
    RAW.mkdir(parents=True, exist_ok=True)
    META.mkdir(parents=True, exist_ok=True)
    if not (LABEL_DIR / "NIH").exists():
        zipfile.ZipFile(LABEL_ZIP).extractall(LABEL_DIR)
        print("extracted", LABEL_ZIP.name, "->", LABEL_DIR / "NIH")

    # move excluded patients out of the dicom folder (reversible)
    EXCL.mkdir(parents=True, exist_ok=True)
    for k, why in EXCLUDE.items():
        src, dst = DICOM / f"MED_LYMPH_{k:03d}", EXCL / f"MED_LYMPH_{k:03d}"
        if src.exists() and not dst.exists():
            shutil.move(str(src), str(dst))
            (EXCL / f"MED_LYMPH_{k:03d}.txt").write_text(f"excluded: {why}\n")
            print(f"moved MED_LYMPH_{k:03d} -> {dst} ({why})")

    pats = sorted(int(p.name.split("_")[-1]) for p in DICOM.glob("MED_LYMPH_*") if p.is_dir())
    rows, t0 = [], time.time()
    for i, k in enumerate(pats, 1):
        c = case_id(k)
        out = RAW / c
        lab_p = LABEL_DIR / "NIH" / f"Pat{k}" / f"pat{k}_labels_LymphNodes.nii.gz"
        if not lab_p.exists():
            print(f"[{i}/{len(pats)}] MED_LYMPH_{k:03d}: no Bouget label, skipped"); continue
        if (out / "source.json").exists() and not args.overwrite:
            rows.append(json.loads((out / "source.json").read_text())); continue
        img, n_series, n_files = read_dicom_series(DICOM / f"MED_LYMPH_{k:03d}")
        lab = sitk.ReadImage(str(lab_p))
        # --- the Bouget label must sit on exactly this DICOM grid ---
        assert img.GetSize() == lab.GetSize(), (c, img.GetSize(), lab.GetSize())
        assert np.allclose(img.GetSpacing(), lab.GetSpacing(), atol=1e-3), (c, img.GetSpacing(), lab.GetSpacing())
        assert np.allclose(img.GetOrigin(), lab.GetOrigin(), atol=0.1), (c, img.GetOrigin(), lab.GetOrigin())
        assert np.allclose(img.GetDirection(), np.eye(3).ravel(), atol=1e-3), (c, "DICOM direction not axial identity", img.GetDirection())
        assert np.allclose(lab.GetDirection(), np.eye(3).ravel(), atol=1e-3), (c, "label direction", lab.GetDirection())
        sp = img.GetSpacing()
        ct = sitk.GetArrayFromImage(img)
        ct = np.clip(ct, -1024, 32767).astype(np.int16)[::-1]          # LPS (+z superior) -> VNS (+z inferior)
        inst = sitk.GetArrayFromImage(lab).astype(np.uint16)[::-1]
        D.write_like(np.ascontiguousarray(ct), sp, str(out / "ct.nii.gz"), sitk.sitkInt16)
        D.write_like(np.ascontiguousarray(inst), sp, str(out / "ln_instances.nii.gz"), sitk.sitkUInt16)
        D.write_like(np.ascontiguousarray((inst > 0).astype(np.uint8)), sp, str(out / "ln_mask.nii.gz"), sitk.sitkUInt8)
        ids = np.unique(inst); ids = ids[ids > 0]
        info = {"case_id": c, "patient": f"MED_LYMPH_{k:03d}", "bouget_pat": k, "n_dicom_series": n_series,
                "n_slices": n_files, "size_xyz": list(img.GetSize()), "spacing_xyz_mm": [round(s, 4) for s in sp],
                "dicom_origin_lps": [round(o, 2) for o in img.GetOrigin()], "flipped_z_to_vns": True,
                "n_bouget_nodes": int(len(ids)), "hu_min": int(ct.min()), "hu_max": int(ct.max())}
        (out / "source.json").write_text(json.dumps(info, indent=2))
        rows.append(info)
        print(f"[{i}/{len(pats)}] {c}: {img.GetSize()} spacing {tuple(round(s, 3) for s in sp)}, "
              f"{len(ids)} nodes, {n_series} series  [{time.time() - t0:.0f} s]", flush=True)
        del ct, inst, img, lab

    cases = pd.DataFrame(rows)
    cases.to_csv(META / "cases.csv", index=False)
    st = pd.read_csv(LABEL_DIR / "NIH" / "stations_nih.csv", sep=";", index_col=0)
    st.insert(0, "case_id", st.Patient_id.map(case_id))
    st = st[st.case_id.isin(cases.case_id)].rename(columns={"Label_value": "node_id"})
    st.to_csv(META / "bouget_stations.csv", index=False)
    print(f"\n{len(cases)} cases in {RAW} | {cases.n_bouget_nodes.sum()} Bouget nodes | "
          f"slice thickness: {cases.spacing_xyz_mm.map(lambda s: s[2]).value_counts().to_dict()}")
    print("next: python tools/run_totalseg.py --all --tasks trunk_cavities --raw_dir data/raw/nih --out_dir data/processed/totalseg_nih")


def crop(args):
    CROP.mkdir(parents=True, exist_ok=True)
    META.mkdir(parents=True, exist_ok=True)
    cases = sorted(p.name for p in RAW.iterdir() if (p / "ct.nii.gz").exists())
    missing = [c for c in cases if not all((TS / c / f"{p}.nii.gz").exists() for p in TS_PARTS)]
    if missing:
        sys.exit(f"TS masks missing for {len(missing)} cases, e.g. {missing[:5]}: run run_totalseg.py first")
    rows, node_rows, t0 = [], [], time.time()
    for i, c in enumerate(cases, 1):
        od = CROP / c
        if (od / "crop.json").exists() and not args.overwrite:
            rows.append(json.loads((od / "crop.json").read_text()))
            node_rows += pd.read_csv(od / "nodes_raw.csv").to_dict("records")
            continue
        img = sitk.ReadImage(str(RAW / c / "ct.nii.gz"))
        sp = img.GetSpacing()
        ct = sitk.GetArrayFromImage(img).astype(np.int16)
        inst = sitk.GetArrayFromImage(sitk.ReadImage(str(RAW / c / "ln_instances.nii.gz"))).astype(np.int32)
        roi = np.zeros(ct.shape, bool)
        for p in TS_PARTS:
            m = sitk.ReadImage(str(TS / c / f"{p}.nii.gz"))
            assert np.allclose(m.GetSpacing(), sp, atol=1e-4), (c, p, "spacing differs from CT")
            a = sitk.GetArrayFromImage(m) > 0
            assert a.shape == ct.shape, (c, p, a.shape, ct.shape)
            roi |= a
        del a
        bb = C.bbox_zyx(roi)
        sl = tuple(slice(s, e) for s, e in bb)
        ids = np.unique(inst); ids = ids[ids > 0]
        n_vox = np.bincount(inst.ravel(), minlength=int(ids.max()) + 1 if len(ids) else 1)
        n_in = np.bincount(inst[roi], minlength=len(n_vox))
        n_box = np.bincount(inst[sl].ravel(), minlength=len(n_vox))
        outside = np.zeros(len(n_vox), bool); outside[ids] = n_in[ids] < n_vox[ids]
        lost = [int(k) for k in ids if n_box[k] == 0]                   # node entirely outside the crop box
        label = np.zeros(inst.shape, np.uint8)
        label[(inst > 0) & ~outside[inst]] = 1
        label[(inst > 0) & outside[inst]] = 2
        org = C.origin_for(bb, sp)
        ct_c = np.where(roi[sl], ct[sl], FILL).astype(np.int16)
        D.write_like(ct_c, sp, str(od / "ct.nii.gz"), sitk.sitkInt16, origin=org)
        D.write_like(roi[sl].astype(np.uint8), sp, str(od / "thorax_mask.nii.gz"), sitk.sitkUInt8, origin=org)
        D.write_like(label[sl], sp, str(od / "ln_label.nii.gz"), sitk.sitkUInt8, origin=org)
        D.write_like(inst[sl].astype(np.uint16), sp, str(od / "ln_instances.nii.gz"), sitk.sitkUInt16, origin=org)
        # node table + target rules, exactly as notebook 07 (but Bouget instances)
        nr = N.node_table(c, inst[sl], label[sl], roi[sl].astype(np.uint8), sp, [b[0] for b in bb])
        nd = N.assign_targets(pd.DataFrame(nr), N.RULES) if nr else pd.DataFrame()
        tids = nd.node_id[nd.target].values if len(nd) else []
        D.write_like(N.label_v2(inst[sl], tids), sp, str(od / "ln_label_v2.nii.gz"), sitk.sitkUInt8, origin=org)
        pd.DataFrame(nr).to_csv(od / "nodes_raw.csv", index=False)
        node_rows += nr
        ln = inst > 0
        info = C.save_crop_json(str(od / "crop.json"), c, bb, ct.shape, sp, 0,
                                (int(len(ids)), int(len(ids) - outside.sum()), int(outside.sum())), FILL)
        info.update({"roi": "TotalSegmentator " + " | ".join(TS_PARTS),
                     "roi_volume_ml": round(float(roi.sum()) * sp[0] * sp[1] * sp[2] / 1000.0, 1),
                     "ln_voxel_coverage": round(float((ln & roi).sum()) / max(1, int(ln.sum())), 4),
                     "n_nodes_fully_inside": int(len(ids) - outside.sum()),
                     "n_nodes_partly_outside": int(sum(1 for k in ids if 0 < n_in[k] < n_vox[k])),
                     "n_nodes_fully_outside": int(sum(1 for k in ids if n_in[k] == 0)),
                     "n_nodes_lost_by_crop": len(lost), "lost_node_ids": lost,
                     "n_targets": int(len(tids)), "node_source": "Bouget instances"})
        (od / "crop.json").write_text(json.dumps(info, indent=2))
        # checks
        assert np.array_equal(ct_c[roi[sl]], ct[sl][roi[sl]]), "CT inside ROI changed"
        assert (ct_c[~roi[sl]] == FILL).all(), "CT outside ROI not filled"
        rows.append(info)
        print(f"[{i}/{len(cases)}] {c}: crop {info['crop_size_xyz']} kept {100 * info['volume_fraction_kept']:.0f}% | "
              f"LN voxel coverage {100 * info['ln_voxel_coverage']:.1f}% | nodes {len(ids)}: inside {info['n_nodes_fully_inside']}, "
              f"partly out {info['n_nodes_partly_outside']}, fully out {info['n_nodes_fully_outside']} | "
              f"targets {len(tids)}  [{time.time() - t0:.0f} s]", flush=True)
        del ct, inst, roi, label, ct_c

    summ = pd.DataFrame([{k: (v if not isinstance(v, (list, dict)) else str(v)) for k, v in r.items() if k != "ln_label"}
                         for r in rows])
    summ.to_csv(META / "crop_summary.csv", index=False)
    raw = pd.DataFrame(node_rows)
    raw.to_csv(META / "nodes_raw.csv", index=False)
    df = N.assign_targets(raw, N.RULES)
    st = META / "bouget_stations.csv"
    if st.exists():
        s = pd.read_csv(st)[["case_id", "node_id", "Primary_station", "Secondary_station", "Tertiary_station"]]
        df = df.drop(columns=["station"]).merge(s, on=["case_id", "node_id"], how="left")
        df["station"] = df.Primary_station.str.split(" - ").str[0]
    df.to_csv(META / "nodes.csv", index=False)
    json.dump({**N.RULES, "processed_dir": CROP.name, "nodes": "Bouget instances", "date": time.strftime("%Y-%m-%d")},
              open(META / "node_rules.json", "w"), indent=2)

    tot_vox_cov = (summ.ln_voxel_coverage * 1.0)
    lines = [
        f"NIH (Bouget labels), {len(summ)} cases, ROI = TS thoracic_cavity | mediastinum",
        f"LN voxel coverage per case: mean {100 * tot_vox_cov.mean():.1f}%, median {100 * tot_vox_cov.median():.1f}%, "
        f"min {100 * tot_vox_cov.min():.1f}% ({summ.case_id[tot_vox_cov.idxmin()]})",
        f"nodes {int(summ.n_nodes.sum())}: fully inside ROI {int(summ.n_nodes_fully_inside.sum())} "
        f"({100 * summ.n_nodes_fully_inside.sum() / summ.n_nodes.sum():.1f}%), partly outside {int(summ.n_nodes_partly_outside.sum())}, "
        f"fully outside {int(summ.n_nodes_fully_outside.sum())}, lost by the crop box {int(summ.n_nodes_lost_by_crop.sum())}",
        f"targets (label 1 in ln_label_v2): {int(df.target.sum())} | ignored: {int((~df.target).sum())} -> "
        + ", ".join(f"{k} {v}" for k, v in df.loc[~df.target, 'ignore_reason'].str.split(';').explode().value_counts().items()),
        f"volume kept: mean {100 * summ.volume_fraction_kept.mean():.1f}% (min {100 * summ.volume_fraction_kept.min():.1f}%, "
        f"max {100 * summ.volume_fraction_kept.max():.1f}%)",
        "cases with LN voxel coverage < 95%: " + ", ".join(f"{r.case_id} {100 * r.ln_voxel_coverage:.1f}%"
                                                          for r in summ[summ.ln_voxel_coverage < 0.95].itertuples()),
    ]
    if "station" in df:
        out = df[df.partly_outside]
        if len(out):
            lines.append("partly/fully outside nodes by Bouget station: " +
                         ", ".join(f"{k} {v}" for k, v in out.station.value_counts().head(12).items()))
    (META / "coverage.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nwritten: {CROP}, {META}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["convert", "crop"])
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    convert(a) if a.step == "convert" else crop(a)
