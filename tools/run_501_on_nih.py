r"""Headless version of notebooks/19_nnunet_501_on_nih.ipynb (same code, generated from it):
external test of the five Dataset501 nnU-Net models (and their ensemble) on the NIH CT Lymph Nodes data (Bouget labels).

Run (Anaconda Prompt, env lndnnunet), from the project folder:
    python tools/run_501_on_nih.py
or tools\run_501_on_nih.bat (writes nnunet\logs\run_501_on_nih.log).
Safe to re-run: evaluated cases are skipped.
Tables are printed; figures and CSVs are saved to nnunet/nnUNet_results/ext_501_on_nih/.
"""
import matplotlib
matplotlib.use("Agg")


def display(x):
    import pandas as pd
    if isinstance(x, (pd.DataFrame, pd.Series)):
        with pd.option_context("display.width", 200, "display.max_columns", 50, "display.max_rows", 200):
            print(x)
    else:
        print(x)


def main():
    # # 19 · External test: our Dataset501 nnU-Net models on the public NIH data
    #
    # The five 501 models (`nnUNetTrainer_VoCo_150ep`, trained on our 36 CV cases, VoCo init) are applied, unchanged, to the
    # NIH CT Lymph Nodes cases with the Bouget labels (Dataset511 crops, notebook 17). No NIH image was used in their training,
    # so this is a real external test: other scanners, other protocols, slice thickness 1.0–1.5 mm instead of 0.5 mm.
    #
    # - Each of the 5 fold models is evaluated on every NIH case, plus the **5-fold ensemble** (mean of the 5 probability maps,
    #   the usual nnU-Net way of using CV models on new data).
    # - Same ROI crop, label rules and detection evaluation as notebooks 12 / 17 (relaxed + strict rules, prob 0.5 operating point),
    #   final epoch, no TTA, no post-processing. nnU-Net resamples each NIH case to the 501 spacing and back.
    # - Main report: 85 cases (`nih_006` without targets and the outlier `nih_016` left out, as for notebook 17); 87 cases alongside.
    # - Two target sets: all annotated nodes (SA ≥ 5 mm) and enlarged nodes only (SA ≥ 10 mm; smaller target nodes re-scored as
    #   ignore, background FPs unchanged; `lnd.seg.subset`).
    # - Reference: the NIH in-domain 5-fold CV of notebook 17 (models trained on NIH), from its cached per-case results.
    #
    # Time: 5 forward passes per case, ~87 cases. Results are cached per case, so the run can be stopped and restarted.
    # Headless: `tools\run_501_on_nih.bat` (runs `tools/run_501_on_nih.py`, generated from this notebook). Kernel: `lndnnunet`.

    from pathlib import Path
    import os, sys, json, re, time, gc
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    ROOT = Path(os.environ.get("LND_ROOT", r"E:\Users\yzh5474\LNDetection_2026"))
    NNUNET_BASE = ROOT / "nnunet"
    CONFIG, PLANS = "3d_fullres", "nnUNetPlans_VoCo"

    SRC_DS = "Dataset501_LNDv2"                          # models under test
    SRC_TRAINER = "nnUNetTrainer_VoCo_150ep"
    FOLDS = [0, 1, 2, 3, 4]
    ENSEMBLE = True
    MODEL_TAG = "501 VoCo"

    NIH_DS = "Dataset511_NIHBouget"                       # NIH in-domain reference (notebook 17)
    NIH_TRAINER = "nnUNetTrainer_VoCo_150ep"
    NIH_SPLIT = ROOT / "data/splits/nih87_cv5_seed0.json"
    CROP = ROOT / "data/processed/nih_ts_cavity_crop"
    NODES_CSV = ROOT / "data/meta/nih/nodes.csv"
    CASES_CSV = ROOT / "data/meta/nih/cases.csv"
    LABEL_FILE = "ln_label_v2.nii.gz"
    EXCLUDE = ["nih_006", "nih_016"]                      # left out of the main (85-case) report
    ENLARGED_MM = 10.0

    EVAL_CFG = ROOT / "experiments/configs/swinunetr_ctonly.yaml"   # evaluation parameters ("val" section)
    USE_TTA = False
    DEVICE = "cuda"
    OUT = NNUNET_BASE / "nnUNet_results" / "ext_501_on_nih"

    import torch, yaml, SimpleITK as sitk
    os.environ["nnUNet_raw"] = str(NNUNET_BASE / "nnUNet_raw")
    os.environ["nnUNet_preprocessed"] = str(NNUNET_BASE / "nnUNet_preprocessed")
    os.environ["nnUNet_results"] = str(NNUNET_BASE / "nnUNet_results")
    os.environ.setdefault("nnUNet_compile", "f")
    sys.path.insert(0, str(ROOT / "src"))
    from lnd.seg.metrics import evaluate_detection, summarize_detection, case_row, dice_ignore, remove_small
    from lnd.seg.subset import restrict_det, keep_ids_by_size, sens_at
    from lnd.nodes import load_node_info
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO

    RES = NNUNET_BASE / "nnUNet_results"
    MODEL_DIR = RES / SRC_DS / f"{SRC_TRAINER}__{PLANS}__{CONFIG}"
    NIH_DIR = RES / NIH_DS / f"{NIH_TRAINER}__{PLANS}__{CONFIG}"
    V = yaml.safe_load(EVAL_CFG.read_text())["val"]
    EVAL = dict(thr_hi=V.get("threshold", 0.5), thr_lo=V.get("froc_threshold", 0.1), min_volume_mm3=V.get("min_volume_mm3", 0.0),
                dilate_mm=V.get("relax_dilate_mm", 2.0), cover_frac=V.get("relax_cover", 0.5), cover_purity=V.get("relax_purity", 0.2))
    THR = EVAL["thr_hi"]
    NODE_INFO = load_node_info(NODES_CSV)
    FINAL_EP = int(re.search(r"_(\d+)ep", NIH_TRAINER).group(1))

    CASES = sorted(p.name for p in CROP.iterdir() if (p / "crop.json").exists() and (p / LABEL_FILE).exists())
    MAIN = [c for c in CASES if c not in EXCLUDE]
    for f in FOLDS:
        assert (MODEL_DIR / f"fold_{f}" / "checkpoint_final.pth").exists(), f"501 fold {f} not trained"
    src_plans = json.loads((MODEL_DIR / "plans.json").read_text())["configurations"][CONFIG]
    print(f"{len(CASES)} NIH cases ({len(MAIN)} in the main report) | models: {MODEL_DIR.name}, folds {FOLDS}"
          f"{' + ensemble' if ENSEMBLE else ''}")
    print(f"501 model spacing {[round(s, 3) for s in src_plans['spacing']]} mm, patch {src_plans['patch_size']}")
    print("torch", torch.__version__, "| CUDA", torch.cuda.is_available())
    TAGS = [f"fold_{f}" for f in FOLDS] + (["ensemble"] if ENSEMBLE else [])
    for t in TAGS:
        (OUT / t).mkdir(parents=True, exist_ok=True)

    # ## 1. Inference + evaluation (cached per case and model in `ext_501_on_nih/<fold_k | ensemble>/<case>.json`)

    def to_json(det, dice):
        return {"dice": dice, "det": {r: {"recs": recs, "per_gt": {str(k): v for k, v in g.items()}} for r, (recs, g) in det.items()}}

    def from_json(d):
        return {r: (v["recs"], {int(k): g for k, g in v["per_gt"].items()}) for r, v in d["det"].items()}, d["dice"]

    predictors = {}
    for f in FOLDS:
        p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=USE_TTA,
                            perform_everything_on_device=(DEVICE == "cuda"), device=torch.device(DEVICE),
                            verbose=False, allow_tqdm=False)
        p.initialize_from_trained_model_folder(str(MODEL_DIR), use_folds=(f,), checkpoint_name="checkpoint_final.pth")
        predictors[f] = p
    reader = SimpleITKIO()

    def evaluate(prob, c, sp_zyx, label, inst, thorax):
        dice = dice_ignore(remove_small((prob >= THR) & (thorax > 0), sp_zyx, EVAL["min_volume_mm3"]), label)
        det = evaluate_detection(prob, inst, NODE_INFO.get(c, {}), sp_zyx, thorax, **EVAL)
        return to_json(det, dice)

    t0 = time.time()
    todo = [c for c in CASES if not all((OUT / t / f"{c}.json").exists() for t in TAGS)]
    print(f"{len(CASES) - len(todo)} cases cached, {len(todo)} to run")
    for i, c in enumerate(todo):
        dc = CROP / c
        img, props = reader.read_images([str(dc / "ct.nii.gz")])
        sp_zyx = sitk.ReadImage(str(dc / "ct.nii.gz")).GetSpacing()[::-1]
        label = sitk.GetArrayFromImage(sitk.ReadImage(str(dc / LABEL_FILE)))
        inst = sitk.GetArrayFromImage(sitk.ReadImage(str(dc / "ln_instances.nii.gz"))).astype(np.int32)
        thorax = sitk.GetArrayFromImage(sitk.ReadImage(str(dc / "thorax_mask.nii.gz")))
        assert img.shape[1:] == label.shape, f"{c}: grid mismatch {img.shape} vs {label.shape}"
        acc, msg = None, []
        for f in FOLDS:
            _, prob = predictors[f].predict_single_npy_array(img, props, None, None, True)
            prob = prob[1].astype(np.float32)
            r = evaluate(prob, c, sp_zyx, label, inst, thorax)
            (OUT / f"fold_{f}" / f"{c}.json").write_text(json.dumps(r))
            msg.append(f"{r['dice']:.2f}")
            acc = prob if acc is None else acc + prob
            del prob
        if ENSEMBLE:
            acc /= len(FOLDS)
            r = evaluate(acc, c, sp_zyx, label, inst, thorax)
            (OUT / "ensemble" / f"{c}.json").write_text(json.dumps(r))
            msg.append(f"ens {r['dice']:.2f}")
        print(f"[{i + 1}/{len(todo)}] {c}: Dice {' / '.join(msg)} | {time.time() - t0:.0f} s", flush=True)
        del img, acc, label, inst, thorax; gc.collect()
    print("evaluation cache complete")

    # ## 2. Results: all annotated nodes and enlarged nodes only
    # For each model: all cases pooled (each model sees every NIH case). "single models" = mean ± SD over the 5 fold models.
    # "NIH in-domain CV" = notebook 17 (models trained on NIH; each case predicted by the fold model that did not see it).

    cols = ["relaxed_cpm", "strict_cpm", "relaxed_sens@1", "relaxed_sens@2", "relaxed_sens@4", "relaxed_sens@8",
            "relaxed_max_sens", "relaxed_recall@thr", "relaxed_fp_per_case@thr", "strict_recall@thr", "dice_mean", "n_targets"]
    SUBSETS = {"all": None, "enlarged": ENLARGED_MM}

    def load(tag_dir, cases):
        files = [tag_dir / f"{c}.json" for c in cases]
        missing = [p.name for p in files if not p.exists()]
        if missing:
            return None
        dets, dices = zip(*[from_json(json.loads(p.read_text())) for p in files])
        return list(dets), list(dices)

    def restrict(dets, cases, min_sa):
        return dets if min_sa is None else [restrict_det(d, keep_ids_by_size(NODE_INFO.get(c, {}), min_sa)) for c, d in zip(cases, dets)]

    nih_split = json.loads(NIH_SPLIT.read_text())
    case_fold = {c: k for k, fo in enumerate(nih_split["folds"]) for c in fo["val"]}
    REF = "NIH in-domain CV (nb 17)"
    SOURCES = {t: (OUT / t, None) for t in TAGS}
    SOURCES[REF] = (None, lambda c: NIH_DIR / f"fold_{case_fold[c]}" / "snapshot_eval" / f"ep{FINAL_EP:04d}" / f"{c}.json")

    def load_source(name, cases):
        d, fn = SOURCES[name]
        if fn is None:
            return load(d, cases)
        files = [fn(c) for c in cases]
        if not all(p.exists() for p in files):
            return None
        dets, dices = zip(*[from_json(json.loads(p.read_text())) for p in files])
        return list(dets), list(dices)

    rows, lit = [], []
    MAIN_LBL, ALL_LBL = f"{len(MAIN)} cases", f"{len(CASES)} cases"
    for case_set, cases in ((MAIN_LBL, MAIN), (ALL_LBL, CASES)):
        for name in SOURCES:
            got = load_source(name, cases)
            if got is None:
                print(f"{name}: results missing for {case_set}, left out"); continue
            dets, dices = got
            for sub, min_sa in SUBSETS.items():
                dd = restrict(dets, cases, min_sa)
                rows.append({"cases": case_set, "subset": sub, "model": name, **summarize_detection(dd, dices, THR)})
                lit.append({"cases": case_set, "subset": sub, "model": name,
                            **{k: v for k, v in sens_at(dd, "relaxed").items() if k.startswith("sens@")}})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(lit).to_csv(OUT / "sens_at_fp.csv", index=False)

    singles = [f"fold_{f}" for f in FOLDS]
    for case_set in (MAIN_LBL, ALL_LBL):
        for sub in SUBSETS:
            r = res[(res.cases == case_set) & (res.subset == sub)].set_index("model")[cols]
            if not len(r):
                continue
            tab = pd.DataFrame({
                "single models (mean)": r.loc[r.index.intersection(singles)].mean(),
                "single models (SD)": r.loc[r.index.intersection(singles)].std(),
                **({"5-fold ensemble": r.loc["ensemble"]} if "ensemble" in r.index else {}),
                **({REF: r.loc[REF]} if REF in r.index else {})}).T
            print(f"=== {case_set}, {sub} {'(SA >= %g mm)' % ENLARGED_MM if sub == 'enlarged' else '(SA >= 5 mm)'} ===")
            display(tab.round(3))
    l = pd.DataFrame(lit)
    print(f"relaxed sensitivity at 1/2/3/4/6/8 FP per case ({MAIN_LBL}):")
    display(l[(l.cases == MAIN_LBL) & l.model.isin(["ensemble", REF])].set_index(["subset", "model"]).drop(columns="cases").round(3))
    print(f"per fold model, {MAIN_LBL} (relaxed CPM):")
    display(res[(res.cases == MAIN_LBL) & res.model.isin(singles)].pivot(index="model", columns="subset", values="relaxed_cpm").round(3))

    # ## 3. FROC curves (85 cases): 501 ensemble (external) vs NIH in-domain CV

    def froc_curve(case_results):
        n_cases = len(case_results); n_tgt = sum(len(g) for _, g in case_results)
        recs = sorted((r for cr, _ in case_results for r in cr if r["status"] in ("tp", "fp")), key=lambda r: -r["score"])
        tp = np.cumsum([r["n_hit"] if r["status"] == "tp" else 0 for r in recs]); fp = np.cumsum([r["status"] == "fp" for r in recs])
        return fp / max(n_cases, 1), tp / max(n_tgt, 1)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, (sub, min_sa) in zip(ax, SUBSETS.items()):
        for name, style in (("ensemble", "-"), (REF, "--")) + tuple((t, ":") for t in singles):
            got = load_source(name, MAIN) if name in SOURCES else None
            if got is None:
                continue
            x, y = froc_curve([d["relaxed"] for d in restrict(got[0], MAIN, min_sa)])
            lab = {"ensemble": f"{MODEL_TAG} 5-fold ensemble (external)"}.get(name, name)
            a.plot(x, y, style, lw=1.8 if name in ("ensemble", REF) else 0.8, alpha=1 if name in ("ensemble", REF) else 0.5,
                   label=lab if name in ("ensemble", REF, "fold_0") else None, color=None if name in ("ensemble", REF) else "grey")
        a.set_xscale("log"); a.set_xlim(0.125, 16); a.set_ylim(0, 1); a.grid(alpha=.3)
        for f in (1, 2, 4, 8):
            a.axvline(f, color="k", lw=0.4, alpha=0.3)
        a.set_xlabel("FP per case"); a.set_ylabel("sensitivity (relaxed)")
        a.set_title(f"NIH, {MAIN_LBL}: {'all nodes (SA >= 5 mm)' if sub == 'all' else 'enlarged nodes (SA >= 10 mm)'}")
        a.legend(fontsize=8, loc="lower right")
    plt.tight_layout(); plt.savefig(OUT / "froc_501_on_nih.png", dpi=120); plt.show()

    # ## 4. Recall by subgroup and per case (ensemble vs NIH in-domain, relaxed, prob ≥ 0.5, 85 cases)

    def node_found(d, rule="relaxed", thr=THR):
        recs = d["det"][rule]["recs"]; per_gt = {int(k): v for k, v in d["det"][rule]["per_gt"].items()}
        score = {}
        for r in recs:
            if r["status"] in ("tp", "dup"):
                for g in r["gt"]:
                    if g in per_gt and g not in score:
                        score[g] = r["score"]
        return {k: bool(g["hit"] and score.get(k, -1) >= thr) for k, g in per_gt.items()}

    cmp_models = (["ensemble"] if ENSEMBLE else singles[:1]) + [REF]
    rows = []
    for name in cmp_models:
        d, fn = SOURCES[name]
        for c in MAIN:
            p = fn(c) if fn else d / f"{c}.json"
            if not p.exists():
                continue
            for nid, ok in node_found(json.loads(p.read_text())).items():
                rows.append({"case_id": c, "node_id": nid, "model": name, "found": ok})
    nf = pd.DataFrame(rows).pivot_table(index=["case_id", "node_id"], columns="model", values="found", aggfunc="first").reset_index()
    nodes = pd.read_csv(NODES_CSV)
    keep = [c for c in ("case_id", "node_id", "sa_mm", "station") if c in nodes]
    nf = nf.merge(nodes[keep], on=["case_id", "node_id"], how="left")
    nf["size"] = pd.cut(nf.sa_mm, [0, 7, 10, 15, 20, np.inf], right=False, labels=["5-7", "7-10", "10-15", "15-20", ">=20"])
    nf["enlarged"] = np.where(nf.sa_mm >= ENLARGED_MM, f">={ENLARGED_MM:g} mm", f"<{ENLARGED_MM:g} mm")
    meta = pd.read_csv(CASES_CSV).set_index("case_id")
    if "spacing_xyz_mm" in meta:
        nf["slice_mm"] = nf.case_id.map(meta.spacing_xyz_mm.map(lambda s: round(json.loads(s)[2] if isinstance(s, str) else s[2], 2)))
    GROUP = {"2R": "R_paratracheal", "4R": "R_paratracheal", "2L": "L_paratracheal", "4L": "L_paratracheal",
             "3a": "prevascular_AP", "3aR": "prevascular_AP", "3aL": "prevascular_AP", "5": "prevascular_AP", "6": "prevascular_AP",
             "7": "subcarinal", "7L": "subcarinal", "7R": "subcarinal", "3p": "posterior", "8": "posterior", "8L": "posterior",
             "8R": "posterior", "10R": "R_hilar", "11R": "R_hilar", "11Rs": "R_hilar", "11Ri": "R_hilar", "12R": "R_hilar",
             "10L": "L_hilar", "11L": "L_hilar", "12L": "L_hilar", "1R": "low_cervical", "1L": "low_cervical", "1": "low_cervical"}
    if "station" in nf:
        nf["station_group"] = nf.station.astype(str).map(GROUP).fillna("other / undefined")
    cm = [m for m in cmp_models if m in nf]
    for m in cm:
        nf[m] = nf[m].astype(bool)
    nf["all"] = "all"
    tabs = {}
    for g in [x for x in ("all", "enlarged", "size", "station_group", "slice_mm") if x in nf]:
        t = nf.groupby(g, observed=True)[cm].mean().round(3)
        t.insert(0, "n", nf.groupby(g, observed=True).size())
        if len(cm) == 2:
            t["diff (external - in-domain)"] = (t[cm[0]] - t[cm[1]]).round(3)
        tabs[g] = t
        print(f"=== recall @ {THR} by {g} ==="); display(t)
    pd.concat(tabs, names=["grouping", "group"]).to_csv(OUT / "recall_by_group.csv")
    nf.to_csv(OUT / "nodes_with_outcome.csv", index=False)

    case_rows = []
    for name in cm:
        d, fn = SOURCES[name]
        for c in MAIN:
            p = fn(c) if fn else d / f"{c}.json"
            if p.exists():
                dt, di = from_json(json.loads(p.read_text()))
                case_rows.append({"model": name, "case": c, "dice": round(di, 4), **case_row(dt, THR)})
    cdf = pd.DataFrame(case_rows)
    cdf.to_csv(OUT / "cases.csv", index=False)
    if len(cm) == 2 and len(cdf):
        fp_col = [c for c in cdf.columns if "fp" in c.lower() and "relaxed" in c.lower()]
        if fp_col:
            w = cdf.pivot(index="case", columns="model", values=fp_col[0])
            print(f"cases with the most FPs ({fp_col[0]}), external model:")
            display(w.sort_values(cm[0], ascending=False).head(10))
    print("saved to", OUT)


if __name__ == "__main__":
    main()
