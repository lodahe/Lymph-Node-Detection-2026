"""Headless version of notebooks/17_nnunet_nih_cv.ipynb (same code, generated from it): NIH 87-case nnU-Net 5-fold CV.

Run (Anaconda Prompt, env lndnnunet), from the project folder:
    python tools/run_nih_cv.py
or tools\run_nih_after_crop.bat, which first waits until tools/build_nih_dataset.py crop has finished.
Safe to re-run: finished folds / evaluated cases are skipped, an interrupted fold resumes.
Tables are printed; figures and CSVs are saved (see the notebook for the paths).
"""
import matplotlib
matplotlib.use("Agg")


def display(x):
    import pandas as pd
    if isinstance(x, (pd.DataFrame, pd.Series)):
        with pd.option_context("display.width", 200, "display.max_columns", 50):
            print(x)
    else:
        print(x)


def main():
    from pathlib import Path
    import os, sys, json, shutil, subprocess, re, time, gc, copy
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import SimpleITK as sitk

    ROOT = Path(os.environ.get("LND_ROOT", r"E:\Users\yzh5474\LNDetection_2026"))
    NNUNET_BASE = ROOT / "nnunet"
    DATASET_ID = 511
    DATASETS = {DATASET_ID: "NIHBouget"}
    SRC_NAME = "NIHBouget"
    CROP = ROOT / "data/processed/nih_ts_cavity_crop"
    NODES_CSV = ROOT / "data/meta/nih/nodes.csv"
    CASES_CSV = ROOT / "data/meta/nih/cases.csv"
    LABEL_FILE = "ln_label_v2.nii.gz"
    SPLIT_FILE = ROOT / "data/splits/nih87_cv5_seed0.json"
    N_FOLDS, SEED = 5, 0

    TRAINER = "nnUNetTrainer_VoCo_150ep"
    PLANS = "nnUNetPlans_VoCo"
    CONFIG = "3d_fullres"
    FOLDS = [0, 1, 2, 3, 4]
    VOCO_WEIGHTS = ROOT / "models/pretrained/VoComni_nnunet.pt"
    REF_VOCO_PLANS = ROOT / "nnunet/nnUNet_preprocessed/Dataset501_LNDv2/nnUNetPlans_VoCo.json"   # network copied from here

    N_PROC_PRE = 2         # preprocessing processes (4 ran out of host RAM for 501)
    N_PROC_DA = 6          # data-augmentation workers
    N_PROC_EXPORT = 2      # nnU-Net's own end-of-training validation export
    RUN_TRAINING = True

    EVAL_CFG = ROOT / "experiments/configs/swinunetr_ctonly.yaml"   # evaluation parameters ("val" section), as in 12 / 15
    USE_TTA = False
    DEVICE = "cuda"
    EXPORT_TAG = "nih87_nnunet-vocomniNnunet150"
    EXPORT = True

    # ---- nnU-Net environment + command-line helpers ----
    RAW = NNUNET_BASE / "nnUNet_raw"
    PRE = NNUNET_BASE / "nnUNet_preprocessed"
    RES = NNUNET_BASE / "nnUNet_results"
    for p in (RAW, PRE, RES):
        p.mkdir(parents=True, exist_ok=True)
    os.environ["nnUNet_raw"] = str(RAW)
    os.environ["nnUNet_preprocessed"] = str(PRE)
    os.environ["nnUNet_results"] = str(RES)
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ.setdefault("nnUNet_compile", "f")


    def nnunet_exe(name):
        """nnUNetv2_* executable of the current kernel's conda env (Windows: <env>/Scripts/*.exe)."""
        env = Path(sys.executable).parent
        for c in (env / "Scripts" / f"{name}.exe", env / "Scripts" / name, env / "bin" / name, env / name):
            if c.exists():
                return str(c)
        w = shutil.which(name)
        if w is None:
            raise FileNotFoundError(f"{name} not found: the kernel must be the nnU-Net env (lndnnunet)")
        return w


    def run(args, log_file=None):
        """Run a command, stream its output here (and to log_file). Interrupting the kernel stops it."""
        args = [str(a) for a in args]
        print(">>", " ".join(args), flush=True)
        f = open(log_file, "a", encoding="utf-8") if log_file else None
        p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", bufsize=1, env=os.environ.copy())
        try:
            for line in p.stdout:
                print(line, end="", flush=True)
                if f:
                    f.write(line); f.flush()
            p.wait()
        except KeyboardInterrupt:
            p.terminate(); p.wait()
            print("\n[interrupted] subprocess stopped", flush=True)
            raise
        finally:
            if f:
                f.close()
        if p.returncode != 0:
            raise RuntimeError(f"command failed with return code {p.returncode}")


    def ds_name(i):
        return f"Dataset{i:03d}_{DATASETS[i] if i in DATASETS else SRC_NAME}"

    os.environ["nnUNet_n_proc_DA"] = str(N_PROC_DA)
    os.environ["nnUNet_def_n_proc"] = str(N_PROC_EXPORT)
    os.environ["LND_PRETRAINED"] = str(VOCO_WEIGHTS)
    DS = ds_name(DATASET_ID)
    MODEL_DIR = RES / DS / f"{TRAINER}__{PLANS}__{CONFIG}"
    OUT = MODEL_DIR / "cv_eval"
    print("dataset:", DS, "| model dir:", MODEL_DIR)

    import nnunetv2, torch
    src = ROOT / "src/lnd/nnunet/nnUNetTrainer_LND.py"
    dst_dir = Path(nnunetv2.__file__).parent / "training/nnUNetTrainer/variants/lnd"
    dst_dir.mkdir(parents=True, exist_ok=True)
    (dst_dir / "__init__.py").touch()
    shutil.copy2(src, dst_dir / src.name)
    print("trainer installed ->", dst_dir / src.name, "| CUDA:", torch.cuda.is_available())

    CASES = sorted(p.name for p in CROP.iterdir() if (p / "crop.json").exists() and (p / LABEL_FILE).exists())
    nodes = pd.read_csv(NODES_CSV)
    meta = pd.read_csv(CASES_CSV).set_index("case_id")
    print(f"{len(CASES)} cropped cases | nodes {len(nodes)}, targets {int(nodes.target.sum())}")
    assert len(CASES) == len(meta), f"{len(meta)} converted cases but {len(CASES)} crops: run tools/build_nih_dataset.py crop"
    no_target = sorted(set(CASES) - set(nodes.case_id[nodes.target]))
    print("cases without any target node:", no_target or "none")

    def link(src_p, dst_p):
        if dst_p.exists():
            return
        try:
            os.link(src_p, dst_p)
        except OSError:
            shutil.copy2(src_p, dst_p)

    d = RAW / DS
    (d / "imagesTr").mkdir(parents=True, exist_ok=True); (d / "labelsTr").mkdir(parents=True, exist_ok=True)
    for c in CASES:
        link(CROP / c / "ct.nii.gz", d / "imagesTr" / f"{c}_0000.nii.gz")
        link(CROP / c / LABEL_FILE, d / "labelsTr" / f"{c}.nii.gz")
    (d / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "CT"}, "labels": {"background": 0, "node": 1, "ignore": 2},
        "numTraining": len(CASES), "file_ending": ".nii.gz", "name": DATASETS[DATASET_ID],
        "description": "NIH CT Lymph Nodes (mediastinal, 87 cases) with Bouget refined labels; crop TS thoracic_cavity|mediastinum; "
                       "ln_label_v2 (1 target, 2 ignore: SA<5mm, >30000mm3, partly outside ROI)"}, indent=2))
    print(f"{d}: {len(list((d / 'imagesTr').glob('*.nii.gz')))} images, {len(list((d / 'labelsTr').glob('*.nii.gz')))} labels")

    if SPLIT_FILE.exists():
        split = json.loads(SPLIT_FILE.read_text())
        assert sorted(c for f in split["folds"] for c in f["val"]) == CASES, "existing split does not match the cases"
        print("loaded", SPLIT_FILE)
    else:
        rng = np.random.default_rng(SEED)
        thick = meta.loc[CASES, "spacing_xyz_mm"].map(lambda s: round(json.loads(s)[2] if isinstance(s, str) else s[2], 2))
        val = [[] for _ in range(N_FOLDS)]
        k = 0
        for t in sorted(thick.unique()):
            cs = list(rng.permutation(sorted(thick.index[thick == t])))
            for c in cs:
                val[k % N_FOLDS].append(c); k += 1
        split = {"seed": SEED, "stratified_by": "slice thickness",
                 "folds": [{"train": sorted(set(CASES) - set(v)), "val": sorted(v)} for v in val]}
        SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        SPLIT_FILE.write_text(json.dumps(split, indent=2))
        print("written", SPLIT_FILE)
    tg = nodes[nodes.target].groupby("case_id").size()
    for f, fd in enumerate(split["folds"]):
        print(f"fold {f}: {len(fd['val'])} val cases, {int(tg.reindex(fd['val']).fillna(0).sum())} target nodes")

    log_dir = NNUNET_BASE / "logs"; log_dir.mkdir(exist_ok=True)
    pre = PRE / DS
    if not (pre / "nnUNetPlans.json").exists():
        run([nnunet_exe("nnUNetv2_plan_and_preprocess"), "-d", DATASET_ID, "-pl", "ExperimentPlanner", "-c", "3d_fullres",
             "-np", N_PROC_PRE, "-npfp", N_PROC_PRE, "--verify_dataset_integrity"], log_file=log_dir / f"{DS}_plan_preprocess.log")
    else:
        print("nnUNetPlans.json exists: planning / preprocessing skipped")
    (pre / "splits_final.json").write_text(json.dumps([{"train": f["train"], "val": f["val"]} for f in split["folds"]], indent=2))

    plans = json.loads((pre / "nnUNetPlans.json").read_text())
    ref = json.loads(REF_VOCO_PLANS.read_text())
    p2 = copy.deepcopy(plans)
    p2["plans_name"] = PLANS
    c3, r3 = p2["configurations"]["3d_fullres"], ref["configurations"]["3d_fullres"]
    old_patch = list(c3["patch_size"])
    c3["architecture"] = copy.deepcopy(r3["architecture"])
    c3["batch_dice"] = r3.get("batch_dice", c3.get("batch_dice"))     # same loss setting as 501
    n = c3["architecture"]["arch_kwargs"]["n_stages"]
    m = 2 ** (n - 1)
    c3["patch_size"] = [max(m, (p // m) * m) for p in old_patch]
    (pre / f"{PLANS}.json").write_text(json.dumps(p2, indent=2))
    print(f"NIH plan: spacing {[round(s, 3) for s in c3['spacing']]}, median size {c3['median_image_size_in_voxels']}, "
          f"batch {c3['batch_size']}")
    print(f"patch {old_patch} -> {c3['patch_size']} (multiple of {m}); network = Dataset501 VoCo plans")

    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    import importlib, nnunetv2.training.nnUNetTrainer.variants.lnd.nnUNetTrainer_LND as T
    importlib.reload(T)
    pm = PlansManager(p2); cm = pm.get_configuration("3d_fullres")
    lm = pm.get_label_manager(json.loads((RAW / DS / "dataset.json").read_text()))
    net = get_network_from_plans(cm.network_arch_class_name, cm.network_arch_init_kwargs, cm.network_arch_init_kwargs_req_import,
                                 1, lm.num_segmentation_heads, allow_init=True, deep_supervision=True)
    rep = T.load_matching_weights(net, VOCO_WEIGHTS)
    body = [x[0] for x in rep["shape_mismatch"] if ".seg_layers." not in x[0]] + \
           [k for k in rep["missing_in_pretrained"] if ".seg_layers." not in k]
    print(f"VoCo load check: {rep['tensors_loaded']}/{rep['tensors_model']} tensors, "
          f"{100 * rep['nonhead_param_fraction_loaded']:.2f}% non-head params; not loaded outside heads: {body or 'none'}")
    assert not body
    del net

    if RUN_TRAINING:
        t_all = time.time()
        for f in FOLDS:
            fd = MODEL_DIR / f"fold_{f}"
            if (fd / "checkpoint_final.pth").exists():
                print(f"===== fold {f}: done, skipped =====", flush=True); continue
            a = [nnunet_exe("nnUNetv2_train"), DATASET_ID, CONFIG, f, "-tr", TRAINER, "-p", PLANS, "--npz"]
            if (fd / "checkpoint_latest.pth").exists():
                a += ["--c"]
            print(f"\n===== fold {f} ({time.strftime('%Y-%m-%d %H:%M')}) =====", flush=True)
            try:
                run(a, log_file=log_dir / f"{DS}_{TRAINER}__{PLANS}__{CONFIG}_fold{f}_{time.strftime('%Y%m%d_%H%M')}.log")
            except RuntimeError as e:
                if (fd / "checkpoint_final.pth").exists():
                    print(f"fold {f}: training finished; nnU-Net's own validation step failed ({e}) - checkpoint is fine", flush=True)
                else:
                    raise
        print(f"\nall folds done in {(time.time() - t_all) / 3600:.1f} h")

    def parse_log(fold_dir):
        rows, ep = {}, None
        for lf in sorted(Path(fold_dir).glob("training_log_*.txt")):
            for line in lf.read_text(encoding="utf-8", errors="replace").splitlines():
                msg = line.split(": ", 1)[1].strip() if ": " in line else line.strip()
                mm = re.fullmatch(r"Epoch (\d+)", msg)
                if mm:
                    ep = int(mm.group(1)); rows[ep] = {"epoch": ep}; continue
                if ep is None:
                    continue
                if mm := re.match(r"train_loss (-?[\d.eE+-]+)", msg): rows[ep]["train_loss"] = float(mm.group(1))
                elif mm := re.match(r"val_loss (-?[\d.eE+-]+)", msg): rows[ep]["val_loss"] = float(mm.group(1))
                elif msg.startswith("Pseudo dice"):
                    v = re.findall(r"-?\d+\.\d+(?:e-?\d+)?", msg.split("[", 1)[1]); rows[ep]["pseudo_dice"] = float(v[0]) if v else np.nan
                elif mm := re.match(r"Epoch time: ([\d.]+) s", msg): rows[ep]["epoch_time_s"] = float(mm.group(1))
        df = pd.DataFrame(sorted(rows.values(), key=lambda r: r["epoch"])).set_index("epoch") if rows else pd.DataFrame()
        if "pseudo_dice" in df:
            df["ema_pseudo_dice"] = df["pseudo_dice"].ewm(alpha=0.1, adjust=False).mean()
        return df

    n_ep = int(re.search(r"_(\d+)ep", TRAINER).group(1))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for f in FOLDS:
        df = parse_log(MODEL_DIR / f"fold_{f}")
        if not len(df):
            continue
        done = (MODEL_DIR / f"fold_{f}" / "checkpoint_final.pth").exists()
        print(f"fold {f}: epoch {int(df.index.max()) + 1}/{n_ep}{' (final)' if done else ''}, "
              f"median epoch time {df['epoch_time_s'].median():.0f} s" if "epoch_time_s" in df else f"fold {f}")
        if "ema_pseudo_dice" in df: ax[0].plot(df.index, df["ema_pseudo_dice"], label=f"fold {f}")
        if "train_loss" in df: ax[1].plot(df.index, df["train_loss"], label=f"fold {f} train")
    ax[0].set_title("EMA pseudo Dice"); ax[1].set_title("train loss")
    for a in ax: a.set_xlabel("epoch"); a.grid(alpha=.3); a.legend(fontsize=8)
    plt.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True); plt.savefig(OUT / "training_curves.png", dpi=110); plt.show()

    import yaml
    sys.path.insert(0, str(ROOT / "src"))
    from lnd.seg.metrics import evaluate_detection, summarize_detection, case_row, dice_ignore, remove_small
    from lnd.nodes import load_node_info
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO

    V = yaml.safe_load(EVAL_CFG.read_text())["val"]
    EVAL = dict(thr_hi=V.get("threshold", 0.5), thr_lo=V.get("froc_threshold", 0.1), min_volume_mm3=V.get("min_volume_mm3", 0.0),
                dilate_mm=V.get("relax_dilate_mm", 2.0), cover_frac=V.get("relax_cover", 0.5), cover_purity=V.get("relax_purity", 0.2))
    THR = EVAL["thr_hi"]
    NODE_INFO = load_node_info(NODES_CSV)
    FINAL_EP = int(re.search(r"_(\d+)ep", TRAINER).group(1))
    eval_dir = lambda f: MODEL_DIR / f"fold_{f}" / ("snapshot_eval_tta" if USE_TTA else "snapshot_eval") / f"ep{FINAL_EP:04d}"

    def to_json(det, dice):
        return {"dice": dice, "det": {r: {"recs": recs, "per_gt": {str(k): v for k, v in g.items()}} for r, (recs, g) in det.items()}}

    def from_json(dd):
        return {r: (v["recs"], {int(k): g for k, g in v["per_gt"].items()}) for r, v in dd["det"].items()}, dd["dice"]

    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=USE_TTA,
                                perform_everything_on_device=(DEVICE == "cuda"), device=torch.device(DEVICE),
                                verbose=False, allow_tqdm=False)
    reader = SimpleITKIO()
    t0 = time.time()
    for f in FOLDS:
        fd = MODEL_DIR / f"fold_{f}"
        out = eval_dir(f); out.mkdir(parents=True, exist_ok=True)
        todo = [c for c in split["folds"][f]["val"] if not (out / f"{c}.json").exists()]
        if not todo:
            continue
        if not (fd / "checkpoint_final.pth").exists():
            print(f"fold {f}: not trained yet, skipped"); continue
        predictor.initialize_from_trained_model_folder(str(MODEL_DIR), use_folds=(f,), checkpoint_name="checkpoint_final.pth")
        for c in todo:
            dc = CROP / c
            img, props = reader.read_images([str(dc / "ct.nii.gz")])
            sp_zyx = sitk.ReadImage(str(dc / "ct.nii.gz")).GetSpacing()[::-1]
            label = sitk.GetArrayFromImage(sitk.ReadImage(str(dc / LABEL_FILE)))
            inst = sitk.GetArrayFromImage(sitk.ReadImage(str(dc / "ln_instances.nii.gz"))).astype(np.int32)
            thorax = sitk.GetArrayFromImage(sitk.ReadImage(str(dc / "thorax_mask.nii.gz")))
            _, prob = predictor.predict_single_npy_array(img, props, None, None, True)
            prob = prob[1].astype(np.float32)
            dice = dice_ignore(remove_small((prob >= THR) & (thorax > 0), sp_zyx, EVAL["min_volume_mm3"]), label)
            det = evaluate_detection(prob, inst, NODE_INFO.get(c, {}), sp_zyx, thorax, **EVAL)
            (out / f"{c}.json").write_text(json.dumps(to_json(det, dice)))
            print(f"fold {f} {c}: Dice {dice:.3f} | {time.time() - t0:.0f} s", flush=True)
            del img, prob, label, inst, thorax, det; gc.collect()
    print("evaluation cache complete")

    cols = ["relaxed_cpm", "strict_cpm", "relaxed_sens@1", "relaxed_sens@2", "relaxed_sens@4", "relaxed_sens@8",
            "relaxed_max_sens", "relaxed_recall@thr", "relaxed_fp_per_case@thr", "dice_mean"]
    fold_rows, case_rows, dets_all, dices_all = [], [], [], []
    for f in FOLDS:
        val = split["folds"][f]["val"]
        files = [eval_dir(f) / f"{c}.json" for c in val]
        if not all(p.exists() for p in files):
            print(f"fold {f}: incomplete, left out"); continue
        dets, dices = zip(*[from_json(json.loads(p.read_text())) for p in files])
        fold_rows.append({"fold": f, **summarize_detection(list(dets), list(dices), THR)})
        for c, dt, di in zip(val, dets, dices):
            case_rows.append({"fold": f, "case": c, "dice": round(di, 4), **case_row(dt, THR)})
        dets_all += list(dets); dices_all += list(dices)
    folds_df = pd.DataFrame(fold_rows).set_index("fold")
    display(folds_df[cols].round(3))
    summary = pd.DataFrame({"fold mean": folds_df[cols].mean(), "fold std": folds_df[cols].std(),
                            "pooled": pd.Series(summarize_detection(dets_all, dices_all, THR))[cols]}).T
    print(f"{len(folds_df)} folds, {len(case_rows)} cases, prob >= {THR}, TTA={USE_TTA}:")
    display(summary.round(3))
    folds_df.to_csv(OUT / "folds.csv"); summary.to_csv(OUT / "summary.csv")
    pd.DataFrame(case_rows).to_csv(OUT / "cases.csv", index=False)

    def node_found(dd, rule="relaxed", thr=THR):
        recs = dd["det"][rule]["recs"]; per_gt = {int(k): v for k, v in dd["det"][rule]["per_gt"].items()}
        score = {}
        for r in recs:
            if r["status"] in ("tp", "dup"):
                for g in r["gt"]:
                    if g in per_gt and g not in score:
                        score[g] = r["score"]
        return {k: (bool(g["hit"] and score.get(k, -1) >= thr), bool(g["hit"])) for k, g in per_gt.items()}

    rows = []
    for f in folds_df.index:
        for c in split["folds"][f]["val"]:
            for nid, (ok, anyhit) in node_found(json.loads((eval_dir(f) / f"{c}.json").read_text())).items():
                rows.append({"case_id": c, "node_id": nid, "fold": f, "found": ok, "found_any_thr": anyhit})
    nf = pd.DataFrame(rows).merge(nodes, on=["case_id", "node_id"], how="left")
    nf["size"] = pd.cut(nf.sa_mm, [0, 7, 10, 15, 20, np.inf], right=False, labels=["5-7", "7-10", "10-15", "15-20", ">=20"])
    nf["enlarged"] = np.where(nf.sa_mm >= 10, ">=10 mm", "5-10 mm")
    nf["slice_mm"] = nf.case_id.map(meta.spacing_xyz_mm.map(lambda s: round(json.loads(s)[2] if isinstance(s, str) else s[2], 2)))
    GROUP = {"2R": "R_paratracheal", "4R": "R_paratracheal", "2L": "L_paratracheal", "4L": "L_paratracheal",
             "3a": "prevascular_AP", "3aR": "prevascular_AP", "3aL": "prevascular_AP", "5": "prevascular_AP", "6": "prevascular_AP",
             "7": "subcarinal", "7L": "subcarinal", "7R": "subcarinal", "3p": "posterior", "8": "posterior", "8L": "posterior",
             "8R": "posterior", "10R": "R_hilar", "11R": "R_hilar", "11Rs": "R_hilar", "11Ri": "R_hilar", "12R": "R_hilar",
             "10L": "L_hilar", "11L": "L_hilar", "12L": "L_hilar", "1R": "low_cervical", "1L": "low_cervical", "1": "low_cervical"}
    if "station" in nf:
        nf["station_group"] = nf.station.map(GROUP).fillna("other / undefined")
    tabs = {}
    for g in ["enlarged", "size", "station_group", "slice_mm", "fold"]:
        if g not in nf:
            continue
        t = nf.groupby(g, observed=True).agg(n=("found", "size"), recall=("found", "mean"), recall_any_thr=("found_any_thr", "mean")).round(3)
        tabs[g] = t
        print(f"=== recall @ {THR} (relaxed) by {g} ==="); display(t)
    pd.concat(tabs, names=["grouping", "group"]).to_csv(OUT / "recall_by_group.csv")
    nf.to_csv(OUT / "nodes_with_outcome.csv", index=False)
    print("saved to", OUT)

    if EXPORT:
        cdf = pd.DataFrame(case_rows)
        for f in folds_df.index:
            fd = MODEL_DIR / f"fold_{f}"
            dst = ROOT / "models/trained" / f"{EXPORT_TAG}_fold{f}"
            dst.mkdir(parents=True, exist_ok=True)
            for name in ("checkpoint_final.pth", "progress.png", "pretrained_load_report.json", "debug.json"):
                if (fd / name).exists() and not (dst / name).exists():
                    shutil.copy2(fd / name, dst / name)
            for name in ("plans.json", "dataset.json"):
                if (MODEL_DIR / name).exists():
                    shutil.copy2(MODEL_DIR / name, dst / name)
            for lf in fd.glob("training_log_*.txt"):
                shutil.copy2(lf, dst / lf.name)
            cdf[cdf.fold == f].to_csv(dst / f"val_fold{f}_cases_final.csv", index=False)
            (dst / "summary.json").write_text(json.dumps({
                "dataset": DS, "data": "NIH CT Lymph Nodes mediastinal, Bouget labels, 87 cases", "trainer": TRAINER, "plans": PLANS,
                "fold": int(f), "epoch": FINAL_EP, "pretrained": "VoComni_nnunet.pt", "split": str(SPLIT_FILE.relative_to(ROOT)),
                "val_cases": split["folds"][f]["val"], **{k: float(v) for k, v in folds_df.loc[f, cols].items()}}, indent=2))
            print("exported", dst)


if __name__ == "__main__":
    main()
