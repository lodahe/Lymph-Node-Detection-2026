r"""Headless version of notebooks/18_nnunet_nih_pretrain_finetune.ipynb (same code, generated from it):
experiment 2a = nnU-Net pretraining on 85 NIH cases, then 5-fold fine-tuning on our data, evaluation vs the 501 baseline.

Run (Anaconda Prompt, env lndnnunet), from the project folder:
    python tools/run_nih_pretrain_ft.py
or tools\run_nih_pretrain_ft.bat (writes nnunet\logs\nih_pretrain_ft_run.log).
Safe to re-run: finished folds / evaluated cases are skipped, an interrupted fold resumes.
Tables are printed; figures and CSVs are saved to nnunet/nnUNet_results/nih_pretrain_ft/.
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
    # # 18 · NIH pretraining → fine-tuning on our data (experiment 2a)
    #
    # Question: does a model that has first learned lymph nodes on the public NIH data (85 cases, Bouget labels) do better on
    # our 36 CV cases than the 501 baseline, which starts from VoCo weights only?
    #
    # | stage | data | init | trainer / folder |
    # |---|---|---|---|
    # | A. pretrain | Dataset511 NIH. Default: **reuse the notebook 17 CV model of fold 1** (69 training cases, trained without the outlier `nih_016`); option: train a new model on all 85 cases (extra fold 5) | VoCo (`VoComni_nnunet.pt`) | `nnUNetTrainer_VoCo_150ep`, `Dataset511_NIHBouget/.../fold_1` (or `fold_5`) |
    # | B. fine-tune | Dataset501 (ours), same 5 folds as 501 | stage A `checkpoint_final.pth` (every tensor, heads included) | `nnUNetTrainer_NIHft_150ep`, `Dataset501_LNDv2/nnUNetTrainer_NIHft_150ep__nnUNetPlans_VoCo__3d_fullres` |
    # | baseline | Dataset501 | VoCo | `nnUNetTrainer_VoCo_150ep` (already trained and evaluated) |
    #
    # Everything in stage B equals the 501 baseline (plans, preprocessing, splits, 150 epochs, learning rate, evaluation);
    # only the starting weights differ. The NIH plan has the same network as the 501 VoCo plan (notebook 17 copied it), so
    # the NIH checkpoint fits the 501 network exactly. The CT normalisation of each stage uses its own dataset statistics
    # (nnU-Net default); fine-tuning adapts to ours.
    #
    # Evaluation: as notebooks 12 / 15 (final epoch, original grid, no TTA, relaxed + strict rules), plus the same numbers
    # for enlarged nodes only (SA ≥ 10 mm; smaller target nodes re-scored as ignore), subgroup recall (notebook 13 features)
    # and nodes gained / lost against 501.
    #
    # `PRE_FROM_CV_FOLD = 1` (default) skips stage A training; `None` trains the 85-case model first.
    #
    # Time: stage A 0 h when reused (~2.4 h when trained); stage B ≈ 5 × 501 folds (~2.7 h each). Every training cell can be stopped and
    # re-run: finished folds are skipped, an interrupted fold resumes from its last checkpoint (`--c`).
    # Headless: `tools\run_nih_pretrain_ft.bat` (runs `tools/run_nih_pretrain_ft.py`, generated from this notebook).
    #
    # Kernel: `lndnnunet`.

    from pathlib import Path
    import os, sys, json, shutil, subprocess, re, time, gc, copy
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    ROOT = Path(os.environ.get("LND_ROOT", r"E:\Users\yzh5474\LNDetection_2026"))
    NNUNET_BASE = ROOT / "nnunet"
    CONFIG = "3d_fullres"
    PLANS = "nnUNetPlans_VoCo"
    FOLDS = [0, 1, 2, 3, 4]                                   # fine-tuning folds = 501 folds

    # stage A: NIH pretraining
    NIH_ID, NIH_NAME = 511, "NIHBouget"
    PRE_TRAINER = "nnUNetTrainer_VoCo_150ep"
    PRE_FROM_CV_FOLD = 1                                      # reuse this notebook-17 CV fold model (its val set holds nih_016);
                                                              # None = train a new model on all cases except PRE_EXCLUDE
    PRE_EXCLUDE = ["nih_006", "nih_016"]                      # no target / outlier: kept out of the new 85-case model
    PRE_FOLD = PRE_FROM_CV_FOLD if PRE_FROM_CV_FOLD is not None else 5   # 5 = extra fold appended to splits_final.json
    VOCO_WEIGHTS = ROOT / "models/pretrained/VoComni_nnunet.pt"

    # stage B: fine-tuning on our data
    SRC_ID, SRC_NAME = 501, "LNDv2"
    FT_TRAINER = "nnUNetTrainer_NIHft_150ep"
    BASE_TRAINER = "nnUNetTrainer_VoCo_150ep"                 # 501 baseline (already trained + evaluated)
    LABELS = {"base": "501 VoCo", "ft": "501 NIH-pretrained"}

    N_PROC_DA = 6          # data-augmentation workers (8 ran out of host RAM)
    N_PROC_EXPORT = 2      # nnU-Net's own end-of-training validation export
    RUN_PRETRAIN = True
    RUN_FINETUNE = True

    EVAL_CFG = ROOT / "experiments/configs/swinunetr_ctonly.yaml"      # evaluation parameters ("val" section), as in 12 / 15
    USE_TTA = False
    DEVICE = "cuda"
    NODE_FEATURES = ROOT / "experiments/analysis/miss_analysis/node_features.csv"      # notebook 13
    NODE_TS_OVERLAP = ROOT / "experiments/analysis/miss_analysis/node_ts_overlap.csv"  # notebook 13, extra cell
    ENLARGED_MM = 10.0
    OUT = NNUNET_BASE / "nnUNet_results" / "nih_pretrain_ft"
    EXPORT = True
    EXPORT_TAG_PRE = "nih85_nnunet-vocomniNnunet150"           # models/trained/<tag>_all  (stage A, only when trained here)
    EXPORT_TAG_FT = ("n41_nnunet-nih85Pre150Ft150" if PRE_FROM_CV_FOLD is None      # models/trained/<tag>_fold<k>  (stage B)
                     else f"n41_nnunet-nihCvF{PRE_FROM_CV_FOLD}Pre150Ft150")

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
    os.environ["nnUNet_n_proc_DA"] = str(N_PROC_DA)
    os.environ["nnUNet_def_n_proc"] = str(N_PROC_EXPORT)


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


    def run(args, log_file=None, extra_env=None):
        """Run a command, stream its output here (and to log_file). Interrupting the kernel stops it."""
        args = [str(a) for a in args]
        print(">>", " ".join(args), flush=True)
        env = os.environ.copy()
        env.update({k: str(v) for k, v in (extra_env or {}).items()})
        f = open(log_file, "a", encoding="utf-8") if log_file else None
        p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", bufsize=1, env=env)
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


    def train_fold(ds_id, ds, trainer, fold, pretrained, log_dir):
        """nnUNetv2_train one fold; skipped when finished, resumed (--c) when interrupted."""
        fd = RES / ds / f"{trainer}__{PLANS}__{CONFIG}" / f"fold_{fold}"
        if (fd / "checkpoint_final.pth").exists():
            print(f"===== {ds} {trainer} fold {fold}: done, skipped =====", flush=True)
            return
        a = [nnunet_exe("nnUNetv2_train"), ds_id, CONFIG, fold, "-tr", trainer, "-p", PLANS, "--npz"]
        if (fd / "checkpoint_latest.pth").exists():
            a += ["--c"]
        print(f"\n===== {ds} {trainer} fold {fold} ({time.strftime('%Y-%m-%d %H:%M')}) =====", flush=True)
        try:
            run(a, log_file=log_dir / f"{ds}_{trainer}__{PLANS}__{CONFIG}_fold{fold}_{time.strftime('%Y%m%d_%H%M')}.log",
                extra_env={"LND_PRETRAINED": pretrained})
        except RuntimeError as e:
            if (fd / "checkpoint_final.pth").exists():
                print(f"fold {fold}: training finished; nnU-Net's own validation step failed ({e}) - checkpoint is fine", flush=True)
            else:
                raise


    NIH_DS = f"Dataset{NIH_ID:03d}_{NIH_NAME}"
    SRC_DS = f"Dataset{SRC_ID:03d}_{SRC_NAME}"
    PRE_DIR = RES / NIH_DS / f"{PRE_TRAINER}__{PLANS}__{CONFIG}"
    PRE_CKPT = PRE_DIR / f"fold_{PRE_FOLD}" / "checkpoint_final.pth"
    MODEL_DIRS = {"base": RES / SRC_DS / f"{BASE_TRAINER}__{PLANS}__{CONFIG}",
                  "ft": RES / SRC_DS / f"{FT_TRAINER}__{PLANS}__{CONFIG}"}
    LOG_DIR = NNUNET_BASE / "logs"; LOG_DIR.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    print("stage A:", PRE_DIR / f"fold_{PRE_FOLD}")
    print("stage B:", MODEL_DIRS["ft"])
    print("baseline:", MODEL_DIRS["base"])

    # ## 1. Pre-flight checks
    # Installs the current trainer file (adds `nnUNetTrainer_NIHft_*`), checks that the NIH and 501 VoCo plans build the
    # same network, and adds fold 5 (= 85 training cases) to the Dataset511 splits. Folds 0–4 stay unchanged.

    import torch, nnunetv2
    src = ROOT / "src/lnd/nnunet/nnUNetTrainer_LND.py"
    dst_dir = Path(nnunetv2.__file__).parent / "training/nnUNetTrainer/variants/lnd"
    dst_dir.mkdir(parents=True, exist_ok=True)
    (dst_dir / "__init__.py").touch()
    shutil.copy2(src, dst_dir / src.name)
    assert "NIHft" in (dst_dir / src.name).read_text(), "trainer file is the old version (no NIHft trainer)"
    print("trainer installed ->", dst_dir / src.name, "| torch", torch.__version__, "| CUDA", torch.cuda.is_available())

    assert VOCO_WEIGHTS.exists(), VOCO_WEIGHTS
    for ds in (NIH_DS, SRC_DS):
        for f in (f"{PLANS}.json", "dataset.json", "splits_final.json"):
            assert (PRE / ds / f).exists(), f"{PRE / ds / f} missing (run notebook 17 for 511, 10/10b for 501)"
    arch = {ds: json.loads((PRE / ds / f"{PLANS}.json").read_text())["configurations"][CONFIG]["architecture"] for ds in (NIH_DS, SRC_DS)}
    assert arch[NIH_DS] == arch[SRC_DS], "NIH and 501 VoCo plans have different networks: the NIH checkpoint would not fit"
    labels = {ds: json.loads((RAW / ds / "dataset.json").read_text())["labels"] for ds in (NIH_DS, SRC_DS)}
    assert labels[NIH_DS] == labels[SRC_DS], f"label sets differ: {labels}"
    print("NIH and 501 plans: same network ✓, same labels", labels[SRC_DS], "✓")

    sp_path = PRE / NIH_DS / "splits_final.json"
    nih_splits = json.loads(sp_path.read_text())
    nih_cases = sorted({c for s in nih_splits[:5] for c in s["val"]})
    pre_split = {"train": sorted(set(nih_cases) - set(PRE_EXCLUDE)), "val": sorted(PRE_EXCLUDE)}
    if PRE_FROM_CV_FOLD is not None:
        pre_split = nih_splits[PRE_FROM_CV_FOLD]
        print(f"reusing CV fold {PRE_FROM_CV_FOLD}: trained on {len(pre_split['train'])} cases; "
              f"excluded cases in its training set: {[c for c in PRE_EXCLUDE if c in pre_split['train']] or 'none'}")
        assert "nih_016" not in pre_split["train"], "this fold was trained with the outlier nih_016: pick the fold whose val holds it"
    else:
        assert all(c in nih_cases for c in PRE_EXCLUDE), PRE_EXCLUDE
    if PRE_FROM_CV_FOLD is not None:
        pass
    elif len(nih_splits) > PRE_FOLD:
        assert nih_splits[PRE_FOLD] == pre_split, f"{sp_path} has a different fold {PRE_FOLD}"
        print(f"fold {PRE_FOLD} already in {sp_path.name}")
    else:
        assert len(nih_splits) == PRE_FOLD, f"expected {PRE_FOLD} folds in {sp_path}, found {len(nih_splits)}"
        nih_splits.append(pre_split)
        sp_path.write_text(json.dumps(nih_splits, indent=2))
        print(f"fold {PRE_FOLD} appended to {sp_path.name}")
    print(f"stage A: {len(pre_split['train'])} NIH training cases, 'val' = {pre_split['val']}")

    ref_splits = json.loads((PRE / SRC_DS / "splits_final.json").read_text())
    print("501 folds:", [len(s["val"]) for s in ref_splits[:5]], "validation cases")
    print("501 baseline final checkpoints:", [f for f in FOLDS if (MODEL_DIRS["base"] / f"fold_{f}" / "checkpoint_final.pth").exists()])

    # ## 2. Stage A: NIH model (reused CV fold by default; otherwise trained on 85 NIH cases, VoCo init, 150 epochs)

    if RUN_PRETRAIN and PRE_FROM_CV_FOLD is None:
        t0 = time.time()
        train_fold(NIH_ID, NIH_DS, PRE_TRAINER, PRE_FOLD, VOCO_WEIGHTS, LOG_DIR)
        print(f"stage A done ({(time.time() - t0) / 3600:.1f} h)")
    assert PRE_CKPT.exists(), f"{PRE_CKPT} missing: stage A has not finished"

    # ## 3. Check that the NIH checkpoint fits the 501 network
    # Every tensor, the segmentation heads included, must load (same network, same labels).

    import importlib
    import nnunetv2.training.nnUNetTrainer.variants.lnd.nnUNetTrainer_LND as T
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    importlib.reload(T)
    pm = PlansManager(json.loads((PRE / SRC_DS / f"{PLANS}.json").read_text())); cm = pm.get_configuration(CONFIG)
    lm = pm.get_label_manager(json.loads((RAW / SRC_DS / "dataset.json").read_text()))
    net = get_network_from_plans(cm.network_arch_class_name, cm.network_arch_init_kwargs, cm.network_arch_init_kwargs_req_import,
                                 1, lm.num_segmentation_heads, allow_init=True, deep_supervision=True)
    rep = T.load_matching_weights(net, PRE_CKPT)
    print(f"NIH checkpoint -> 501 network: {rep['tensors_loaded']}/{rep['tensors_model']} tensors, "
          f"{100 * rep['params_loaded'] / rep['params_model']:.2f}% of all params")
    assert rep["tensors_loaded"] == rep["tensors_model"], rep["shape_mismatch"] + rep["missing_in_pretrained"]
    del net

    # ## 4. Stage B: fine-tune on our data, all 5 folds

    if RUN_FINETUNE:
        t0 = time.time()
        for f in FOLDS:
            train_fold(SRC_ID, SRC_DS, FT_TRAINER, f, PRE_CKPT, LOG_DIR)
        print(f"stage B done ({(time.time() - t0) / 3600:.1f} h)")

    # ## 5. Training curves
    # EMA pseudo Dice per fold: NIH-pretrained (colour) vs 501 VoCo baseline (grey), and the stage A curve.
    # Can be run from a second kernel while training runs.

    def parse_log(fold_dir):
        rows, ep = {}, None
        for lf in sorted(Path(fold_dir).glob("training_log_*.txt")):
            for line in lf.read_text(encoding="utf-8", errors="replace").splitlines():
                msg = line.split(": ", 1)[1].strip() if ": " in line else line.strip()
                m = re.fullmatch(r"Epoch (\d+)", msg)
                if m:
                    ep = int(m.group(1)); rows[ep] = {"epoch": ep}; continue
                if ep is None:
                    continue
                if m := re.match(r"train_loss (-?[\d.eE+-]+)", msg): rows[ep]["train_loss"] = float(m.group(1))
                elif m := re.match(r"val_loss (-?[\d.eE+-]+)", msg): rows[ep]["val_loss"] = float(m.group(1))
                elif msg.startswith("Pseudo dice"):
                    v = re.findall(r"-?\d+\.\d+(?:e-?\d+)?", msg.split("[", 1)[1]); rows[ep]["pseudo_dice"] = float(v[0]) if v else np.nan
                elif m := re.match(r"Epoch time: ([\d.]+) s", msg): rows[ep]["epoch_time_s"] = float(m.group(1))
        df = pd.DataFrame(sorted(rows.values(), key=lambda r: r["epoch"])).set_index("epoch") if rows else pd.DataFrame()
        if "pseudo_dice" in df:
            df["ema_pseudo_dice"] = df["pseudo_dice"].ewm(alpha=0.1, adjust=False).mean()
        return df

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
    a = parse_log(PRE_DIR / f"fold_{PRE_FOLD}")
    if len(a):
        if "ema_pseudo_dice" in a: ax[0].plot(a.index, a["ema_pseudo_dice"], label="EMA pseudo Dice")
        if "train_loss" in a: ax[0].plot(a.index, a["train_loss"], label="train loss")
        print(f"stage A: epoch {int(a.index.max()) + 1}{' (final)' if PRE_CKPT.exists() else ''}")
    ax[0].set_title(f"stage A: NIH fold {PRE_FOLD} ({len(pre_split['train'])} training cases)")
    for f in FOLDS:
        b = parse_log(MODEL_DIRS["base"] / f"fold_{f}")
        d = parse_log(MODEL_DIRS["ft"] / f"fold_{f}")
        if "ema_pseudo_dice" in b:
            ax[1].plot(b.index, b["ema_pseudo_dice"], color="grey", lw=0.8, alpha=0.6, label=LABELS["base"] if f == 0 else None)
        if "ema_pseudo_dice" in d:
            ax[1].plot(d.index, d["ema_pseudo_dice"], lw=1.4, label=f"fold {f}")
        if "train_loss" in b:
            ax[2].plot(b.index, b["train_loss"], color="grey", lw=0.8, alpha=0.6, label=LABELS["base"] if f == 0 else None)
        if "train_loss" in d:
            ax[2].plot(d.index, d["train_loss"], lw=1.4, label=f"fold {f}")
        if len(d):
            print(f"stage B fold {f}: epoch {int(d.index.max()) + 1}"
                  f"{' (final)' if (MODEL_DIRS['ft'] / f'fold_{f}' / 'checkpoint_final.pth').exists() else ''}")
    ax[1].set_title(f"stage B: EMA pseudo Dice ({LABELS['ft']} vs grey baseline)"); ax[2].set_title("stage B: train loss")
    for x in ax: x.set_xlabel("epoch"); x.grid(alpha=.3); x.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(OUT / "training_curves.png", dpi=110); plt.show()

    # ## 6. 5-fold evaluation (final epoch), baseline and NIH-pretrained
    # Per-case results are cached in `fold_k/snapshot_eval/ep0150/` (they already exist for the baseline).

    import yaml, SimpleITK as sitk
    sys.path.insert(0, str(ROOT / "src"))
    from lnd.seg.metrics import evaluate_detection, summarize_detection, case_row, dice_ignore, remove_small
    from lnd.seg.subset import restrict_det, keep_ids_by_size, sens_at
    from lnd.nodes import load_node_info
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO

    cfg = yaml.safe_load(EVAL_CFG.read_text())
    V = cfg["val"]
    EVAL = dict(thr_hi=V.get("threshold", 0.5), thr_lo=V.get("froc_threshold", 0.1), min_volume_mm3=V.get("min_volume_mm3", 0.0),
                dilate_mm=V.get("relax_dilate_mm", 2.0), cover_frac=V.get("relax_cover", 0.5), cover_purity=V.get("relax_purity", 0.2))
    THR = EVAL["thr_hi"]
    CROP = ROOT / cfg["data"]["root"]
    LABEL_FILE = cfg["data"].get("label_file", "ln_label_v2.nii.gz")
    NODES_CSV = ROOT / cfg["data"].get("nodes_csv", "data/meta/nodes.csv")
    NODE_INFO = load_node_info(NODES_CSV)
    ref_splits = json.loads((PRE / SRC_DS / "splits_final.json").read_text())
    FINAL_EP = int(re.search(r"_(\d+)ep", FT_TRAINER).group(1))
    assert FINAL_EP == int(re.search(r"_(\d+)ep", BASE_TRAINER).group(1))

    def to_json(det, dice):
        return {"dice": dice, "det": {r: {"recs": recs, "per_gt": {str(k): v for k, v in g.items()}} for r, (recs, g) in det.items()}}

    def from_json(d):
        return {r: (v["recs"], {int(k): g for k, g in v["per_gt"].items()}) for r, v in d["det"].items()}, d["dice"]

    def eval_dir(m, f):
        return MODEL_DIRS[m] / f"fold_{f}" / ("snapshot_eval_tta" if USE_TTA else "snapshot_eval") / f"ep{FINAL_EP:04d}"

    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=USE_TTA,
                                perform_everything_on_device=(DEVICE == "cuda"), device=torch.device(DEVICE),
                                verbose=False, allow_tqdm=False)
    reader = SimpleITKIO()
    t0 = time.time()
    for m in MODEL_DIRS:
        for f in FOLDS:
            fd = MODEL_DIRS[m] / f"fold_{f}"
            out = eval_dir(m, f); out.mkdir(parents=True, exist_ok=True)
            todo = [c for c in sorted(ref_splits[f]["val"]) if not (out / f"{c}.json").exists()]
            if not todo:
                continue
            if not (fd / "checkpoint_final.pth").exists():
                print(f"{LABELS[m]} fold {f}: not trained yet, skipped"); continue
            predictor.initialize_from_trained_model_folder(str(MODEL_DIRS[m]), use_folds=(f,), checkpoint_name="checkpoint_final.pth")
            for c in todo:
                img, props = reader.read_images([str(RAW / SRC_DS / "imagesTr" / f"{c}_0000.nii.gz")])
                d = CROP / c
                sp_zyx = sitk.ReadImage(str(d / "ct.nii.gz")).GetSpacing()[::-1]
                label = sitk.GetArrayFromImage(sitk.ReadImage(str(d / LABEL_FILE)))
                inst = sitk.GetArrayFromImage(sitk.ReadImage(str(d / "ln_instances.nii.gz")))
                thorax = sitk.GetArrayFromImage(sitk.ReadImage(str(d / "thorax_mask.nii.gz")))
                assert img.shape[1:] == label.shape, f"{c}: grid mismatch {img.shape} vs {label.shape}"
                _, prob = predictor.predict_single_npy_array(img, props, None, None, True)
                del img
                prob = prob[1].astype(np.float32)
                dice = dice_ignore(remove_small((prob >= THR) & (thorax > 0), sp_zyx, EVAL["min_volume_mm3"]), label)
                det = evaluate_detection(prob, inst, NODE_INFO.get(c, {}), sp_zyx, thorax, **EVAL)
                (out / f"{c}.json").write_text(json.dumps(to_json(det, dice)))
                print(f"{LABELS[m]} fold {f} {c}: Dice {dice:.3f} | {time.time() - t0:.0f} s", flush=True)
                del prob, label, inst, thorax, det; gc.collect()
    print("evaluation cache complete")

    # ## 7. Comparison: all target nodes and enlarged nodes only
    # "enlarged": only target nodes with SA ≥ `ENLARGED_MM` count; smaller target nodes are re-scored as ignore nodes
    # (`lnd.seg.subset`), so a hit on them is neither TP nor FP and the background FPs stay the same.
    # Only folds that are finished for both models are compared.

    cols = ["relaxed_cpm", "strict_cpm", "relaxed_sens@1", "relaxed_sens@2", "relaxed_sens@4", "relaxed_sens@8",
            "relaxed_max_sens", "n_targets", "relaxed_recall@thr", "relaxed_fp_per_case@thr", "strict_recall@thr", "dice_mean"]
    SUBSETS = {"all": None, "enlarged": ENLARGED_MM}

    def load_fold(m, f):
        val = sorted(ref_splits[f]["val"])
        files = [eval_dir(m, f) / f"{c}.json" for c in val]
        if not all(p.exists() for p in files):
            return None
        dets, dices = zip(*[from_json(json.loads(p.read_text())) for p in files])
        return val, list(dets), list(dices)

    done = [f for f in FOLDS if all(load_fold(m, f) is not None for m in MODEL_DIRS)]
    print("folds evaluated for both models:", done)
    fold_rows, pooled_rows, case_rows, lit_rows = [], [], [], []
    for m in MODEL_DIRS:
        for sub, min_sa in SUBSETS.items():
            dets_all, dices_all = [], []
            for f in done:
                val, dets, dices = load_fold(m, f)
                if min_sa is not None:
                    dets = [restrict_det(d, keep_ids_by_size(NODE_INFO.get(c, {}), min_sa)) for c, d in zip(val, dets)]
                fold_rows.append({"model": LABELS[m], "subset": sub, "fold": f, **summarize_detection(dets, dices, THR)})
                if sub == "all":
                    for c, dt, di in zip(val, dets, dices):
                        case_rows.append({"model": LABELS[m], "fold": f, "case": c, "dice": round(di, 4), **case_row(dt, THR)})
                dets_all += dets; dices_all += dices
            if dets_all:
                pooled_rows.append({"model": LABELS[m], "subset": sub, **summarize_detection(dets_all, dices_all, THR)})
                lit_rows.append({"model": LABELS[m], "subset": sub, **{k: v for k, v in sens_at(dets_all, "relaxed").items()
                                                                       if k.startswith("sens@")}})
    folds_df = pd.DataFrame(fold_rows)
    pooled_df = pd.DataFrame(pooled_rows).set_index(["subset", "model"])
    g = folds_df.groupby(["subset", "model"])[cols]
    mean_df, std_df = g.mean(), g.std()
    print(f"fold mean (std), final epoch, prob >= {THR}, TTA={USE_TTA}:")
    display((mean_df.round(3).astype(str) + " (" + std_df.round(3).astype(str) + ")"))
    print("pooled over all CV cases:"); display(pooled_df[[c for c in cols if c in pooled_df]].round(3))
    print("pooled relaxed sensitivity at 1/2/3/4/6/8 FP per case:"); display(pd.DataFrame(lit_rows).set_index(["subset", "model"]).round(3))
    for sub in SUBSETS:
        pf = folds_df[folds_df.subset == sub].pivot(index="fold", columns="model", values="relaxed_cpm")[[LABELS["base"], LABELS["ft"]]]
        pf["diff"] = pf[LABELS["ft"]] - pf[LABELS["base"]]
        print(f"relaxed CPM per fold ({sub}); diff > 0 = NIH pretraining better:"); display(pf.round(3))
        if len(pf) > 1:
            print(f"  mean diff {pf['diff'].mean():+.3f}, folds better {int((pf['diff'] > 0).sum())}/{len(pf)}")
    folds_df.to_csv(OUT / "folds.csv", index=False); pooled_df.to_csv(OUT / "pooled.csv")
    pd.DataFrame(lit_rows).to_csv(OUT / "pooled_sens_at_fp.csv", index=False)
    pd.DataFrame(case_rows).to_csv(OUT / "cases.csv", index=False)
    print("saved to", OUT)

    # ## 8. Recall by node subgroup, and nodes gained / lost
    # Per target node, found at prob ≥ 0.5 under the relaxed rule; subgroups from notebook 13.

    def node_found(d, rule="relaxed", thr=THR):
        recs = d["det"][rule]["recs"]; per_gt = {int(k): v for k, v in d["det"][rule]["per_gt"].items()}
        score = {}
        for r in recs:
            if r["status"] in ("tp", "dup"):
                for g in r["gt"]:
                    if g in per_gt and g not in score:
                        score[g] = r["score"]
        return {k: bool(g["hit"] and score.get(k, -1) >= thr) for k, g in per_gt.items()}

    rows = []
    for m in MODEL_DIRS:
        for f in done:
            for c in sorted(ref_splits[f]["val"]):
                for nid, ok in node_found(json.loads((eval_dir(m, f) / f"{c}.json").read_text())).items():
                    rows.append({"case_id": c, "node_id": nid, "fold": f, "model": LABELS[m], "found": ok})
    nf = pd.DataFrame(rows).pivot_table(index=["case_id", "node_id", "fold"], columns="model", values="found", aggfunc="first")
    nf = nf[[LABELS["base"], LABELS["ft"]]].reset_index()
    nodes = pd.read_csv(NODES_CSV)
    nf = nf.merge(nodes[["case_id", "node_id", "sa_mm"]], on=["case_id", "node_id"], how="left")
    nf["size"] = pd.cut(nf.sa_mm, [0, 7, 10, 15, np.inf], right=False, labels=["5-7", "7-10", "10-15", ">=15"])
    nf["enlarged"] = np.where(nf.sa_mm >= ENLARGED_MM, f">={ENLARGED_MM:g} mm", f"<{ENLARGED_MM:g} mm")
    groups = ["enlarged", "size", "fold"]
    if NODE_FEATURES.exists():
        ft = pd.read_csv(NODE_FEATURES)
        nf = nf.merge(ft, on=["case_id", "node_id"], how="left")
        nf["contrast"] = pd.qcut(nf.hu_contrast.rank(method="first"), 3, labels=["low", "mid", "high"])
        nf["touch_vessel"] = np.where(nf.contact_vessel > 0.2, "yes", "no")
        groups += ["station_group", "contrast", "touch_vessel"]
    if NODE_TS_OVERLAP.exists():
        ov = pd.read_csv(NODE_TS_OVERLAP)[["case_id", "node_id", "in_lung_arteries"]]
        nf = nf.merge(ov, on=["case_id", "node_id"], how="left")
        nf["in_TS_lung_arteries"] = np.where(nf.in_lung_arteries > 0.1, ">10% inside", "no")
        groups += ["in_TS_lung_arteries"]
    models = [LABELS["base"], LABELS["ft"]]
    for mname in models:
        nf[mname] = nf[mname].astype(bool)
    nf["all"] = "all"
    sub_tables = {}
    for gname in ["all"] + groups:
        t = nf.groupby(gname, observed=True)[models].mean().round(3)
        t.insert(0, "n", nf.groupby(gname, observed=True).size())
        t["diff"] = (t[models[1]] - t[models[0]]).round(3)
        sub_tables[gname] = t
        print(f"=== recall @ {THR} by {gname} ==="); display(t)
    pd.concat(sub_tables, names=["grouping", "group"]).to_csv(OUT / "recall_by_subgroup.csv")
    gain = int((~nf[models[0]] & nf[models[1]]).sum()); loss = int((nf[models[0]] & ~nf[models[1]]).sum())
    print(f"{models[1]} vs {models[0]}: +{gain} nodes newly found, -{loss} nodes lost (net {gain - loss:+d}) of {len(nf)}")
    nf.to_csv(OUT / "nodes_with_outcome.csv", index=False)

    # ## 9. Export
    # Stage A → `models/trained/<EXPORT_TAG_PRE>_all/`; stage B → `models/trained/<EXPORT_TAG_FT>_fold<k>/`
    # (checkpoint, progress.png, load report, plans, dataset.json, training logs, per-case table, summary.json).

    def export(src_dir, model_dir, dst, info):
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("checkpoint_final.pth", "progress.png", "pretrained_load_report.json", "debug.json"):
            if (src_dir / name).exists() and not (dst / name).exists():
                shutil.copy2(src_dir / name, dst / name)
        for name in ("plans.json", "dataset.json"):
            if (model_dir / name).exists():
                shutil.copy2(model_dir / name, dst / name)
        for lf in src_dir.glob("training_log_*.txt"):
            shutil.copy2(lf, dst / lf.name)
        (dst / "summary.json").write_text(json.dumps(info, indent=2))
        print("exported", dst)

    if EXPORT:
        if PRE_CKPT.exists() and PRE_FROM_CV_FOLD is None:
            export(PRE_DIR / f"fold_{PRE_FOLD}", PRE_DIR, ROOT / "models/trained" / f"{EXPORT_TAG_PRE}_all", {
                "dataset": NIH_DS, "data": "NIH CT Lymph Nodes mediastinal, Bouget labels", "trainer": PRE_TRAINER, "plans": PLANS,
                "fold": PRE_FOLD, "train_cases": pre_split["train"] if "pre_split" in dir() else None, "excluded": PRE_EXCLUDE,
                "epoch": FINAL_EP, "pretrained": "VoComni_nnunet.pt", "use": "initialization for notebook 18 stage B"})
        cdf = pd.DataFrame(case_rows)
        for f in FOLDS:
            fd = MODEL_DIRS["ft"] / f"fold_{f}"
            if not (fd / "checkpoint_final.pth").exists():
                continue
            fr = folds_df[(folds_df.model == LABELS["ft"]) & (folds_df.fold == f)].set_index("subset")
            dst = ROOT / "models/trained" / f"{EXPORT_TAG_FT}_fold{f}"
            export(fd, MODEL_DIRS["ft"], dst, {
                "dataset": SRC_DS, "trainer": FT_TRAINER, "plans": PLANS, "configuration": CONFIG, "fold": f, "epoch": FINAL_EP,
                "pretrained": f"{NIH_DS} {PRE_TRAINER} fold {PRE_FOLD} checkpoint_final.pth (VoCo -> NIH, {len(pre_split['train'])} cases)",
                "eval_grid": "original", "tta": USE_TTA, "val_cases": sorted(ref_splits[f]["val"]),
                **({f"{s}_{k}": float(v) for s in fr.index for k, v in fr.loc[s, cols].items()} if len(fr) else {})})
            if len(cdf):
                cdf[(cdf.model == LABELS["ft"]) & (cdf.fold == f)].to_csv(dst / f"val_fold{f}_cases_final.csv", index=False)


if __name__ == "__main__":
    main()
