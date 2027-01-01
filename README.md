# LNDetection_2026

3D lymph node (LN) detection in chest CT, for bronchoscopy planning in the MIPL Virtual Navigation System (VNS).

This project continues our earlier LN work ([He and Higgins, SPIE Medical Imaging 2025](#reference)). It rebuilds the dataset with correct voxel geometry, adds automatic IASLC station maps derived from TotalSegmentator, and compares several 3D networks (Swin UNETR with different pretrained initializations, and nnU-Net v2) under one detection-oriented evaluation. The end goal is a model that runs on a planning CT inside VNS and returns lymph node candidates the route planner can use.

> **Data availability.** The CT scans and annotations are not part of this repository. Under the current data-use agreement they cannot be shared. They may be released later. The [Dataset](#dataset) section describes the folder structure and file formats so the code can be read and adapted.

---

## Contents

- [Pipeline](#pipeline)
- [Repository layout](#repository-layout)
- [Dataset](#dataset)
- [Environments](#environments)
- [Usage](#usage)
- [Evaluation](#evaluation)
- [Results](#results)
- [Conventions](#conventions)
- [Reference](#reference)

---

## Pipeline

```
raw CT + LN masks ──► TotalSegmentator ──► ROI crop ──► node instances / labels ──► splits ──► training ──► prediction + FROC
 (build_raw_dataset)   (run_totalseg)       (03c)         (07)                         (04)       (05 / 11)    (06 / 12)
                              │
                              └──► station maps (make_station_maps) ──► station groups (03d) ──► station-prior training (05b)
```

1. **Raw dataset**: rebuild every case on its original voxel grid with the true spacing (`tools/build_raw_dataset.py`).
2. **Anatomy**: run TotalSegmentator (`total`, `lung_vessels`, `trunk_cavities`) on every CT (`tools/run_totalseg.py`).
3. **ROI crop**: set the CT to −1024 HU outside TotalSegmentator `thoracic_cavity ∪ mediastinum`, then crop the CT and all masks to the ROI bounding box (`notebooks/03c_crop_ts_cavity.ipynb`).
4. **Node instances and training labels**: one ID per node, a per-node attribute table, and target/ignore rules (`notebooks/07_node_instances.ipynb`).
5. **Splits**: 5 locked test patients plus 5-fold patient-level CV, balanced on target-node count (`notebooks/04_make_splits.ipynb`).
6. **Training**:
   - Swin UNETR, CT only (`notebooks/05_train_swinunetr.ipynb`, or `tools/train_swinunetr.py`)
   - Swin UNETR with a station prior (`notebooks/05b_train_swinunetr_station.ipynb`)
   - nnU-Net v2 baseline (`notebooks/10_nnunet_prepare.ipynb`, `notebooks/11_nnunet_train.ipynb`)
7. **Prediction and evaluation**: map predictions back to the original grid and compute relaxed and strict FROC (`notebooks/06_predict_swinunetr.ipynb`, `tools/predict_swinunetr.py`).

## Repository layout

```
LNDetection_2026/
├── src/lnd/                    project package (add src/ to PYTHONPATH; notebooks do this themselves)
│   ├── data.py                 case loading, spacing handling
│   ├── crop.py                 ROI masking, crop / uncrop
│   ├── ln_stats.py             per-node statistics (legacy stats notebook)
│   ├── nodes.py                node instances, size measures (SA/LA), target / ignore rules
│   ├── splits.py               locked test set + patient-level K-fold CV
│   ├── nnunet/
│   │   └── nnUNetTrainer_LND.py nnU-Net trainers with VoCo / own pretrained weights, snapshots every 10 epochs
│   ├── seg/                    segmentation / detection
│   │   ├── pipeline.py         MONAI transforms, model construction, sliding-window inference
│   │   ├── infer.py            predict one case, map back to the cropped and full grid
│   │   ├── losses.py           CE + Dice with an ignore label
│   │   ├── metrics.py          Dice, node-level detection (relaxed / strict hit rules), FROC, CPM
│   │   ├── subset.py           re-score cached detections for a subset of nodes (e.g. enlarged only)
│   │   ├── pretrained.py       load MONAI-SSL / VoCo / own checkpoints into SwinUNETR
│   │   └── station_prior.py    station-group input channels and auxiliary station head
│   └── stations/               rule-based IASLC station maps from TotalSegmentator masks
│       ├── io.py, landmarks.py, airway.py, pipeline.py, qc.py
├── tools/                      command-line scripts
│   ├── build_raw_dataset.py    rebuild data/raw with the true spacing
│   ├── run_totalseg.py         TotalSegmentator on all cases (handles VNS orientation; --raw_dir / --out_dir for NIH)
│   ├── make_station_maps.py    station maps + QC figures
│   ├── get_pretrained.py       fetch the pretrained Swin encoders into models/pretrained/
│   ├── check_env.py            environment, GPU, and data-loading self test
│   ├── train_swinunetr.py      CLI training (same code path as notebook 05)
│   ├── nih_dicom_download.py   download the NIH CT Lymph Nodes DICOM (idc-index)
│   ├── build_nih_dataset.py    NIH + Bouget labels → VNS raw convention, ROI crop, node table
│   ├── run_nih_cv.py           headless NIH 5-fold nnU-Net training + evaluation (same steps as notebook 17)
│   ├── run_nih_after_crop.bat  waits for the NIH crop, then starts run_nih_cv.py
│   ├── run_nih_pretrain_ft.py/.bat  headless experiment 2a (same steps as notebook 18)
│   ├── run_501_on_nih.py/.bat  headless external test of the 501 models on NIH (same steps as notebook 19)
│   └── predict_swinunetr.py    CLI prediction + metrics (same code path as notebook 06)
├── notebooks/                  rerunnable analysis / training notebooks (outputs stripped)
├── LNReviewTool/               standalone review GUI (3 linked CT views + 3D, candidate editing, LNSPlanner .iroi export); see its README
├── experiments/configs/        training configs (swinunetr_ctonly.yaml)
└── docs/                       setup notes (Swin UNETR, TotalSegmentator)
    └── results/                dated result summaries + metric tables (CSV, no images)
```

Not tracked (see `.gitignore`): `data/`, `experiments/` (except `configs/`), `models/`, `nnunet/`, and all images, checkpoints and QC figures.

### Local output folders (not tracked)

```
experiments/
├── cache/                                  MONAI PersistentDataset cache (train_*/, val_*/), ~3 GB
└── swinunetr/<data>_ctonly_<init>/fold<k>/ one training run: config.yaml, train_log.csv, val_log.csv,
                                            val_cases_best.csv, best.pt, last.pt, checkpoints/iter_*.pt
models/
├── pretrained/                             external weights: model_swinvit.pt, VoComni_B.pt
└── trained/                                exported models for comparison (notebook 05, CV section)
    ├── <data>_<model>_fold<k>/             e.g. n41_swinunetr-vocomniB_fold0
    │   ├── best.pt, config.yaml, train_log.csv, val_log.csv
    │   ├── summary.json                    validation metrics at best.pt and at the last iteration
    │   ├── training_curves.png             train loss / val Dice / val FROC (red line = best.pt)
    │   ├── val_fold<k>_cases_best.csv/.png per-case validation table at best.pt
    │   ├── reeval_fold<k>.json             re-evaluation with the current hit rule (comparison cell)
    │   └── README.md                       run folder, best iteration, headline metrics
    ├── <data>_<model>_cv_summary.csv       best-checkpoint metrics of every fold + mean
    └── <data>_compare_<A>_vs_<B>[_cases].csv  model comparison on the same validation folds
nnunet/
├── nnUNet_raw/Dataset501_LNDv2/            (Dataset502_LNDv2small1 for variant B)
├── nnUNet_preprocessed/
└── nnUNet_results/
```

Naming: `<data>` is the dataset/split tag (`n41` = 41-case split); `<init>` / `<model>` name the pretrained weights (`swinunetr-ssl`, `swinunetr-vocomniB`).

### Notebooks

| notebook | purpose | kernel |
|---|---|---|
| `01_ln_statistics` | node counts, sizes, inside/outside thorax | yhenv |
| `02_thorax_mask_expansion`, `03_crop_to_thorax` | earlier thorax-mask dilation and crop (superseded) | yhenv |
| `03b_ts_cavity_vs_thorax_crop`, `04_ts_cavity_vs_thorax_crop` | comparison of ROI masks; led to the TS-cavity choice | — |
| `03c_crop_ts_cavity` | **current ROI crop** → `data/processed/ts_cavity_crop/` | lndtrain |
| `03d_station_groups` | 16 stations → 7 dense station groups on the crop | lndtrain |
| `04_make_splits` | locked test set + 5-fold CV (also nnU-Net format) | lndtrain |
| `05_train_swinunetr` | Swin UNETR training: one fold with live curves; then folds 1–4 back to back with export to `models/trained/`, a CV summary, and a comparison of pretrained inits on the same folds | lndtrain |
| `05b_train_swinunetr_station` | Swin UNETR + station prior (experiments 2 and 3) | lndtrain |
| `06_predict_swinunetr`, `06b_predict_swinunetr_station` | prediction, FROC, recall by size, overlays | lndtrain |
| `07_node_instances` | node IDs, node table, `ln_label_v2` and variant B labels | lndtrain |
| `08_qc_label_overlay` | visual QC of labels on the raw CT | lndtrain |
| `10_nnunet_prepare` | nnU-Net v2 dataset conversion, plan/preprocess, fixed `splits_final.json` | lndnnunet |
| `10b_nnunet_voco_setup` | VoCo weights → nnU-Net (`VoComni_nnunet.pt`), `nnUNetPlans_VoCo`, trainer install | lndnnunet |
| `11_nnunet_train` | nnU-Net v2 training (Dataset501) | lndnnunet |
| `12_nnunet_snapshot_eval` | detection evaluation of the 10-epoch snapshots, CV summary, comparison with Swin UNETR | lndnnunet |
| `13_miss_analysis` | per-node miss analysis: contrast, vessel contact, TotalSegmentator overlap, station group | lndnnunet |
| `14_nnunet_prior_prepare` | prior-channel datasets 502 (anatomy), 503 (station), 504 (both) | lndnnunet |
| `15_nnunet_prior_train_eval` | train and evaluate 502–504, ablation tables | lndnnunet |
| `17_nnunet_nih_cv` | NIH / Bouget Dataset511: conversion check, plan, 5-fold training and evaluation | lndnnunet |
| `18_nnunet_nih_pretrain_finetune` | experiment 2a: pretrain on 85 NIH cases, fine-tune 5-fold on our data, compare with 501 (all / enlarged nodes) | lndnnunet |
| `19_nnunet_501_on_nih` | external test: the five Dataset501 models (+ ensemble) on NIH / Bouget, all vs enlarged nodes, vs NIH in-domain CV | lndnnunet |
| `20_colab_setup` | Google Colab setup: mount Drive, extract the upload bundle (`LND/colab_upload/*.tar`) to local disk, get the code (clone with a `GITHUB_TOKEN` secret, else a snapshot on Drive), install `nnunetv2==2.8.1` + our trainer, sanity check | Colab (L4) |
| `21_joint_train` | Joint training on our data + NIH (Dataset521: 36 + 85 cases, 501 VoCo plans, VoCo init, 150 epochs, 5 folds). Self-contained Colab notebook: builds and preprocesses the dataset, trains on local disk, copies checkpoints to Drive, resumes on a new runtime | Colab (A100) |
| `22_joint_eval` | Evaluation of the joint model: our 36 CV cases against 501 and 2a, 85 NIH cases against the NIH in-domain CV and the 501 ensemble; all and enlarged nodes, paired bootstrap, FROC, recall by subgroup. Self-contained; per-case cache and tables on Drive (`LND/nnUNet_results/joint_eval`) | Colab (L4) |

Run notebooks with the repository root as the project folder, as described in each notebook's first cell.
On Colab, run `20_colab_setup` first in each new runtime (`21_joint_train` and `22_joint_eval` do their own setup); it sets `LND_ROOT=/content/LNDetection_2026`, which the other notebooks read.

---

## Dataset

### Overview

| | |
|---|---|
| Modality | High-resolution chest CT used for guided-bronchoscopy planning (slice spacing < 1 mm for almost all cases) |
| Size | 41 annotated scans from 40 patients (one CT was annotated twice; both copies always go to the same split) |
| Scanner series | three case-ID prefixes; the test-set draw requires every series to be represented |
| Grid | 512 × 512 in-plane, 304–814 slices |
| Spacing | in-plane 0.5–0.92 mm; slice spacing 0.5 mm (two cases: 0.75 mm and 1.0 mm) |
| Annotation | binary lymph node masks (manual), converted to per-node instances |
| Split | 5 locked test patients; 5-fold patient-level CV on the remaining 35 |

Case IDs have the form `<series>_<number>`, e.g. `20349_3_11`.

### Folder structure

All data lives under `data/` in the project folder:

```
data/
├── raw/mipl_hr/<case>/                 original voxel grid, true spacing (tools/build_raw_dataset.py)
│   ├── ct.nii.gz                       int16   full CT (HU)
│   ├── thorax_mask.nii.gz              uint8   legacy thoracic-cavity mask (0/1)
│   ├── ct_thorax.nii.gz                int16   CT inside thorax_mask, −1024 outside
│   └── ln_mask.nii.gz                  uint8   lymph node mask (0/1)
├── processed/
│   ├── totalseg/<case>/                uint8 TotalSegmentator masks on the raw CT grid
│   │   ├── <structure>.nii.gz          e.g. trachea, aorta, mediastinum, thoracic_cavity, lung_airways, vertebrae_T4, ...
│   │   └── .done_<task>                completion markers (total, lung_vessels, trunk_cavities)
│   ├── ts_cavity_crop/<case>/          **training input** (notebooks 03c, 07, 03d)
│   │   ├── ct.nii.gz                   int16   CT, −1024 outside the ROI, cropped to the ROI bbox
│   │   ├── thorax_mask.nii.gz          uint8   ROI = TS thoracic_cavity ∪ mediastinum (0/1)
│   │   ├── ln_label.nii.gz             uint8   0 bg / 1 node / 2 ignore (node partly outside the ROI)
│   │   ├── ln_instances.nii.gz         uint16  node IDs (26-connected components) = node_id in nodes.csv
│   │   ├── ln_label_v2.nii.gz          uint8   training label: 0 bg / 1 target / 2 ignore
│   │   ├── ln_label_v2_small1.nii.gz   uint8   variant B: nodes < 5 mm SA trained as target
│   │   ├── station_groups.nii.gz       uint8   0 none / 1..7 station group (station-prior runs only)
│   │   └── crop.json                   crop geometry and node counts (below)
│   └── stations/<case>/                rule-based IASLC station maps (tools/make_station_maps.py)
│       ├── stations.nii.gz             uint8 station IDs on the raw CT grid
│       ├── stations.json               station name → ID, volume per station (ml), landmarks, skipped stations + reason
│       ├── nodes.json                  per node: station (majority vote), centroid, fraction covered
│       └── qc_axial.png, qc_coronal.png
├── splits/
│   ├── test5_cv5_seed0.json            current split (locked test + 5 folds)
│   └── test5_cv5_seed0_nnunet.json     the same folds in nnU-Net splits_final.json format
└── meta/
    ├── cases.csv                       one row per case: status, patient_group, source, size, spacing, LN volume
    ├── spacing.csv, spacing_manual.csv spacing recovered from the original Analyze (.hdr) headers
    ├── nodes.csv                       one row per node (below)
    ├── node_rules.json                 thresholds used by notebook 07
    └── crop_summary_ts_cavity.csv      per-case crop statistics
```

### File formats

**Images.** All volumes are gzipped NIfTI (`.nii.gz`), written with SimpleITK.

- **Spacing** is in mm, ordered (x, y, z), taken from the original Analyze headers. Every file keeps the true spacing.
- **Origin and direction.** Raw volumes have origin (0, 0, 0) and identity direction, which is the raw Analyze voxel order used by VNS: +x → patient left, +y → posterior, +z → inferior. `tools/run_totalseg.py` gives TotalSegmentator a temporary copy with the correct LPS direction and maps its outputs back onto the raw geometry.
- **Cropped volumes** keep the original spacing, and their origin is `bbox_start × spacing`, so they overlay the full CT in physical space. `lnd.crop.uncrop(arr, bbox_zyx, full_shape)` maps a cropped prediction back to the full grid.
- **Array order.** SimpleITK arrays are (z, y, x), MONAI arrays are (x, y, z). `src/lnd/seg/pipeline.py` works in xyz throughout.

**Labels** (`ln_label_v2.nii.gz`):

| value | meaning |
|---|---|
| 0 | background |
| 1 | target node |
| 2 | ignore: node partly outside the ROI, or axial short axis < 5 mm, or volume > 30,000 mm³ |

Label 2 is excluded from the loss and is never a miss or a false positive. Nodes < 5 mm are ignored because annotators labelled small nodes inconsistently across cases. Variant B (`ln_label_v2_small1`) trains them as targets as an ablation. Touching nodes stay merged as one component and are flagged `suspect_merge`.

**`crop.json`** (per case):

```json
{
  "case_id": "<case>",
  "bbox_zyx": [[z0, z1], [y0, y1], [x0, x1]],
  "bbox_xyz_start": [x0, y0, z0],
  "full_size_xyz": [512, 512, 814],
  "crop_size_xyz": [389, 254, 667],
  "spacing_xyz_mm": [0.92, 0.92, 0.5],
  "fill_value_outside_thorax": -1024,
  "roi": "TotalSegmentator thoracic_cavity | mediastinum",
  "ln_label": {"0": "background", "1": "lymph node", "2": "ignore ..."},
  "n_nodes": 12, "n_label1": 12, "n_ignored": 0,
  "volume_fraction_kept": 0.31, "roi_volume_ml": 7464.6, "ln_voxel_coverage": 1.0
}
```

**`nodes.csv`**: one row per node, keyed by `(case_id, node_id)`:

| column group | columns |
|---|---|
| identity | `case_id`, `node_id` |
| size | `n_voxels`, `volume_mm3`, `sa_mm`, `la_mm` (axial short/long axis, RECIST-like), `sa_slice_z`, `sa3d_mm`, `la3d_mm`, `elongation`, `solidity` |
| position | `cz_crop, cy_crop, cx_crop` (crop voxels), `cz_full, cy_full, cx_full` (full voxels), `x_mm, y_mm, z_mm`, `bbox_crop_zyx` |
| ROI | `frac_in_thorax`, `partly_outside`, `touches_crop_edge` |
| station | `station` (IASLC, from the station map) |
| rules | `ignore_reason`, `target` (bool), `suspect_merge` (bool) |

**Split file** (`test5_cv5_seed0.json`):

```json
{
  "description": "...", "processed_dir": "data/processed/ts_cavity_crop",
  "n_cases": 41, "n_patients": 40,
  "patient_group": {"<case>": "P_<case>", ...},
  "nodes_per_case": {"<case>": 12, ...},
  "test_patients": ["P_..."], "test": ["<case>", ...], "n_test_nodes": 55,
  "folds": [{"fold": 0, "train": [...], "val": [...], "n_val_patients": 7, "n_val_nodes": 88}, ...]
}
```

**Station maps.** The 16 stations made are 1R/1L, 2R/2L, 3a, 3p, 4R/4L, 5, 6, 7, 8, 10R/10L and 11R/11L. Of these, 1R/1L are currently empty. Stations 9 and 12–14 are not made, because TotalSegmentator gives no reliable landmark for them. `stations.json` records the reason for every skipped station. For the station prior, notebook 03d merges the stations into 7 groups.

---

## Environments

Each model gets its own conda environment, to avoid dependency conflicts.

| env | used for | main packages |
|---|---|---|
| `totalseg` | `run_totalseg.py`, `make_station_maps.py` | Python 3.11, PyTorch (CUDA 12.8), TotalSegmentator 2.18, SimpleITK |
| `lndtrain` | Swin UNETR training / prediction, most notebooks | Python 3.11, PyTorch 2.11 (cu128), MONAI 1.6.2, SimpleITK, itk, einops, scipy, pandas, pyyaml |
| `lndnnunet` | nnU-Net notebooks 10–11 | nnunetv2 2.8.1 |
| `yhenv` | older statistics notebooks (01–03) | — |

Example (`lndtrain`):

```bash
conda create -n lndtrain python=3.11 -y
conda activate lndtrain
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install monai einops SimpleITK itk scipy pandas pyyaml matplotlib scikit-image huggingface_hub
python tools/check_env.py          # PASS/FAIL per item, incl. a real Swin UNETR training step
```

TotalSegmentator setup: [`docs/totalseg_setup.md`](docs/totalseg_setup.md). Training was developed on one 24 GB RTX 3090.

---

## Usage

All commands run from the repository root.

### 1. Build the raw dataset

```bash
python tools/build_raw_dataset.py --legacy <path-to-legacy-LND-code>
```

Cases with no known spacing are marked `pending_spacing` in `data/meta/cases.csv` and skipped. They are never written with a guessed spacing. To add them, fill in `data/meta/spacing_manual.csv` and rerun.

### 2. Anatomy and stations (env `totalseg`)

```bash
python tools/run_totalseg.py --all                      # total, lung_vessels, trunk_cavities
python tools/make_station_maps.py --all --qc
```

Reruns skip finished tasks (`.done_<task>` markers) and retry failed ones.

### 3. Crop, labels, splits (env `lndtrain`)

Run the notebooks in this order: `03c_crop_ts_cavity` → `07_node_instances` → `04_make_splits`. Notebook `08_qc_label_overlay` (QC) and notebook `03d_station_groups` (station-prior runs only) are optional.

### 4. Pretrained weights

```bash
python tools/get_pretrained.py
```

| `INIT` (notebook 05) | file | `use_v2` | notes |
|---|---|---|---|
| `scratch` | — | no | random initialization |
| `ssl` | `models/pretrained/model_swinvit.pt` | no | MONAI self-supervised Swin encoder (Tang et al., 2022), encoder only |
| `vocomniB` | `models/pretrained/VoComni_B.pt` | yes | VoCo VoComni-B (Wu et al.; Hugging Face `Luffy503/VoCo`), encoder + decoder |
| `vocoB` | `models/pretrained/VoCo_B_SSL_head.pt` | yes | VoCo-B SSL (PreCT-160K); not downloaded yet |

The command-line script `tools/train_swinunetr.py` uses `--init scratch | ssl | voco`, where `voco` loads `VoComni_B.pt`.

### 5. Train Swin UNETR

The notebook is the main way to train. Open `notebooks/05_train_swinunetr.ipynb` and set `FOLD`, `INIT`, `RUN_TAG` and the hyperparameters in the hyperparameter cell. The notebook has three parts:

1. **Single fold** (top): trains one fold with live curves. The training cell can be interrupted and re-run; `RESUME = True` continues from `last.pt`.
2. **Cross-validation** (folds 1–4 back to back, ≈ 27 h): restart the kernel, run the first code cell and the hyperparameter cell, then the CV cells. Every fold uses exactly the same `CFG`. Each finished fold is exported to `models/trained/<data>_swinunetr-<INIT>_fold<k>/`. Finished folds are skipped on rerun, and an unfinished fold resumes from its `last.pt`. The summary cell writes `<data>_swinunetr-<INIT>_cv_summary.csv`.
3. **Compare pretrained inits**: re-evaluates `best.pt` of each model in `CMP_MODELS` on the same validation folds with the *current* hit rule, so models trained under older metric versions are scored the same way. Results are cached per model (`reeval_fold<k>.json`). Output: `<data>_compare_<A>_vs_<B>.csv` and `..._cases.csv`.

The CV cells check that the kernel has the current `lnd.seg.metrics` loaded. After any code update, restart the kernel.

The command-line equivalent for a single fold:

```bash
python tools/train_swinunetr.py --fold 0 --init ssl        # or voco / scratch / <checkpoint>
python tools/train_swinunetr.py --fold 0 --init ssl --resume
```

All settings are in `experiments/configs/swinunetr_ctonly.yaml`: 0.8 mm isotropic, HU [−1000, 1000], 4 × 96³ patches with a 1:1 background:node crop-centre ratio, AdamW 1e-4 with warmup and cosine decay, 30k iterations, bf16, CE + Dice with ignore, and gradient checkpointing. Each run writes `experiments/swinunetr/<run>/fold<k>/` with `config.yaml`, `train_log.csv`, `val_log.csv`, `best.pt` (selected by relaxed CPM), `last.pt`, and a weights-only `checkpoints/iter_*.pt` at every validation. The first run builds a preprocessing cache under `experiments/cache/` (about 3 GB).

### 6. Predict and evaluate

```bash
python tools/predict_swinunetr.py --run experiments/swinunetr/<run>/fold0 --full
python tools/predict_swinunetr.py --run experiments/swinunetr/<run>/fold0 --cases test
```

`--full` maps predictions back to the original grid. Report the numbers from the original grid.

### 7. nnU-Net v2 baseline (env `lndnnunet`)

`notebooks/10_nnunet_prepare.ipynb` converts the crops into `Dataset501_LNDv2` (label 2 becomes the nnU-Net `ignore` label), keeps the test cases in `imagesTs` only, and writes our folds as `splits_final.json`. `notebooks/11_nnunet_train.ipynb` trains one fold at a time (default `nnUNetTrainer_250epochs`, with `--npz` so FROC can be computed). Variant B uses `Dataset502_LNDv2small1`.

---

## Evaluation

The evaluation is node-level detection, implemented in `src/lnd/seg/metrics.py`.

- **Candidates.** Every connected component of prob ≥ 0.5 is a candidate, plus every component of prob ≥ 0.1 that contains no voxel ≥ 0.5. A candidate's score is its maximum probability. The operating point is the set of ≥ 0.5 components.
- **Relaxed hit rule (main metric).** A candidate hits a target node if any one of these holds:
  - (a) the centroid distance is < max(SA/2, 5 mm);
  - (b) the candidate centroid lies within 2 mm of the node mask;
  - (c) the node centroid lies inside the candidate and ≥ 50 % of the node is covered, **and** node voxels (any node) make up ≥ 20 % of the candidate (`relax_purity`). This purity guard stops one huge blob from "hitting" every node it happens to cover.

  Under (c) one candidate can hit several adjacent nodes. Merged or adjacent nodes are often indistinguishable, and for route planning finding the right location is what matters.
- **Strict hit rule.** Rule (a) only, reported alongside the relaxed rule.
- **Counting.** Duplicate hits on the same node are not false positives. A candidate that hits only ignore nodes, or that hits nothing but has ≥ 20 % of its voxels on ignore nodes, is `ignored` (not an FP). A large blob that merely touches an ignore node stays an FP.
- **Parameters** (`val` section of the config): `threshold` 0.5, `froc_threshold` 0.1, `relax_dilate_mm` 2.0, `relax_cover` 0.5, `relax_purity` 0.2, `select_by` `relaxed_cpm`.
- **Summary.** FROC sensitivity at 1/2/4/8 FP per case, and CPM (their mean). Also reported: recall and FP/case at 0.5, recall by node size, and Dice.

Main API: `evaluate_detection(...)` returns `{"relaxed": ..., "strict": ...}`, then `froc(...)`, `summarize_detection(...)` and `case_row(...)` turn the results into summaries and per-case tables.

## Results

No post-processing in any number below. Details and tables: [`docs/results/`](docs/results/).

### Our data (5-fold CV on the 36 non-test cases, 394 target nodes)

The 5 locked test cases have not been evaluated yet.

| Model | Relaxed CPM | Sens @ 1 / 2 / 4 / 8 FP | Strict CPM | Recall @ 0.5 | Summary |
|---|---|---|---|---|---|
| Swin UNETR, SSL init (`model_swinvit.pt`) | 0.537 | 0.41 / 0.50 / 0.58 / 0.65 | 0.389 | | [2026-11-30](docs/results/2026-11-30_swinunetr_ssl_vs_vocomniB.md) |
| Swin UNETR, VoComni-B init (`VoComni_B.pt`), best.pt | **0.618** | 0.49 / 0.59 / 0.67 / 0.73 | 0.458 | 0.75 | [2026-11-30](docs/results/2026-11-30_swinunetr_ssl_vs_vocomniB.md) |
| nnU-Net v2, VoCo init, 150 ep, CT only (Dataset501) | 0.552 ± 0.056 | 0.38 / 0.49 / 0.61 / 0.73 | 0.451 | **0.76** | [2026-12-13](docs/results/2026-12-13_nnunet_prior_ablation.md) |
| nnU-Net + anatomy prior channels (502) | 0.553 ± 0.068 | | 0.434 | 0.73 | [2026-12-13](docs/results/2026-12-13_nnunet_prior_ablation.md) |
| nnU-Net + station prior channels (503) | 0.530 ± 0.079 | | 0.428 | 0.71 | [2026-12-13](docs/results/2026-12-13_nnunet_prior_ablation.md) |
| nnU-Net + anatomy + station (504) | 0.576 ± 0.080 | | 0.453 | 0.74 | [2026-12-13](docs/results/2026-12-13_nnunet_prior_ablation.md) |
| nnU-Net 2a: NIH-pretrained, fine-tuned on our data | 0.566 ± 0.090 | | 0.439 | 0.77 | [2026-12-31](docs/results/2026-12-31_nnunet_joint_521.md) |
| nnU-Net joint: our data + NIH (Dataset521) | 0.572 ± 0.074 | 0.40 / 0.51 / 0.64 / 0.73 | 0.474 | 0.79 | [2026-12-31](docs/results/2026-12-31_nnunet_joint_521.md) |

Mean over 5 folds. Swin UNETR `best.pt` is selected on the validation fold (optimistic); nnU-Net uses the final epoch. Swin numbers are on the 0.8 mm grid, nnU-Net on the native grid. The prior channels do not give a significant gain. Joint training with NIH does not change the overall CPM either (pooled difference to 501: −0.010, 95 % interval −0.051 to +0.055); it finds more enlarged nodes but runs at more FPs (13.7 against 10.1 per case at prob 0.5).

### Public data: NIH CT Lymph Nodes with Bouget labels (5-fold CV inside NIH)

nnU-Net v2, VoCo init, 150 epochs, trained and validated on NIH only. 85 cases (`nih_006` without targets and the outlier `nih_016` left out). Same ROI crop, labels and evaluation as for our data.

| Targets | Nodes | Relaxed CPM | Sens @ 1 / 2 / 4 / 8 FP | Sens @ 3 / 6 FP | Strict CPM | Recall @ 0.5 | FP/case @ 0.5 |
|---|---|---|---|---|---|---|---|
| All annotated nodes (SA ≥ 5 mm) | 1330 | **0.714 ± 0.040** | 0.58 / 0.70 / 0.77 / 0.81 | 0.74 / 0.80 | 0.375 | 0.79 | 5.6 |
| Enlarged nodes only (SA ≥ 10 mm) | 622 | **0.850 ± 0.042** | 0.76 / 0.85 / 0.89 / 0.91 | 0.87 / 0.90 | 0.412 | 0.90 | 5.6 |

For the enlarged-only rows, nodes of 5–10 mm are ignore nodes (a hit on them is neither TP nor FP). Summary, per-fold numbers, recall by size/station and published results for context: [2026-12-14](docs/results/2026-12-14_nnunet_nih_bouget_cv.md).

### One model for both datasets (joint training, NIH side)

Relaxed CPM on the same 85 NIH cases, fold mean ± SD. The 501 models never saw NIH data (external test, pooled over the 85 cases).

| Model | All nodes | Enlarged nodes | Recall / FP per case @ 0.5 |
|---|---|---|---|
| Trained on NIH only | **0.714 ± 0.040** | **0.850 ± 0.042** | 0.79 / 5.6 |
| Joint: our data + NIH (Dataset521) | 0.612 ± 0.032 | 0.699 ± 0.072 | 0.86 / 12.7 |
| Trained on our data only (501, 5-fold ensemble) | 0.461 | 0.408 | 0.62 / 7.7 |

The joint model finds more nodes than the NIH-only model but has more than twice the false positives. Details: [2026-12-31](docs/results/2026-12-31_nnunet_joint_521.md).

---

## Conventions

- `data/raw` is never edited by hand. It is rebuilt with `tools/build_raw_dataset.py`.
- Every NIfTI keeps the true voxel spacing. When writing an image from an array, always copy the geometry; never call `sitk.GetImageFromArray` without setting the spacing.
- Splits are made by `patient_group`, not by case.
- Evaluation always uses the test set of the split a model was trained with. A model trained on an older split must never be evaluated on cases that were in its training data.
- Notebooks are committed with their outputs stripped, so no image data enters the repository.

## Reference

Y. He and W. E. Higgins, "Automated detection of central chest lymph nodes for guided bronchoscopy," *Proc. SPIE* 13407, Medical Imaging 2025: Computer-Aided Diagnosis, 134072J (2025). doi:[10.1117/12.3045046](https://doi.org/10.1117/12.3045046)

Medical Image Processing Lab (MIPL), Penn State University. Advisor: Prof. W. E. Higgins.
