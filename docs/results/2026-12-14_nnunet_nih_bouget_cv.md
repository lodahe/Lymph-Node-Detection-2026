# nnU-Net v2 (VoCo init) on the public NIH CT Lymph Nodes data, Bouget labels (5-fold CV)

Date: 2026-12-14 · Data: NIH CT Lymph Nodes (TCIA), mediastinal part, with the refined annotations of Bouget et al. · Validation only (5-fold CV inside the NIH data), no post-processing.

**Result.** On all annotated nodes with short axis ≥ 5 mm the model reaches a relaxed CPM of **0.714 ± 0.040** (recall 0.79 at 5.6 FP per case). On enlarged nodes only (short axis ≥ 10 mm, the usual NIH benchmark target) it reaches a relaxed CPM of **0.850 ± 0.042**, with sensitivity **0.85 at 2 FP**, **0.89 at 4 FP** and **0.90 at 6 FP** per case.

## Data

| | |
|---|---|
| Source | NIH CT Lymph Nodes (TCIA collection `ct_lymph_nodes`), 90 mediastinal CTs; DICOM downloaded with `idc-index` (`tools/nih_dicom_download.py`) |
| Labels | Bouget et al. refined annotations: an instance map per case (touching nodes keep separate IDs) and a station table. 1967 nodes in 89 cases, against 388 nodes (SA ≥ 10 mm) in the original NIH annotation |
| Excluded before training | MED_LYMPH_043 (no labels), MED_LYMPH_021 and _073 (5 mm slices) → **87 cases** |
| Spacing | in-plane 0.63–0.98 mm (median 0.80); slices 1.0 mm (66 cases), 1.25 mm (20), 1.5 mm (1) |
| Conversion | `tools/build_nih_dataset.py convert`: DICOM (LPS) → the VNS raw convention (identity direction, origin 0, +z inferior; the volume is flipped along z) |
| ROI crop | same pipeline as our data: TotalSegmentator `trunk_cavities` → ROI = `thoracic_cavity ∪ mediastinum`, −1024 HU outside, cropped to the ROI bounding box (`tools/build_nih_dataset.py crop`) |
| Crop coverage | LN voxel coverage mean 93.5 %, median 98.1 %. Of 1943 nodes, 1555 are fully inside the ROI, 342 partly outside, 46 fully outside (mostly stations 1L/1R and 7/8) |
| Labels v2 | same rules as our data: 0 bg / 1 target / 2 ignore (partly outside the ROI, SA < 5 mm, or > 30,000 mm³). 1343 targets, 600 ignored (388 outside the ROI, 235 SA < 5 mm, 19 giant) |

## Setup

- nnU-Net v2.8.1, `Dataset511_NIHBouget`, `3d_fullres`, `nnUNetPlans_VoCo`. The plan uses the NIH data fingerprint (spacing [1.0, 0.80, 0.80] mm) and copies the network architecture from our `Dataset501_LNDv2` VoCo plan; the patch was rounded down to multiples of 32 → 128 × 96 × 160.
- Trainer `nnUNetTrainer_VoCo_150ep`: initialized from `VoComni_nnunet.pt` (VoCo pretrained weights; 282 of 292 tensors loaded, only the segmentation heads are new). **Not** initialized from our 501 models.
- 150 epochs, 5 folds, split `data/splits/nih87_cv5_seed0.json` (stratified by slice thickness).
- Run: `notebooks/17_nnunet_nih_cv.ipynb`, or headless `tools/run_nih_cv.py` (`tools/run_nih_after_crop.bat`).
- Evaluation: the same detection evaluation as for our data (`lnd.seg.metrics`, relaxed and strict hit rules, thresholds 0.5 / 0.1; see the README), on the cropped grid of each validation case.

**Cases reported.** Two of the 87 cases are left out of the numbers below: `nih_006` has no target node after cropping, and `nih_016` produces 110 false positives at threshold 0.5 (an outlier scan). **85 cases, 1330 target nodes.** With all 87 cases, the relaxed CPM on all nodes is 0.699 ± 0.051.

**Enlarged-only scoring.** The same predictions are re-scored with only nodes of SA ≥ 10 mm as targets (622 nodes). Nodes of 5–10 mm become ignore nodes: a candidate that hits only such a node is neither a TP nor an FP. False positives on background stay FPs, so the FP-per-case axis is the same as for the all-node scoring.

## Results: all annotated nodes (SA ≥ 5 mm, 1330 nodes)

| Metric | Relaxed (main) | Strict |
|---|---|---|
| CPM (mean sens @ 1/2/4/8 FP), fold mean ± SD | **0.714 ± 0.040** | 0.375 ± 0.045 |
| CPM, pooled over 85 cases | 0.713 | 0.370 |
| Sens @ 1 / 2 / 4 / 8 FP (fold mean) | 0.58 / 0.70 / 0.77 / 0.81 | 0.23 / 0.34 / 0.44 / 0.49 |
| Sens @ 3 / 6 FP (fold mean) | 0.74 / 0.80 | 0.41 / 0.48 |
| Recall @ prob 0.5 | 0.791 | 0.479 |
| FP per case @ prob 0.5 | 5.6 ± 1.4 | 6.6 ± 1.2 |
| Dice (per case, mean) | 0.671 | |

## Results: enlarged nodes only (SA ≥ 10 mm, 622 nodes)

| Metric | Relaxed (main) | Strict |
|---|---|---|
| CPM (mean sens @ 1/2/4/8 FP), fold mean ± SD | **0.850 ± 0.042** | 0.412 ± 0.028 |
| CPM, pooled over 85 cases | 0.850 | 0.408 |
| Sens @ 1 / 2 / 4 / 8 FP (fold mean) | 0.76 / 0.85 / 0.89 / 0.91 | 0.31 / 0.41 / 0.46 / 0.48 |
| Sens @ 3 / 6 FP (fold mean) | 0.87 / 0.90 | 0.44 / 0.47 |
| Recall @ prob 0.5 | 0.900 | 0.476 |
| FP per case @ prob 0.5 | 5.6 ± 1.4 | 6.6 ± 1.2 |

For comparison, the small nodes alone (5–10 mm, 708 nodes): relaxed CPM 0.599 ± 0.061, recall 0.70 at prob 0.5.

The strict rule (centroid distance < max(SA/2, 5 mm)) is much lower on NIH than the relaxed rule. Bouget's instance labels split many clusters of touching nodes into separate IDs, and one predicted blob over such a cluster counts as a hit for only the node whose centroid it is near.

### Per fold (relaxed CPM)

| Fold | Cases | Targets all / enlarged | CPM all | CPM enlarged | Recall @ 0.5 all / enlarged | FP/case @ 0.5 |
|---|---|---|---|---|---|---|
| 0 | 17 | 258 / 132 | 0.758 | 0.856 | 0.81 / 0.90 | 5.2 |
| 1 | 17 | 247 / 119 | 0.713 | 0.800 | 0.82 / 0.87 | 5.3 |
| 2 | 17 | 311 / 139 | 0.706 | 0.815 | 0.75 / 0.85 | 3.9 |
| 3 | 17 | 270 / 135 | 0.742 | 0.889 | 0.84 / 0.95 | 7.6 |
| 4 | 17 | 244 / 97 | 0.654 | 0.892 | 0.74 / 0.93 | 6.1 |

## Recall by subgroup (relaxed, prob ≥ 0.1, 85 cases)

| Node size (SA) | Nodes | Recall |
|---|---|---|
| 5–7 mm | 309 | 0.54 |
| 7–10 mm | 399 | 0.81 |
| 10–15 mm | 361 | 0.90 |
| 15–20 mm | 163 | 0.88 |
| ≥ 20 mm | 98 | 0.94 |

| Station group | Nodes | Recall |
|---|---|---|
| R paratracheal (2R/4R) | 321 | 0.88 |
| R hilar (10R/11R) | 121 | 0.84 |
| L paratracheal (2L/4L) | 116 | 0.84 |
| L hilar (10L/11L) | 128 | 0.81 |
| Subcarinal (7) | 93 | 0.76 |
| Posterior (8/3p) | 155 | 0.74 |
| Prevascular / AP (3a/5/6) | 235 | 0.72 |
| Low cervical (1) | 51 | 0.55 |
| Other / undefined | 110 | 0.76 |

| Slice thickness | Nodes | Recall |
|---|---|---|
| 1.0 mm | 1058 | 0.81 |
| 1.25 mm | 267 | 0.73 |
| 1.5 mm | 5 | 0.60 |

Small nodes (5–7 mm), low-cervical nodes (often cut by the ROI) and thicker slices are where the misses are.

## Context: published results on NIH mediastinal nodes

The table lists results reported on the NIH mediastinal data (or similar data, marked). It is context only, **not a head-to-head comparison**: most of these methods were scored on the original NIH annotation (388 nodes with SA ≥ 10 mm), with their own hit criterion and often with post-processing, whereas our numbers use the Bouget labels, our ROI crop, our relaxed hit rule and no post-processing.

| Work | Data | Reported sensitivity |
|---|---|---|
| Barbu / Feulner et al. | other data | 52.9 % @ 3.1 FP, 60.9 % @ 6.1 FP |
| Roth et al. 2014 | NIH | 70 % @ 3 FP, 83 % @ 6 FP |
| Seff et al. 2015 | NIH | 78.0 % @ 6 FP, 86.1 % @ 10 FP |
| Shin / Gao et al. 2016 | NIH | 86 % @ 3 FP |
| Liu et al. 2016 | own 70 cases | 88 % @ 8 FP |
| Singh et al. 2020 | NIH | 84 % @ 2.88 FP |
| Iuga et al. 2021 | own data | 76.9 % @ 10.3 FP (CV), 69.9 % (test) |
| Bouget et al. 2021 | NIH + own, Bouget labels | patient-wise recall 92 % @ 5 FP (1178 nodes ≥ 10 mm) |
| Oda et al. | own data | 95.5 % @ 16.3 FP |
| **This work** (nnU-Net, VoCo init) | NIH, Bouget labels, SA ≥ 10 mm | **85 % @ 2 FP, 87 % @ 3 FP, 90 % @ 6 FP** (relaxed rule) |

## Files

- `nih85_nnunet-vocomniNnunet150_all_vs_enlarged.csv`: FROC / CPM / recall / FP for all, enlarged and small nodes, relaxed and strict, pooled and fold mean ± SD
- `nih85_nnunet-vocomniNnunet150_folds.csv`: per-fold numbers, all vs enlarged
- `nih85_nnunet-vocomniNnunet150_recall_by_group.csv`: recall by size, station group and slice thickness
- Trained models (not in the repository): `models/trained/nih87_nnunet-vocomniNnunet150_fold<k>/`

## Next

1. **NIH pretraining → fine-tune on our 36 cases** (5-fold, same splits as Dataset501), to test whether the NIH labels help our model.
2. **Our Dataset501 models tested on NIH** (external test), scored for all nodes and for enlarged nodes only.
