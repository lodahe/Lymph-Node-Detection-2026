# Swin UNETR: SSL vs VoComni-B initialization (5-fold CV, n41)

Date: 2026-11-30 · Split: `test5_cv5_seed0` (41 cases / 40 patients; 36 cases in CV, 5 locked test cases not used) · Validation only, on the 0.8 mm resampled grid, no post-processing.

**Result:** initializing Swin UNETR with VoComni-B raises the mean relaxed CPM from 0.537 to 0.618 (+0.081), the strict CPM from 0.389 to 0.458 and the Dice from 0.455 to 0.503. At fixed iterations (6k, 8k, 10k) VoComni-B is higher on every fold. The cost is about 1.5 more false positives per case at probability 0.5. VoComni-B replaces the SSL weights as the default Swin UNETR init.

## Setup

Both runs use identical settings; only the pretrained weights differ.

| | `ssl` | `vocomniB` |
|---|---|---|
| Weights | `model_swinvit.pt` (MONAI SwinUNETR SSL, Tang et al. CVPR 2022, 5,050 CT) | `VoComni_B.pt` (VoCo / VoComni-B, Wu et al., large-scale CT pre-training) |
| What is loaded | Swin encoder only | encoder + decoder (165/167 tensors; only the 2-class output head is new) |
| `use_v2` | no | yes |
| GPU memory / speed (RTX 3090) | 9.0 GB, 0.61 s/step | 16.0 GB, 0.62 s/step |

Common: SwinUNETR feature size 48, CT only, 0.8 mm isotropic, HU [−1000, 1000] → [0, 1], 96³ patches × 4 per step, AdamW 1e-4, 500 warm-up + cosine, 30k iterations, bf16, CE + batch Dice with ignore label. Validation every 1k iterations; `best.pt` = highest relaxed CPM. Training: `notebooks/05_train_swinunetr.ipynb` (CV cells); comparison: last cell of the same notebook.

Metrics (see `src/lnd/seg/metrics.py` and the Evaluation section of the README): relaxed CPM = mean FROC sensitivity at 1, 2, 4, 8 FP/case under the relaxed hit rule (including the 20% purity guard); strict CPM uses the centroid-distance rule only. All numbers below re-evaluate each fold's `best.pt` with the *current* rule, so both models are scored the same way.

## Per fold (best.pt)

| Fold | Targets | ssl best iter | ssl relaxed CPM | vocomniB best iter | vocomniB relaxed CPM | Δ |
|---|---|---|---|---|---|---|
| 0 | 88 | 13k | 0.472 | 4k | 0.577 | +0.105 |
| 1 | 79 | 9k | 0.544 | 4k | 0.652 | +0.108 |
| 2 | 81 | 13k | 0.537 | 2k | 0.605 | +0.068 |
| 3 | 75 | 7k | 0.567 | 3k | 0.690 | +0.123 |
| 4 | 71 | 25k | 0.563 | 8k | 0.567 | +0.004 |

Fold 4 is close only at `best.pt`, because the SSL run had a late spike at 25k. At 10k, fold 4 is 0.560 (vocomniB) vs 0.482 (ssl).

Fold 0 of the SSL run was logged before the purity guard existed (0.494 in `n41_swinunetr-ssl_cv_summary.csv`). It is 0.472 under the current rule.

## Mean over 5 folds (best.pt)

| Metric | ssl | vocomniB |
|---|---|---|
| Relaxed CPM | 0.537 | **0.618** |
| Sens @ 1 / 2 / 4 / 8 FP per case | 0.41 / 0.50 / 0.58 / 0.65 | 0.49 / 0.59 / 0.67 / 0.73 |
| Strict CPM | 0.389 | **0.458** |
| Dice | 0.455 | **0.503** |
| Recall at prob 0.5 (pooled, 394 targets) | 259 (0.66) | **295 (0.75)** |
| FP per case at prob 0.5 | 10.3 | 11.8 |

## Validation curves (mean of 5 folds)

`best.pt` is the best of 30 noisy validation points on 7–8 cases per fold, so it is optimistic. The 5-fold mean at a fixed iteration is the fairer comparison and is what the final training length will be chosen from.

| Iteration | ssl relaxed CPM | vocomniB relaxed CPM | vocomniB sens@8 | vocomniB FP/case @0.5 |
|---|---|---|---|---|
| 2k | 0.425 | 0.557 | 0.68 | 16.0 |
| 4k | 0.480 | 0.588 | 0.70 | 9.5 |
| 6k | 0.472 | 0.565 | 0.68 | 9.1 |
| 8k | 0.485 | 0.565 | 0.68 | 8.9 |
| 10k | 0.481 | 0.578 | 0.70 | 8.8 |
| 15k | 0.502 | 0.575 | 0.68 | 8.6 |
| 20k | 0.502 | 0.559 | 0.66 | 7.6 |
| 30k | 0.497 | 0.557 | 0.66 | 7.7 |

- SSL peaks at 0.514 (22k). VoComni-B peaks at 0.592 (3k), stays on a 0.565–0.588 plateau from 4k to 15k, then declines slowly.
- The late decline of VoComni-B is mostly in sens@1 (probabilities saturate and the ranking of candidates gets worse), while sens@8 and recall stay about the same.
- Full table, including every fold: `n41_swinunetr_ssl_vs_vocomniB_val_curves.csv`.

## Per case and per series (best.pt, prob 0.5)

- VoComni-B finds more nodes in 19 of 36 cases, fewer in 7 and the same number in 10. Dice is better in 25 of 36 cases.

| Series | Cases | Targets | Hits ssl → vocomniB | FP ssl → vocomniB |
|---|---|---|---|---|
| 21405 | 7 | 103 | 57 → 76 | 33 → 59 |
| 20349_3 | 20 | 211 | 135 → 154 | 208 → 226 |
| 20714 | 9 | 80 | 67 → 65 | 128 → 138 |

- Largest gains: 21405_13 (+8 hits), 21405_3 (+5), 21405_67 (+5), 20349_3_31 (+4).
- Hard for both models: 20349_3_32 (Dice 0.10 / 0.19), 20349_3_17 (2 targets; VoComni-B 0 hits and 16 FP), 20349_3_31 (27 / 38 FP).
- Per-case table: `n41_compare_ssl_vs_vocomniB_cases.csv`.

## Next steps

1. Fix the training length from the mean curve (about 10k–12k iterations, with the cosine schedule ending there) and confirm on 1–2 folds.
2. nnU-Net v2 on the same split: from scratch and fine-tuned from VoCo's `VoComni_nnunet.pt`, evaluated with the same `evaluate_detection`.
3. Reduce false positives without retraining, decided on CV predictions only (candidate score, flip TTA, minimum-volume filter).
4. Evaluate the 5 locked test cases once, with the 5-fold ensemble, after the final recipes are fixed.

## Files in this folder

| File | Content |
|---|---|
| `n41_compare_ssl_vs_vocomniB.csv` | per fold + mean, both models, current rule |
| `n41_compare_ssl_vs_vocomniB_cases.csv` | per case: Dice, hits, FP, targets for both models |
| `n41_swinunetr-ssl_cv_summary.csv` | SSL CV summary as logged during training (fold 0: old rule) |
| `n41_swinunetr-vocomniB_cv_summary.csv` | VoComni-B CV summary as logged during training |
| `n41_swinunetr_ssl_vs_vocomniB_val_curves.csv` | validation metrics every 1k iterations, 5-fold mean + relaxed CPM per fold |
