# nnU-Net v2: anatomy and station priors as extra input channels (5-fold CV, our data)

Date: 2026-12-13 · Split: `test5_cv5_seed0` (36 CV cases, 394 target nodes; 5 locked test cases not used) · Validation only, no post-processing.

**Result.** Neither prior helps. The CT-only baseline (Dataset501) has relaxed CPM 0.552 ± 0.056; adding the anatomy prior gives 0.553, the station prior 0.530 and both 0.576 ± 0.080. All differences are well inside the fold-to-fold spread (± 0.06–0.08), and recall at prob 0.5 is lower with every prior. The prior channels do not fix the main miss causes either (low-contrast nodes and nodes touching vessels).

## Setup

| Dataset | Input channels |
|---|---|
| 501 | CT |
| 502 | CT + 6 anatomy masks from TotalSegmentator: systemic great vessels (aorta, SVC, brachiocephalic veins), pulmonary arteries, pulmonary veins, airway, oesophagus, pericardium |
| 503 | CT + 5 station-group masks from the rule-based station maps (notebook 03d), left/right merged because nnU-Net mirrors left-right: paratracheal, prevascular/AP, subcarinal, posterior, hilar |
| 504 | CT + 6 anatomy + 5 station masks |

All four: `nnUNetPlans_VoCo`, `nnUNetTrainer_VoCo_150ep` (VoCo init; the first convolution gets the pretrained CT weights and zeros for the extra channels, so every run starts from the 501 starting point; masks are not normalised), 150 epochs, the same 5 folds. Prepared in `notebooks/14_nnunet_prior_prepare.ipynb`, trained and evaluated in `notebooks/15_nnunet_prior_train_eval.ipynb`.

## Fold mean ± SD

| Dataset | Input | Relaxed CPM | Strict CPM | Recall @ 0.5 | FP/case @ 0.5 | Dice |
|---|---|---|---|---|---|---|
| 501 | CT | 0.552 ± 0.056 | 0.451 ± 0.051 | **0.762** | 10.1 | 0.545 |
| 502 | CT + anatomy | 0.553 ± 0.068 | 0.434 ± 0.063 | 0.734 | 8.8 | 0.537 |
| 503 | CT + station | 0.530 ± 0.079 | 0.428 ± 0.076 | 0.710 | 8.1 | 0.535 |
| 504 | CT + anatomy + station | **0.576 ± 0.080** | **0.453 ± 0.046** | 0.741 | 9.7 | **0.548** |

Per fold, relaxed CPM:

| Fold | 501 | 502 | 503 | 504 |
|---|---|---|---|---|
| 0 | 0.531 | 0.520 | 0.509 | 0.574 |
| 1 | 0.614 | 0.620 | 0.652 | 0.665 |
| 2 | 0.583 | 0.617 | 0.494 | 0.627 |
| 3 | 0.563 | 0.460 | 0.553 | 0.560 |
| 4 | 0.468 | 0.549 | 0.440 | 0.454 |

## Miss analysis (CT-only, notebook 13)

Of 394 target nodes, 95 are missed at prob 0.5 (recall 0.76; 0.78 at prob 0.1). The main factors:

| Subgroup | Recall 501 | 502 | 503 | 504 |
|---|---|---|---|---|
| Low contrast (lowest third) | 0.60 | 0.61 | 0.56 | 0.61 |
| High contrast (highest third) | 0.89 | 0.83 | 0.81 | 0.84 |
| Touching a vessel | 0.61 | 0.61 | 0.56 | 0.60 |
| Not touching a vessel | 0.84 | 0.80 | 0.79 | 0.82 |
| > 10 % inside TS `lung_arteries` | 0.54 | 0.57 | 0.51 | 0.48 |
| Posterior station group | 0.47 | 0.47 | 0.47 | 0.42 |
| L hilar | 0.67 | 0.72 | 0.63 | 0.72 |

Full table: `n36_nnunet_prior_ablation_recall_by_subgroup.csv`.

## Files

- `n36_nnunet_prior_ablation_folds.csv`: all metrics per dataset and fold
- `n36_nnunet_prior_ablation_pooled.csv`: metrics pooled over all 36 validation cases
- `n36_nnunet_prior_ablation_recall_by_subgroup.csv`: recall by size, station group, contrast and vessel contact
