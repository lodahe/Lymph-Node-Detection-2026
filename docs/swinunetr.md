# Swin UNETR, CT-only (2026-11)

## Files
| file | what |
|---|---|
| `notebooks/04_make_splits.ipynb` | 5-fold patient-level CV → `data/splits/cv5_seed0.json` (+ `_nnunet.json`, same folds for nnU-Net) |
| `experiments/configs/swinunetr_ctonly.yaml` | all settings (spacing, HU window, ROI, iterations, LR) |
| `notebooks/05_train_swinunetr.ipynb` | **main way to train**: hyperparameters in one cell, training loop visible, live curves |
| `notebooks/06_predict_swinunetr.ipynb` | predict, map back to the original grid, metrics, overlay plots |
| `tools/train_swinunetr.py`, `tools/predict_swinunetr.py` | same thing from the command line (e.g. for all 5 folds overnight) |
| `src/lnd/seg/` | `pipeline.py` (transforms, model, sliding window), `infer.py` (predict + map back), `losses.py`, `metrics.py`, `pretrained.py` |

## Setup (once, in `yhenv`)
```
pip install monai einops SimpleITK itk scipy pyyaml
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # must print True
```
If it prints `False`, install a CUDA build of PyTorch from pytorch.org (e.g. the CUDA 12.x wheel).

Pretrained weights go in `models/pretrained/`:
- `model_swinvit.pt`: copy from `E:\Users\yzh5474\LND-code\model_swinvit.pt` (MONAI self-supervised Swin encoder, 5,050 CTs).
- `VoComni_B.pt`: from Hugging Face `Luffy503/VoCo` (VoCo, 160K CTs). Download only this file:
  `huggingface-cli download Luffy503/VoCo VoComni_B.pt --local-dir models/pretrained`
  (if the file sits in a subfolder of the repo, move it up to `models/pretrained/`).

## Run
Notebook: open `notebooks/05_train_swinunetr.ipynb` (kernel yhenv), set `FOLD` / `INIT` / hyperparameters, run all.

Command line (from `LNDetection_2026`):
```
python tools/train_swinunetr.py --fold 0 --init ssl
python tools/train_swinunetr.py --fold 0 --init voco
python tools/train_swinunetr.py --fold 0 --init scratch
python tools/predict_swinunetr.py --run experiments/swinunetr/ctonly_ssl/fold0 --full
```
The first run spends ~10-15 min building the preprocessing cache (`experiments/cache/`, ~3 GB). Later runs reuse it.
Each `--init` writes to its own folder `experiments/swinunetr/ctonly_<init>/fold<k>/`. `--resume` continues from `last.pt`.

## Before training
Run `notebooks/07_node_instances.ipynb` once. It writes `ln_instances.nii.gz` and `ln_label_v2.nii.gz` per case and `data/meta/nodes.csv`; training and evaluation read these.

## Choices
- **Input:** cropped CT (−1024 outside the 13 mm-expanded thorax), resampled to 0.8 mm isotropic, HU [−1000, 1000] → [0, 1].
- **Labels:** `ln_label_v2`: 0 background, 1 target node, 2 ignore (partly outside thorax, axial short axis < 5 mm, or > 30,000 mm³). Label 2 is excluded from the loss and from all metrics.
- **Why nodes < 5 mm are ignored (2026-11-19):** annotators labelled small nodes inconsistently (14 of 27 nodes < 5 mm in 20349_3_15, none in 20349_3_35). As background they would contradict the ≥ 5 mm targets across a boundary inside measurement error; as targets, correct predictions of the small nodes that were *not* labelled in other cases would count as false positives. As ignore they give no gradient: the model gets no direct supervision on small nodes and relies on the features learned from ≥ 5 mm nodes generalizing to them (node appearance changes continuously with size).
- **Ablation (variant B):** `ln_label_v2_small1.nii.gz` (notebook 07) trains the < 5 mm nodes as label 1; evaluation still ignores them (it uses the `target` flag in `nodes.csv`). Set `label_file` to it and give the run its own `RUN_NAME` (e.g. `ctonly_ssl_small1`). Compare CPM, recall of 5–10 mm nodes, and FP/case against the baseline on fold 0.
- **Patches:** 96³ (77 mm). Crop centres: 50% on a node voxel, 50% on background inside the thorax.
- **Loss:** cross-entropy + batch soft Dice on the node channel.
- **Augmentation:** small rotation/scale, left-right flip, intensity scale/shift, noise. Turn the L-R flip off (`p_flip_lr: 0`) once station channels are added, since flipping would swap left/right stations.
- **Validation** (every 1000 iterations, on the 0.8 mm grid): Dice, FROC sensitivity at 1/2/4/8 FP per case and their mean (CPM), recall and FP/case at threshold 0.5. `best.pt` is chosen on CPM. Validation loads 4 full volumes per case: about 5 GB of RAM.
- **Hit rule:** a predicted component hits a target node if the centroids are closer than max(node short axis / 2, 5 mm); if several nodes are in range, the nearest wins. Extra hits on the same node are duplicates, not FPs. Components on ignore nodes are never FPs. FROC candidates are components of prob ≥ 0.1, scored by their max probability.
- **`predict_swinunetr.py`** reports the same metrics on the original grid. Use those numbers for comparisons.

## Plan
1. Fold 0: scratch vs ssl vs voco, same 30k iterations.
2. Run all 5 folds with the best init.
3. nnU-Net with the same `cv5_seed0_nnunet.json` folds.
