# TotalSegmentator setup (for LN station priors)

Machine: RTX 3090 (24 GB), driver CUDA 13.4. Existing envs `yhenv` (py3.7) and `lnenv` are left untouched;
TotalSegmentator 2.18 needs Python >= 3.9, so it gets its own env.

## 1. Environment (Anaconda Prompt)
```
conda create -n totalseg python=3.11 -y
conda activate totalseg
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install totalsegmentator SimpleITK pandas
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
TotalSegmentator --version
```
The torch check must print `True ... RTX 3090`. If the cu128 wheel is not available, try `cu126`.

## 2. Licence (only for `heartchambers_highres` = pulmonary artery)
Request a free academic licence at https://backend.totalsegmentator.com/license-academic/ , then:
```
totalseg_set_license -l <key>
```
All other tasks below are open.

## 3. Tasks used
| task | classes we use | licence |
|---|---|---|
| total (roi_subset) | lung lobes, trachea, esophagus, aorta, heart, brachiocephalic veins/trunk, SVC, sternum, clavicles, C6-T12 | no |
| lung_vessels | lung_airways (+wall), lung_arteries, lung_veins | no |
| trunk_cavities | thoracic_cavity, mediastinum | no |
| heartchambers_highres | pulmonary_artery | yes |

## 4. First test
```
cd /d E:\Users\yzh5474\LNDetection_2026
python tools/build_raw_dataset.py                     # if data/raw/mipl_hr is still empty
python tools/run_totalseg.py --cases 20349_3_11 --tasks total lung_vessels trunk_cavities
```
Output: `data/processed/totalseg/<case>/*.nii.gz` (same voxel grid as `ct.nii.gz`) and `data/processed/totalseg/run_log.csv`.
The `total` step prints an L/R, S/I, A/P orientation check; all three must say OK.

Weights (~ several GB) download to `C:\Users\yzh5474\.totalsegmentator` on first run.
To put them elsewhere, set `TOTALSEG_HOME_DIR` before running.
