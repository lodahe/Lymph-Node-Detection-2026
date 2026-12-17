# LN Review Tool

Standalone offline tool for reviewing lymph-node candidates from the LN detection model on CT and
exporting the kept ones to **LNSPlanner** as a VNS `.iroi` file. It does not touch VNS or its build;
the only interface is the `.iroi` file.

Part of `LNDetection_2026` (this folder: `LNDetection_2026/LNReviewTool`).

## What it does now
- Three slice views (transverse, coronal, sagittal) with mouse-wheel slice scrolling, linked cross-hair,
  zoom/pan and window/level.
- Overlays: TotalSegmentator masks, any extra mask, imported VNS ROIs, and the model's candidates
  (coloured by review status: yellow pending, green accepted, red rejected; cyan = selected).
- Candidates from a file (Candidates panel → **Load candidates…**, or File → Load candidates, Ctrl+M).
  The file type decides what the candidates are — see *Candidate files* below. Each candidate is
  listed in the table and can be reviewed; it is either a **mask** (its voxels) or a **box** (its
  minimum bounding box). Volumes can be turned into boxes when loading.
- Review: click a candidate (2D or 3D) or pick it in the list; accept / reject / reset, undo, next/previous.
- 3D view (VTK): airway tree, any mask layer, and the candidates; rotate, zoom, pan, pick.
- Review sessions (`*_review.json` + `*_review_candidates.nii.gz`) to stop and continue later.
- Export to `.iroi` (default: everything not rejected) + a `_summary.csv`.

Not yet: running TotalSegmentator and the model from the tool (next step), automatic FP filters,
station labels.

## Install (Windows, once)
```
cd E:\Users\yzh5474\LNDetection_2026\LNReviewTool
conda env create -f environment.yml
conda activate lndreview
python scripts\make_demo_case.py          # small synthetic case in demo\
python tests\test_core.py                 # reader/writer + extraction checks
python run_app.py --ct demo\ct.nii.gz --ts-dir demo\totalseg --pred demo\prob.nii.gz --pred-kind prob
```
`run_app.bat` starts the tool by double click (it activates `lndreview`).

## Use
```
python run_app.py                                   # then File menu
python run_app.py --case 21405_106                  # data/raw/mipl_hr/<case>/ct.nii.gz + data/processed/totalseg/<case>/
python run_app.py --case 21405_106 --pred experiments\swinunetr\...\predictions\21405_106_prob.nii.gz --pred-kind prob1000
python run_app.py --ct <CT .nii.gz or VNS Analyze .hdr> --ts-dir <TS folder> --airway <mask or VNS .roi> --pred <file>
python run_app.py --ct <CT .hdr> --pred <ln_mask.nii.gz> --pred-kind mask --cand-as box     # LN mask as boxes
python run_app.py --ct <CT .hdr> --pred <boxes.csv>                                          # box table
python run_app.py --session <..._review.json>
```
Predictions saved by `tools/predict_swinunetr.py` are on the cropped grid. The tool places them on the
CT grid with `data/processed/ts_cavity_crop/<case>/crop.json` (found automatically, or `--crop-json`).

### Controls
| Where | Action | Input |
|---|---|---|
| Slice views | next / previous slice | wheel (Shift: ×5) |
| | zoom / reset | Ctrl + wheel / double click |
| | move cross-hair, select candidate | left click or drag |
| | window / level | right drag (presets in the toolbar) |
| | pan | middle drag |
| 3D view | rotate / zoom / pan | left drag / wheel or right drag / middle drag |
| | select candidate | right click on it |
| Review | accept / reject / pending | A / D or Delete / U |
| | next / previous, undo | N / P, Ctrl+Z |
| | candidate overlay, cross-hair on/off | C, X |
| File | save session, export .iroi | Ctrl+S, Ctrl+E |

After accepting or rejecting one candidate the selection moves to the next pending one.

## Candidate files
| File | Formats | Candidates | Mask or box |
|---|---|---|---|
| LN mask | `.nii.gz .nii .mha .mhd .nrrd .hdr .npy .npz` | each 26-connected component | chosen when loading |
| Label map (e.g. `ln_instances`) | same | each label value | chosen when loading |
| Probability map | same (float 0–1, or uint16 ×1000) | rule of `src/lnd/seg/metrics.py`: components of prob ≥ high threshold, plus prob ≥ low threshold components with no high voxel; optionally only inside TS `thoracic_cavity ∪ mediastinum`; thresholds editable, *Re-extract* | chosen when loading |
| Box table | `.csv .tsv .txt .json` | one row = one box | always box |
| VNS ROI file | `.iroi` | one ROI = one candidate (name kept) | chosen when loading |

Volumes must be on the CT voxel grid, or on the training crop grid with its `crop.json`.
`.npy/.npz` arrays are taken as (z, y, x).

**Box table columns** (case-insensitive; VNS voxel indices x = column, y = row, z = slice; min/max inclusive):
- `x_min, y_min, z_min, x_max, y_max, z_max` (also `min_x … max_z`, `xmin … zmax`, `x0 … z1`), or
- `center_x, center_y, center_z, size_x, size_y, size_z` (also `cx, cy, cz, w, h, d`), or
- a `box` column / JSON key `[x_min, y_min, z_min, x_max, y_max, z_max]`.
- Add `_mm` to the six column names to give them in mm instead of voxels (`x_min_mm`, `center_x_mm`, …).
- Optional: `score` (or `prob`, `confidence`), `name`, `status` (pending/accepted/rejected), `note`.

JSON may be a list of such objects, or `{"boxes": [...]}`. The `_summary.csv` written by the export is
itself a valid box table. Boxes are drawn as rectangles (2D) and translucent boxes (3D); overlapping
boxes all stay visible; a click selects the smallest box under the cursor. Exporting a box candidate
writes every voxel of the box to the `.iroi`.

## Coordinates (important)
All arrays are numpy `(z, y, x)` in the raw Analyze / VNS voxel order: **+x patient left, +y posterior,
+z inferior** (same as `data/raw`, see `tools/run_totalseg.py`). A VNS ROI voxel `(x, y, z)` is
`array[z, y, x]`. The tool never reorients: NIfTI files are used as stored (direction ignored) and
Analyze `.hdr/.img` is read straight from the header. Masks and predictions must be on the CT's voxel grid
(or come with `crop.json`). In the 3D view the world frame is LPS (Z = −z, superior up) so the anatomy is
not mirrored.

## `.iroi` format (LNSPlanner import)
From `vns-source/Modules/mvnKernel/mvnROITools.cpp`, little-endian:
`int16 n_rois`, then per ROI: `int32 name_len (+1024 = has name/description)`, polygon file name,
`int16×3 min`, `int16×3 max`, `int32 n_voxels`, `int16×3 (x,y,z)` per voxel, `int16 flags`,
`uint8×3 RGB`, `float32 opacity`, `int32 name length`, `int32 description length`, name, description.
The reader/writer reproduces the sample file byte for byte (`samples/LNSPlanner_sample_ROIs.iroi`,
checked in `tests/test_core.py`). Exported ROIs hold the candidate's voxels (not its box), are named
`LN-01, LN-02, …` from top to bottom, flags = visible, colour (0,170,255), opacity 0.5.
In LNSPlanner: ROI tool → biopsy import → select the `.iroi`.

## Folder
```
LNReviewTool/
├── run_app.py, run_app.bat        start the GUI
├── environment.yml                conda env "lndreview"
├── configs/default.json           paths (relative to LNDetection_2026), TS layers + colours, thresholds,
│                                  window presets, export defaults (see lnreview/config.py)
├── lnreview/
│   ├── io/volume.py               CT / mask reading (NIfTI as stored, Analyze from the header)
│   ├── io/iroi.py                 VNS .iroi read/write, .roi read (airway tree)
│   ├── core/candidates.py         candidate extraction, review state, session file
│   ├── core/case.py               loaded case: CT, mask layers (bbox-cropped), candidates
│   ├── core/mesh.py               marching-cubes surfaces for 3D
│   └── gui/                       main_window, slice_view, view3d, panels
├── scripts/make_demo_case.py      synthetic phantom (demo/, not in git)
├── scripts/inspect_iroi.py        print the contents of .iroi / .roi files
├── samples/                       LNSPlanner sample .iroi
└── tests/                         test_core.py, gui_smoke_test.py
```

## Settings worth knowing (`configs/default.json`)
- `ts_layers`: which TS structures are loaded as overlays, their colours and default visibility.
- `airway_masks`: TS masks whose union is the 3D airway tree (`trachea` + `lung_airways`).
- `thr_hi`, `thr_lo`, `min_volume_mm3`, `restrict_to_ts_roi`: candidate extraction defaults.
- `export_statuses`: which review statuses are exported (default pending + accepted).
