"""Tool settings. Defaults below; override any key in configs/default.json (or a file given
with --config). Paths may be relative to the LNDetection_2026 folder (project_root)."""
import copy
import json
import os

TOOL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULTS = {
    # LNDetection_2026 folder (this tool lives in <project_root>/LNReviewTool)
    "project_root": "..",
    "raw_dir": "data/raw/mipl_hr",                 # <case>/ct.nii.gz
    "totalseg_dir": "data/processed/totalseg",      # <case>/<structure>.nii.gz
    "crop_dir": "data/processed/ts_cavity_crop",    # <case>/crop.json (to un-crop predictions)

    # TotalSegmentator structures shown as 2D overlays when a case is opened
    "ts_layers": {
        "thoracic_cavity": {"color": [80, 160, 255], "visible": False, "show_3d": False},
        "mediastinum": {"color": [255, 120, 200], "visible": False, "show_3d": False},
        "trachea": {"color": [230, 200, 150], "visible": False, "show_3d": False},
        "esophagus": {"color": [180, 120, 255], "visible": False, "show_3d": False},
        "aorta": {"color": [255, 60, 60], "visible": False, "show_3d": False},
        "superior_vena_cava": {"color": [60, 90, 255], "visible": False, "show_3d": False},
        "lung_arteries": {"color": [90, 140, 255], "visible": False, "show_3d": False},
        "pulmonary_vein": {"color": [255, 100, 100], "visible": False, "show_3d": False},
    },
    # Airway tree for the 3D view = union of these TS masks (first ones found are used)
    "airway_masks": ["trachea", "lung_airways"],
    "airway_fallback_masks": ["lung_trachea_bronchia"],
    "airway_color": [230, 200, 150],

    # Candidate extraction (same rule as src/lnd/seg/metrics.py)
    "thr_hi": 0.5,
    "thr_lo": 0.1,
    "min_volume_mm3": 0.0,
    "restrict_to_ts_roi": True,        # keep only voxels inside thoracic_cavity | mediastinum
    "prob_scale_auto": True,           # uint16 prob maps saved as prob x 1000 are rescaled to [0, 1]

    # Display
    "window_presets": {
        "Mediastinum": [350, 40],
        "Lung": [1500, -600],
        "Bone": [2000, 400],
        "Soft tissue": [400, 50],
    },
    "default_window": "Mediastinum",
    "mask_alpha": 0.35,
    "candidate_alpha": 0.30,
    "status_colors": {"pending": [255, 220, 0], "accepted": [0, 220, 90], "rejected": [230, 40, 40]},
    "selected_color": [0, 255, 255],
    "hide_rejected_3d": True,

    # Export to LNSPlanner (.iroi)
    "export_statuses": ["pending", "accepted"],    # everything not rejected
    "export_name_prefix": "LN",
    "export_color": [0, 170, 255],
    "export_opacity": 0.5,
}


def _abs(root, p):
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(root, p))


def load_config(path=None):
    cfg = copy.deepcopy(DEFAULTS)
    path = path or os.path.join(TOOL_ROOT, "configs", "default.json")
    if os.path.exists(path):
        with open(path) as f:
            user = json.load(f)
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    root = _abs(TOOL_ROOT, cfg["project_root"])
    cfg["project_root"] = root
    for k in ("raw_dir", "totalseg_dir", "crop_dir"):
        cfg[k] = _abs(root, cfg[k])
    return cfg
