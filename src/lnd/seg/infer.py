"""Predict one case and map the result back to the original (cropped and full) voxel grid."""
import json
import os

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F

from ..crop import uncrop
from . import pipeline as P
from ..nodes import load_node_info
from .metrics import case_row, dice_ignore, evaluate_detection, remove_small


def load_run(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = P.build_model(cfg)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg


_NODE_INFO = {}


def node_info(cfg, case):
    p = P.abspath(cfg["data"].get("nodes_csv", "data/meta/nodes.csv"))
    if p not in _NODE_INFO:
        _NODE_INFO[p] = load_node_info(p)
    return _NODE_INFO[p].get(case, {})


def predict_case(model, cfg, case, device, threshold=None):
    """Returns dict with zyx arrays on the cropped grid (prob, pred, label, ct), voxel metrics and
    the node-level detection result ("det": {rule: (candidate records, per-target hits)}) on the original grid."""
    thr = cfg["val"].get("threshold", 0.5) if threshold is None else threshold
    d = P.cfg_case(cfg, case)
    x = P.eval_transforms(cfg, with_label=False)({"image": d["image"], "thorax": d["thorax"]})["image"][None]
    prob = P.predict_volume(model, x, cfg, device)                       # xyz, resampled grid
    ref = sitk.ReadImage(d["image"])
    prob = F.interpolate(torch.from_numpy(prob)[None, None], size=ref.GetSize(), mode="trilinear",
                         align_corners=False)[0, 0].numpy().transpose(2, 1, 0)   # -> zyx, original grid
    thorax = sitk.GetArrayFromImage(sitk.ReadImage(d["thorax"]))
    pred = P.postprocess(prob, thorax, thr)
    label = sitk.GetArrayFromImage(sitk.ReadImage(d["label"]))
    sp_zyx = ref.GetSpacing()[::-1]
    V = cfg["val"]
    m = {"dice": dice_ignore(remove_small(pred, sp_zyx, V.get("min_volume_mm3", 0.0)), label)}
    inst = sitk.GetArrayFromImage(sitk.ReadImage(d["inst"]))
    det = evaluate_detection(prob, inst, node_info(cfg, case), sp_zyx, thorax, thr_hi=thr,
                             thr_lo=V.get("froc_threshold", 0.1), min_volume_mm3=V.get("min_volume_mm3", 0.0),
                             dilate_mm=V.get("relax_dilate_mm", 2.0), cover_frac=V.get("relax_cover", 0.5),
                             cover_purity=V.get("relax_purity", 0.2))
    m.update(case_row(det, thr))
    return {"case": case, "prob": prob, "pred": pred, "label": label, "inst": inst, "ref": ref,
            "ct": sitk.GetArrayFromImage(ref), "metrics": {"case": case, **m}, "det": det}


def _write(arr_zyx, ref, path, pixel_type):
    img = sitk.Cast(sitk.GetImageFromArray(arr_zyx), pixel_type)
    img.CopyInformation(ref)
    sitk.WriteImage(img, path, True)


def save_case(r, cfg, out_dir, full=False):
    """Write <case>_prob (x1000, uint16), <case>_pred and optionally <case>_pred_full."""
    os.makedirs(out_dir, exist_ok=True)
    c, ref = r["case"], r["ref"]
    _write((r["prob"] * 1000).astype(np.uint16), ref, os.path.join(out_dir, c + "_prob.nii.gz"), sitk.sitkUInt16)
    _write(r["pred"].astype(np.uint8), ref, os.path.join(out_dir, c + "_pred.nii.gz"), sitk.sitkUInt8)
    if full:
        d = P.cfg_case(cfg, c)
        info = json.load(open(os.path.join(os.path.dirname(d["image"]), "crop.json")))
        full_arr = uncrop(r["pred"].astype(np.uint8), info["bbox_zyx"], tuple(info["full_size_xyz"][::-1]))
        img = sitk.GetImageFromArray(full_arr)
        img.SetSpacing(ref.GetSpacing())
        img.SetOrigin((0.0, 0.0, 0.0))
        img.SetDirection(ref.GetDirection())
        sitk.WriteImage(img, os.path.join(out_dir, c + "_pred_full.nii.gz"), True)
