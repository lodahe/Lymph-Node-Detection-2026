"""Data lists, MONAI transforms, model construction and sliding-window inference.

Axis note: MONAI's ITKReader returns arrays in (x, y, z) order (channel first),
SimpleITK's GetArrayFromImage returns (z, y, x). Everything in this module is xyz;
transpose with .transpose(2, 1, 0) when going to/from SimpleITK arrays.
No Orientationd is applied: images keep the raw voxel order used by VNS.
"""
import hashlib
import inspect
import json
import os

import numpy as np
import torch
from monai import transforms as T
from monai.inferers import sliding_window_inference
from monai.networks.nets import SwinUNETR

from ..data import ROOT

IGNORE = 2


def abspath(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def case_dict(processed_dir, case, label_file="ln_label_v2.nii.gz"):
    """label: 0 bg / 1 target node / 2 ignore (v2 from notebook 07); inst: node IDs (notebook 07)."""
    d = os.path.join(abspath(processed_dir), case)
    return {"case": case, "image": os.path.join(d, "ct.nii.gz"),
            "label": os.path.join(d, label_file), "thorax": os.path.join(d, "thorax_mask.nii.gz"),
            "inst": os.path.join(d, "ln_instances.nii.gz")}


def cfg_case(cfg, case):
    return case_dict(cfg["data"]["root"], case, cfg["data"].get("label_file", "ln_label_v2.nii.gz"))


def load_fold(cfg, fold):
    with open(abspath(cfg["data"]["splits"])) as f:
        sp = json.load(f)
    s = sp["folds"][fold]
    return [cfg_case(cfg, c) for c in s["train"]], [cfg_case(cfg, c) for c in s["val"]]


def _scaled_threshold(d):
    """Value just above the fill value (-1024 HU) after intensity scaling: defines 'inside thorax'."""
    lo, hi = d["hu_min"], d["hu_max"]
    return (max(-1024.0, lo) - lo) / (hi - lo)


def deterministic_transforms(cfg, keys):
    d = cfg["data"]
    modes = {"image": "bilinear", "label": "nearest", "thorax": "nearest", "inst": "nearest"}
    return [
        T.LoadImaged(keys=keys, reader="ITKReader", image_only=True),
        T.EnsureChannelFirstd(keys=keys),
        T.Spacingd(keys=keys, pixdim=d["spacing_mm"], mode=[modes[k] for k in keys], dtype=torch.float32),
        T.ScaleIntensityRanged(keys="image", a_min=d["hu_min"], a_max=d["hu_max"], b_min=0.0, b_max=1.0, clip=True),
    ]


def train_transforms(cfg):
    tr = cfg["train"]
    roi = tr["roi"]
    thr = _scaled_threshold(cfg["data"])
    keys = ["image", "label"]
    return T.Compose(deterministic_transforms(cfg, keys) + [
        T.SpatialPadd(keys=keys, spatial_size=roi, value=0),
        # Precompute crop-centre candidates once (cached). Background centres only inside the thorax.
        T.ClassesToIndicesd(keys="label", num_classes=3, image_key="image", image_threshold=thr,
                            max_samples_per_class=tr.get("max_samples_per_class", 200000)),
        T.EnsureTyped(keys="image", dtype=torch.float16, track_meta=False),
        T.EnsureTyped(keys="label", dtype=torch.uint8, track_meta=False),
        # ---- everything above is cached on disk; everything below is random ----
        T.RandCropByLabelClassesd(keys=keys, label_key="label", spatial_size=roi, num_classes=3,
                                  ratios=tr["class_ratios"], num_samples=tr["samples_per_case"],
                                  indices_key="label_cls_indices", allow_smaller=False),
        T.EnsureTyped(keys=keys, dtype=torch.float32, track_meta=False),
        T.RandAffined(keys=keys, prob=tr.get("p_affine", 0.2), rotate_range=[0.17] * 3,
                      scale_range=[0.1] * 3, mode=["bilinear", "nearest"], padding_mode="border"),
        # Left-right flip is fine for CT-only. With station channels it would swap L/R stations: turn off.
        T.RandFlipd(keys=keys, prob=tr.get("p_flip_lr", 0.5), spatial_axis=0),
        T.RandScaleIntensityd(keys="image", factors=0.1, prob=0.5),
        T.RandShiftIntensityd(keys="image", offsets=0.05, prob=0.5),
        T.RandGaussianNoised(keys="image", prob=0.15, std=0.01),
        T.DeleteItemsd(keys="label_cls_indices"),
    ])


def eval_transforms(cfg, with_label=True):
    keys = ["image", "label", "thorax", "inst"] if with_label else ["image", "thorax"]
    return T.Compose(deterministic_transforms(cfg, keys) + [
        T.EnsureTyped(keys=keys, dtype=torch.float32, track_meta=False),
    ])


def cache_dir(cfg, mode):
    """Disk cache keyed by everything that changes the deterministic preprocessing."""
    d = cfg["data"]
    key = json.dumps({k: d.get(k) for k in ("root", "label_file", "spacing_mm", "hu_min", "hu_max")}, sort_keys=True)
    if mode == "train":
        key += json.dumps({"roi": cfg["train"]["roi"], "ms": cfg["train"].get("max_samples_per_class", 200000)})
    h = hashlib.md5(key.encode()).hexdigest()[:10]
    return os.path.join(abspath(cfg.get("cache_root", "experiments/cache")), "%s_%s" % (mode, h))


def build_model(cfg):
    m = cfg["model"]
    kw = dict(in_channels=1, out_channels=2, feature_size=m["feature_size"],
              use_checkpoint=m.get("use_checkpoint", True), use_v2=m.get("use_v2", False),
              drop_rate=0.0, attn_drop_rate=0.0, dropout_path_rate=m.get("dropout_path_rate", 0.0))
    if "img_size" in inspect.signature(SwinUNETR.__init__).parameters:  # MONAI < 1.5
        kw["img_size"] = cfg["train"]["roi"]
    return SwinUNETR(**kw)


def autocast(cfg, device):
    amp = cfg["train"].get("amp", "bf16")
    if device.type != "cuda" or amp in (None, "none", False):
        return torch.autocast(device_type=device.type, enabled=False)
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16 if amp == "bf16" else torch.float16)


@torch.no_grad()
def predict_volume(model, image, cfg, device):
    """image: (1, 1, X, Y, Z) on CPU -> LN probability (X, Y, Z) float32 numpy, on the resampled grid.

    The whole volume stays on CPU; only the sliding-window patches go to the GPU.
    """
    v = cfg["val"]

    def predictor(x):
        # one channel (logit difference) instead of two: halves the full-volume buffers on the CPU
        with autocast(cfg, device):
            out = model(x).float()
        return out[:, 1:2] - out[:, 0:1]

    logit = sliding_window_inference(
        image, roi_size=cfg["train"]["roi"], sw_batch_size=v.get("sw_batch_size", 4), predictor=predictor,
        overlap=v.get("overlap", 0.5), mode="gaussian", sw_device=device, device=torch.device("cpu"))
    return torch.sigmoid_(logit[0, 0]).numpy()  # = softmax probability of the node class


def postprocess(prob, thorax, threshold=0.5):
    """Binary LN prediction, restricted to the (expanded) thorax mask."""
    return (prob >= threshold) & (np.asarray(thorax) > 0)
