"""Station prior for Swin UNETR (experiments 2 and 3). Nothing in pipeline.py / infer.py is changed.

Experiment 2: CT + G station-group channels as input        (cfg["station"]["channels"] = True)
Experiment 3: as 2, plus an auxiliary head that predicts the station group of every node voxel
                                                              (cfg["station"]["aux_head"] = True)

Data: data/processed/<crop>/<case>/station_groups.nii.gz  (uint8 on the cropped CT grid, made by notebook 08)
      0 = outside the station region, 1..G = GROUPS below. "Dense": inside the station region every voxel
      (vessels and airways included) carries the group of the nearest station, so a node is never cut.

Input channels: CT (window [0,1]) + G channels = one-hot(group) smoothed with a Gaussian (sigma_mm).
Left-right flip swaps the R/L groups (RandFlipSwapStationd), so augmented patches stay anatomically valid.
Weights: extra input channels start at zero, so before training the model equals the CT-only model.

Axes as in pipeline.py: MONAI arrays are (C, x, y, z); +x = patient left.
"""
import hashlib
import json
import os

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from monai import transforms as T
from monai.inferers import sliding_window_inference
from monai.transforms import MapTransform, RandomizableTransform
from scipy import ndimage as ndi

from . import pipeline as P
from .pretrained import _candidates, _unwrap

# Same ids as lnd.stations.STATION_IDS / stations.json (not imported: lnd.stations needs scikit-image).
STATION_IDS = {s: i for i, s in enumerate(
    ["1R", "1L", "2R", "2L", "3a", "3p", "4R", "4L", "5", "6", "7", "8", "10R", "10L", "11R", "11L"], 1)}

# ---------------------------------------------------------------------------- groups
GROUPS = [
    ("R_paratracheal", ["2R", "4R"]),
    ("L_paratracheal", ["2L", "4L"]),
    ("prevascular_AP", ["3a", "5", "6"]),
    ("subcarinal", ["7"]),
    ("posterior", ["3p", "8"]),
    ("R_hilar", ["10R", "11R"]),
    ("L_hilar", ["10L", "11L"]),
]
GROUP_NAMES = [g for g, _ in GROUPS]
N_GROUPS = len(GROUPS)
FLIP_PAIRS = [(1, 2), (6, 7)]          # group ids swapped by a left-right flip
STATION_FILE = "station_groups.nii.gz"

DEFAULT = {"file": STATION_FILE, "channels": True, "sigma_mm": 4.0, "aux_head": False,
           "aux_weight": 0.3, "flip_swap": True}


def scfg(cfg):
    s = dict(DEFAULT)
    s.update(cfg.get("station", {}) or {})
    return s


def station_to_group_lut():
    lut = np.zeros(256, np.uint8)
    for gi, (_, sts) in enumerate(GROUPS, 1):
        for s in sts:
            lut[STATION_IDS[s]] = gi
    return lut


# ---------------------------------------------------------------------------- data preparation (notebook 08)
def make_group_map(stations_full_zyx, crop_info, roi_crop_zyx, spacing_xyz, fill_mm=10.0):
    """Dense group map on the cropped grid.

    stations_full_zyx: uint8 station ids on the full grid (data/processed/stations/<case>/stations.nii.gz)
    crop_info: crop.json of the training crop; roi_crop_zyx: its thorax_mask (TS cavity ∪ mediastinum)
    Every ROI voxel within fill_mm of a station voxel gets the group of the nearest station voxel.
    """
    (z0, z1), (y0, y1), (x0, x1) = crop_info["bbox_zyx"]
    g = station_to_group_lut()[stations_full_zyx[z0:z1, y0:y1, x0:x1]]
    assert g.shape == roi_crop_zyx.shape, (g.shape, roi_crop_zyx.shape)
    out = np.zeros(g.shape, np.uint8)
    if not g.any():
        return out
    spz = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])
    idx = np.argwhere(g > 0)
    pad = [int(np.ceil(fill_mm / s)) + 1 for s in spz]
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + pad + 1, g.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    sub = g[sl]
    dist, ind = ndi.distance_transform_edt(sub == 0, sampling=spz, return_indices=True)
    near = sub[tuple(ind)]
    near[dist > fill_mm] = 0
    out[sl] = near
    out &= np.where(roi_crop_zyx > 0, 255, 0).astype(np.uint8)
    out[g > 0] = g[g > 0]          # original labels always kept
    return out


def build_group_map_for_case(case, crop_root, stations_root, fill_mm=10.0, overwrite=False):
    d = os.path.join(P.abspath(crop_root), case)
    out_p = os.path.join(d, STATION_FILE)
    if os.path.exists(out_p) and not overwrite:
        return out_p, None
    info = json.load(open(os.path.join(d, "crop.json")))
    ref = sitk.ReadImage(os.path.join(d, "ct.nii.gz"))
    roi = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(d, "thorax_mask.nii.gz")))
    sdir = os.path.join(P.abspath(stations_root), case)
    ids = json.load(open(os.path.join(sdir, "stations.json"))).get("ids")
    assert ids is None or ids == STATION_IDS, "station ids in %s differ from STATION_IDS" % sdir
    st = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(sdir, "stations.nii.gz")))
    full_zyx = tuple(info["full_size_xyz"][::-1])
    assert st.shape == full_zyx, (case, st.shape, full_zyx)
    g = make_group_map(st, info, roi, ref.GetSpacing(), fill_mm)
    img = sitk.GetImageFromArray(g)
    img.CopyInformation(ref)
    sitk.WriteImage(img, out_p, True)
    return out_p, g


def node_groups(inst_zyx, group_zyx):
    """node_id -> group id (majority over the node's voxels; 0 if none)."""
    out = {}
    ids = np.unique(inst_zyx)
    for nid in ids[ids > 0]:
        v = group_zyx[inst_zyx == nid]
        v = v[v > 0]
        out[int(nid)] = int(np.bincount(v).argmax()) if v.size else 0
    return out


# ---------------------------------------------------------------------------- transforms
class RandFlipSwapStationd(RandomizableTransform, MapTransform):
    """Flip all keys along one spatial axis together; in the station key swap the R/L group ids."""

    def __init__(self, keys, station_key="station", spatial_axis=0, prob=0.5, pairs=FLIP_PAIRS, swap=True):
        RandomizableTransform.__init__(self, prob)
        MapTransform.__init__(self, keys)
        self.station_key, self.axis, self.pairs, self.swap = station_key, spatial_axis, pairs, swap

    def __call__(self, data):
        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d
        for k in self.keys:
            d[k] = torch.flip(torch.as_tensor(d[k]), dims=[self.axis + 1])
        if self.swap and self.station_key in d:
            s = torch.as_tensor(d[self.station_key])
            o = s.clone()
            for a, b in self.pairs:
                o[s == a] = b
                o[s == b] = a
            d[self.station_key] = o
        return d


def _gauss_kernel(sigma_vox):
    r = max(1, int(round(3 * sigma_vox)))
    x = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma_vox) ** 2)
    return k / k.sum()


def smooth_one_hot(group, n_groups, sigma_vox, dtype=torch.float32):
    """group: (x, y, z) integer tensor -> (G, x, y, z) smoothed one-hot, per group only inside its bbox."""
    group = torch.as_tensor(group).round().long()
    out = torch.zeros((n_groups,) + tuple(group.shape), dtype=dtype)
    k = _gauss_kernel(sigma_vox) if sigma_vox and sigma_vox > 0 else None
    r = (len(k) // 2) if k is not None else 0
    for gi in range(1, n_groups + 1):
        m = group == gi
        if not m.any():
            continue
        if k is None:
            out[gi - 1] = m.to(dtype)
            continue
        nz = m.nonzero()
        lo = torch.clamp(nz.min(0).values - 2 * r, min=0)
        hi = torch.minimum(nz.max(0).values + 2 * r + 1, torch.tensor(group.shape))
        sub = m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].float()[None, None]
        for ax in range(3):                         # separable Gaussian
            shape = [1, 1, 1, 1, 1]
            shape[2 + ax] = len(k)
            sub = F.conv3d(sub, k.view(shape), padding=[r if a == ax else 0 for a in range(3)])
        out[gi - 1, lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = sub[0, 0].clamp_(0, 1).to(dtype)
    return out


class StationChannelsd(MapTransform):
    """image (1, x, y, z) + station (1, x, y, z) -> image (1 + G, x, y, z).

    With aux=True the integer group map is kept as `station_target` (for the auxiliary loss)."""

    def __init__(self, image_key="image", station_key="station", n_groups=N_GROUPS, sigma_vox=5.0,
                 channels=True, aux=False):
        MapTransform.__init__(self, [image_key])
        self.ik, self.sk, self.g, self.sig, self.ch, self.aux = image_key, station_key, n_groups, sigma_vox, channels, aux

    def __call__(self, data):
        d = dict(data)
        s = torch.as_tensor(d[self.sk])[0]
        if self.ch:
            img = torch.as_tensor(d[self.ik]).float()
            d[self.ik] = torch.cat([img, smooth_one_hot(s, self.g, self.sig, img.dtype)], 0)
        if self.aux:
            d["station_target"] = s.round().to(torch.uint8)[None]
        del d[self.sk]
        return d


def _keys_modes(keys):
    modes = {"image": "bilinear", "label": "nearest", "thorax": "nearest", "inst": "nearest", "station": "nearest"}
    return [modes[k] for k in keys]


def case_dict_sp(cfg, case):
    d = P.cfg_case(cfg, case)
    d["station"] = os.path.join(os.path.dirname(d["image"]), scfg(cfg)["file"])
    return d


def load_fold_sp(cfg, fold):
    with open(P.abspath(cfg["data"]["splits"])) as f:
        sp = json.load(f)
    s = sp["folds"][fold]
    return [case_dict_sp(cfg, c) for c in s["train"]], [case_dict_sp(cfg, c) for c in s["val"]]


def _sigma_vox(cfg):
    return float(scfg(cfg)["sigma_mm"]) / float(cfg["data"]["spacing_mm"][0])


def train_transforms_sp(cfg):
    """= pipeline.train_transforms + the station key, R/L-swapping flip, station channels at the end."""
    tr, S = cfg["train"], scfg(cfg)
    roi = tr["roi"]
    thr = P._scaled_threshold(cfg["data"])
    keys = ["image", "label", "station"]
    return T.Compose(_deterministic(cfg, keys) + [
        T.SpatialPadd(keys=keys, spatial_size=roi, value=0),
        T.ClassesToIndicesd(keys="label", num_classes=3, image_key="image", image_threshold=thr,
                            max_samples_per_class=tr.get("max_samples_per_class", 200000)),
        T.EnsureTyped(keys="image", dtype=torch.float16, track_meta=False),
        T.EnsureTyped(keys=["label", "station"], dtype=torch.uint8, track_meta=False),
        # ---- everything above is cached on disk; everything below is random ----
        T.RandCropByLabelClassesd(keys=keys, label_key="label", spatial_size=roi, num_classes=3,
                                  ratios=tr["class_ratios"], num_samples=tr["samples_per_case"],
                                  indices_key="label_cls_indices", allow_smaller=False),
        T.EnsureTyped(keys=keys, dtype=torch.float32, track_meta=False),
        T.RandAffined(keys=keys, prob=tr.get("p_affine", 0.2), rotate_range=[0.17] * 3,
                      scale_range=[0.1] * 3, mode=["bilinear", "nearest", "nearest"], padding_mode="border"),
        RandFlipSwapStationd(keys=keys, station_key="station", spatial_axis=0, prob=tr.get("p_flip_lr", 0.5),
                             swap=S["flip_swap"]),
        T.RandScaleIntensityd(keys="image", factors=0.1, prob=0.5),
        T.RandShiftIntensityd(keys="image", offsets=0.05, prob=0.5),
        T.RandGaussianNoised(keys="image", prob=0.15, std=0.01),
        StationChannelsd(sigma_vox=_sigma_vox(cfg), channels=S["channels"], aux=S["aux_head"]),
        T.DeleteItemsd(keys="label_cls_indices"),
    ])


def _deterministic(cfg, keys):
    d = cfg["data"]
    return [
        T.LoadImaged(keys=keys, reader="ITKReader", image_only=True),
        T.EnsureChannelFirstd(keys=keys),
        T.Spacingd(keys=keys, pixdim=d["spacing_mm"], mode=_keys_modes(keys), dtype=torch.float32),
        T.ScaleIntensityRanged(keys="image", a_min=d["hu_min"], a_max=d["hu_max"], b_min=0.0, b_max=1.0, clip=True),
    ]


def eval_transforms_sp(cfg, with_label=True):
    """Cached part only (station stays a uint8 map); channels are added per case by add_station_channels()."""
    keys = (["image", "label", "thorax", "inst"] if with_label else ["image", "thorax"]) + ["station"]
    return T.Compose(_deterministic(cfg, keys) + [
        T.EnsureTyped(keys=[k for k in keys if k != "station"], dtype=torch.float32, track_meta=False),
        T.EnsureTyped(keys="station", dtype=torch.uint8, track_meta=False),
    ])


def add_station_channels(cfg, image, station):
    """image (B=1, 1, x, y, z), station (1, 1, x, y, z) -> (1, 1+G, x, y, z) float16 on CPU (or image as is)."""
    if not scfg(cfg)["channels"]:
        return image
    ch = smooth_one_hot(station[0, 0], N_GROUPS, _sigma_vox(cfg), torch.float16)
    return torch.cat([image.to(torch.float16), ch[None]], 1)


def cache_dir_sp(cfg, mode):
    d, S = cfg["data"], scfg(cfg)
    key = json.dumps({k: d.get(k) for k in ("root", "label_file", "spacing_mm", "hu_min", "hu_max")}, sort_keys=True)
    key += json.dumps({"station_file": S["file"], "v": 1})
    if mode == "train":
        key += json.dumps({"roi": cfg["train"]["roi"], "ms": cfg["train"].get("max_samples_per_class", 200000)})
    h = hashlib.md5(key.encode()).hexdigest()[:10]
    return os.path.join(P.abspath(cfg.get("cache_root", "experiments/cache")), "sp_%s_%s" % (mode, h))


# ---------------------------------------------------------------------------- model
def n_in(cfg):
    return 1 + (N_GROUPS if scfg(cfg)["channels"] else 0)


def n_out(cfg):
    return 2 + (N_GROUPS if scfg(cfg)["aux_head"] else 0)


def build_model_sp(cfg):
    """Same Swin UNETR as pipeline.build_model, with 1+G input and 2(+G) output channels."""
    from monai.networks.nets import SwinUNETR
    import inspect
    m = cfg["model"]
    kw = dict(in_channels=n_in(cfg), out_channels=n_out(cfg), feature_size=m["feature_size"],
              use_checkpoint=m.get("use_checkpoint", True), use_v2=m.get("use_v2", False),
              drop_rate=0.0, attn_drop_rate=0.0, dropout_path_rate=m.get("dropout_path_rate", 0.0))
    if "img_size" in inspect.signature(SwinUNETR.__init__).parameters:
        kw["img_size"] = cfg["train"]["roi"]
    return SwinUNETR(**kw)


def load_pretrained_sp(model, path, min_encoder_fraction=0.9, verbose=True):
    """Like pretrained.load_pretrained, but tensors that differ only in the channel count are adapted:
    input-channel dim (dim 1) larger in the model -> pretrained weights in the first channels, zeros in the
    new ones (patch embedding, encoder1 convs); output dim (dim 0) larger -> pretrained rows first, the new
    rows keep their fresh init (output layer when initialising exp 3 from a CT-only checkpoint)."""
    src = _unwrap(torch.load(path, map_location="cpu", weights_only=False))
    cur = model.state_dict()
    matched, adapted, mismatch = {}, [], []
    for k, v in src.items():
        if not torch.is_tensor(v):
            continue
        for c in _candidates(k):
            if c not in cur:
                continue
            t = cur[c]
            if t.shape == v.shape:
                matched[c] = v
            elif t.dim() == v.dim() and t.dim() >= 2 and t.shape[2:] == v.shape[2:]:
                new = t.clone()
                if t.shape[0] == v.shape[0] and t.shape[1] > v.shape[1]:
                    new.zero_()
                    new[:, :v.shape[1]] = v
                    matched[c] = new; adapted.append(c)
                elif t.shape[1] == v.shape[1] and t.shape[0] > v.shape[0]:
                    new[:v.shape[0]] = v
                    matched[c] = new; adapted.append(c)
                else:
                    mismatch.append(c)
            elif t.dim() == 1 and v.dim() == 1 and t.shape[0] > v.shape[0]:   # output bias
                new = t.clone(); new[:v.shape[0]] = v
                matched[c] = new; adapted.append(c)
            else:
                mismatch.append(c)
            break
    enc = [k for k in cur if k.startswith("swinViT.")]
    n_enc = sum(k in matched for k in enc)
    frac = n_enc / max(len(enc), 1)
    cur.update(matched)
    model.load_state_dict(cur)
    report = {"file": str(path), "loaded_tensors": len(matched), "model_tensors": len(cur),
              "encoder_loaded": n_enc, "encoder_total": len(enc), "encoder_fraction": round(frac, 3),
              "adapted_channels": adapted, "shape_mismatch": mismatch[:10]}
    if verbose:
        print("[pretrained] %s: %d/%d tensors, encoder %d/%d, adapted (new channels): %s" % (
            path, len(matched), len(cur), n_enc, len(enc), adapted))
    if frac < min_encoder_fraction:
        raise RuntimeError("Only %.0f%% of the Swin encoder was loaded from %s: %s" % (100 * frac, path, report))
    return report


# ---------------------------------------------------------------------------- loss
class StationAuxLoss(torch.nn.Module):
    """seg loss on logits[:, :2] (the usual MaskedDiceCELoss) + aux_weight * CE of the station group on
    target-node voxels (label == 1 and group > 0) from logits[:, 2:]."""

    def __init__(self, seg_loss, aux_weight=0.3):
        super().__init__()
        self.seg, self.w = seg_loss, aux_weight

    def forward(self, logits, label, station_target=None):
        loss, parts = self.seg(logits[:, :2], label)
        aux = logits.new_zeros(())
        if logits.shape[1] > 2 and station_target is not None:
            g = station_target[:, 0].long()
            m = (label[:, 0] == 1) & (g > 0)
            if m.any():
                lg = logits[:, 2:].float().permute(0, 2, 3, 4, 1)[m]       # (n, G)
                aux = F.cross_entropy(lg, g[m] - 1)
            loss = loss + self.w * aux
        parts["aux_ce"] = float(aux.detach())
        return loss, parts


# ---------------------------------------------------------------------------- inference
@torch.no_grad()
def predict_volume_sp(model, image, cfg, device, return_groups=False):
    """image: (1, C, x, y, z) on CPU (any float dtype) -> LN probability (x, y, z) float32 numpy.
    With return_groups and an aux head, also the predicted group (argmax) on the same grid."""
    v = cfg["val"]
    aux = n_out(cfg) > 2 and return_groups

    def predictor(x):
        with P.autocast(cfg, device):
            out = model(x.float()).float()
        d = out[:, 1:2] - out[:, 0:1]
        return torch.cat([d, out[:, 2:]], 1) if aux else d

    out = sliding_window_inference(
        image, roi_size=cfg["train"]["roi"], sw_batch_size=v.get("sw_batch_size", 4), predictor=predictor,
        overlap=v.get("overlap", 0.5), mode="gaussian", sw_device=device, device=torch.device("cpu"))
    prob = torch.sigmoid(out[0, 0]).numpy()
    if aux:
        return prob, (out[0, 1:].argmax(0) + 1).to(torch.uint8).numpy()
    return prob


def load_run_sp(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = build_model_sp(cfg)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg


def predict_case_sp(model, cfg, case, device, threshold=None):
    """Station-aware version of infer.predict_case (same outputs, plus the node -> group table)."""
    from . import infer as I
    from .metrics import evaluate_case, evaluate_detection
    thr = cfg["val"].get("threshold", 0.5) if threshold is None else threshold
    d = case_dict_sp(cfg, case)
    b = eval_transforms_sp(cfg, with_label=False)({"image": d["image"], "thorax": d["thorax"], "station": d["station"]})
    x = add_station_channels(cfg, b["image"][None], b["station"][None])
    prob = predict_volume_sp(model, x, cfg, device)
    ref = sitk.ReadImage(d["image"])
    prob = F.interpolate(torch.from_numpy(prob)[None, None], size=ref.GetSize(), mode="trilinear",
                         align_corners=False)[0, 0].numpy().transpose(2, 1, 0)
    thorax = sitk.GetArrayFromImage(sitk.ReadImage(d["thorax"]))
    pred = P.postprocess(prob, thorax, thr)
    label = sitk.GetArrayFromImage(sitk.ReadImage(d["label"]))
    sp_zyx = ref.GetSpacing()[::-1]
    m = evaluate_case(pred, label, sp_zyx, cfg["val"].get("min_volume_mm3", 0.0))
    inst = sitk.GetArrayFromImage(sitk.ReadImage(d["inst"]))
    det = evaluate_detection(prob, inst, I.node_info(cfg, case), sp_zyx, thorax,
                             cfg["val"].get("froc_threshold", 0.1), cfg["val"].get("min_volume_mm3", 0.0))
    groups = sitk.GetArrayFromImage(sitk.ReadImage(d["station"]))
    m.update({"n_targets": len(det[1]),
              "hit_at_thr": sum(r["status"] == "tp" and r["score"] >= thr for r in det[0]),
              "fp_at_thr": sum(r["status"] == "fp" and r["score"] >= thr for r in det[0])})
    return {"case": case, "prob": prob, "pred": pred, "label": label, "inst": inst, "ref": ref,
            "ct": sitk.GetArrayFromImage(ref), "metrics": dict(case=case, **m), "det": det,
            "node_group": node_groups(inst, groups)}


def recall_by_group(results, threshold):
    """Per station group: target nodes found at `threshold` / all target nodes (from predict_case_sp results)."""
    rows = []
    for c, r in results.items():
        hit = {x["gt"] for x in r["det"][0] if x["status"] == "tp" and x["score"] >= threshold}
        for nid in r["det"][1]:
            g = r["node_group"].get(int(nid), 0)
            rows.append({"case_id": c, "node_id": int(nid), "group": GROUP_NAMES[g - 1] if g else "none",
                         "found": int(nid) in hit})
    return rows
