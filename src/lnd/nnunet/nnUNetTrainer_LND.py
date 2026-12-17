"""
LNDetection_2026 custom nnU-Net v2 trainers.

Install (done by notebook 11): copy this file into
    <env>/Lib/site-packages/nnunetv2/training/nnUNetTrainer/variants/lnd/
nnU-Net finds trainers by class name inside that package, for training AND for inference.

Trainers
--------
nnUNetTrainer_VoCo_<N>ep     init from VoCo nnU-Net weights (path in env var LND_PRETRAINED), N epochs
nnUNetTrainer_Scratch_<N>ep  same, random init (control)
nnUNetTrainer_NIHft_<N>ep    fine-tuning from our own NIH-pretrained nnU-Net checkpoint (path in LND_PRETRAINED,
                             e.g. Dataset511 .../fold_5/checkpoint_final.pth). Same code as VoCo; the separate name
                             gives the run its own results folder (notebook 18).
N in {50, 75, 100, 125, 150, 200, 250}

Both: snapshot of the network weights every LND_SNAPSHOT_EVERY epochs (default 10) as
fold_k/snapshots/checkpoint_ep0010.pth, ... (weights only, usable with nnUNetv2_predict -chk).
checkpoint_latest.pth (for --c) is written every 10 epochs instead of every 50.

Pretrained loading: every tensor whose name AND shape match is copied; the rest keeps its random init.
Extra input channels (2026-12-04, datasets 502-504 = CT + prior masks): a conv weight that differs from the
pretrained one only in the input-channel dimension (dim 1) gets the pretrained weights for the first channels
(the CT) and ZEROS for the extra channels, so at the start the network equals the CT-only VoCo network.
A report is written to fold_k/pretrained_load_report.json. The run stops if any tensor outside the
segmentation heads (decoder.seg_layers.*) could not be loaded, unless env LND_PRETRAINED_ALLOW_PARTIAL=1.
"""
import json
import os
from os.path import join

import torch
from torch._dynamo import OptimizedModule

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


def _unwrap(net):
    if hasattr(net, "module"):          # DDP
        net = net.module
    if isinstance(net, OptimizedModule):
        net = net._orig_mod
    return net


def _read_state_dict(path):
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # nnU-Net checkpoints also hold the training log (numpy scalars), which weights_only refuses.
        # Only our own local checkpoints are loaded here.
        ck = torch.load(path, map_location="cpu", weights_only=False)
    for k in ("network_weights", "state_dict", "net", "model"):
        if isinstance(ck, dict) and k in ck and isinstance(ck[k], dict):
            ck = ck[k]
            break
    sd = {}
    for k, v in ck.items():
        for pre in ("module.", "_orig_mod."):
            if k.startswith(pre):
                k = k[len(pre):]
        sd[k] = v
    return sd


def load_matching_weights(network, path):
    """Copy every tensor with matching name and shape. Returns a report dict."""
    mod = _unwrap(network)
    own = mod.state_dict()
    src = _read_state_dict(path)

    loaded, shape_mismatch, missing, expanded = [], [], [], []
    new = {}
    for k, v in own.items():
        if k not in src:
            missing.append(k)
            new[k] = v
        elif tuple(src[k].shape) == tuple(v.shape):
            loaded.append(k)
            new[k] = src[k].to(v.dtype)
        elif (src[k].dim() == v.dim() and v.dim() >= 3 and src[k].shape[0] == v.shape[0]
              and tuple(src[k].shape[2:]) == tuple(v.shape[2:]) and src[k].shape[1] < v.shape[1]):
            w = torch.zeros_like(v)                           # extra input channels start at zero
            w[:, :src[k].shape[1]] = src[k].to(v.dtype)
            new[k] = w
            loaded.append(k)
            expanded.append([k, list(src[k].shape), list(v.shape)])
        else:
            shape_mismatch.append([k, list(src[k].shape), list(v.shape)])
            new[k] = v
    mod.load_state_dict(new, strict=True)

    n = lambda ks: int(sum(own[k].numel() for k in ks))
    is_head = lambda k: ".seg_layers." in k
    non_head = [k for k in own if not is_head(k)]
    enc = [k for k in own if k.startswith("encoder.")]
    return {
        "file": str(path),
        "tensors_model": len(own),
        "tensors_loaded": len(loaded),
        "encoder_loaded": sum(k in loaded for k in enc),
        "encoder_total": len(enc),
        "params_model": n(own),
        "params_loaded": n(loaded),
        "nonhead_param_fraction_loaded": n([k for k in non_head if k in loaded]) / max(n(non_head), 1),
        "expanded_input_channels": expanded,
        "shape_mismatch": shape_mismatch,
        "missing_in_pretrained": missing,
        "unused_in_pretrained": [k for k in src if k not in own],
    }


class _LNDTrainerBase(nnUNetTrainer):
    NUM_EPOCHS = 150
    USE_PRETRAINED = False

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = self.NUM_EPOCHS
        self.save_every = 10
        self.snapshot_every = int(os.environ.get("LND_SNAPSHOT_EVERY", "10"))
        self.pretrained_path = os.environ.get("LND_PRETRAINED") if self.USE_PRETRAINED else None
        if self.USE_PRETRAINED and not self.pretrained_path:
            raise RuntimeError("This trainer needs env var LND_PRETRAINED = path to the pretrained weights "
                               "(VoComni_nnunet.pt, or an nnU-Net checkpoint for NIHft)")

    def initialize(self):
        super().initialize()
        if self.pretrained_path:
            rep = load_matching_weights(self.network, self.pretrained_path)
            self.print_to_log_file(
                f"Pretrained {rep['file']}: encoder {rep['encoder_loaded']}/{rep['encoder_total']} tensors, "
                f"{rep['tensors_loaded']}/{rep['tensors_model']} tensors overall, "
                f"{100 * rep['nonhead_param_fraction_loaded']:.2f}% of non-head params. "
                f"Not loaded (shape): {[m[0] for m in rep['shape_mismatch']]}. "
                f"Input channels expanded (extra channels zero-init): {[m[0] for m in rep['expanded_input_channels']]}")
            not_loaded_body = [m[0] for m in rep["shape_mismatch"] if ".seg_layers." not in m[0]] + \
                              [k for k in rep["missing_in_pretrained"] if ".seg_layers." not in k]
            rep["not_loaded_outside_heads"] = not_loaded_body
            os.makedirs(self.output_folder, exist_ok=True)
            with open(join(self.output_folder, "pretrained_load_report.json"), "w") as f:
                json.dump(rep, f, indent=2)
            if not_loaded_body and os.environ.get("LND_PRETRAINED_ALLOW_PARTIAL", "0") != "1":
                raise RuntimeError(f"Pretrained weights do not fit these layers: {not_loaded_body[:5]} ... see "
                                   "pretrained_load_report.json. Use the VoCo-compatible plans (nnUNetPlans_VoCo).")

    def on_epoch_end(self):
        epoch = self.current_epoch            # 0-based, before super() increments it
        super().on_epoch_end()
        if self.local_rank == 0 and self.snapshot_every > 0 and (epoch + 1) % self.snapshot_every == 0:
            d = join(self.output_folder, "snapshots")
            os.makedirs(d, exist_ok=True)
            torch.save({
                "network_weights": _unwrap(self.network).state_dict(),
                "current_epoch": epoch + 1,
                "init_args": self.my_init_kwargs,
                "trainer_name": self.__class__.__name__,
                "inference_allowed_mirroring_axes": self.inference_allowed_mirroring_axes,
            }, join(d, f"checkpoint_ep{epoch + 1:04d}.pth"))


# concrete classes (nnU-Net selects trainers by class name)
for _n in (50, 75, 100, 125, 150, 200, 250):
    for _tag, _pre in (("VoCo", True), ("Scratch", False), ("NIHft", True)):
        _name = f"nnUNetTrainer_{_tag}_{_n}ep"
        globals()[_name] = type(_name, (_LNDTrainerBase,), {"NUM_EPOCHS": _n, "USE_PRETRAINED": _pre})
del _n, _tag, _pre, _name
