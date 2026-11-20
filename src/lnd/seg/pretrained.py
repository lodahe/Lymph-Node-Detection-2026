"""Load pretrained Swin UNETR weights, whatever their key naming.

Handles:
  * MONAI SSL `model_swinvit.pt` (Tang et al. 2022): keys "module.layers1...", MLP "fc1/fc2"
  * VoCo / VoComni (Wu et al. 2024/2025): keys already match MONAI SwinUNETR (use_v2=True)
  * our own checkpoints (dict with "model")
Only tensors whose name AND shape match are loaded; everything else keeps its
fresh initialization. The report says how much of the encoder was loaded, and the
call fails if that is below `min_encoder_fraction`, so a wrong file or a wrong
use_v2 setting can't silently fall back to training from scratch.
"""
import torch


def _unwrap(ck):
    if isinstance(ck, dict):
        for k in ("state_dict", "model", "net"):
            if k in ck and isinstance(ck[k], dict):
                return ck[k]
    return ck


def _candidates(k):
    for p in ("module.", "model."):
        if k.startswith(p):
            k = k[len(p):]
    k2 = k.replace("mlp.fc1", "mlp.linear1").replace("mlp.fc2", "mlp.linear2")
    seen = []
    for c in (k, k2, "swinViT." + k, "swinViT." + k2):
        if c not in seen:
            seen.append(c)
            yield c


def load_pretrained(model, path, min_encoder_fraction=0.9, verbose=True):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    src = _unwrap(ck)
    cur = model.state_dict()
    matched, shape_mismatch = {}, []
    for k, v in src.items():
        if not torch.is_tensor(v):
            continue
        for c in _candidates(k):
            if c in cur:
                if cur[c].shape == v.shape:
                    matched[c] = v
                else:
                    shape_mismatch.append(c)
                break

    enc = [k for k in cur if k.startswith("swinViT.")]
    n_enc = sum(k in matched for k in enc)
    frac = n_enc / max(len(enc), 1)
    cur.update(matched)
    model.load_state_dict(cur)
    report = {
        "file": str(path), "loaded_tensors": len(matched), "model_tensors": len(cur),
        "encoder_loaded": n_enc, "encoder_total": len(enc), "encoder_fraction": round(frac, 3),
        "conv_blocks_loaded": sum(k.startswith("encoder") for k in matched),
        "shape_mismatch": shape_mismatch[:10],
    }
    if verbose:
        print("[pretrained] %(file)s: %(loaded_tensors)d/%(model_tensors)d tensors, "
              "encoder %(encoder_loaded)d/%(encoder_total)d, conv blocks %(conv_blocks_loaded)d" % report)
    if frac < min_encoder_fraction:
        raise RuntimeError("Only %.0f%% of the Swin encoder was loaded from %s. Wrong file, or use_v2 / "
                           "feature_size don't match the checkpoint. Report: %s" % (100 * frac, path, report))
    return report
