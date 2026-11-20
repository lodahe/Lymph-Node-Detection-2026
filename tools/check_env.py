"""Check the training environment (lndtrain): packages, GPU, a real Swin UNETR step, data loading.

    conda activate lndtrain
    cd /d E:\\Users\\yzh5474\\LNDetection_2026
    python tools/check_env.py              # all checks
    python tools/check_env.py --no-gpu-test

Prints PASS / FAIL per item and a summary at the end. Paste the whole output back if anything fails.
"""
import argparse
import importlib
import os
import platform
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
RESULTS = []


def report(name, ok, detail=""):
    RESULTS.append((name, ok))
    print("[%s] %s%s" % ("PASS" if ok else "FAIL", name, (": " + detail) if detail else ""), flush=True)


def check_packages():
    print("\n== packages ==")
    print("python", sys.version.split()[0], "|", platform.platform())
    report("python >= 3.9", sys.version_info >= (3, 9), sys.version.split()[0])
    for mod, pip_name in [("torch", "torch (cu128 wheel)"), ("monai", "monai"), ("einops", "einops"),
                          ("SimpleITK", "SimpleITK"), ("itk", "itk"), ("numpy", "numpy"), ("scipy", "scipy"),
                          ("pandas", "pandas"), ("yaml", "pyyaml"), ("matplotlib", "matplotlib"),
                          ("openpyxl", "openpyxl"), ("ipykernel", "ipykernel"), ("huggingface_hub", "huggingface_hub")]:
        try:
            m = importlib.import_module(mod)
            report("import %s" % mod, True, getattr(m, "__version__", ""))
        except Exception as e:  # noqa: BLE001
            report("import %s" % mod, False, "%s  -> pip install %s" % (e, pip_name))


def check_gpu():
    print("\n== GPU ==")
    import torch
    ok = torch.cuda.is_available()
    report("torch.cuda.is_available()", ok,
           "torch %s, CUDA build %s" % (torch.__version__, torch.version.cuda))
    if not ok:
        print("   -> this torch is a CPU build. Fix: pip uninstall -y torch && "
              "pip install torch --index-url https://download.pytorch.org/whl/cu128 --force-reinstall --no-cache-dir")
        return False
    p = torch.cuda.get_device_properties(0)
    report("GPU", True, "%s, %.1f GB, compute %d.%d" % (p.name, p.total_memory / 2 ** 30, p.major, p.minor))
    report("bf16 supported", torch.cuda.is_bf16_supported())
    return True


def check_training_step(steps=5, batch=4, roi=96, checkpoint=True):
    """One real configuration: Swin UNETR fs48, <batch> x <roi>^3 patches, bf16, optional gradient checkpointing."""
    print("\n== Swin UNETR training step on GPU (fs48, %d x %d^3, bf16, checkpointing %s) =="
          % (batch, roi, "on" if checkpoint else "off"))
    import torch
    from lnd.seg import pipeline as P
    from lnd.seg.losses import MaskedDiceCELoss
    cfg = {"model": {"feature_size": 48, "use_checkpoint": checkpoint, "use_v2": False, "dropout_path_rate": 0.1},
           "train": {"roi": [roi] * 3, "amp": "bf16"}}
    dev = torch.device("cuda")
    try:
        model = P.build_model(cfg).to(dev).train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        loss_fn = MaskedDiceCELoss()
        x = torch.rand(batch, 1, roi, roi, roi, device=dev)
        y = (torch.rand(batch, 1, roi, roi, roi, device=dev) > 0.99).float()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(steps):
            torch.cuda.synchronize(); t = time.time()
            with P.autocast(cfg, dev):
                out = model(x)
            loss, _ = loss_fn(out, y)
            opt.zero_grad(); loss.backward(); opt.step()
            torch.cuda.synchronize(); times.append(time.time() - t)
        mem = torch.cuda.max_memory_allocated() / 2 ** 30
        t_step = float(np.median(times[1:] or times))
        report("forward + backward", True, "loss %.3f, %.2f s/step (median after warm-up), %.3f s per patch, "
               "peak GPU memory %.1f GB" % (float(loss.detach()), t_step, t_step / batch, mem))
        report("fits in GPU memory with margin", mem < 20, "%.1f GB of 24 GB" % mem)
        model.eval()
        with torch.no_grad():
            img = torch.rand(1, 1, 200, 160, 180)
            t = time.time()
            prob = P.predict_volume(model, img, {"train": cfg["train"], "val": {"sw_batch_size": 4, "overlap": 0.5}}, dev)
            report("sliding-window inference", prob.shape == (200, 160, 180), "%.1f s for a 200x160x180 volume" % (time.time() - t))
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        report("training step", False, "see traceback above")


def check_pretrained():
    print("\n== pretrained weights (models/pretrained/) ==")
    from lnd.seg import pipeline as P
    from lnd.seg.pretrained import load_pretrained
    for fname, v2 in [("model_swinvit.pt", False), ("VoComni_B.pt", True)]:
        p = os.path.join(ROOT, "models", "pretrained", fname)
        if not os.path.exists(p):
            report(fname, False, "missing -> run python tools/get_pretrained.py")
            continue
        cfg = {"model": {"feature_size": 48, "use_checkpoint": False, "use_v2": v2}, "train": {"roi": [96, 96, 96]}}
        try:
            r = load_pretrained(P.build_model(cfg), p, verbose=False)
            report(fname, True, "encoder %d/%d tensors loaded" % (r["encoder_loaded"], r["encoder_total"]))
        except Exception as e:  # noqa: BLE001
            report(fname, False, str(e)[:300])


def check_data():
    print("\n== data (one case through the training preprocessing) ==")
    import yaml
    from lnd.seg import pipeline as P
    cfg = yaml.safe_load(open(os.path.join(ROOT, "experiments", "configs", "swinunetr_ctonly.yaml")))
    root = P.abspath(cfg["data"]["root"])
    cases = sorted(c for c in os.listdir(root) if os.path.isdir(os.path.join(root, c))) if os.path.isdir(root) else []
    if not cases:
        report("processed data", False, "%s is empty -> run notebook 03c" % root)
        return
    d = P.cfg_case(cfg, cases[0])
    if not os.path.exists(d["label"]) or not os.path.exists(d["inst"]):
        report("node labels (notebook 07)", False, "missing ln_label_v2 / ln_instances for %s -> run notebook 07" % cases[0])
        return
    t = time.time()
    b = P.eval_transforms(cfg)(d)
    report("load + resample %s" % cases[0], True, "image %s at %s mm in %.0f s"
           % (tuple(b["image"].shape[1:]), cfg["data"]["spacing_mm"], time.time() - t))
    sp = os.path.join(ROOT, cfg["data"]["splits"])
    report("split file", os.path.exists(sp), cfg["data"]["splits"] + ("" if os.path.exists(sp) else " missing -> run notebook 04"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gpu-test", action="store_true")
    ap.add_argument("--speed-only", action="store_true", help="only the GPU training-step test")
    ap.add_argument("--batch", type=int, default=4, help="patches per step")
    ap.add_argument("--roi", type=int, default=96)
    ap.add_argument("--no-checkpoint", action="store_true", help="test with gradient checkpointing off")
    a = ap.parse_args()
    if a.speed_only:
        check_training_step(batch=a.batch, roi=a.roi, checkpoint=not a.no_checkpoint)
        return
    check_packages()
    if all(ok for _, ok in RESULTS):
        if check_gpu() and not a.no_gpu_test:
            check_training_step(batch=a.batch, roi=a.roi, checkpoint=not a.no_checkpoint)
        check_pretrained()
        check_data()
    failed = [n for n, ok in RESULTS if not ok]
    print("\n== summary: %d checks, %d failed ==" % (len(RESULTS), len(failed)))
    for n in failed:
        print("  FAIL", n)
    if not failed:
        print("  environment ready for notebooks 05 / 06")


if __name__ == "__main__":
    main()
