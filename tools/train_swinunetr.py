"""Train Swin UNETR for CT-only lymph-node segmentation on one CV fold (GPU).

Usage (from LNDetection_2026, conda env yhenv):
    python tools/train_swinunetr.py --fold 0 --init ssl
    python tools/train_swinunetr.py --fold 0 --init voco
    python tools/train_swinunetr.py --fold 0 --init scratch
    python tools/train_swinunetr.py --fold 0 --init ssl --resume      # continue an interrupted run

--init  scratch : random initialization
        ssl     : MONAI self-supervised Swin encoder, models/pretrained/model_swinvit.pt (use_v2=False)
        voco    : VoCo / VoComni base model, models/pretrained/VoComni_B.pt (use_v2=True)
        <path>  : any other checkpoint (set --use-v2 if it is a Swin-V2 model)

Output: experiments/swinunetr/<tag>_ctonly_<init>/fold<k>/ (checkpoints/iter_*.pt at every validation)
    config.yaml, train_log.csv, val_log.csv, val_cases_best.csv, best.pt, last.pt
Training is GPU-only; --allow-cpu exists only for a smoke test.
"""
import argparse
import copy
import csv
import math
import os
import random
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from monai.data import DataLoader, PersistentDataset, list_data_collate  # noqa: E402

from lnd.seg import pipeline as P  # noqa: E402
from lnd.seg.losses import MaskedDiceCELoss  # noqa: E402
from lnd.nodes import load_node_info  # noqa: E402
from lnd.seg.metrics import case_row, dice_ignore, evaluate_detection, remove_small, summarize_detection  # noqa: E402
from lnd.seg.pretrained import load_pretrained  # noqa: E402

INITS = {
    "scratch": (None, False),
    "ssl": ("models/pretrained/model_swinvit.pt", False),
    "voco": ("models/pretrained/VoComni_B.pt", True),
}


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="experiments/configs/swinunetr_ctonly.yaml")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--init", default="ssl", help="scratch | ssl | voco | <checkpoint path>")
    ap.add_argument("--use-v2", action="store_true", help="only with --init <path>")
    ap.add_argument("--name", default=None, help="run name (default: <tag>_ctonly_<init>)")
    ap.add_argument("--tag", default="n41", help="dataset tag in the run name (41-case split)")
    ap.add_argument("--max-iters", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true", help="smoke test only")
    ap.add_argument("--val-cases", type=int, default=None, help="limit validation cases (smoke test)")
    return ap.parse_args()


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def lr_lambda(warmup, total):
    def f(it):
        if it < warmup:
            return (it + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (it - warmup) / max(1, total - warmup))))
    return f


def infinite(loader):
    while True:
        for b in loader:
            yield b


def validate(model, loader, cfg, device, spacing, node_info):
    """Same as run_validation() in notebooks/05_train_swinunetr.ipynb."""
    model.eval()
    V = cfg["val"]
    thr, mv = V.get("threshold", 0.5), V.get("min_volume_mm3", 0.0)
    rows, dets = [], []
    for b in loader:
        case = b["case"][0]
        prob = P.predict_volume(model, b["image"], cfg, device)
        thorax = b["thorax"][0, 0].numpy()
        pred = P.postprocess(prob, thorax, thr)
        r = {"case": case, "dice": dice_ignore(remove_small(pred, spacing, mv), b["label"][0, 0].numpy().astype(np.uint8))}
        det = evaluate_detection(prob, b["inst"][0, 0].numpy().astype(np.int32), node_info.get(case, {}), spacing,
                                 thorax, thr_hi=thr, thr_lo=V.get("froc_threshold", 0.1), min_volume_mm3=mv,
                                 dilate_mm=V.get("relax_dilate_mm", 2.0), cover_frac=V.get("relax_cover", 0.5),
                                 cover_purity=V.get("relax_purity", 0.2))
        dets.append(det)
        r.update(case_row(det, thr))
        rows.append(r)
    model.train()
    return rows, summarize_detection(dets, [r["dice"] for r in rows], thr)


def append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    a = parse()
    os.chdir(P.ROOT)
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    if a.max_iters:
        cfg["train"]["max_iters"] = a.max_iters
    if a.init in INITS:
        path, v2 = INITS[a.init]
    else:
        path, v2 = a.init, a.use_v2
    cfg["model"]["use_v2"] = v2
    cfg["pretrained"] = {"init": a.init, "path": path}
    name = a.name or "%sctonly_%s" % (a.tag + "_" if a.tag else "",
                                       a.init if a.init in INITS else os.path.splitext(os.path.basename(a.init))[0])
    run = os.path.join("experiments", "swinunetr", name, "fold%d" % a.fold)
    os.makedirs(run, exist_ok=True)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("GPU:", torch.cuda.get_device_name(0))
    elif a.allow_cpu:
        device = torch.device("cpu")
        print("WARNING: running on CPU (smoke test only)")
    else:
        sys.exit("No CUDA GPU visible to PyTorch. Install a CUDA build of torch in yhenv "
                 "(check: python -c \"import torch; print(torch.cuda.is_available())\").")

    tr, va = cfg["train"], cfg["val"]
    set_seed(tr.get("seed", 0) + a.fold)
    train_files, val_files = P.load_fold(cfg, a.fold)
    if a.val_cases:
        val_files = val_files[:a.val_cases]
    print("fold %d: %d train / %d val cases" % (a.fold, len(train_files), len(val_files)))

    train_ds = PersistentDataset(train_files, P.train_transforms(cfg), cache_dir=P.cache_dir(cfg, "train"))
    val_ds = PersistentDataset(val_files, P.eval_transforms(cfg), cache_dir=P.cache_dir(cfg, "val"))
    nw = tr.get("num_workers", 4)
    train_loader = DataLoader(train_ds, batch_size=tr["cases_per_batch"], shuffle=True, num_workers=nw,
                              collate_fn=list_data_collate, persistent_workers=nw > 0, pin_memory=device.type == "cuda",
                              drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=min(2, nw))

    model = P.build_model(cfg).to(device)  # on the GPU before the optimizer state is created / loaded
    loss_fn = MaskedDiceCELoss(ignore_label=P.IGNORE)
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(tr["warmup_iters"], tr["max_iters"]))
    start, best = 0, -1.0

    last_p, best_p = os.path.join(run, "last.pt"), os.path.join(run, "best.pt")
    if a.resume and os.path.exists(last_p):
        ck = torch.load(last_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best = ck["iter"], ck["best"]
        print("resumed at iter %d (best dice %.4f)" % (start, best))
    elif path:
        cfg["pretrained"]["report"] = load_pretrained(model, path)
    with open(os.path.join(run, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    model.train()

    spacing = tuple(cfg["data"]["spacing_mm"])
    node_info = load_node_info(P.abspath(cfg["data"].get("nodes_csv", "data/meta/nodes.csv")))
    select_by = cfg["val"].get("select_by", "relaxed_cpm")
    ck_dir = os.path.join(run, "checkpoints")
    it_loader = infinite(train_loader)
    t0, run_loss = time.time(), []
    for it in range(start, tr["max_iters"]):
        b = next(it_loader)
        x, y = b["image"].to(device, non_blocking=True), b["label"].to(device, non_blocking=True)
        with P.autocast(cfg, device):
            logits = model(x)
        loss, parts = loss_fn(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tr.get("grad_clip", 12.0))
        opt.step()
        sched.step()
        run_loss.append([float(loss.detach()), parts["ce"], parts["dice_loss"]])

        if (it + 1) % tr.get("log_every", 50) == 0:
            m = np.mean(run_loss, axis=0)
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0
            row = {"iter": it + 1, "loss": round(m[0], 5), "ce": round(m[1], 5), "dice_loss": round(m[2], 5),
                   "lr": opt.param_groups[0]["lr"], "sec_per_iter": round((time.time() - t0) / len(run_loss), 3),
                   "gpu_mem_gb": round(mem, 2)}
            append_csv(os.path.join(run, "train_log.csv"), row)
            print("it %(iter)d loss %(loss).4f (ce %(ce).4f dice %(dice_loss).4f) lr %(lr).2e "
                  "%(sec_per_iter).2fs/it mem %(gpu_mem_gb).1fG" % row, flush=True)
            t0, run_loss = time.time(), []

        last = it + 1 == tr["max_iters"]
        if (it + 1) % tr["val_every"] == 0 or last:
            rows, s = validate(model, val_loader, cfg, device, spacing, node_info)
            s_row = {"iter": it + 1, **{k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()}}
            append_csv(os.path.join(run, "val_log.csv"), s_row)
            print("VAL it %d: dice %.3f | relaxed sens@1/2/4/8 %.2f/%.2f/%.2f/%.2f CPM %.3f | strict CPM %.3f" %
                  (it + 1, s["dice_mean"], s["relaxed_sens@1"], s["relaxed_sens@2"], s["relaxed_sens@4"],
                   s["relaxed_sens@8"], s["relaxed_cpm"], s["strict_cpm"]), flush=True)
            if tr.get("save_val_ckpts", True):
                os.makedirs(ck_dir, exist_ok=True)
                torch.save({"model": model.state_dict(), "iter": it + 1, "cfg": copy.deepcopy(cfg), "val": s},
                           os.path.join(ck_dir, "iter_%06d.pt" % (it + 1)))
            state = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "iter": it + 1, "best": best, "cfg": copy.deepcopy(cfg)}
            if s[select_by] > best:
                best = state["best"] = s[select_by]
                torch.save({"model": state["model"], "iter": it + 1, "best": best, "cfg": state["cfg"]}, best_p)
                with open(os.path.join(run, "val_cases_best.csv"), "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
                print("  new best -> %s" % best_p)
            torch.save(state, last_p)
            t0 = time.time()
    print("done. best val %s %.4f" % (select_by, best))


if __name__ == "__main__":
    main()
