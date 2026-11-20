"""Put the two pretrained Swin UNETR checkpoints into models/pretrained/.

    python tools/get_pretrained.py                      # both
    python tools/get_pretrained.py --skip-voco          # only the MONAI SSL encoder

1. model_swinvit.pt  (MONAI self-supervised Swin encoder, Tang et al. 2022)
   copied from the old LND-code folder (it was used there in Nov 2024).
2. VoComni_B.pt      (VoCo base model, Wu et al. 2024/2025; Hugging Face repo Luffy503/VoCo, Apache-2.0)
   downloaded with huggingface_hub (only this one file, not the whole repo).
"""
import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "models", "pretrained")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy", default=r"E:\Users\yzh5474\LND-code", help="old LND-code folder")
    ap.add_argument("--skip-ssl", action="store_true")
    ap.add_argument("--skip-voco", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    ok = True

    if not a.skip_ssl:
        dst = os.path.join(OUT, "model_swinvit.pt")
        src = os.path.join(a.legacy, "model_swinvit.pt")
        if os.path.exists(dst):
            print("model_swinvit.pt already there")
        elif os.path.exists(src):
            shutil.copy2(src, dst)
            print("copied", src, "->", dst, "(%.0f MB)" % (os.path.getsize(dst) / 2 ** 20))
        else:
            ok = False
            print("NOT FOUND:", src)
            print("  It is the MONAI SSL checkpoint; the original download link is in the MONAI research-contributions"
                  " SwinUNETR/BTCV README (model_swinvit.pt). Put it in", OUT)

    if not a.skip_voco:
        dst = os.path.join(OUT, "VoComni_B.pt")
        if os.path.exists(dst):
            print("VoComni_B.pt already there")
        else:
            from huggingface_hub import hf_hub_download, list_repo_files
            files = [f for f in list_repo_files("Luffy503/VoCo") if os.path.basename(f) == "VoComni_B.pt"]
            if not files:
                ok = False
                print("VoComni_B.pt not found in Luffy503/VoCo. Files there:")
                print("\n".join("  " + f for f in list_repo_files("Luffy503/VoCo")))
            else:
                print("downloading Luffy503/VoCo/%s ..." % files[0])
                p = hf_hub_download("Luffy503/VoCo", files[0], local_dir=os.path.join(OUT, "_hf"))
                shutil.move(p, dst)
                shutil.rmtree(os.path.join(OUT, "_hf"), ignore_errors=True)
                print("saved", dst, "(%.0f MB)" % (os.path.getsize(dst) / 2 ** 20))

    print("done" if ok else "some files are missing (see above)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
