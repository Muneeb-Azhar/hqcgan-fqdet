"""Extract frozen CLIP ViT-L/14 + DINOv2-L features (PROTOCOL Sections 3-4).

Every image follows the identical path: uint8 128x128 (-> 64x64 for the size study) -> bicubic to 224x224 -> backbone
normalisation. Output: feats/<size>/<set>.npy, float16, shape (N, 1792) = [CLIP 768 | DINOv2 1024].

Usage: python extract.py --size 128      (main)    |    python extract.py --size 64   (size study)
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from evaluate import load_folder  # same PIL bicubic loader as the HQCGAN study

from transformers import CLIPVisionModelWithProjection, Dinov2Model

FAMS = ("classical", "bottleneck", "matched", "hqcgan")
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IN_MEAN, IN_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def sets():
    yield "train_real", lambda: np.load(os.path.join(ROOT, "data", "train_real.npy"))
    yield "test_real", lambda: np.load(os.path.join(ROOT, "data", "test_real.npy"))
    for f in FAMS:
        yield f"train_fake_{f}", lambda f=f: np.load(os.path.join(ROOT, "fakes", f"fakes_train_{f}.npy"), mmap_mode="r")
        yield f"test_fake_{f}", lambda f=f: np.load(os.path.join(ROOT, "fakes", f"fakes_test_{f}.npy"), mmap_mode="r")
    yield "ext_real", lambda: load_folder(os.path.join(ROOT, "external_data", "real"), size=128)
    yield "ext_fake", lambda: load_folder(os.path.join(ROOT, "external_data", "fake"), size=128)


def norm(x, m, s):
    return (x - torch.tensor(m, device=x.device).view(1, 3, 1, 1)) / torch.tensor(s, device=x.device).view(1, 3, 1, 1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=128, choices=[64, 128])
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    dev = torch.device("cuda")
    clip = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-large-patch14", dtype=torch.float16).to(dev).eval()
    dino = Dinov2Model.from_pretrained("facebook/dinov2-large", dtype=torch.float16).to(dev).eval()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "feats", str(a.size))
    os.makedirs(out_dir, exist_ok=True)
    for name, loader in sets():
        path = os.path.join(out_dir, f"{name}.npy")
        if os.path.exists(path):
            print("skip", name, flush=True)
            continue
        t0 = time.time()
        imgs = loader()
        assert imgs.shape[1:] == (128, 128, 3), (name, imgs.shape)
        out = np.empty((len(imgs), 1792), np.float16)
        for i in range(0, len(imgs), a.batch):
            x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + a.batch])).to(dev).permute(0, 3, 1, 2).float() / 255.0
            if a.size == 64:
                x = F.interpolate(x, size=64, mode="bicubic", antialias=True, align_corners=False)
            x = F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
            c = clip(pixel_values=norm(x, CLIP_MEAN, CLIP_STD).half()).image_embeds
            d = dino(pixel_values=norm(x, IN_MEAN, IN_STD).half()).pooler_output
            out[i:i + len(x)] = torch.cat([c, d], 1).float().cpu().numpy().astype(np.float16)
        assert np.isfinite(out.astype(np.float32)).all(), name
        np.save(path, out)
        print(f"{name}: {out.shape} in {time.time() - t0:.0f}s ({len(imgs) / (time.time() - t0):.0f} img/s)", flush=True)
    print("done", a.size)


if __name__ == "__main__":
    main()
