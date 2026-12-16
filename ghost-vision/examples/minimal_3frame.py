"""Minimal standalone 3-frame ghost-vision example (no package install required).

Takes an ordered folder of frames (f_*.png) and writes 3-frame temporal ghost
images using the validated 55% / 30% / 15% + oldest-layer blur & cool-tint recipe.
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

# Ordered NEWEST -> OLDEST (matches j = i - k below)
WEIGHTS = (0.55, 0.30, 0.15)
BLUR_RADII = (0.0, 0.0, 1.2)


def run(src_dir: str, dst_dir: str, enable_tint: bool = False) -> None:
    os.makedirs(dst_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(src_dir, "*.png")))
    if not files:
        raise SystemExit(f"No PNG frames found in {src_dir}")

    imgs = [Image.open(f).convert("RGB") for f in files]
    for i in range(len(imgs)):
        h, w = imgs[i].height, imgs[i].width
        acc = np.zeros((h, w, 3), dtype=np.float32)
        ws = 0.0
        for k, (weight, blur) in enumerate(zip(WEIGHTS, BLUR_RADII)):
            j = i - k
            if j < 0:
                continue
            im = imgs[j].filter(ImageFilter.GaussianBlur(blur)) if blur > 0 else imgs[j]
            arr = np.asarray(im, dtype=np.float32).copy()
            if enable_tint and k == len(WEIGHTS) - 1:
                arr[..., 0] *= 0.92
                arr[..., 2] = np.clip(arr[..., 2] * 1.12 + 6.0, 0.0, 255.0)
            acc += arr * weight
            ws += weight
        out = np.clip(acc / ws, 0, 255).astype(np.uint8)
        Image.fromarray(out).save(os.path.join(dst_dir, f"ghost_{i:04d}.png"))

    print(f"Done: {len(files)} ghost frames written to {dst_dir}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python minimal_3frame.py <frames_dir> <out_dir> [--tint]")
    run(sys.argv[1], sys.argv[2], enable_tint="--tint" in sys.argv[3:])
