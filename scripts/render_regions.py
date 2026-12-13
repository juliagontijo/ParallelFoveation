#!/usr/bin/env python3
"""Render a v3 output (regions.bin) on top of its input frame.

usage:
  python scripts/render_regions.py frame.ppm regions.bin out.png [--max-width 3000]

out.png has two panels side by side:
  left : the frame with region borders drawn in red
  right: every region filled with its average color, borders in black
"""
import argparse
import struct

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None   # our own frames can be very large


def read_bin(path):
    with open(path, "rb") as f:
        w, h, n, num_regions = struct.unpack("<4i", f.read(16))
        leaves = np.frombuffer(f.read(16 * n), dtype="<i4").reshape(n, 4)   # x, y, s, label
    return w, h, num_regions, leaves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frame")
    ap.add_argument("bin")
    ap.add_argument("out")
    ap.add_argument("--max-width", type=int, default=3000)
    a = ap.parse_args()

    w, h, num_regions, leaves = read_bin(a.bin)
    frame = np.asarray(Image.open(a.frame).convert("RGB"))

    # 1. label map at block resolution (g = smallest leaf side, so every leaf is whole blocks)
    g = int(leaves[:, 2].min())
    gw, gh = w // g, h // g
    labels = np.zeros((gh, gw), dtype=np.int64)
    for x, y, s, lab in leaves:
        labels[y // g:(y + s) // g, x // g:(x + s) // g] = lab

    # 2. average color of every region (average of its blocks' average colors)
    block_mean = frame[:gh * g, :gw * g].reshape(gh, g, gw, g, 3).mean(axis=(1, 3))
    _, idx = np.unique(labels, return_inverse=True)
    idx = idx.reshape(gh, gw)
    counts = np.bincount(idx.ravel())
    region_color = np.stack([np.bincount(idx.ravel(), weights=block_mean[..., ch].ravel()) / counts
                             for ch in range(3)], axis=1)
    filled = region_color[idx].astype(np.uint8)

    # 3. border blocks: a block whose right or lower neighbor is in another region
    border = np.zeros((gh, gw), dtype=bool)
    border[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    border[:-1, :] |= labels[:-1, :] != labels[1:, :]

    # 4. scale everything to full size (or less, if the frame is very wide)
    scale = max(1, -(-w // a.max_width))          # integer step, at least 1
    def up(arr):
        big = np.kron(arr, np.ones((g, g) + (1,) * (arr.ndim - 2), dtype=arr.dtype)) if arr.ndim == 3 \
            else np.kron(arr, np.ones((g, g), dtype=arr.dtype))
        return big[::scale, ::scale]
    left = frame[:gh * g:scale, :gw * g:scale].copy()
    right = up(filled)
    b = up(border.astype(np.uint8)).astype(bool)
    left[b] = (255, 0, 0)
    right[b] = (0, 0, 0)

    ph, pw = left.shape[:2]
    out = np.full((ph, 2 * pw + 16, 3), 255, dtype=np.uint8)
    out[:, :pw] = left
    out[:, pw + 16:] = right
    Image.fromarray(out).save(a.out)
    print(f"{len(leaves)} leaves, {num_regions} regions -> wrote {a.out}")


if __name__ == "__main__":
    main()
