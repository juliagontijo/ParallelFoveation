#!/usr/bin/env python3
"""Render a v1 output (.bin) on top of its input frame.

usage:
  python render_quadtree.py frame.ppm frame.bin out.png [gx gy]

out.png has two panels side by side:
  left : the frame with every leaf outlined (color = leaf size) and the gaze point
  right: what the model "sees" -- each leaf filled with its r x r token averages
It also prints how many leaves there are of each size.
"""
import struct
import sys
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

SIZE_COLORS = {8: (255, 70, 70), 16: (255, 170, 0), 32: (80, 200, 120), 64: (80, 140, 255)}


def read_bin(path):
    with open(path, "rb") as f:
        w, h, c, n, r = struct.unpack("<5i", f.read(20))
        leaves, tokens = [], []
        for _ in range(n):
            x, y, s = struct.unpack("<3i", f.read(12))
            tok = np.frombuffer(f.read(r * r * c), dtype=np.uint8).reshape(r, r, c)
            leaves.append((x, y, s))
            tokens.append(tok)
    return w, h, c, r, leaves, tokens


def main():
    if len(sys.argv) not in (4, 6):
        sys.exit(__doc__)
    frame_path, bin_path, out_path = sys.argv[1:4]
    gaze = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) == 6 else None
    if gaze and gaze[0] < 0:
        gaze = None

    w, h, c, r, leaves, tokens = read_bin(bin_path)
    frame = Image.open(frame_path).convert("RGB")

    # left panel: outlines
    left = frame.copy()
    draw = ImageDraw.Draw(left)
    for x, y, s in leaves:
        draw.rectangle([x, y, x + s - 1, y + s - 1], outline=SIZE_COLORS.get(s, (255, 255, 255)), width=1)

    # right panel: token mosaic
    mosaic = np.zeros((h, w, 3), dtype=np.uint8)
    for (x, y, s), tok in zip(leaves, tokens):
        q = s // r
        cell = tok if c == 3 else np.repeat(tok, 3, axis=2)
        mosaic[y:y + s, x:x + s] = np.kron(cell, np.ones((q, q, 1), dtype=np.uint8))
    right = Image.fromarray(mosaic)
    rdraw = ImageDraw.Draw(right)
    for x, y, s in leaves:
        rdraw.rectangle([x, y, x + s - 1, y + s - 1], outline=(0, 0, 0), width=1)

    for img in (left, right):
        if gaze:
            d = ImageDraw.Draw(img)
            gx, gy = gaze
            d.ellipse([gx - 14, gy - 14, gx + 14, gy + 14], outline=(255, 0, 0), width=4)
            d.ellipse([gx - 4, gy - 4, gx + 4, gy + 4], fill=(255, 0, 0))

    out = Image.new("RGB", (2 * w + 16, h), (255, 255, 255))
    out.paste(left, (0, 0))
    out.paste(right, (w + 16, 0))
    out.save(out_path)

    counts = Counter(s for _, _, s in leaves)
    print(f"{len(leaves)} leaves  (uniform {min(counts)}px grid would be {(w // min(counts)) * (h // min(counts))})")
    for s in sorted(counts):
        print(f"  {s:3d}px: {counts[s]}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
