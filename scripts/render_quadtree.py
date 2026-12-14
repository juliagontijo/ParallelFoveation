#!/usr/bin/env python3
"""Render a v1/v2 output (.bin) on top of its input frame.

usage:
  python scripts/render_quadtree.py frame.ppm frame.bin out.png [gx gy] [--max-width 3000]

out.png has two panels side by side:
  left : the frame with every leaf outlined (color = leaf size) and the gaze point
  right: what the model "sees" -- each leaf filled with its r x r token averages
Large frames are scaled down so each panel is at most --max-width pixels wide.
"""
import argparse
import struct
import sys
from collections import Counter

from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None   # our own frames can be large (e.g. 14528 x 8384); not a decompression bomb

SIZE_COLORS = {8: (255, 70, 70), 16: (255, 170, 0), 32: (80, 200, 120), 64: (80, 140, 255), 128: (190, 90, 255)}


def read_bin(path):
    with open(path, "rb") as f:
        w, h, c, n, r = struct.unpack("<5i", f.read(20))
        leaves, tokens = [], []
        for _ in range(n):
            x, y, s = struct.unpack("<3i", f.read(12))
            leaves.append((x, y, s))
            tokens.append(f.read(r * r * c))
    return w, h, c, r, leaves, tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frame")
    ap.add_argument("bin")
    ap.add_argument("out")
    ap.add_argument("gaze", nargs="*", type=int)
    ap.add_argument("--max-width", type=int, default=3000)
    a = ap.parse_args()
    gaze = tuple(a.gaze) if len(a.gaze) == 2 and a.gaze[0] >= 0 else None

    w, h, c, r, leaves, tokens = read_bin(a.bin)
    frame = Image.open(a.frame).convert("RGB")
    if frame.size != (w, h):
        sys.exit(f"mismatch: {a.bin} was made from a {w}x{h} frame, but {a.frame} is "
                 f"{frame.size[0]}x{frame.size[1]}. Rerun v1 on this frame with a real output path.")

    k = min(1.0, a.max_width / w)                    # scale factor for drawing
    W, H = max(1, round(w * k)), max(1, round(h * k))
    S = lambda v: round(v * k)
    rect = lambda x0, y0, x1, y1: [S(x0), S(y0), max(S(x0), S(x1) - 1), max(S(y0), S(y1) - 1)]  # never empty when scaled down

    left = frame.resize((W, H), Image.BILINEAR) if k < 1 else frame
    right = Image.new("RGB", (W, H))
    ld, rd = ImageDraw.Draw(left), ImageDraw.Draw(right)
    lw = 1 if k < 0.5 else 2

    for (x, y, s), tok in zip(leaves, tokens):
        q = s // r
        for j in range(r * r):                       # token cells, channel bytes in order
            px = tok[j * c:(j + 1) * c]
            col = tuple(px) if c == 3 else (px[0],) * 3
            u, v = x + (j % r) * q, y + (j // r) * q
            rd.rectangle(rect(u, v, u + q, v + q), fill=col)
        box = rect(x, y, x + s, y + s)
        ld.rectangle(box, outline=SIZE_COLORS.get(s, (255, 255, 255)), width=lw)
        if S(s) >= 6:
            rd.rectangle(box, outline=(0, 0, 0), width=1)

    if gaze:
        gx, gy, rad = S(gaze[0]), S(gaze[1]), max(8, W // 120)
        for d in (ld, rd):
            d.ellipse([gx - rad, gy - rad, gx + rad, gy + rad], outline=(255, 0, 0), width=max(2, rad // 3))

    out = Image.new("RGB", (2 * W + 16, H), (255, 255, 255))
    out.paste(left, (0, 0))
    out.paste(right, (W + 16, 0))
    out.save(a.out)

    counts = Counter(s for _, _, s in leaves)
    s_min = min(counts)
    print(f"frame {w}x{h}, {len(leaves)} leaves  (uniform {s_min}px grid would be {(w // s_min) * (h // s_min)})")
    for s in sorted(counts):
        print(f"  {s:4d}px: {counts[s]}")
    print(f"wrote {a.out}  ({2 * W + 16}x{H}, scale {k:.3f})")


if __name__ == "__main__":
    main()