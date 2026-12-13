#!/usr/bin/env python3
"""Generate a huge, deterministic, renderable test frame for v1/v2: a city at dusk.

The scene mixes quiet and busy regions on purpose, so the quadtree has real choices:
  sky gradient + soft clouds   -> quiet, stays as big tiles
  sun                          -> quiet with one sharp edge
  mountains with rocky texture -> busy, splits a lot
  snow caps                    -> quiet
  city skyline with windows    -> busy, regular structure
  water reflection with ripples-> medium

It is written strip by strip (never the whole image in memory) as a binary PPM (P6),
plus a small preview PNG and a gaze.csv in the same format aea_preprocess.py writes.

usage:
  python scripts/gen_big_frame.py /tmp/$USER/frames/big                    # 24576 x 16384, ~1.2 GB
  python scripts/gen_big_frame.py /tmp/$USER/frames/big --width 32768 --height 16384   # ~1.6 GB
  python scripts/gen_big_frame.py /tmp/test --width 2048 --height 1024     # quick test
Width and height must be multiples of 64 (v1's s_max).
"""
import argparse
import csv
import os
import time

import numpy as np
from PIL import Image

SEED = 7


# ---------- deterministic value noise (pure numpy, works on any slice of the image) ----------
def _hash(ix, iy, seed):
    h = (ix.astype(np.uint32) * np.uint32(374761393)) ^ (iy.astype(np.uint32) * np.uint32(668265263)) ^ np.uint32(seed)
    h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
    h = h ^ (h >> np.uint32(16))
    return h.astype(np.float32) / np.float32(4294967295.0)


def noise(x, y, seed):
    """Smooth value noise in [0, 1]; x, y are float arrays in noise-cell units."""
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    ix, iy = x0.astype(np.int64), y0.astype(np.int64)
    a, b = _hash(ix, iy, seed), _hash(ix + 1, iy, seed)
    c, d = _hash(ix, iy + 1, seed), _hash(ix + 1, iy + 1, seed)
    return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy


def fbm(x, y, octaves, seed):
    total, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        total = total + amp * noise(x, y, seed + 101 * o)
        norm += amp
        x, y, amp = x * 2.0, y * 2.0, amp * 0.5
    return total / norm


# ---------- scene layout (computed once per column, cheap) ----------
class Scene:
    def __init__(self, W, H):
        self.W, self.H = W, H
        u = (np.arange(W, dtype=np.float32) + 0.5) / W
        self.horizon = int(H * 0.62)                       # water starts here
        # mountain ridge: height (as a row index) for every column
        ridge = fbm(u * 7.0, np.zeros_like(u), 6, SEED + 1)
        self.ridge = (H * (0.22 + 0.22 * (1.0 - ridge))).astype(np.int64)
        self.snow = self.ridge + (H * 0.035 * (0.6 + fbm(u * 40, np.ones_like(u), 3, SEED + 2))).astype(np.int64)
        # buildings: random widths along x, each with a height, a wall color and window rhythm
        rng = np.random.default_rng(SEED)
        bid = np.empty(W, dtype=np.int64)
        x, k = 0, 0
        while x < W:
            w = int(W * rng.uniform(0.006, 0.02))
            bid[x:x + w] = k
            x, k = x + w, k + 1
        nb = k
        self.bid = bid
        self.bx0 = np.searchsorted(bid, bid, side="left")          # first column of each pixel's building
        tops = H * (0.40 + 0.18 * rng.random(nb)) * (0.9 + 0.2 * (np.sin(np.arange(nb) * 0.37) * 0.5 + 0.5))
        self.btop = tops.astype(np.int64)[bid]
        walls = rng.integers(25, 70, size=(nb, 3)) + np.array([0, 0, 10])
        self.bwall = walls[bid].astype(np.float32)
        cell = np.maximum(12, (W * rng.uniform(0.0008, 0.0016, nb)).astype(np.int64))
        self.bcell = cell[bid]
        self.blit = rng.uniform(0.25, 0.65, nb).astype(np.float32)[bid]
        self.sun = (int(W * 0.68), int(H * 0.33), H * 0.06)

    def color(self, X, Y):
        """RGB float32 image for pixel grids X, Y (2-D int arrays of the same shape)."""
        W, H = self.W, self.H
        Xc = np.clip(X, 0, W - 1)
        v = Y.astype(np.float32) / H
        out = np.empty(X.shape + (3,), dtype=np.float32)

        # sky: dusk gradient + soft clouds
        t = np.clip(v / 0.45, 0, 1)[..., None]
        top, bot = np.array([18, 28, 74], np.float32), np.array([250, 150, 95], np.float32)
        sky = top + (bot - top) * t
        cl = fbm(X / (W * 0.08), Y / (H * 0.05), 4, SEED + 3)
        cl = np.clip((cl - 0.55) * 3.0, 0, 1)[..., None] * (v < 0.42)[..., None]
        sky = sky * (1 - 0.5 * cl) + np.array([255, 205, 175], np.float32) * 0.5 * cl
        sx, sy, sr = self.sun
        sun = ((X - sx) ** 2 + (Y - sy) ** 2) < sr * sr
        sky[sun] = (255, 236, 190)
        out[:] = sky

        # mountains: rocky texture below the ridge line, snow near the top
        m = Y >= self.ridge[Xc]
        if m.any():
            xm, ym = X[m].astype(np.float32), Y[m].astype(np.float32)
            rock = fbm(xm / 37.0, ym / 29.0, 5, SEED + 4)                  # fine, busy texture
            shade = fbm(xm / 900.0, ym / 700.0, 3, SEED + 5)
            base = 60 + 90 * shade
            col = np.stack([base * 0.85 + 70 * rock, base * 0.80 + 60 * rock, base + 50 * rock], -1)
            snow = Y[m] < self.snow[Xc[m]]
            col[snow] = np.array([235, 238, 245], np.float32) - 25 * rock[snow, None]
            out[m] = col

        # buildings: walls with a grid of lit and dark windows
        b = Y >= self.btop[Xc]
        if b.any():
            xb, yb = Xc[b], Y[b]
            cell = self.bcell[xb]
            lx, ly = (xb - self.bx0[xb]) % cell, (yb - self.btop[xb]) % (cell * 4 // 3)
            win = (lx > cell // 4) & (lx < cell * 3 // 4) & (ly > cell // 4) & (ly < cell)
            wid = (xb - self.bx0[xb]) // cell * 7919 + (yb - self.btop[xb]) // (cell * 4 // 3)
            lit = _hash(wid, self.bid[xb], SEED + 6) < self.blit[xb]
            col = self.bwall[xb].copy()
            col[win & lit] = (255, 214, 120)
            col[win & ~lit] = (20, 24, 40)
            out[b] = col
        return out

    def strip(self, y0, y1):
        Y, X = np.mgrid[y0:y1, 0:self.W]
        out = np.empty((y1 - y0, self.W, 3), dtype=np.float32)
        land = Y < self.horizon
        if land.any():
            r = np.where(land.any(1))[0]
            out[r] = self.color(X[r], Y[r])
        if (~land).any():                                          # water: rippled reflection
            r = np.where((~land).any(1))[0]
            Xw, Yw = X[r], Y[r]
            rip = (fbm(Xw / 400.0, Yw / 9.0, 3, SEED + 7) - 0.5) * 60
            Ym = np.clip(2 * self.horizon - Yw - 1, 0, self.horizon - 1)
            refl = self.color((Xw + rip).astype(np.int64), Ym)
            out[r] = refl * 0.55 + np.array([10, 25, 45], np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="output folder")
    ap.add_argument("--width", type=int, default=24576)
    ap.add_argument("--height", type=int, default=16384)
    ap.add_argument("--rows", type=int, default=128, help="rows per strip (memory vs speed)")
    a = ap.parse_args()
    W, H = a.width, a.height
    if W % 64 or H % 64:
        raise SystemExit("width and height must be multiples of 64")
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "frame_000000.ppm")
    scene = Scene(W, H)
    k = max(1, W // 2000)                                          # preview: every k-th pixel
    prev = []
    t0 = time.time()
    with open(path, "wb") as f:
        f.write(f"P6\n{W} {H}\n255\n".encode())
        for y0 in range(0, H, a.rows):
            s = scene.strip(y0, min(H, y0 + a.rows))
            f.write(s.tobytes())
            first = (-y0) % k
            prev.append(s[first::k, ::k])
            done = min(H, y0 + a.rows)
            if done == H or (y0 // a.rows) % 16 == 0:
                el = time.time() - t0
                print(f"  {done}/{H} rows  {el:.0f}s elapsed, ~{el / done * (H - done):.0f}s left", flush=True)
    Image.fromarray(np.concatenate(prev)).save(os.path.join(a.out, "preview.png"))
    gx, gy = int(W * 0.30), int(H * 0.50)                          # default gaze: mountains meet city
    with open(os.path.join(a.out, "gaze.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_index", "file", "timestamp_ns", "gx", "gy"])
        w.writerow([0, "frame_000000.ppm", 0, gx, gy])
    gb = (W * H * 3) / 1e9
    print(f"wrote {path}  {W}x{H} = {W * H / 1e6:.0f} M pixels, {gb:.2f} GB  ({time.time() - t0:.0f}s)")
    print(f"suggested gaze: {gx} {gy}   preview: {os.path.join(a.out, 'preview.png')}")


if __name__ == "__main__":
    main()