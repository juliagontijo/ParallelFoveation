#!/usr/bin/env python3
"""Build the VLM test set: for each frame, three upright images with token counts.

  full      the frame as is                         ~ (w/P)^2 tokens  (P = patch side, 14 for llava)
  foveated  our quadtree: one P x P patch per leaf   N tokens          (N = number of leaves)
  uniform   the frame shrunk to a sqrt(N) x sqrt(N) grid of P x P patches, blown back up
                                                     ~ N tokens        (same budget, spread evenly)

usage (on crunchy1, from ~/Parallel/FinalProject, after building the program):
  python make_vlm_set.py ./v2 llava data/frames/loc5_script4_seq6_rec1 results/vlm_set \
         frame_000030 frame_000120 frame_000240 frame_000360 frame_000480 s_min=16 s_max=128

  arguments with "=" (s_min=16 s_max=128 tau0=...) are passed on to the program as settings

writes results/vlm_set/<frame>_{full,foveated,uniform}.png and results/vlm_set/tokens.csv
Give each image to the VLM in a FRESH chat, ask the same questions, and score the answers.
"""
import csv
import math
import os
import struct
import subprocess
import sys

import numpy as np
from PIL import Image

PATCH = {"llava": 14, "paligemma": 14, "qwen2vl": 28}


def gaze_of(folder, name):
    with open(os.path.join(folder, "gaze.csv")) as f:
        for row in csv.DictReader(f):
            if row["file"].strip() == name + ".ppm":
                return int(row["gx"].strip()), int(row["gy"].strip())
    sys.exit(f"{name}.ppm not in {folder}/gaze.csv")


def read_bin(path):
    with open(path, "rb") as f:
        w, h, c, n, p = struct.unpack("<5i", f.read(20))
        leaves = []
        for _ in range(n):
            x, y, s = struct.unpack("<3i", f.read(12))
            patch = np.frombuffer(f.read(p * p * c), dtype=np.uint8).reshape(p, p, c)
            leaves.append((x, y, s, patch))
    return w, h, c, p, leaves


def paint(w, h, c, leaves):
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for x, y, s, patch in leaves:
        cell = patch if c == 3 else np.repeat(patch, 3, axis=2)
        out[y:y + s, x:x + s] = np.asarray(Image.fromarray(cell).resize((s, s), Image.BILINEAR))
    return Image.fromarray(out)


def main():
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    program, vlm, folder, outdir = sys.argv[1:5]
    frames = [a for a in sys.argv[5:] if "=" not in a]
    settings = [a for a in sys.argv[5:] if "=" in a]
    p = PATCH[vlm]
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for name in frames:
        ppm = os.path.join(folder, name + ".ppm")
        gx, gy = gaze_of(folder, name)
        if gx < 0:
            print(f"skipping {name}: no gaze for this frame")
            continue
        binpath = os.path.join(outdir, name + ".bin")
        run = subprocess.run([program, "@mpl", "procs", "16", "--", ppm, binpath, str(gx), str(gy), f"r={vlm}"] + settings,
                             capture_output=True, text=True, check=True)
        w, h, c, pp, leaves = read_bin(binpath)
        assert pp == p, f"{binpath} has {pp} px patches, expected {p}"
        n = len(leaves)
        g = max(1, round(math.sqrt(n)))
        full = Image.open(ppm).convert("RGB")
        fov = paint(w, h, c, leaves)
        uni = full.resize((g * p, g * p), Image.BOX).resize((w, h), Image.BILINEAR)
        full_tokens = math.ceil(w / p) * math.ceil(h / p)
        # Aria frames are sideways (ceiling on the left): turn everything clockwise, the same way
        for kind, im in (("full", full), ("foveated", fov), ("uniform", uni)):
            im.rotate(-90, expand=True).save(os.path.join(outdir, f"{name}_{kind}.png"))
        os.remove(binpath)
        rows.append([name, gx, gy, full_tokens, n, g * g, round(full_tokens / n, 1)])
        print(f"{name}: full {full_tokens} tokens | foveated {n} | uniform {g*g} | "
              f"{full_tokens / n:.1f}x fewer   ({run.stdout.strip()})")
    with open(os.path.join(outdir, "tokens.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "gx", "gy", "full_tokens", "foveated_tokens", "uniform_tokens", "reduction"])
        wr.writerows(rows)
    print(f"wrote {outdir}/tokens.csv and {3 * len(rows)} images")


if __name__ == "__main__":
    main()
