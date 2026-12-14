#!/usr/bin/env python3
"""Load a v1/v2 output (.bin) as tensors a VLM's vision encoder can take.

usage:
  python scripts/to_vlm.py frame.bin out.npz --vlm qwen2vl

out.npz holds
  pixel_values  float32 (N, 3, P, P)   one patch per leaf, scaled to [0, 1], then
                                       normalized with that VLM's mean / std
  boxes         int32   (N, 3)         x, y, s of every leaf, in frame pixels
  centers       float32 (N, 2)         leaf centers in units of the VLM's patch grid,
                                       a starting point for that model's position encoding

The .bin must have been made with the same VLM name (the patch size P is checked).
Wiring these into a specific model's forward pass is model-specific (see QLIP, AQuaUI).
"""
import argparse
import struct

import numpy as np

# patch side per token, and the image normalization each vision encoder was trained with
VLMS = {
    "llava":     dict(patch=14, mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),  # CLIP
    "paligemma": dict(patch=14, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),                                          # SigLIP
    "qwen2vl":   dict(patch=28, mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),  # CLIP stats
}


def read_bin(path):
    with open(path, "rb") as f:
        w, h, c, n, p = struct.unpack("<5i", f.read(20))
        boxes, patches = [], []
        for _ in range(n):
            boxes.append(struct.unpack("<3i", f.read(12)))
            patches.append(np.frombuffer(f.read(p * p * c), dtype=np.uint8).reshape(p, p, c))
    return w, h, c, p, np.array(boxes, dtype=np.int32), np.stack(patches)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin")
    ap.add_argument("out")
    ap.add_argument("--vlm", required=True, choices=sorted(VLMS))
    a = ap.parse_args()
    cfg = VLMS[a.vlm]

    w, h, c, p, boxes, patches = read_bin(a.bin)
    if p != cfg["patch"]:
        raise SystemExit(f"{a.bin} has {p} px patches but {a.vlm} needs {cfg['patch']}: rerun v2 with '{a.vlm}'")
    if c == 1:
        patches = np.repeat(patches, 3, axis=3)                      # gray -> 3 channels

    x = patches.astype(np.float32) / 255.0                           # (N, P, P, 3) in [0, 1]
    x = (x - np.array(cfg["mean"], np.float32)) / np.array(cfg["std"], np.float32)
    pixel_values = x.transpose(0, 3, 1, 2)                           # (N, 3, P, P), the layout encoders take

    centers = (boxes[:, :2] + boxes[:, 2:3] / 2.0) / p               # leaf center, in patch-grid units
    np.savez(a.out, pixel_values=pixel_values, boxes=boxes, centers=centers.astype(np.float32))
    print(f"{len(boxes)} patches of {p}x{p} for {a.vlm} (uniform grid would be {(w // p) * (h // p)}) -> {a.out}")


if __name__ == "__main__":
    main()
