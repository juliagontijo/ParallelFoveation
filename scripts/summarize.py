#!/usr/bin/env python3
"""Summarize bench.sh timings: median per setting, speedup over 1 core, and v1 vs v2.

usage:
  python scripts/summarize.py results/TAG/times.csv

prints three tables and writes results/TAG/summary.csv (+ speedup.png if matplotlib is installed).
  total ms  = step1 + step2   (tree + tokens for v1/v2, split + merge for v3)
  speedup   = median total at 1 core / median total at p cores, same version and frame
  v1 / v2   = how many times faster v2 is than v1, same frame and cores
  baseline  = if the baseline was timed: how many times faster each version is than the
              sequential baseline (the honest speedup: against the sequential program, not
              against the parallel program on one core)
"""
import csv
import os
import sys
from collections import defaultdict
from statistics import median


def main():
    path = sys.argv[1]
    runs = defaultdict(list)          # (version, image, procs) -> [(step1, step2)]
    leaves = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            key = (row["version"], row["image"], int(row["procs"]))
            runs[key].append((int(row["step1_ms"]), int(row["step2_ms"])))
            leaves[key] = row["leaves"]

    med = {k: (median(a for a, _ in v), median(b for _, b in v)) for k, v in runs.items()}
    total = {k: a + b for k, (a, b) in med.items()}
    images = sorted({k[1] for k in med})
    procs = sorted({k[2] for k in med})
    versions = sorted({k[0] for k in med})

    print("\nmedian ms (step1 + step2), and speedup over 1 core")
    for img in images:
        print(f"\n  {img}")
        print("    procs " + "".join(f"{v:>24}" for v in versions))
        for p in procs:
            cells = []
            for v in versions:
                k = (v, img, p)
                if k not in med:
                    cells.append(f"{'-':>24}")
                    continue
                base = total.get((v, img, procs[0]))
                sp = base / total[k] if base and total[k] else float("nan")
                cells.append(f"{med[k][0]:>8.0f}+{med[k][1]:<6.0f} {sp:5.1f}x  ")
            print(f"    {p:>5} " + "".join(cells))

    if "v1" in versions and "v2" in versions:
        print("\nv2 speedup over v1 (v1 total / v2 total, tree + tokens)")
        print("    procs " + "".join(f"{img:>10}" for img in images))
        for p in procs:
            row = []
            for img in images:
                a, b = total.get(("v1", img, p)), total.get(("v2", img, p))
                row.append(f"{a / b:>9.2f}x" if a and b else f"{'-':>10}")
            print(f"    {p:>5} " + "".join(row))

    if "baseline" in versions:
        others = [v for v in versions if v != "baseline"]
        print("\nspeedup over the sequential baseline (baseline total at its core count / version total)")
        for img in images:
            base = next((total[("baseline", img, p)] for p in procs if ("baseline", img, p) in total), None)
            if not base:
                continue
            print(f"\n  {img}   (baseline {base:.0f} ms)")
            print("    procs " + "".join(f"{v:>10}" for v in others))
            for p in procs:
                row = [f"{base / total[(v, img, p)]:>9.2f}x" if total.get((v, img, p)) else f"{'-':>10}"
                       for v in others]
                print(f"    {p:>5} " + "".join(row))

    out = os.path.join(os.path.dirname(path), "summary.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["version", "image", "procs", "leaves", "step1_ms", "step2_ms", "total_ms", "speedup"])
        for (v, img, p), (a, b) in sorted(med.items()):
            base = total.get((v, img, procs[0]))
            w.writerow([v, img, p, leaves[(v, img, p)], a, b, a + b,
                        round(base / (a + b), 2) if base and a + b else ""])
    print(f"\nwrote {out}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, len(images), figsize=(5 * len(images), 4), squeeze=False)
    for ax, img in zip(axes[0], images):
        for v in versions:
            ps = [p for p in procs if (v, img, p) in total]
            base = total[(v, img, ps[0])]
            ax.plot(ps, [base / total[(v, img, p)] for p in ps], marker="o", label=v)
        ax.plot(procs, procs, "k--", lw=0.8, label="ideal")
        ax.set_title(img)
        ax.set_xlabel("cores")
        ax.set_ylabel("speedup")
        ax.legend()
    png = os.path.join(os.path.dirname(path), "speedup.png")
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    print(f"wrote {png}")


if __name__ == "__main__":
    main()
