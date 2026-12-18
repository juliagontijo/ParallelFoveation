# Parallel Foveated Tokenization

Gaze- and content-adaptive image tokenization in parallel, written in [MaPLe (MPL)](https://github.com/MPLLang/mpl).

NYU Parallel Computing (Fall 2026) final project · Julia Gontijo Lopes, Mackenzie Thies

Given an image and the point a person is looking at (the **gaze**), we cut the image into a **quadtree**. Squares stay large where the image is plain and far from the gaze, and get small where there is detail or where the person is looking. Each final square (a **leaf**) becomes one fixed-size **token**. The result has far fewer tokens than a uniform grid while keeping detail where it matters, the way the eye's fovea works.

The report compares two parallel versions, **V1** and **V2**, with a **sequential baseline**. V3 and V4 are experimental extras that are not part of the report.

---

## The algorithm

The image is divided into tiles of `s_max` × `s_max` pixels (64). A square splits into four if

```
H  >  tau0 · (1 + alpha · d / n)
   H = entropy of the square's 16-bin brightness histogram (0 = flat … 4 bits = very busy)
   d = distance from the gaze to the square,  n = max(image width, height)
```

and squares stop splitting at `s_min` (8). Each leaf is then averaged down to `r` × `r` pixels, which gives its token.

- **Input:** a PPM (color) or PGM (gray) image whose sides are multiples of `s_max`, plus an optional gaze point.
- **Output:** a header, then the leaves in a fixed order: tiles row by row, and Z-order inside each tile. Each leaf is stored as its position, its size and its token.

Because every version uses the same order and the same entropy table, **all three versions produce byte-identical output files.**

## The versions

| | file | how it works | parallelism |
|---|---|---|---|
| **Baseline** | `src/SeqBaseline.sml` | One tile at a time. It reads each pixel once to build a histogram for every 8 px block, sums blocks into their parents up to the whole tile, then decides splits top-down. A tile's histograms take a few KB and are reused for the next tile. Tokens come from the shared tokenizer, one leaf at a time. | None. This is the fastest sequential version we have and the reference for every speedup. |
| **V1, top-down** | `src/v1.sml` | Starts from each tile and recursively splits: each square computes its own histogram from its pixels and, if it splits, builds its 4 children. Leaves are joined in Z-order with list append. A pixel is re-read at every level its square reaches (up to 4 times), so V1 does more work when the tree splits a lot. | `ForkJoin.par` over tiles (divide and conquer), over the 4 children of every square that splits, and inside each histogram (a reduction over rows, sequential below 4096 pixels). |
| **V2, bottom-up** | `src/v2.sml` | The baseline's algorithm made parallel, one level of the tree at a time: (1) a histogram for every 8 px block, reading each pixel once; (2) merge 4 children into their parent, level by level; (3) a split flag for every square; (4) top-down, mark the squares that were reached and are leaves; (5) pack the leaves in order with a scan and a filter. It stores image-sized histogram arrays, and every core waits at the end of each level. | `ForkJoin.parfor` over the nodes of each level and step, grain 16 nodes. |

**Shared code:**
- **`src/tokenizer.sml`** turns each leaf into its token. Every output pixel averages its box of the leaf, and the boxes are at least 1 px, so leaves smaller than `r` work. V1 and V2 run it in parallel with `parfor` over the leaves, grain 1, because leaves range from 8 to 64 px.
- **`src/Image.sml`** reads PPM and PGM images, computes brightness, writes the output file and parses the command line.

**`src/Checker.sml`** checks an output file against the image. It recomputes everything from the image rather than comparing versions:
- a valid header;
- leaves that are valid squares, in the right order;
- every pixel covered exactly once;
- the split rule for every leaf and every square above it;
- every token byte.

**Experimental, not in the report:**
- `src/v3.sml` merges neighbouring leaves into regions (segmentation).
- `src/v4.sml` is V1 with several gaze points.

---

## Build

You need `mpl` on your `PATH`; it is already installed on NYU's crunchy servers.

```bash
make versions    # ./baseline ./v1 ./v2 (and ./v3 ./v4): one program per binary; use these for timing
make             # ./main: every version and the checker behind one driver
```

## Run

```bash
./v1 @mpl procs 16 -- in.ppm out.bin [gx gy] [key=value …]      # likewise ./v2; gaze -1 -1 or none = gaze off
./baseline in.ppm out.bin [gx gy] [key=value …]
./main checker in.ppm out.bin [gx gy] [key=value …]               # same image, gaze and settings; prints PASS or FAIL
```

Each version prints its leaf count and the time of its two steps, the tree and the tokens.

| setting | default | meaning |
|---|---|---|
| `s_min`, `s_max` | 8, 64 | smallest and largest square side (px); image sides must be multiples of `s_max` |
| `bins` | 16 | brightness histogram bins |
| `tau0` | 1.0 | entropy bar at the gaze; lower means more splitting |
| `alpha` | 6.0 | how fast the bar rises away from the gaze (0 ignores the gaze) |
| `r` | 2 | token side in pixels, or a VLM's patch size: `llava` (14), `qwen2vl` (28) |

Example, with a check that the versions agree:

```bash
./v1 @mpl procs 16 -- test_imgs/look.ppm v1.bin 785 662
./v2 @mpl procs 16 -- test_imgs/look.ppm v2.bin 785 662
./baseline test_imgs/look.ppm base.bin 785 662
cmp v1.bin v2.bin && cmp v1.bin base.bin && echo identical
./main checker test_imgs/look.ppm v2.bin 785 662
```

**`scripts/test_checker.sh`** tests the checker itself, in about 10 seconds after `make`.
- **Correct outputs:** 42 cases from the baseline, V1 and V2. That covers a color and a gray synthetic image and `look.ppm`, gaze on and off, and 7 settings. All three versions must give byte-identical files, and the checker must PASS each.
- **Broken outputs:** 15 cases, each of which must FAIL with the right error:
  - a flat tile that was split;
  - checking with the wrong `tau0`, gaze, `r` or image;
  - a changed token byte;
  - a leaf moved off its grid;
  - swapped, duplicated or missing leaves;
  - a cut-off file;
  - a file in another format.

---

## Test images

The three images go in `test_imgs/`. Only `test_imgs/gaze.csv` is in git, because the images are 6 MB to 1.2 GB.

| file | image | size | gaze |
|---|---|---|---|
| `look.ppm` | Aria smart-glasses frame 30 ([Aria Everyday Activities](https://www.projectaria.com/datasets/aea/), recording `loc5_script4_seq6_rec1`) | 1408 × 1408, 2 M px | `785 662`, real eye tracking |
| `space.ppm` | James Webb "Cosmic Cliffs" | 14528 × 8384, 122 M px | `7264 4192`, placed by hand (center) |
| `big.ppm` | synthetic city at dusk | 24576 × 16384, 403 M px | `7372 8192`, placed by hand |

How to get each one:
- **look:** extract frames with `scripts/aea_preprocess.py`, which needs `projectaria-tools` and a CPU with AVX2. Then copy `frame_000030.ppm` to `test_imgs/look.ppm`.
- **space:** download the TIFF in `data/frames/webb_cosmic_cliffs/source.json` (144 MB; its SHA-256 is listed there). Then center-crop it to 14528 × 8384 (x = 23, y = 28) and save it as a P6 PPM.
- **big:** run `python scripts/gen_big_frame.py <folder>` (about 10 minutes), then move its `frame_000000.ppm` to `test_imgs/big.ppm`. Don't generate it straight into `test_imgs/`: the script writes its own `gaze.csv`, which would replace the one listing all three gaze points.

To check you have the right images: at the default settings, `./baseline` prints `leaves 1678` (look), `64510` (space) and `104784` (big).

---

## Benchmark

```bash
PROCS="1 2 4 8 16 32 64" scripts/bench.sh final_t1
PROCS="1 2 4 8 16 32 64" OPTS="tau0=0.25" scripts/bench.sh final_t025
python scripts/summarize.py results/final_t1/times.csv
python scripts/summarize.py results/final_t025/times.csv
```

**`bench.sh`:**
- times the baseline (one core), V1 and V2 on the three test images, 3 runs each, and writes `results/TAG/times.csv`;
- times only the tree and token steps, not reading or writing files;
- `IMGS=folder` points it at images outside `test_imgs/`.

**`summarize.py`:**
- prints median times, and speedup over the **baseline's one-core time**;
- writes `summary.csv`, which also keeps each version's speedup over its own one-core time;
- writes `speedup.png`.

## Results

Measured on crunchy1: 64 cores, 1 thread per core, median of 3 runs. The full data is in `results/final_t1` (`tau0=1.0`, the default) and `results/final_t025` (`tau0=0.25`, a much busier tree: 1.43 M leaves on big instead of 105 k).

**One core, seconds** (tree + tokens):

| image | `tau0` | baseline | V1 | V2 |
|---|---|---|---|---|
| look | 1.0 | **0.116** | 0.173 | 0.216 |
| space | 1.0 | **7.14** | 10.56 | 13.09 |
| big | 1.0 | **22.65** | 33.04 | 43.38 |
| look | 0.25 | **0.146** | 0.321 | 0.249 |
| space | 0.25 | **9.15** | 19.61 | 16.03 |
| big | 0.25 | **26.81** | 53.37 | 47.49 |

**Speedup over the baseline at 64 cores:**

| image | `tau0=1.0`: V1 | `tau0=1.0`: V2 | `tau0=0.25`: V1 | `tau0=0.25`: V2 |
|---|---|---|---|---|
| look | **16.6×** | 5.8× | **11.2×** | 5.6× |
| space | **29.7×** | 12.3× | **17.8×** | 13.2× |
| big | **32.6×** | 12.5× | **20.5×** | 13.3× |

**What the numbers show:**
- **Break-even:** on one core V1 and V2 run at 0.5–0.7× the baseline's speed. They need 2–4 cores to break even.
- **V1 scales best.** Its tree step runs 50× faster on 64 cores than on 1 (big, `tau0=1.0`), against 20× for V2's. Both share the same token step, which scales about equally well in both.
- **A crossover on busy trees.** At `tau0=0.25`, V2 is 1.1–1.3× faster than V1 up to 8 cores, because it reads each pixel once. They tie at about 16 cores, and V1 wins from there on. At `tau0=1.0`, V1 is faster at every core count.
- **Why V2 likely stops scaling (not profiled):** its large histogram arrays use a lot of memory bandwidth, and every core waits at the end of each level. On look, V2's tree step stops improving after 32 cores (17 → 18 ms).
- **Latency on look:** V1 takes 24 ms on 8 cores and 7 ms on 64, against 116 ms for the baseline.

---

## Notes

- **Time the standalone binaries** (`./v1`, `./v2`, `./baseline`), not `./main`. The same code is slower when every version is compiled into one binary; outputs are identical either way.
- **Use `Int.quot`, not `div`, in hot loops.** mpl compiles `div` to a call to a shared routine, while `Int.quot` is one machine division. They give the same answer for numbers ≥ 0. The switch made V1's one-core tree step about 2.4× faster.
- **If you call `mpl` yourself,** compile the `.mlb`, not the `.sml`, with `-default-type int64 -default-type word64` (see the `Makefile`). 64-bit integers are needed for images above about 700 M pixels.
- **On crunchy,** keep the large images in `/tmp/$USER/`, because the home quota is about 500 MB. Pass `IMGS=/tmp/$USER/test_imgs` to `bench.sh`.

**Other scripts:**
- `scripts/render.sh` and `render_quadtree.py` draw the quadtree and the token mosaic.
- `scripts/to_vlm.py` turns an output file into VLM input tensors.
- `make_vlm_set.py` and `ask_vlm.py` run a small test of whether a VLM still answers questions about foveated images.

**Output file format** (32-bit little-endian integers):
- header: `w, h, c, numLeaves, r`;
- then, for each leaf: `x, y, s`, followed by its r·r·c token bytes (row by row, channels together).
