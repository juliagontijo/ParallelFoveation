# Parallel Foveated Tokenization

Gaze- and content-adaptive image tokenization, built in parallel with [MaPLe (MPL)](https://github.com/MPLLang/mpl).

Given an image and the point a person is looking at (their **gaze**), we cut the image into a **quadtree**: squares stay big where the image is boring and far from the gaze, and get small where there is detail or where the person is looking. Every final square (a **leaf**) becomes one fixed-size token. The result is far fewer tokens than a uniform grid, with detail kept where it matters, the way the human eye's fovea works.

NYU Parallel Computing (Fall 2026) final project · Julia Gontijo Lopes, Mackenzie Thies

**Final Report covers:** V1 (top-down) and V2 (bottom-up), compared with the sequential baseline. V3 (segmentation) and V4 (several gaze points) are experimental extras: they are in the repo and still build and run, but are not part of the report (section 5.7).

---

## Contents

1. [Requirements](#1-requirements)
2. [Get the data](#2-get-the-data)
3. [Build](#3-build)
4. [Run each version](#4-run-each-version)
5. [Experiments](#5-experiments) — what to run, and what each one tells you
6. [File formats](#6-file-formats)
7. [Gotchas](#7-gotchas)

### What's in the repo

```
Makefile, README.md
src/        the MaPLe programs (.sml) and their build files (.mlb)
scripts/    Python and shell tools: get data, benchmark, render pictures, VLM test
data/       frame folders with gaze.csv (the frames themselves are not in git)
results/    our results
main, v1 … v4, baseline   built by make (not in git)
```

| File | What it is |
|---|---|
| `src/SeqBaseline.sml` | **Sequential baseline**, the reference for speedups: the fastest sequential version we have. One tile at a time: one pass over the tile's pixels into 8 px block histograms, sums them up to the tile, then decides splits top-down. Gives exactly V1's output. |
| `src/v1.sml` | **V1, top-down.** Recursive fork-join: each square counts its pixels and, if busy, forks 4 children in parallel. Tiles are built in parallel. |
| `src/v2.sml` | **V2, bottom-up.** Counts every 8 px block once (`parfor`), merges 4 child histograms into their parent level by level, decides splits, then packs the leaves with scan + filter. Same output as V1. |
| `src/v3.sml` | *Experimental, not in the report.* **V3, split-and-merge segmentation.** V2's split, then neighbouring leaves with similar histograms are merged into regions (parallel label propagation). |
| `src/v4.sml` | *Experimental, not in the report.* **V4, several gaze points.** V1 where each square uses the distance to its *nearest* gaze point. With one gaze point it is exactly V1. |
| `src/tokenizer.sml` | Shared: turns every leaf into a P×P×c patch (P = 2 by default, or a VLM's patch size). |
| `src/Image.sml` | Shared by every program: reads PPM/PGM, writes the token file, and parses the command line (gaze points and `key=value` settings, section 3). |
| `src/Checker.sml` | **Output checker**: header, leaf shapes, leaf order, every pixel covered exactly once, the split rule for every leaf and every square above it, and every token byte (section 4). |
| `src/Main.sml`, `src/main.mlb` | `./main`: one driver for everything above (`./main v1 …`, `./main baseline …`, `./main checker …`). |
| `src/v1.mlb` … `v4.mlb`, `src/baseline.mlb`, `src/run_*.sml` | Standalone `./v1` … `./v4` and `./baseline`, one program per binary. Use these for timing (section 7). |
| `Makefile` | `make` builds `./main`; `make versions` builds `./v1` … `./v4` and `./baseline` (binaries go in the repo root). |
| `scripts/aea_preprocess.py` | Aria Everyday Activities recording → undistorted PPM frames + `gaze.csv`. |
| `scripts/gen_big_frame.py` | Generates the synthetic 24576 × 16384 "city at dusk" test frame. |
| `scripts/bench.sh`, `scripts/summarize.py` | Timing sweep (versions × frames × core counts) and its summary table and plot. |
| `scripts/render.sh`, `scripts/render_quadtree.py`, `scripts/render_regions.py` | Pictures: quadtree outlines + token mosaic (V1/V2/V4), regions (V3). |
| `scripts/to_vlm.py` | Output file → tensors a VLM vision encoder takes. |
| `scripts/make_vlm_set.py`, `scripts/ask_vlm.py` | The VLM test: build full / foveated / uniform images, ask a VLM questions on Hugging Face, score. |
| `results/` | Our results (timings, renders, VLM answers). |

---

## 1. Requirements

**To build and run the programs**
- **MaPLe (MPL)** compiler, `mpl` on your `PATH` — https://github.com/MPLLang/mpl (already installed on NYU's `crunchy` servers). Check with `which mpl`.
- A multicore Linux machine (we used `crunchy1`, 16 cores).

**For the scripts** (Python ≥ 3.9)
```bash
python -m venv ~/aria_env && source ~/aria_env/bin/activate
pip install numpy pillow matplotlib          # rendering, summaries, plots
pip install -U huggingface_hub               # only for the VLM test (ask_vlm.py)
pip install projectaria-tools                # only to extract Aria frames (aea_preprocess.py)
```
- `projectaria-tools` needs a CPU with AVX2. `crunchy1` doesn't have it ("Illegal instruction"), so run `aea_preprocess.py` on another machine and copy the frames over.
- The VLM test needs a **Hugging Face token** with Inference Providers enabled (huggingface.co/settings/inference-providers).

**Disk:** frames are large (glasses: 6 MB each, Webb: 365 MB, city: 1.2 GB). On `crunchy1`, keep the big ones in `/tmp/$USER/` (home quota is about 500 MB; see section 2). Frames and `.bin` outputs are not in git (`.gitignore`).

---

## 2. Get the data

All programs read binary **PPM (P6, color)** or **PGM (P5, gray)**, with width and height multiples of `s_max` (64). Each frame folder has a `gaze.csv`: `frame_index,file,timestamp_ns,gx,gy` (`-1,-1` = no gaze).

**The three test images** go in `test_imgs/`; `bench.sh` and `render.sh` use them by default. Only `test_imgs/gaze.csv` is in git (the images are too big):

| file | image | size | gaze | from |
|---|---|---|---|---|
| `look.ppm` | Aria glasses frame 30 | 1408 × 1408, 6 MB | `785 662` (real eye tracking) | a) below |
| `space.ppm` | James Webb "Cosmic Cliffs" | 14528 × 8384, 365 MB | `7264 4192` (center, placed by hand) | b) below |
| `big.ppm` | synthetic city at dusk | 24576 × 16384, 1.2 GB | `7372 8192` (placed by hand) | c) below |

On `crunchy1`, keep them in `/tmp/$USER/test_imgs/` (home quota) with `gaze.csv` next to them, and give the scripts `IMGS=/tmp/$USER/test_imgs`:
```bash
mkdir -p /tmp/$USER/test_imgs && cp test_imgs/gaze.csv /tmp/$USER/test_imgs/      # then put the three .ppm files there
IMGS=/tmp/$USER/test_imgs scripts/bench.sh final_t1
```
To check you have the right images: at the default settings, `./baseline` prints `leaves 1678` (look), `64510` (space) and `104784` (big).

**a) Real smart-glasses frames: Aria Everyday Activities** (1408 × 1408, real eye gaze)
```bash
# 1. download one recording + its eye gaze (needs the AEA download URLs file from projectaria.com)
aria_dataset_downloader -c aea_urls.json -o aea -l loc5_script4_seq6_rec1 -d 0 4
# 2. extract every 30th frame (20 frames), undistorted, with gaze in pixel coordinates
python scripts/aea_preprocess.py aea/loc5_script4_seq6_rec1 data/frames/loc5_script4_seq6_rec1 --every 30 --max-frames 20
```
`data/frames/loc5_script4_seq6_rec1/gaze.csv` (in the repo) lists the gaze of every frame. Frame 0 has none; frame 30 looks at the phone (`785 662`). Frames are stored sideways, the way Aria records them. The test image is frame 30:
```bash
cp data/frames/loc5_script4_seq6_rec1/frame_000030.ppm test_imgs/look.ppm
```

**b) James Webb "Cosmic Cliffs"** (14528 × 8384, 122 M pixels): download the original TIFF listed in `data/frames/webb_cosmic_cliffs/source.json` (144 MB; its SHA-256 is there too), then crop it to multiples of 64:
```bash
python - <<'EOF'
from PIL import Image; Image.MAX_IMAGE_PIXELS = None
im = Image.open("weic2205a.tif").convert("RGB"); W, H = im.size
w, h = W // 64 * 64, H // 64 * 64; x0, y0 = (W - w) // 2, (H - h) // 2
im.crop((x0, y0, x0 + w, y0 + h)).save("test_imgs/space.ppm")
EOF
```
The gaze is the center (`7264 4192`).

**c) Synthetic city** (24576 × 16384, 403 M pixels, about 6–10 min to generate):
```bash
python scripts/gen_big_frame.py /tmp/$USER/frames/big        # writes frame_000000.ppm, gaze.csv (7372 8192), preview.png
mv /tmp/$USER/frames/big/frame_000000.ppm test_imgs/big.ppm
```
Don't generate it straight into `test_imgs/`: the script writes its own `gaze.csv` there, replacing the one with all three gaze points.

---

## 3. Build

```bash
make             # ./main: every version + baseline + checker, one binary
make versions    # ./v1 ./v2 ./v3 ./v4 ./baseline: one program per binary (used for timing)
make v2          # just one of them
make clean       # remove all binaries
```
Both compile with `mpl -default-type int64 -default-type word64` (see the `Makefile`). If you call `mpl` yourself, compile the **`.mlb`**, not the `.sml`.

Settings are **command-line options**, `key=value`, after the file names and gaze. The defaults are in `src/Image.sml` and are the same for every version, so V1 and V2 build the same tree unless you give them different options:

| Setting | Default | Meaning |
|---|---|---|
| `s_min` | 8 | smallest square side (px) |
| `s_max` | 64 | tile side = biggest square; image sides must be multiples of it |
| `bins` | 16 | brightness histogram bins |
| `tau0` | 1.0 | entropy bar at the gaze (bits, max 4) — lower = more splitting |
| `alpha` | 6.0 | how fast the bar rises away from the gaze (0 = gaze ignored) |
| `r` | 2 | patch side of every token: a number, or `tiny` (2), `llava` (14), `paligemma` (14), `qwen2vl` (28) |
| `delta` | 0.35 (V3 only) | how similar two neighbouring leaves must be to join a region |

An unknown option is an error. One setting is still a constant in the code: `grain` (V1/V4: 4096 **pixels**; V2/V3: 16 **nodes**), when to stop forking. **Different units:** don't copy V2's value into V1 (a small V1 grain makes `histRows` recurse forever).

The split rule, used by every version:
```
split a square (bigger than s_min)  if   H  >  tau0 · (1 + alpha · d / n)
   H = entropy of its 16-bin brightness histogram (0 = flat … 4 bits = very busy)
   d = distance from the gaze (V4: the nearest gaze) to the square,  n = max(width, height)
```

---

## 4. Run each version

General form (`procs N` = number of cores), with the standalone binary or through `./main`, which take the same arguments:
```bash
./vX @mpl procs N -- input.ppm output.bin [gx gy] [key=value …]
./main @mpl procs N -- vX input.ppm output.bin [gx gy] [key=value …]
```
Gaze `-1 -1` (or none) = gaze off. Only V4 takes more than one gaze pair. Settings are listed in section 3; `r=` sets the patch size of each token (`r=qwen2vl`, `r=14`, …).

```bash
G=test_imgs/look.ppm

# V1 — top-down
./v1 @mpl procs 16 -- $G out_v1.bin 785 662           # prints: leaves 1678  tree … ms  tokens … ms
./v1 @mpl procs 16 -- $G out_v1.bin -1 -1             # gaze off

# V2 — bottom-up (same output file as V1)
./v2 @mpl procs 16 -- $G out_v2.bin 785 662
cmp out_v1.bin out_v2.bin && echo identical

# the sequential baseline (one core; same output file as V1)
./baseline $G out_base.bin 785 662
cmp out_v1.bin out_base.bin && echo identical

# tokens sized for a real VLM
./v2 @mpl procs 16 -- $G out_qwen.bin 785 662 r=qwen2vl
```

**Check an output.** Give the checker the frame, the output file, and the same gaze and settings the program ran with. It checks the header, that leaves are valid squares in the right order, that every pixel is covered exactly once, that every leaf and every square above it obeys the split rule, and that every token byte is the average it should be. It prints PASS, or FAIL with the first 20 errors (and exits with 1):
```bash
./main checker $G out_v2.bin 785 662
./main checker $G out_qwen.bin 785 662 r=qwen2vl
```
It reads V1 / V2 / baseline output (and V4's with one gaze point), not V3's.

**Experimental (not in the report):**
```bash
# V3 — segmentation into regions
./v3 @mpl procs 16 -- $G regions.bin 785 662            # prints: leaves … regions … rounds … split … ms merge … ms

# V4 — several gaze points (pairs of numbers)
./v4 @mpl procs 16 -- $G out_v4.bin 785 662 408 612    # phone + TV; prints: gazes 2  leaves 2137 …
```

**Look at the results:**
```bash
python scripts/render_quadtree.py $G out_v1.bin out_v1.png 785 662   # left: squares; right: what the model sees
python scripts/to_vlm.py out_qwen.bin out_qwen.npz --vlm qwen2vl      # patches as (N, 3, P, P) normalized tensors
python scripts/render_regions.py  $G regions.bin regions.png          # experimental V3: region borders + average colors
```

---

## 5. Experiments

Run from the repo root after `make versions`. Long runs: use `tmux new -s run` (detach with Ctrl-B then D, come back with `tmux attach -t run`).

The experiments used to need a copy of V1/V2 per setting (`v1_t0.5`, `v1_deep`, `v2_fov`, …). Settings are now options, so each experiment is the same binary with different `key=value` arguments. Our results below were measured with those copies; each one gives byte-identical output to the options shown.

### 5.0 Correctness: every version builds the same, correct tree
```bash
G=test_imgs/look.ppm
for v in baseline v1 v2; do ./$v $G /tmp/$USER/$v.bin 785 662; done
cmp /tmp/$USER/v1.bin /tmp/$USER/v2.bin && cmp /tmp/$USER/v1.bin /tmp/$USER/baseline.bin && echo identical
./main checker $G /tmp/$USER/v2.bin 785 662                              # PASS

source ~/aria_env/bin/activate
scripts/render.sh s8-64_t1_a6            # pictures; TAG = a name for the current settings
```
`cmp` shows the three programs agree byte for byte; the checker shows the answer is right (it recomputes the split rule and every token from the image). `render.sh` runs V1 and V2 once per test image at 16 cores (add `V3=1` for the experimental V3), checks `cmp v1.bin v2.bin`, and renders pictures to `results/TAG/` (`.bin` files go to `/tmp/$USER/bins/TAG`).
**Tells you:** whether the versions agree and are correct. If `cmp` fails, their settings differ.
**Our result:** identical on all three frames. The checker passes for the baseline, V1 and V2 on the glasses frame and a synthetic frame, color and gray, with gaze on and off, and with `tau0=0.25`, `s_min=4 s_max=128`, `bins=32`, `r=llava`, `r=qwen2vl` and `r=16`; it fails, as it should, on outputs we broke on purpose.

### 5.1 Scaling: how fast is each version on 1 → 16 cores?
```bash
scripts/bench.sh s8-64_t1_a6 2>&1 | tee results/s8-64_t1_a6.log
python scripts/summarize.py results/s8-64_t1_a6/times.csv
```
3 frames × baseline/V1/V2 × 1, 2, 4, 8, 16 cores × 3 repeats → `times.csv` (the baseline at 1 core only); `summarize.py` prints medians, speedup over 1 core, V2-vs-V1, and speedup over the baseline, and saves `summary.csv` + `speedup.png`. (`scripts/bench.sh` finds the repo by itself. Settings go in front of the command: `VERSIONS="baseline v1 v2"` (the default; any of `baseline v1 v2 v3 v4`; the baseline is timed at the first core count only), `PROCS="1 2 4 8 16"`, `REPS=3`, `OPTS="tau0=0.25"` (settings passed to every program), and `IMGS=folder` (where the three test images are; default `test_imgs/`), or `FRAMES="label:path …"` for other images, where path is a `.ppm` file or a frame folder with `gaze.csv` next to it.)
**Tells you:** how well each version uses more cores, and which is faster.
**Our result:** on 16 cores V1 reaches about 15× speedup and V2 about 11×. V1 is faster on every frame (city: 2.6 s vs 4.8 s).

**After that run, the baseline was rewritten and V1, V2 and the tokenizer were sped up (`Int.quot`, section 7), so all of these numbers must be measured again.** One core, on a laptop (Apple M5), the three test images, median of 3, tree + tokens in ms:

| image | settings | **baseline** | V1 | V2 |
|---|---|---|---|---|
| look (1408²) | default | **14** | **14** | 19 |
| space (14528 × 8384) | default | **953** | 972 | 1264 |
| big (24576 × 16384) | default | **3159** | 3423 | 4731 |
| look | `tau0=0.25` | **15** | 22 | 21 |
| space | `tau0=0.25` | **979** | 1441 | 1405 |
| big | `tau0=0.25` | **3361** | 4199 | 4990 |

The baseline is the fastest on one core, or tied with V1 on calm images; on busy ones it takes 20–30% less time than the faster of V1 and V2, because it reads every pixel once and keeps each tile's histograms in a few KB. The old baseline was about 2.3× slower than this one (big, default: 7359 ms). In the tree step alone V1 is a little faster than the baseline on calm images (big, default: 1029 vs 1145 ms); the baseline makes it up in the token step, where it averages each box directly instead of going through the general tokenizer.

### 5.2 Is it the grain? (V2, grain 16 vs 1024)
```bash
sed 's/^val grain = 16 /val grain = 1024 /' src/v2.sml > src/v2g.sml       # grain is still a constant, so this one needs a copy
sed 's/^v2.sml/v2g.sml/' src/v2.mlb > src/v2g.mlb
mpl -default-type int64 -default-type word64 -output v2g src/v2g.mlb
F=test_imgs/big.ppm
for v in v2 v2g v2 v2g; do echo -n "$v: "; ./$v @mpl procs 16 -- $F /dev/null 7372 8192; done
```
**Tells you:** whether V2 is slow because its parallel tasks are too small.
**Our result:** no — 4.0–4.2 s either way.

### 5.3 Why V1 wins: how busy is the image? (`tau0` 1.0 / 0.5 / 0.25)
```bash
F=test_imgs/big.ppm
for t in 0.5 0.25; do for p in 1 16; do for v in v1 v2 v1 v2; do
  echo -n "tau0 $t procs $p $v: "; ./$v @mpl procs $p -- $F /dev/null 7372 8192 tau0=$t
done; done; done 2>&1 | tee tau_test.log
```
**Tells you:** whether V1 vs V2 depends on how much the tree splits. V1 re-reads pixels at every level it splits through (cost grows with splitting); V2 always does the same full pass plus big histogram arrays (cost is flat).
**Our result** (city, 1 core, tree time): `tau0` 1.0 → V1 29 s / V2 42 s; 0.5 → 38 / 43; 0.25 (1.4 M leaves) → 58 / **43, V2 wins**. On 16 cores they almost tie (3.8 / 4.1 s): V2 scales worse, probably because its arrays live in main memory shared by all cores (a hypothesis; not profiled). At the default settings 93% of the city's tiles never split, which is why V1 wins there.

### 5.4 How deep can we go? (`s_min`/`s_max` 8–64 vs 4–128)
```bash
G=test_imgs/look.ppm; C=test_imgs/big.ppm
DEEP="s_min=4 s_max=128"
./v1 @mpl procs 16 -- $G /tmp/$USER/v1.bin 785 662                      # pictures
./v1 @mpl procs 16 -- $G /tmp/$USER/v1_deep.bin 785 662 $DEEP
python scripts/render_quadtree.py $G /tmp/$USER/v1_deep.bin results/slides/depth_deep.png 785 662
for d in "" "$DEEP" "" "$DEEP" "" "$DEEP"; do                            # time
  echo -n "[$d] "; ./v1 @mpl procs 16 -- $C /dev/null 7372 8192 $d; done
```
(`s_max=128` needs sides that are multiples of 128: the glasses and city frames work, Webb doesn't.)
**Tells you:** what a deeper tree buys and costs.
**Our result:** deeper = sharper around the gaze and chunkier elsewhere. Glasses: 1,678 → 3,085 pieces (11 → 14 ms). City: 104,784 → 31,944 pieces (big boring areas merge into 128 px squares) in about the same time (1.8 → 1.9 s).

### 5.5 What does the gaze buy? (gaze off vs on)
```bash
G=test_imgs/look.ppm
./v2 @mpl procs 16 -- $G /tmp/$USER/nogaze.bin -1 -1
./v2 @mpl procs 16 -- $G /tmp/$USER/gaze.bin 785 662
python scripts/render_quadtree.py $G /tmp/$USER/nogaze.bin results/slides/loc5_nogaze.png
```
**Tells you:** how many tokens knowing where you look saves, with everything else fixed.
**Our result:** 8,197 → 1,678 pieces (about 5× fewer), same speed. A uniform 8 px grid would be 30,976.

### 5.6 Does a VLM still understand the image?
```bash
# 1. three upright images per frame + token counts
#    a more compressed setting: pieces 16-128 px (s_min=16 s_max=128), 14 px patches (llava)
#    arguments with "=" are passed on to the program
python scripts/make_vlm_set.py ./v2 llava data/frames/loc5_script4_seq6_rec1 results/vlm_set \
       frame_000030 frame_000120 frame_000240 frame_000360 frame_000480 s_min=16 s_max=128
# 2. questions: 2 about where the person looks + 2 about the background, per frame
python scripts/ask_vlm.py template results/vlm_set        # then fill in results/vlm_set/questions.csv (ours is in the repo)
# 3. ask the VLM (put your token in HF_TOKEN in ask_vlm.py, or: export HF_TOKEN=hf_...; don't commit it)
python scripts/ask_vlm.py ask results/vlm_set              # 60 requests → answers.csv
# 4. fill the "score" column of answers.csv (1 / 0.5 / 0), then
python scripts/ask_vlm.py summarize results/vlm_set
```
The three versions: **full** (about 10,201 tokens at 14 px), **foveated** (ours, one token per leaf), and **uniform** (the same number of tokens as ours, spread evenly). Each image goes to the model in a fresh request with one question. We used `Qwen/Qwen3-VL-30B-A3B-Instruct` (set `MODEL` in `ask_vlm.py`; pick one your account's providers serve).
**Tells you:** whether foveation keeps the information the model needs where the person is looking.
**Our result** (`results/vlm_set/answers.csv`, scored by hand):

| | avg tokens | gaze questions | background questions |
|---|---|---|---|
| full | 10,201 | 95% | 100% |
| foveated (ours) | 552 (18× fewer) | 95% | 70% |
| uniform, same budget | 560 | 95% | 70% |

The model receives every version as a same-size image, so this measures **information kept**, not an actual speedup inside the model (that needs a variable-patch encoder, as in QLIP or APT). Our gaze questions were about large objects, so they don't separate foveated from uniform; questions about fine detail at the gaze would.

### 5.7 Experimental: V3 and V4 (not in the report)

These two still build, run and give the results below, but they are side experiments, not part of the report. V4's numbers come from an older run; we have not re-timed it.

**V4: two gaze points**
```bash
./v4 @mpl procs 16 -- $G /dev/null 785 662                                # check: must print leaves 1678 (= V1)
./v4 @mpl procs 16 -- $G /tmp/$USER/two_gaze.bin 785 662 408 612          # phone + TV
python scripts/render_quadtree.py $G /tmp/$USER/two_gaze.bin results/slides/two_gaze.png
C=test_imgs/big.ppm                                  # time: 1 vs 2 gazes
for g in "7372 8192" "7372 8192 17000 6000" "7372 8192" "7372 8192 17000 6000"; do
  echo -n "[$g] "; ./v4 @mpl procs 16 -- $C /dev/null $g; done
```
**Tells you:** the cost of a second sharp region.
**Our result:** 2,137 pieces vs 1,678 for one gaze (+27%, still about 4× fewer than gaze off); no measurable extra time.

**V3: segmentation**
```bash
./v3 @mpl procs 16 -- $G /tmp/$USER/regions.bin 785 662
python scripts/render_regions.py $G /tmp/$USER/regions.bin results/regions.png
./v3 @mpl procs 16 -- $G /tmp/$USER/regions.bin 785 662 delta=0.5     # fewer, bigger regions
```
**Tells you:** whether the quadtree's histograms are enough to group the image into regions (walls, table, objects). Tune `delta=`: more tiny regions → raise it; everything one blob → lower it. In `bench.sh`, V3 is timed as split + merge; the merge (label propagation, up to hundreds of rounds) dominates.

---

## 6. File formats

**V1 / V2 / baseline output** (and V4's; 32-bit little-endian ints):
```
header:    w, h, c, numLeaves, P
per leaf:  x, y, s, then P·P·c bytes (pixel by pixel, row by row, channels together)
```
Leaves are in tile order (row by row), Z-order inside each tile.

**V3 output** (experimental): `w, h, numLeaves, numRegions`, then `x, y, s, label` per leaf (label = smallest leaf id in the region).

**`bench.sh` → `times.csv`:** `version,image,procs,rep,leaves,step1_ms,step2_ms` (step1/step2 = tree/tokens for V1/V2, split/merge for V3). Times exclude reading the image and writing the output.

---

## 7. Gotchas

- **Time the standalone `./v1` … `./v4`, not `./main`.** The same code is 2–4× slower in the tree step when every version is compiled into one binary (the compiler optimizes shared code less). Outputs are identical either way, so `./main` is fine for checking.
- **`div` is slow in a hot loop; use `Int.quot` for numbers that can't be negative.** `div` rounds toward minus infinity, so mpl compiles it to a call to a shared routine; `Int.quot` (rounds toward zero, the same answer for numbers ≥ 0) is one machine division. `Image.bright`, V1, V2, the baseline and the tokenizer all use `Int.quot` in their per-pixel and per-byte arithmetic; on one core that made the baseline's tree step about 4× faster (359 → 86 ms on an 8192 × 4096 city frame) and V1's about 2.4× (big: 2479 → 1029 ms). Outputs are byte-identical either way. V3 and V4 still compute their histogram bin with `div`.
- **Build with `make`.** If you call `mpl` yourself, compile the `.mlb`, not the `.sml` — otherwise `Undefined structure: ForkJoin`, `Tokenizer` or `Image`.
- **Settings go after the gaze**, as `key=value`. The old positional VLM name (`… 785 662 llava`) is now an error: write `r=llava`.
- **`grain` means pixels in V1/V4 and nodes in V2/V3** (see section 3).
- **`gaze.csv` files have Windows line endings** (`\r`). The latest `bench.sh`/`render.sh` strip them; if a script prints a garbled line like `)= loc5 …`, or you parse the files yourself, strip `\r` (e.g. `tr -d '\r'`).
- **Huge frames:** above about 700 M pixels a byte index no longer fits in 32 bits. The `Makefile` already compiles with `-default-type int64`; keep it if you call `mpl` yourself.
- **`/tmp` on `crunchy1` can be wiped** on reboot: regenerate the city frame with `gen_big_frame.py` if it's gone.
- **Timings on a shared machine:** check `uptime` before benchmarking; alternate versions in the same loop (as the commands above do) so both see the same load.
