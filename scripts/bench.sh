#!/bin/bash
# bench.sh -- time v1, v2, v3 on every frame at several core counts.
#
# usage:   scripts/bench.sh TAG        TAG names the current settings, e.g. s8-64_t1_a6
# writes:  results/TAG/times.csv     one line per run
#
# Timing runs write to /dev/null (no disk time in the numbers) and use the default "tiny" patches.
# Run it from anywhere after `make versions` (it uses the binaries in the repo root).

TAG=${1:?usage: scripts/bench.sh TAG   (a name for the current settings)}
PROCS="1 2 4 8 16"       # core counts to try (check `nproc` before going higher)
REPS=3                   # runs per setting; summarize.py takes the median

ROOT=$(cd "$(dirname "$0")/.." && pwd)    # the repo: this script lives in ROOT/scripts
OUT=$ROOT/results/$TAG
mkdir -p "$OUT"

# name : folder holding frame_000000.ppm and gaze.csv
FRAMES="loc5:$ROOT/data/frames/loc5_script4_seq6_rec1
webb:$ROOT/data/frames/webb_cosmic_cliffs
big:/tmp/$USER/frames/big"

# gx gy of frame_000000.ppm, read from that folder's gaze.csv
gaze_of() { tr -d '\r' < "$1/gaze.csv" | awk -F, '$2 == "frame_000000.ppm" { print $4, $5 }'; }   # tr: drop Windows line ends

CSV=$OUT/times.csv
echo "version,image,procs,rep,leaves,step1_ms,step2_ms" > "$CSV"
# step1 / step2 = tree / tokens for v1 and v2,  split / merge for v3

for f in $FRAMES; do
  name=${f%%:*}; dir=${f#*:}; ppm=$dir/frame_000000.ppm
  if [ ! -f "$ppm" ]; then echo "skipping $name: $ppm not found"; continue; fi
  read gx gy < <(gaze_of "$dir")
  echo "== $name  (gaze $gx $gy)"
  for v in v1 v2 v3; do
    for p in $PROCS; do
      for rep in $(seq $REPS); do
        line=$("$ROOT"/$v @mpl procs $p -- "$ppm" /dev/null $gx $gy)
        leaves=$(echo "$line" | awk '{ for (i = 1; i < NF; i++) if ($i == "leaves") print $(i + 1) }')
        ms=$(echo "$line" | grep -o '[0-9]* ms' | awk '{ print $1 }' | paste -sd, -)
        echo "$v,$name,$p,$rep,$leaves,$ms" >> "$CSV"
        echo "  $v procs $p rep $rep: $line"
      done
    done
  done
done
echo "wrote $CSV"
