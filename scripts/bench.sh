#!/bin/bash
# bench.sh -- time the baseline, v1 and v2 (or the VERSIONS you name) on every frame at several core counts.
#
# usage:   scripts/bench.sh TAG        TAG names the current settings, e.g. s8-64_t1_a6
# writes:  results/TAG/times.csv     one line per run
#
# Optional settings, given in front of the command (the defaults are below):
#   VERSIONS="baseline v1 v2"   which binaries to time (any of: baseline v1 v2 v3 v4)
#   PROCS="1 2 4 8"             core counts      REPS=5   runs per setting
#   OPTS="tau0=0.25"            settings passed to every program (any key=value from the README)
#   IMGS=/tmp/$USER/test_imgs   folder holding look.ppm, space.ppm, big.ppm and gaze.csv (default: test_imgs/)
#   FRAMES="label:path ..."     frames to use instead. path = a .ppm/.pgm file, or a folder (uses its
#                               frame_000000.ppm); either way gaze.csv must sit next to the frame
# e.g.  VERSIONS="baseline v1 v2" scripts/bench.sh base_v1_v2
#
# Timing runs write to /dev/null (no disk time in the numbers) and use the default "tiny" patches.
# Run it from anywhere after `make versions` (it uses the binaries in the repo root).

TAG=${1:?usage: scripts/bench.sh TAG   (a name for the current settings)}
VERSIONS=${VERSIONS:-"baseline v1 v2"}
PROCS=${PROCS:-"1 2 4 8 16"}   # core counts to try (check `nproc` before going higher)
REPS=${REPS:-3}                # runs per setting; summarize.py takes the median
OPTS=${OPTS:-}                 # key=value settings for every program, e.g. "tau0=0.25"

ROOT=$(cd "$(dirname "$0")/.." && pwd)    # the repo: this script lives in ROOT/scripts
OUT=$ROOT/results/$TAG
mkdir -p "$OUT"

# the three test images (README section 2); gaze.csv in the same folder gives each one's gaze
IMGS=${IMGS:-$ROOT/test_imgs}
FRAMES=${FRAMES:-"look:$IMGS/look.ppm space:$IMGS/space.ppm big:$IMGS/big.ppm"}

# gx gy of frame file $2, read from folder $1's gaze.csv
gaze_of() { tr -d '\r' < "$1/gaze.csv" | awk -F, -v f="$2" '$2 == f { print $4, $5 }'; }   # tr: drop Windows line ends

CSV=$OUT/times.csv
echo "version,image,procs,rep,leaves,step1_ms,step2_ms" > "$CSV"
# step1 / step2 = tree / tokens for baseline, v1, v2, v4;  split / merge for v3

for f in $FRAMES; do
  name=${f%%:*}; path=${f#*:}
  case $path in
    *.ppm|*.pgm) ppm=$path; dir=$(dirname "$path") ;;
    *)           ppm=$path/frame_000000.ppm; dir=$path ;;
  esac
  if [ ! -f "$ppm" ]; then echo "skipping $name: $ppm not found"; continue; fi
  read gx gy < <(gaze_of "$dir" "$(basename "$ppm")")
  if [ -z "$gx" ]; then echo "skipping $name: $(basename "$ppm") not in $dir/gaze.csv"; continue; fi
  echo "== $name  (gaze $gx $gy${OPTS:+, $OPTS})"
  for v in $VERSIONS; do
    if [ ! -x "$ROOT/$v" ]; then echo "  skipping $v: $ROOT/$v not built (make versions)"; continue; fi
    ps=$PROCS
    [ "$v" = baseline ] && ps=${PROCS%% *}    # sequential: one core count is enough
    for p in $ps; do
      for rep in $(seq $REPS); do
        line=$("$ROOT"/$v @mpl procs $p -- "$ppm" /dev/null $gx $gy $OPTS)
        leaves=$(echo "$line" | awk '{ for (i = 1; i < NF; i++) if ($i == "leaves") print $(i + 1) }')
        ms=$(echo "$line" | grep -o '[0-9]* ms' | awk '{ print $1 }' | paste -sd, -)
        echo "$v,$name,$p,$rep,$leaves,$ms" >> "$CSV"
        echo "  $v procs $p rep $rep: $line"
      done
    done
  done
done
echo "wrote $CSV"
