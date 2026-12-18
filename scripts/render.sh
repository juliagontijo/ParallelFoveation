#!/bin/bash
# render.sh -- one real run of v1 and v2 per test image, then pictures. Only needed when settings change.
#
# usage:   scripts/render.sh TAG [vlm]     same TAG as bench.sh; vlm = tiny (default) | llava | paligemma | qwen2vl
# writes:  results/TAG/<image>_v1.png, _v2.png  (quadtree + patches);  with V3=1 also _v3.png (regions)
#          .bin files go to /tmp/$USER/bins/TAG (they can be large; keeps them out of your home quota)
#
# Optional settings, in front of the command (same as bench.sh):
#   IMGS=/tmp/$USER/test_imgs   folder holding look.ppm, space.ppm, big.ppm and gaze.csv (default: test_imgs/)
#   FRAMES="label:path ..."     images to use instead (a .ppm/.pgm file, or a folder with frame_000000.ppm)
#   V3=1                        also run the experimental v3 and draw its regions
#
# Also checks v1 and v2 give byte-identical output (they must, if they get the same settings).
# Run it from anywhere after `make versions`, with the python env active:  source ~/aria_env/bin/activate

TAG=${1:?usage: scripts/render.sh TAG [vlm]}
VLM=${2:-tiny}
P=16                     # cores for these runs (the result does not depend on it)

ROOT=$(cd "$(dirname "$0")/.." && pwd)    # the repo: this script lives in ROOT/scripts
OUT=$ROOT/results/$TAG
BINS=/tmp/$USER/bins/$TAG
mkdir -p "$OUT" "$BINS"

# the three test images (README section 2); gaze.csv in the same folder gives each one's gaze
IMGS=${IMGS:-$ROOT/test_imgs}
FRAMES=${FRAMES:-"look:$IMGS/look.ppm space:$IMGS/space.ppm big:$IMGS/big.ppm"}

# gx gy of frame file $2, read from folder $1's gaze.csv
gaze_of() { tr -d '\r' < "$1/gaze.csv" | awk -F, -v f="$2" '$2 == f { print $4, $5 }'; }   # tr: drop Windows line ends

for f in $FRAMES; do
  name=${f%%:*}; path=${f#*:}
  case $path in
    *.ppm|*.pgm) ppm=$path; dir=$(dirname "$path") ;;
    *)           ppm=$path/frame_000000.ppm; dir=$path ;;
  esac
  if [ ! -f "$ppm" ]; then echo "skipping $name: $ppm not found"; continue; fi
  read gx gy < <(gaze_of "$dir" "$(basename "$ppm")")
  if [ -z "$gx" ]; then echo "skipping $name: $(basename "$ppm") not in $dir/gaze.csv"; continue; fi
  echo "== $name  (gaze $gx $gy, patches $VLM)"

  "$ROOT"/v1 @mpl procs $P -- "$ppm" "$BINS/${name}_v1.bin" $gx $gy r=$VLM
  "$ROOT"/v2 @mpl procs $P -- "$ppm" "$BINS/${name}_v2.bin" $gx $gy r=$VLM
  [ -n "$V3" ] && "$ROOT"/v3 @mpl procs $P -- "$ppm" "$BINS/${name}_v3.bin" $gx $gy

  if cmp -s "$BINS/${name}_v1.bin" "$BINS/${name}_v2.bin"
  then echo "  check: v1 and v2 outputs are identical"
  else echo "  check: v1 and v2 outputs DIFFER (were they given the same settings?)"
  fi

  python "$ROOT"/scripts/render_quadtree.py "$ppm" "$BINS/${name}_v1.bin" "$OUT/${name}_v1.png" $gx $gy
  python "$ROOT"/scripts/render_quadtree.py "$ppm" "$BINS/${name}_v2.bin" "$OUT/${name}_v2.png" $gx $gy
  [ -n "$V3" ] && python "$ROOT"/scripts/render_regions.py "$ppm" "$BINS/${name}_v3.bin" "$OUT/${name}_v3.png"
done
echo "pictures in $OUT"
