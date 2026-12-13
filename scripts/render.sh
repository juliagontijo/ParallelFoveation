#!/bin/bash
# render.sh -- one real run of v1, v2, v3 per frame, then pictures. Only needed when settings change.
#
# usage:   scripts/render.sh TAG [vlm]     same TAG as bench.sh; vlm = tiny (default) | llava | paligemma | qwen2vl
# writes:  results/TAG/<frame>_v1.png, _v2.png  (quadtree + patches),  _v3.png  (regions)
#          .bin files go to /tmp/$USER/bins/TAG (they can be large; keeps them out of your home quota)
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

FRAMES="loc5:$ROOT/data/frames/loc5_script4_seq6_rec1
webb:$ROOT/data/frames/webb_cosmic_cliffs
big:/tmp/$USER/frames/big"

gaze_of() { tr -d '\r' < "$1/gaze.csv" | awk -F, '$2 == "frame_000000.ppm" { print $4, $5 }'; }   # tr: drop Windows line ends

for f in $FRAMES; do
  name=${f%%:*}; dir=${f#*:}; ppm=$dir/frame_000000.ppm
  if [ ! -f "$ppm" ]; then echo "skipping $name: $ppm not found"; continue; fi
  read gx gy < <(gaze_of "$dir")
  echo "== $name  (gaze $gx $gy, patches $VLM)"

  "$ROOT"/v1 @mpl procs $P -- "$ppm" "$BINS/${name}_v1.bin" $gx $gy r=$VLM
  "$ROOT"/v2 @mpl procs $P -- "$ppm" "$BINS/${name}_v2.bin" $gx $gy r=$VLM
  "$ROOT"/v3 @mpl procs $P -- "$ppm" "$BINS/${name}_v3.bin" $gx $gy

  if cmp -s "$BINS/${name}_v1.bin" "$BINS/${name}_v2.bin"
  then echo "  check: v1 and v2 outputs are identical"
  else echo "  check: v1 and v2 outputs DIFFER (were they given the same settings?)"
  fi

  python "$ROOT"/scripts/render_quadtree.py "$ppm" "$BINS/${name}_v1.bin" "$OUT/${name}_v1.png" $gx $gy
  python "$ROOT"/scripts/render_quadtree.py "$ppm" "$BINS/${name}_v2.bin" "$OUT/${name}_v2.png" $gx $gy
  python "$ROOT"/scripts/render_regions.py  "$ppm" "$BINS/${name}_v3.bin" "$OUT/${name}_v3.png"
done
echo "pictures in $OUT"
