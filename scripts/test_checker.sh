#!/usr/bin/env bash
# test_checker.sh -- does ./main checker accept correct outputs and reject broken ones?
#
# usage:   make && scripts/test_checker.sh
#
# 1. Correct outputs: the baseline, V1 and V2 on a synthetic color image, a synthetic gray image and
#    test_imgs/look.ppm (if it is there), gaze on and off, under several settings. The three outputs
#    must be byte-identical (cmp) and the checker must print PASS.
# 2. Broken outputs: V1's output (or a hand-made file) with one thing wrong, or checked with the wrong
#    settings. The checker must print FAIL, and the error must name the right problem.
#
# Needs ./main (make) and perl. Makes its own test files in a temporary folder and deletes them.
# Prints one line per case; exits 1 if any case does not do what it should.

set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MAIN=$ROOT/main
[ -x "$MAIN" ] || { echo "build ./main first: make"; exit 1; }
T=$(mktemp -d "${TMPDIR:-/tmp}/test_checker.XXXXXX")
trap 'rm -rf "$T"' EXIT

ok=0; wrong=0
report() {   # report OK|WRONG label output
  if [ "$1" = OK ]; then ok=$((ok + 1)); printf '  ok     %s\n' "$2"
  else wrong=$((wrong + 1)); printf '  WRONG  %s\n' "$2"; printf '%s\n' "$3" | sed 's/^/           | /'; fi
}

# ---------------- test images (perl, deterministic) ----------------
# syn.ppm: 512 x 384 color. Left: smooth gradient (never splits); middle: stripes; right: noise.
# gray.pgm: 256 x 256 gray, the same idea. flat.pgm: 64 x 64, one gray value.
perl -e '
  my ($w, $h, $seed) = (512, 384, 7);
  sub rnd { $seed = ($seed * 1103515245 + 12345) % 2147483648; return $seed >> 16 }
  print "P6\n$w $h\n255\n";
  for my $y (0 .. $h - 1) { for my $x (0 .. $w - 1) {
    my @p;
    if    ($x < 192) { @p = (int($x * 255 / 191), int($y * 255 / 383), 128) }
    elsif ($x < 352) { my $v = (int($x / 4) + int($y / 6)) % 2 ? 230 : 20; @p = ($v, $v, 255 - $v) }
    else             { @p = (rnd() % 256, rnd() % 256, rnd() % 256) }
    print pack("C3", @p) } }' > "$T/syn.ppm"
perl -e '
  my ($w, $h, $seed) = (256, 256, 11);
  sub rnd { $seed = ($seed * 1103515245 + 12345) % 2147483648; return $seed >> 16 }
  print "P5\n$w $h\n255\n";
  for my $y (0 .. $h - 1) { for my $x (0 .. $w - 1) {
    print pack("C", $x < 128 ? $y : ($y < 128 ? rnd() % 256 : (int($x / 3) % 2) * 255)) } }' > "$T/gray.pgm"
perl -e 'print "P5\n64 64\n255\n", chr(128) x (64 * 64)' > "$T/flat.pgm"

# ---------------- 1. correct outputs ----------------
echo "1. correct outputs: baseline = V1 = V2 (cmp), and the checker says PASS"
IMAGES="$T/syn.ppm:200:150 $T/gray.pgm:100:60"
[ -f "$ROOT/test_imgs/look.ppm" ] && IMAGES="$IMAGES $ROOT/test_imgs/look.ppm:785:662"
SETTINGS=("" "tau0=0.25" "alpha=0" "s_min=4 s_max=128" "bins=32 r=llava" "r=qwen2vl" "s_min=4 r=16")

for entry in $IMAGES; do
  IFS=: read -r img gx gy <<< "$entry"
  for gaze in "$gx $gy" ""; do
    for opts in "${SETTINGS[@]}"; do
      label="$(basename "$img")  gaze [${gaze:-off}]  ${opts:-defaults}"
      for v in baseline v1 v2; do
        "$MAIN" "$v" "$img" "$T/$v.bin" $gaze $opts > /dev/null 2>&1 || true
      done
      if ! cmp -s "$T/v1.bin" "$T/v2.bin" || ! cmp -s "$T/v1.bin" "$T/baseline.bin"; then
        report WRONG "$label" "baseline, V1 and V2 outputs differ"; continue
      fi
      out=$("$MAIN" checker "$img" "$T/v1.bin" $gaze $opts 2>&1)
      if [ $? -eq 0 ] && printf '%s\n' "$out" | grep -qx PASS; then report OK "$label"
      else report WRONG "$label" "$out"; fi
    done
  done
done

# ---------------- 2. broken outputs ----------------
echo
echo "2. broken outputs: the checker says FAIL and names the problem"

# expect_fail label "expected message" checker-args...
expect_fail() {
  local label=$1 want=$2; shift 2
  local out code
  out=$("$MAIN" checker "$@" 2>&1); code=$?
  if [ $code -ne 0 ] && printf '%s\n' "$out" | grep -q '^FAIL' && printf '%s\n' "$out" | grep -qF "$want"; then
    report OK "$label  ->  $(printf '%s\n' "$out" | grep -F "$want" | head -1 | sed 's/^ *//')"
  else report WRONG "$label (expected FAIL with \"$want\")" "$out"; fi
}

# edit FILE OUT 'perl code on $_ (the whole file as a string)'
edit() { perl -0777 -e 'local $_ = <STDIN>; '"$3"'; print' < "$1" > "$2"; }

S="$T/syn.ppm"; G="200 150"
"$MAIN" v1 "$S" "$T/good.bin" $G > /dev/null
REC=24                       # bytes per leaf: x, y, s (12) + 2 * 2 * 3 token bytes

# a flat 64 px tile split into four 32 px leaves: header 64,64,1,4,2 then the leaves in Z-order
perl -e 'print pack("V5", 64, 64, 1, 4, 2);
         print pack("V3", @$_), chr(128) x 4 for [0,0,32], [32,0,32], [0,32,32], [32,32,32]' > "$T/flatsplit.bin"
expect_fail "flat tile split into four"            "rule says keep it whole"   "$T/flat.pgm" "$T/flatsplit.bin"

expect_fail "checked with a lower tau0"            "should have been split"    "$S" "$T/good.bin" $G tau0=0.5
expect_fail "checked with a higher tau0"           "rule says keep it whole"   "$S" "$T/good.bin" $G tau0=1.5
expect_fail "checked with another gaze point"      "split"                     "$S" "$T/good.bin" 450 350
expect_fail "checked with gaze off"                "split"                     "$S" "$T/good.bin"
expect_fail "checked with the wrong r"             "header r is not param r=4" "$S" "$T/good.bin" $G r=4
expect_fail "checked against another image"        "header says"               "$T/gray.pgm" "$T/good.bin" $G

edit "$T/good.bin" "$T/b.bin" 'substr($_, 20 + 12 + 3, 1) = chr((ord(substr($_, 35, 1)) + 1) % 256)'
expect_fail "one token byte changed"               "token byte"                "$S" "$T/b.bin" $G

edit "$T/good.bin" "$T/b.bin" 'substr($_, 20, 4) = pack("V", unpack("V", substr($_, 20, 4)) + 1)'
expect_fail "first leaf moved 1 px off its grid"   "bad size or position"      "$S" "$T/b.bin" $G

edit "$T/good.bin" "$T/b.bin" 'my ($a, $b) = (substr($_, 20, '$REC'), substr($_, 20 + '$REC', '$REC'));
                               substr($_, 20, 2 * '$REC') = $b . $a'
expect_fail "first two leaves swapped"             "out of order"              "$S" "$T/b.bin" $G

edit "$T/good.bin" "$T/b.bin" 'substr($_, 20 + '$REC', '$REC') = substr($_, 20, '$REC')'
expect_fail "second leaf replaced by the first"    "overlaps"                  "$S" "$T/b.bin" $G

edit "$T/good.bin" "$T/b.bin" 'substr($_, 12, 4) = pack("V", unpack("V", substr($_, 12, 4)) - 1);
                               substr($_, -'$REC') = ""'
expect_fail "last leaf removed"                    "some pixels not covered"   "$S" "$T/b.bin" $G

edit "$T/good.bin" "$T/b.bin" 'substr($_, -5) = ""'
expect_fail "file cut off"                         "file length does not match" "$S" "$T/b.bin" $G

head -c 10 "$T/good.bin" > "$T/b.bin"
expect_fail "file shorter than the header"         "shorter than the 20-byte header" "$S" "$T/b.bin" $G

"$MAIN" v3 "$S" "$T/regions.bin" $G > /dev/null 2>&1
expect_fail "a V3 regions file (other format)"     "header"                    "$S" "$T/regions.bin" $G

echo
echo "$ok ok, $wrong wrong"
[ "$wrong" -eq 0 ]
