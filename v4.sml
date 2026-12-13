(* v4.sml -- v1 (top-down parallel quadtree tokenizer) with SEVERAL gaze points

   build:  mpl -output v4 v4.mlb      (v4.mlb pulls in the ForkJoin library and tokenizer.sml)
   run:    ./v4 @mpl procs 8 -- frame.ppm out.bin [gx1 gy1 [gx2 gy2 ...]] [vlm]
             no gaze points (or gx = -1) = gaze off; one point = exactly v1
             vlm = tiny (default, 2x2 tokens) | llava | paligemma | qwen2vl | a patch size like 16

   The only change from v1: a square's threshold uses its distance to the NEAREST gaze point,
       tau0 * (1 + alpha * min_k dist(gaze_k, square) / n)
   so every gaze point gets its own sharp region.

   Input : binary PPM (P6, color) or PGM (P5, gray). Width and height must be multiples of smax.
           (Aria RGB is 1408 x 1408 = 22 x 22 tiles of 64.)
   Output: [w, h, c, numLeaves, P]  then per leaf  [x, y, s, P*P*c patch bytes]   (see tokenizer.sml)
           (ints are 32-bit little-endian; tiles in row-major order, Z-order inside a tile)
*)

(* ---------------- parameters ---------------- *)

val smin  = 8        (* smallest square side *)
val smax  = 64       (* tile side: the image is a grid of these, each one its own quadtree *)
val bins  = 16       (* histogram bins *)
val tau0  = 1.0      (* base entropy threshold, in bits (max is log2 bins) *)
val alpha = 6.0      (* gaze strength; 0.0 turns gaze off *)
val grain = 4096     (* pixels: below this, count sequentially *)

(* sequential loop: f lo, f (lo+1), ..., f (hi-1) *)
fun loop (lo, hi) f = if lo >= hi then () else (f lo; loop (lo + 1, hi) f)

(* ---------------- image ---------------- *)

type image = {w : int, h : int, c : int, px : Word8Vector.vector}   (* row-major, c channels *)

fun channel ({w, c, px, ...} : image) (x, y, k) =
  Word8.toInt (Word8Vector.sub (px, (y * w + x) * c + k))

(* brightness used by the split rule, computed on the fly: no grayscale copy of the image *)
fun bright (img : image) (x, y) =
  if #c img = 1 then channel img (x, y, 0)
  else (299 * channel img (x, y, 0) + 587 * channel img (x, y, 1)
        + 114 * channel img (x, y, 2)) div 1000

fun readImage file : image =
  let
    val ins = BinIO.openIn file
    val b = BinIO.inputAll ins before BinIO.closeIn ins
    val pos = ref 0
    fun ch () = Char.chr (Word8.toInt (Word8Vector.sub (b, !pos)))
    fun skip () =
      if Char.isSpace (ch ()) then (pos := !pos + 1; skip ())
      else if ch () = #"#" then (while ch () <> #"\n" do pos := !pos + 1; skip ())
      else ()
    fun token () =
      let val _ = skip ()
          val start = !pos
          val _ = while not (Char.isSpace (ch ())) do pos := !pos + 1
      in Byte.unpackStringVec (Word8VectorSlice.slice (b, start, SOME (!pos - start))) end
    val c = case token () of "P5" => 1 | "P6" => 3 | _ => raise Fail "need binary PGM (P5) or PPM (P6)"
    val w = valOf (Int.fromString (token ()))
    val h = valOf (Int.fromString (token ()))
    val _ = token ()                (* maxval, assumed 255 *)
    val _ = pos := !pos + 1         (* one whitespace byte before pixel data *)
  in
    {w = w, h = h, c = c,
     px = Word8VectorSlice.vector (Word8VectorSlice.slice (b, !pos, SOME (w * h * c)))}
  end

(* ---------------- histogram + entropy ---------------- *)

fun bin v = v * bins div 256

(* histogram of rows y0..y1-1 of square (x, _, s): parallel divide-and-conquer reduction *)
fun histRows img (x, s) (y0, y1) : int array =
  if (y1 - y0) * s <= grain then
    let val cnt = Array.array (bins, 0)
        fun count (xx, yy) = let val k = bin (bright img (xx, yy))
                             in Array.update (cnt, k, Array.sub (cnt, k) + 1) end
    in
      loop (y0, y1) (fn yy => loop (x, x + s) (fn xx => count (xx, yy)));
      cnt
    end
  else
    let val mid = (y0 + y1) div 2
        val (a, b) = ForkJoin.par (fn () => histRows img (x, s) (y0, mid),
                                   fn () => histRows img (x, s) (mid, y1))
    in Array.tabulate (bins, fn k => Array.sub (a, k) + Array.sub (b, k)) end

fun histogram img (x, y, s) = histRows img (x, s) (y, y + s)

fun log2 v = Math.ln v / Math.ln 2.0

(* shared table T[k] = k log2 k, so every version computes bit-identical entropy *)
val T = Vector.tabulate (smax * smax + 1, fn k => if k = 0 then 0.0 else real k * log2 (real k))

fun entropy hist total =
  log2 (real total) - Array.foldl (fn (k, acc) => acc + Vector.sub (T, k)) 0.0 hist / real total

(* ---------------- split rule ---------------- *)

(* distance from gaze to nearest point of the square (0 if gaze is inside) *)
fun dist (gx, gy) (x, y, s) =
  let fun gap (g, lo) = real (Int.max (0, Int.max (lo - g, g - (lo + s - 1))))
  in Math.sqrt (gap (gx, x) * gap (gx, x) + gap (gy, y) * gap (gy, y)) end

(* distance from the square to the NEAREST gaze point *)
fun nearest gazes sq = List.foldl (fn (g, m) => Real.min (dist g sq, m)) Real.posInf gazes

fun threshold img gazes sq =
  case gazes of
    [] => tau0                                         (* gaze off *)
  | _ => tau0 * (1.0 + alpha * nearest gazes sq / real (Int.max (#w img, #h img)))

fun busy img gazes sq =
  let val (_, _, s) = sq
  in entropy (histogram img sq) (s * s) > threshold img gazes sq end

(* ---------------- V1: top-down recursion ---------------- *)

(* every square here is <= smax, so the split rule is just: big enough and busy *)
fun build img gazes (sq as (_, _, s)) : (int * int * int) list =
  if s > smin andalso busy img gazes sq then splitPar img gazes sq
  else [sq]

and splitPar img gazes (x, y, s) =
  let
    val h = s div 2
    val ((a, b), (c, d)) =
      ForkJoin.par (fn () => ForkJoin.par (fn () => build img gazes (x, y, h),
                                           fn () => build img gazes (x + h, y, h)),
                    fn () => ForkJoin.par (fn () => build img gazes (x, y + h, h),
                                           fn () => build img gazes (x + h, y + h, h)))
  in
    a @ b @ c @ d      (* TL, TR, BL, BR  =>  leaves come out in Z-order *)
  end

(* the image is a cols x rows grid of smax tiles: build them all in parallel *)
fun buildTiles (img : image) gazes =
  let
    val cols = #w img div smax
    val rows = #h img div smax
    fun tile i = build img gazes ((i mod cols) * smax, (i div cols) * smax, smax)
    fun range (lo, hi) =
      if hi - lo = 1 then tile lo
      else let val mid = (lo + hi) div 2
               val (a, b) = ForkJoin.par (fn () => range (lo, mid), fn () => range (mid, hi))
           in a @ b end
  in range (0, cols * rows) end

(* ---------------- tokens + output ---------------- *)
(* in tokenizer.sml: every leaf -> one P x P x c patch, shared with v2 *)

(* ---------------- main ---------------- *)

fun toInt s = valOf (Int.fromString s)

(* arguments: in.ppm out.bin, then gaze points as pairs of numbers, then optionally a vlm name *)
val (inFile, outFile, rest) =
  case CommandLine.arguments () of
    inp :: out :: rest => (inp, out, rest)
  | _ => raise Fail "usage: v4 in.ppm out.bin [gx1 gy1 [gx2 gy2 ...]] [vlm]"

(* an odd number of extra arguments means the last one is the vlm name *)
val (numbers, vlm) =
  if length rest mod 2 = 1 then (List.take (rest, length rest - 1), List.last rest)
  else (rest, "tiny")

fun toPairs (gx :: gy :: more) = (toInt gx, toInt gy) :: toPairs more
  | toPairs _ = []

val gazes = List.filter (fn (gx, _) => gx >= 0) (toPairs numbers)   (* gx = -1 means "no gaze" *)

val patch = Tokenizer.patchFor vlm     (* side of every output patch, in pixels *)

val img = readImage inFile
val _ = if #w img mod smax <> 0 orelse #h img mod smax <> 0
        then raise Fail ("width and height must be multiples of " ^ Int.toString smax)
        else ()

val t0 = Time.now ()
val leaves = Vector.fromList (buildTiles img gazes)
val t1 = Time.now ()
val toks = Tokenizer.tokens img patch leaves
val t2 = Time.now ()

val _ = Tokenizer.writeOut outFile img patch leaves toks

fun ms (a, b) = LargeInt.toString (Time.toMilliseconds (Time.- (b, a)))
val _ = print ("gazes " ^ Int.toString (length gazes)
               ^ "  leaves " ^ Int.toString (Vector.length leaves)
               ^ "  patch " ^ Int.toString patch
               ^ "  tree " ^ ms (t0, t1) ^ " ms  tokens " ^ ms (t1, t2) ^ " ms\n")
