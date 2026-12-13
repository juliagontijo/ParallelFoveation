(* v1.sml -- naive top-down parallel quadtree tokenizer (MaPLe)

   build:  mpl -output v1 v1.mlb      (v1.mlb pulls in the ForkJoin library and tokenizer.sml) 
   run:    ./v1 @mpl procs 8 -- frame.ppm out.bin [gx gy [vlm]]   (gx gy = -1 -1 means no gaze)
             vlm = tiny (default, 2x2 tokens) | llava | paligemma | qwen2vl | a patch size like 16

   Input : binary PPM (P6, color) or PGM (P5, gray). Width and height must be multiples of s_max.
           (Aria RGB is 1408 x 1408 = 22 x 22 tiles of 64.)
   Output: [w, h, c, numLeaves, P]  then per leaf  [x, y, s, P*P*c patch bytes]   (see tokenizer.sml)
           (ints are 32-bit little-endian; tiles in row-major order, Z-order inside a tile)
*)

structure V1 =
struct

(* ---------------- parameters ---------------- *)

val s_min  = 8        (* smallest square side *)
val s_max  = 64       (* tile side: the image is a grid of these, each one its own quadtree *)
val bins  = 16       (* histogram bins *)
val tau0  = 1.0      (* base entropy threshold, in bits (max is log2 bins) *)
val alpha = 6.0      (* gaze strength; 0.0 turns gaze off *)
val grain = 4096     (* pixels: below this, count sequentially *)

(* sequential loop: f lo, f (lo+1), ..., f (hi-1) *)
fun loop (lo, hi) f = if lo >= hi then () else (f lo; loop (lo + 1, hi) f)

(* ---------------- input image + output ---------------- *)

type image = Image.image (* row-major, c channels *)     
val channel = Image.channel
val bright = Image.bright
val writeOut = Image.writeOut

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
val T = Vector.tabulate (s_max * s_max + 1, fn k => if k = 0 then 0.0 else real k * log2 (real k))

fun entropy hist total =
  log2 (real total) - Array.foldl (fn (k, acc) => acc + Vector.sub (T, k)) 0.0 hist / real total

(* ---------------- split rule ---------------- *)

(* distance from gaze to nearest point of the square (0 if gaze is inside) *)
fun dist (gx, gy) (x, y, s) =
  let fun gap (g, lo) = real (Int.max (0, Int.max (lo - g, g - (lo + s - 1))))
  in Math.sqrt (gap (gx, x) * gap (gx, x) + gap (gy, y) * gap (gy, y)) end

fun threshold img gaze sq =
  case gaze of
    NONE => tau0
  | SOME g => tau0 * (1.0 + alpha * dist g sq / real (Int.max (#w img, #h img)))

fun busy img gaze sq =
  let val (_, _, s) = sq
  in entropy (histogram img sq) (s * s) > threshold img gaze sq end

(* ---------------- V1: top-down recursion ---------------- *)

(* every square here is <= s_max, so the split rule is just: big enough and busy *)
fun build img gaze (sq as (_, _, s)) : (int * int * int) list =
  if s > s_min andalso busy img gaze sq then splitPar img gaze sq
  else [sq]

and splitPar img gaze (x, y, s) =
  let
    val h = s div 2
    val ((a, b), (c, d)) =
      ForkJoin.par (fn () => ForkJoin.par (fn () => build img gaze (x, y, h),
                                           fn () => build img gaze (x + h, y, h)),
                    fn () => ForkJoin.par (fn () => build img gaze (x, y + h, h),
                                           fn () => build img gaze (x + h, y + h, h)))
  in
    a @ b @ c @ d      (* TL, TR, BL, BR  =>  leaves come out in Z-order *)
  end

(* the image is a cols x rows grid of s_max tiles: build them all in parallel *)
fun buildTiles (img : image) gaze =
  let
    val cols = #w img div s_max
    val rows = #h img div s_max
    fun tile i = build img gaze ((i mod cols) * s_max, (i div cols) * s_max, s_max)
    fun range (lo, hi) =
      if hi - lo = 1 then tile lo
      else let val mid = (lo + hi) div 2
               val (a, b) = ForkJoin.par (fn () => range (lo, mid), fn () => range (mid, hi))
           in a @ b end
  in range (0, cols * rows) end

(* ---------------- tokens ---------------- *)

(* r x r average pooling of one leaf, every channel kept: bytes ordered cell by cell, then channel *)
fun tokenOf (img : image) (x, y, s) : Word8Vector.vector =
  let
    val c = #c img
    val q = s div r
    fun avg j =
      let val (k, ch) = (j div c, j mod c)
          val (u, v) = (x + (k mod r) * q, y + (k div r) * q)
          val sum = ref 0
      in
        loop (v, v + q) (fn yy => loop (u, u + q) (fn xx => sum := !sum + channel img (xx, yy, ch)));
        Word8.fromInt (!sum div (q * q))
      end
  in Word8Vector.tabulate (r * r * c, avg) end

(* parallel map over the leaves *)
fun tokens img (leaves : (int * int * int) vector) =
  let val out = Array.array (Vector.length leaves, Word8Vector.fromList [])
  in
    ForkJoin.parfor 1 (0, Vector.length leaves)
      (fn i => Array.update (out, i, tokenOf img (Vector.sub (leaves, i))));
    out
  end

(* ---------------- main ---------------- *)

fun toInt s = valOf (Int.fromString s)

fun gazeOf (gx, gy) = if toInt gx < 0 then NONE else SOME (toInt gx, toInt gy)

val (inFile, outFile, gaze, vlm) =
  case CommandLine.arguments () of
    [inp, out]               => (inp, out, NONE, "tiny")
  | [inp, out, gx, gy]       => (inp, out, gazeOf (gx, gy), "tiny")
  | [inp, out, gx, gy, name] => (inp, out, gazeOf (gx, gy), name)
  | _ => raise Fail "usage: v1 in.ppm out.bin [gx gy [vlm]]"

val patch = Tokenizer.patchFor vlm     (* side of every output patch, in pixels *)

val img = readImage inFile
val _ = if #w img mod smax <> 0 orelse #h img mod smax <> 0
        then raise Fail ("width and height must be multiples of " ^ Int.toString smax)
        else ()

val t0 = Time.now ()
val leaves = Vector.fromList (buildTiles img gaze)
val t1 = Time.now ()
val toks = Tokenizer.tokens img patch leaves
val t2 = Time.now ()

val _ = Tokenizer.writeOut outFile img patch leaves toks

fun ms (a, b) = LargeInt.toString (Time.toMilliseconds (Time.- (b, a)))
val _ = print ("leaves " ^ Int.toString (Vector.length leaves)
               ^ "  patch " ^ Int.toString patch
               ^ "  tree " ^ ms (t0, t1) ^ " ms  tokens " ^ ms (t1, t2) ^ " ms\n")
