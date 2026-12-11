(* v1.sml -- naive top-down parallel quadtree tokenizer (MaPLe)

   build:  make (driver in main.mlb)
   run:    ./main @mpl procs 8 -- v1 frame.ppm out.bin [gx gy]      (gx gy = -1 -1 means no gaze)

   Input : binary PPM (P6, color) or PGM (P5, gray). Width and height must be multiples of smax.
           (Aria RGB is 1408 x 1408 = 22 x 22 tiles of 64.)
   Output: [w, h, c, numLeaves, r]  then per leaf  [x, y, s, r*r*c token bytes]
           (ints are 32-bit little-endian; tiles in row-major order, Z-order inside a tile)
*)

structure V1 =
struct

(* ---------------- parameters ---------------- *)

val smin  = 8        (* smallest square side *)
val smax  = 64       (* tile side: the image is a grid of these, each one its own quadtree *)
val bins  = 16       (* histogram bins *)
val tau0  = 2.0      (* base entropy threshold, in bits (max is log2 bins) *)
val alpha = 3.0      (* gaze strength; 0.0 turns gaze off *)
val r     = 2        (* token = r x r average-pooled patch per channel; needs smin >= r *)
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

fun threshold img gaze sq =
  case gaze of
    NONE => tau0
  | SOME g => tau0 * (1.0 + alpha * dist g sq / real (Int.max (#w img, #h img)))

fun busy img gaze sq =
  let val (_, _, s) = sq
  in entropy (histogram img sq) (s * s) > threshold img gaze sq end

(* ---------------- V1: top-down recursion ---------------- *)

(* every square here is <= smax, so the split rule is just: big enough and busy *)
fun build img gaze (sq as (_, _, s)) : (int * int * int) list =
  if s > smin andalso busy img gaze sq then splitPar img gaze sq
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

(* the image is a cols x rows grid of smax tiles: build them all in parallel *)
fun buildTiles (img : image) gaze =
  let
    val cols = #w img div smax
    val rows = #h img div smax
    fun tile i = build img gaze ((i mod cols) * smax, (i div cols) * smax, smax)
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

(* ---------------- output ---------------- *)

fun i32 i = Word8Vector.fromList (List.map Word8.fromInt [i, i div 256, i div 65536, i div 16777216])

fun writeOut file (img : image) leaves toks =
  let val out = BinIO.openOut file
      fun put v = BinIO.output (out, v)
  in
    List.app (put o i32) [#w img, #h img, #c img, Vector.length leaves, r];
    Vector.appi (fn (i, (x, y, s)) =>
                   (List.app (put o i32) [x, y, s]; put (Array.sub (toks, i)))) leaves;
    BinIO.closeOut out
  end

(* ---------------- main ---------------- *)

fun toInt s = valOf (Int.fromString s)
fun ms (a, b) = LargeInt.toString (Time.toMilliseconds (Time.- (b, a)))

fun main args = 
  let
    val (inF, outF, g) = 
      case args of 
        [input, out] => (input, out, NONE)
      | [input, out, gx, gy] => (input, out, if toInt gx < 0 then NONE else SOME (toInt gx, toInt gy))
      | _ => raise Fail "incorrect usage"
    val img = readImage inF
    val _ = if #w img mod smax <> 0 orelse #h img mod smax <> 0
            then raise Fail ("width and height must be multiples of " ^ Int.toString smax)
            else ()

    val t0 = Time.now ()
    val leaves = Vector.fromList (buildTiles img g)
    val t1 = Time.now ()
    val toks = tokens img leaves
    val t2 = Time.now ()

    val _ = writeOut outF img leaves toks
  in 
    print("leaves " ^ Int.toString (Vector.length leaves)
           ^ "  tree " ^ ms (t0, t1) ^ " ms  tokens " ^ ms (t1, t2) ^ " ms\n")
  end
end 