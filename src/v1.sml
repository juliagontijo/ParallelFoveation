(* v1.sml -- naive top-down parallel quadtree tokenizer (MaPLe)

   build:  make                       (driver in main.mlb)
   run:    ./main @mpl procs 8 -- v1 frame.ppm out.bin [gx gy] [s_min=8 s_max=64 bins=16 tau0=2.0 alpha=3.0 r=2]
           (gx gy = -1 -1 means no gaze)
   
   
   oldrun:    ./v1 @mpl procs 8 -- frame.ppm out.bin [gx gy [vlm]]   (gx gy = -1 -1 means no gaze)
             vlm = tiny (default, 2x2 tokens) | llava | paligemma | qwen2vl | a patch size like 16

   Input : binary PPM (P6, color) or PGM (P5, gray). Width and height must be multiples of s_max.
           (Aria RGB is 1408 x 1408 = 22 x 22 tiles of 64.)
   Output: [w, h, c, numLeaves, r]  then per leaf  [x, y, s, r*r*c token bytes]   (see tokenizer.sml)
           (ints are 32-bit little-endian; tiles in row-major order, Z-order inside a tile)
*)

structure V1 =
struct

type image = Image.image (* row-major, c channels *)    
type parameters = Image.parameters
val grain = 4096     (* pixels: below this, count sequentially *)

(* sequential loop: f lo, f (lo+1), ..., f (hi-1) *)
fun loop (lo, hi) f = if lo >= hi then () else (f lo; loop (lo + 1, hi) f)

(* ---------------- histogram + entropy ---------------- *)

(* histogram of rows y0..y1-1 of square (x, _, s): parallel divide-and-conquer reduction *)
fun histRows (p: parameters) img (x, s) (y0, y1) : int array =
  if (y1 - y0) * s <= grain then
    let val bins = #bins p
        val cnt = Array.array (bins, 0)
        fun count (xx, yy) = let val k = Int.quot (Image.bright img (xx, yy) * bins, 256)   (* quot: see Image.bright *)
                             in Array.update (cnt, k, Array.sub (cnt, k) + 1) end
    in
      loop (y0, y1) (fn yy => loop (x, x + s) (fn xx => count (xx, yy)));
      cnt
    end
  else
    let val mid = (y0 + y1) div 2
        val (a, b) = ForkJoin.par (fn () => histRows p img (x, s) (y0, mid),
                                   fn () => histRows p img (x, s) (mid, y1))
    in Array.tabulate (#bins p, fn k => Array.sub (a, k) + Array.sub (b, k)) end

fun histogram p img (x, y, s) = histRows p img (x, s) (y, y + s)

fun log2 v = Math.ln v / Math.ln 2.0

(* T[k] = k log2 k for k <= s_max^2, built once per run (same table as SeqBaseline) *)
fun klogTable (p : parameters) =
  Vector.tabulate (#s_max p * #s_max p + 1, fn k => if k = 0 then 0.0 else real k * log2 (real k))

fun entropy T hist total =
  log2 (real total) - Array.foldl (fn (k, acc) => acc + Vector.sub (T, k)) 0.0 hist / real total

(* ---------------- split rule ---------------- *)

(* distance from gaze to nearest point of the square (0 if gaze is inside) *)
fun dist (gx, gy) (x, y, s) =
  let fun gap (g, lo) = real (Int.max (0, Int.max (lo - g, g - (lo + s - 1))))
  in Math.sqrt (gap (gx, x) * gap (gx, x) + gap (gy, y) * gap (gy, y)) end

fun threshold (p: parameters) (img: image) gaze sq =
  case gaze of
    NONE => #tau0 p
  | SOME g => #tau0 p * (1.0 + #alpha p * dist g sq / real (Int.max (#w img, #h img)))

fun busy p T img gaze sq =
  let val (_, _, s) = sq
  in entropy T (histogram p img sq) (s * s) > threshold p img gaze sq end

(* ---------------- V1: top-down recursion ---------------- *)

(* every square here is <= s_max, so the split rule is just: big enough and busy *)
fun build p T img gaze (sq as (_, _, s)) : (int * int * int) list =
  if s > #s_min p andalso busy p T img gaze sq then splitPar p T img gaze sq
  else [sq]

and splitPar p T img gaze (x, y, s) =
  let
    val h = s div 2
    val ((a, b), (c, d)) =
      ForkJoin.par (fn () => ForkJoin.par (fn () => build p T img gaze (x, y, h),
                                           fn () => build p T img gaze (x + h, y, h)),
                    fn () => ForkJoin.par (fn () => build p T img gaze (x, y + h, h),
                                           fn () => build p T img gaze (x + h, y + h, h)))
  in
    a @ b @ c @ d      (* TL, TR, BL, BR  =>  leaves come out in Z-order *)
  end

(* the image is a cols x rows grid of s_max tiles: build them all in parallel *)
fun buildTiles (p: parameters) T (img : image) gaze =
  let
    val s_max = #s_max p
    val cols = #w img div s_max
    val rows = #h img div s_max
    fun tile i = build p T img gaze ((i mod cols) * s_max, (i div cols) * s_max, s_max)
    fun range (lo, hi) =
      if hi - lo = 1 then tile lo
      else let val mid = (lo + hi) div 2
               val (a, b) = ForkJoin.par (fn () => range (lo, mid), fn () => range (mid, hi))
           in a @ b end
  in range (0, cols * rows) end

(* ---------------- main ---------------- *)
fun ms (a, b) = LargeInt.toString (Time.toMilliseconds (Time.- (b, a)))

fun main argv =
  let
    val {inFile, outFile, gaze, params = p, ...} = Image.args "v1" argv
    val img = Image.readImage inFile
    val s_max = #s_max p
    val _ = if #w img mod s_max <> 0 orelse #h img mod s_max <> 0
            then raise Fail ("width and height must be multiples of s_max=" ^ Int.toString s_max)
            else ()
    val T = klogTable p
    val t0 = Time.now ()
    val leaves = Vector.fromList (buildTiles p T img gaze)
    val t1 = Time.now ()
    val toks = Tokenizer.tokens img (#r p) leaves
    val t2 = Time.now ()
  in
    Image.writeOut outFile img leaves toks (#r p);
    print ("leaves " ^ Int.toString (Vector.length leaves)
           ^ "  tree " ^ ms (t0, t1) ^ " ms  tokens " ^ ms (t1, t2) ^ " ms\n")
  end
end