(* v3.sml -- quadtree split-and-merge segmentation (V3)

   build:  mpl -output v3 v3.mlb
   run:    ./v3 @mpl procs 8 -- in.ppm regions.bin [gx gy]     (gx = -1 turns gaze off)
   view:   python render_regions.py in.ppm regions.bin regions.png

   SPLIT (steps 1-6): exactly v2 -- leaf histograms, merge up, split flags, leaf starts, pack.
   MERGE (steps 7-9): new
     7. leaf map: paint every smin block of the image with the id of the leaf that covers it
     8. label propagation: each leaf starts with its own id as label; in rounds, every leaf
        takes the smallest label among itself and its SIMILAR neighbors, then a shortcut
        step (label[i] := label[label[i]]); repeat until no label changes
     9. write out: every leaf with its region label

   Two neighbors are similar if their brightness histograms are close:
     distance = 1/2 * sum_k | p_k - q_k |      (p, q = histograms divided by pixel count)
   0 = same distribution, 1 = no brightness in common. Merge if distance < mergeDelta.
   A region = a group of leaves connected by similar-neighbor links. *)

(* ---------------- parameters ---------------- *)
val smin  = 8      (* smallest square side, in pixels *)
val smax  = 64     (* tile side = biggest square *)
val bins  = 16     (* histogram bins *)
val tau0  = 1.0    (* entropy bar at the gaze point *)
val alpha = 6.0    (* gaze strength; 0.0 turns gaze off *)
val grain = 16     (* nodes per sequential chunk in parfor *)
val mergeDelta = 0.35   (* max histogram distance for two neighbors to join the same region *)

type image = {w: int, h: int, c: int, px: Word8Vector.vector} (* w = columns, h = rows, c = channels *)

(* ---------------- small helpers ---------------- *)
(* for i = lo to hi - 1 do f i *)
fun loop (lo, hi) f = if lo >= hi then () else (f lo; loop (lo + 1, hi) f)

fun pow (b, e) = if e = 0 then 1 else b * pow (b, e - 1)

(* integer log2 for powers of two: 8 -> 3 (no floating point, so no rounding surprises) *)
fun log2Int n = if n <= 1 then 0 else 1 + log2Int (n div 2)

fun log2 v = Math.ln v / Math.ln 2.0

(* ---------------- get channel ---------------- *)
(* x = column; y = row; k = channel *)
fun channel ({w, c, px, ...} : image) (x, y, k) = Word8.toInt (Word8Vector.sub (px, (y*w + x) * c + k))

(* ---------------- brightness + bins ---------------- *)
fun bin v = v * bins div 256
(* brightness used by the split rule, computed on the fly: no grayscale copy of the image *)
fun bright (img : image) (x, y) =
  if #c img = 1 then channel img (x, y, 0)
  else (299 * channel img (x, y, 0) + 587 * channel img (x, y, 1)
        + 114 * channel img (x, y, 2)) div 1000

(* ---------------- tile layout (does not depend on the image) ---------------- *)
val side          = smax div smin       (* leaf blocks per tile side: 8 *)
val bits          = log2Int side        (* 3 *)
val levels        = bits + 1            (* level 0 = smin blocks ... level bits = whole tiles *)
val leavesPerTile = side * side         (* 64 *)

fun sizeOf lvl  = smin * pow (2, lvl)        (* square side at a level: 8, 16, 32, 64 *)
fun perTile lvl = pow (4, bits - lvl)        (* nodes of a level in one tile: 64, 16, 4, 1 *)

(* z (Z-order position inside a tile) -> (bx, by) in units of that level's square size *)
fun zToXY bits z =
    let
        val binary = Word.fromInt z
        fun bit (w, k) = Word.andb (Word.>> (w, Word.fromInt k), 0w1)
        fun loop (b, x, y) =
            if b = bits then (Word.toInt x, Word.toInt y)
            else
                loop (b+1,
                Word.orb (x, Word.<< (bit (binary, 2*b), Word.fromInt b)),
                Word.orb (y, Word.<< (bit (binary, 2*b + 1), Word.fromInt b)))
    in
        loop (0, 0w0, 0w0)
    end

(* ---------------- entropy ---------------- *)
(* table T[k] = k log2 k, the same table as v1, so both compute bit-identical entropy *)
val T = Vector.tabulate (smax * smax + 1, fn k => if k = 0 then 0.0 else real k * log2 (real k))

(* entropy of node i's histogram, stored in slots bins*i .. bins*i + bins-1 of hist *)
fun entropyAt (hist : int array, i, total) =
  let fun sumT (k, acc) =
        if k = bins then acc
        else sumT (k + 1, acc + Vector.sub (T, Array.sub (hist, i * bins + k)))
  in log2 (real total) - sumT (0, 0.0) / real total end

(* ---------------- 1. read image ---------------- *)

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

fun toInt s = valOf (Int.fromString s)

val (inFile, outFile, gaze) =
  case CommandLine.arguments () of
    [inp, out] => (inp, out, NONE)
  | [inp, out, gx, gy] => (inp, out, if toInt gx < 0 then NONE else SOME (toInt gx, toInt gy))
  | _ => raise Fail "usage: v3 in.ppm out.bin [gx gy]"

val img = readImage inFile

val _ = if #w img mod smax <> 0 orelse #h img mod smax <> 0
        then raise Fail ("width and height must be multiples of " ^ Int.toString smax)
        else ()

(* ---------------- image layout ---------------- *)
val tilesPerRow = #w img div smax
val tilesPerCol = #h img div smax
val numTiles    = tilesPerRow * tilesPerCol
val numLeaves   = numTiles * leavesPerTile

fun numNodes lvl = numTiles * perTile lvl

(* node i of a level -> its square (x, y, s) in pixels *)
fun square lvl i =
  let
    val t = i div perTile lvl               (* which tile *)
    val z = i mod perTile lvl               (* Z position inside the tile *)
    val tx = t mod tilesPerRow              (* tile column *)
    val ty = t div tilesPerRow              (* tile row *)
    val (bx, by) = zToXY (bits - lvl) z
    val s = sizeOf lvl
  in
    (tx * smax + bx * s, ty * smax + by * s, s)
  end

(* ---------------- 2. leaf histograms ---------------- *)
(* one flat array: block i's 16 counts live in slots bins*i .. bins*i + bins-1 *)
fun buildLeafHistogram img =
    let
        val hist = Array.array (numLeaves * bins, 0)
        fun doBlock i =
            let
                val (x0, y0, _) = square 0 i
                fun loop (x,y) =
                    if y >= y0+smin then ()
                    else if x >= x0+smin then loop (x0, y + 1)
                    else
                        let
                            val b = bin (bright img (x, y))
                            val _ = Array.update (hist, i * bins + b, Array.sub (hist, i * bins + b) + 1)
                        in
                            loop (x + 1, y)
                        end
            in
                loop (x0, y0)
            end
    in
        ForkJoin.parfor grain (0, numLeaves) doBlock;
        hist
    end

(* ---------------- 3. merge up ---------------- *)
(* parent j = sum of children 4j .. 4j+3, bin by bin. No pixels are read. *)
fun mergeLevel (child : int array) lvl : int array =
  let
    val n = numNodes lvl
    val parent = Array.array (n * bins, 0)
    fun childBin (c, k) = Array.sub (child, c * bins + k)
    fun doNode j =
      loop (0, bins) (fn k =>
        Array.update (parent, j * bins + k,
          childBin (4*j, k) + childBin (4*j + 1, k) + childBin (4*j + 2, k) + childBin (4*j + 3, k)))
  in
    ForkJoin.parfor grain (0, n) doNode;
    parent
  end

(* histograms of every level: hists[0] = leaves ... hists[levels-1] = tiles.
   Levels run one after another (each reads the one below); the work inside a level is parallel. *)
fun buildPyramid () : int array vector =
  let
    fun up (lvl, below, acc) =
      if lvl = levels then Vector.fromList (rev acc)
      else let val h = mergeLevel below lvl in up (lvl + 1, h, h :: acc) end
    val h0 = buildLeafHistogram img
  in
    up (1, h0, [h0])
  end

(* ---------------- 4. split flags ---------------- *)

(* distance from gaze to nearest point of the square (0 if gaze is inside) -- same as v1 *)
fun dist (gx, gy) (x, y, s) =
  let fun gap (g, lo) = real (Int.max (0, Int.max (lo - g, g - (lo + s - 1))))
  in Math.sqrt (gap (gx, x) * gap (gx, x) + gap (gy, y) * gap (gy, y)) end

(* the bar a square's entropy must clear: tau0 at the gaze, higher further away -- same as v1 *)
fun threshold sq =
  case gaze of
    NONE => tau0
  | SOME g => tau0 * (1.0 + alpha * dist g sq / real (Int.max (#w img, #h img)))

(* flags[lvl][i] = true if node i of that level wants to split *)
fun splitFlags (hists : int array vector) : bool array vector =
  Vector.tabulate (levels, fn lvl =>
    let
      val n = numNodes lvl
      val hist = Vector.sub (hists, lvl)
      val flags = Array.array (n, false)
      fun doNode i =
        let val sq as (_, _, s) = square lvl i
        in Array.update (flags, i, s > smin andalso entropyAt (hist, i, s * s) > threshold sq) end
    in
      ForkJoin.parfor grain (0, n) doNode;
      flags
    end)

(* ---------------- 5. leaf starts, top-down ---------------- *)
(* A node is "reached" if every ancestor split. It is a leaf if it is reached and does not split.
   A leaf at level lvl, index i, covers leaf blocks i * 4^lvl .. (i+1) * 4^lvl - 1.
   We mark its first block: start[i * 4^lvl] = lvl.  Every other block stays ~1.
   Reading start left to right then gives the leaves in v1's order (tiles row by row, Z inside). *)
fun leafStarts (flags : bool array vector) : int array =
  let
    val start = Array.array (numLeaves, ~1)
    fun visit (lvl, reached : bool array) =
      let
        val n = numNodes lvl
        val split = Vector.sub (flags, lvl)
        fun markLeaf i =
          if Array.sub (reached, i) andalso not (Array.sub (split, i))
          then Array.update (start, i * pow (4, lvl), lvl)
          else ()
        val _ = ForkJoin.parfor grain (0, n) markLeaf
      in
        if lvl = 0 then ()
        else
          let
            (* a child is reached if its parent (i div 4) was reached and split *)
            val below = Array.array (numNodes (lvl - 1), false)
            fun reach i = Array.update (below, i,
                            Array.sub (reached, i div 4) andalso Array.sub (split, i div 4))
          in
            ForkJoin.parfor grain (0, numNodes (lvl - 1)) reach;
            visit (lvl - 1, below)
          end
      end
  in
    visit (levels - 1, Array.array (numTiles, true));   (* every tile is reached *)
    start
  end

(* ---------------- 6. pack leaves (scan + filter) ---------------- *)
(* Split start into chunks.  (a) count leaves per chunk in parallel,
   (b) scan the counts to get where each chunk writes, (c) each chunk writes its leaves in parallel. *)
fun pack (start : int array) : (int * int) vector =
  let
    val n = Array.length start
    val chunk = 1024
    val numChunks = (n + chunk - 1) div chunk
    fun range ch = (ch * chunk, Int.min (n, (ch + 1) * chunk))

    (* (a) count *)
    val counts = Array.array (numChunks, 0)
    fun countChunk ch =
      let val (lo, hi) = range ch
          val cnt = ref 0
      in loop (lo, hi) (fn j => if Array.sub (start, j) >= 0 then cnt := !cnt + 1 else ());
         Array.update (counts, ch, !cnt)
      end
    val _ = ForkJoin.parfor 1 (0, numChunks) countChunk

    (* (b) exclusive scan: few chunks (about 30), so a plain sequential loop *)
    val offsets = Array.array (numChunks, 0)
    val total = ref 0
    val _ = loop (0, numChunks) (fn ch =>
              (Array.update (offsets, ch, !total); total := !total + Array.sub (counts, ch)))

    (* (c) write *)
    val out = Array.array (!total, (0, 0))
    fun writeChunk ch =
      let val (lo, hi) = range ch
          val pos = ref (Array.sub (offsets, ch))
          fun put j =
            let val lvl = Array.sub (start, j)
            in if lvl < 0 then ()
               else (Array.update (out, !pos, (lvl, j div pow (4, lvl))); pos := !pos + 1)
            end
      in loop (lo, hi) put end
    val _ = ForkJoin.parfor 1 (0, numChunks) writeChunk
  in
    Array.vector out
  end

(* ================= MERGE: from leaves to regions ================= *)

(* each leaf as (level, index in that level); and its square in pixels *)
type leaf = int * int

(* ---------------- 7. leaf map ---------------- *)
(* the image as a grid of smin blocks, row by row; owner[b] = which leaf covers block b *)
val gw = #w img div smin
val gh = #h img div smin

fun leafMap (leaves : leaf vector) : int array =
  let
    val owner = Array.array (gw * gh, ~1)
    fun paint i =
      let
        val (lvl, idx) = Vector.sub (leaves, i)
        val (x, y, s) = square lvl idx
        val (bx0, by0, k) = (x div smin, y div smin, s div smin)   (* leaf = k x k blocks *)
      in
        loop (by0, by0 + k) (fn by => loop (bx0, bx0 + k) (fn bx => Array.update (owner, by * gw + bx, i)))
      end
  in
    ForkJoin.parfor 1 (0, Vector.length leaves) paint;    (* leaves never overlap: no two tasks write the same block *)
    owner
  end

(* call f on the leaf id of every block just outside leaf i's four sides (repeats are fine) *)
fun appNeighbors (leaves : leaf vector) owner i f =
  let
    val (lvl, idx) = Vector.sub (leaves, i)
    val (x, y, s) = square lvl idx
    val (bx0, by0, k) = (x div smin, y div smin, s div smin)
    fun at (bx, by) = f (Array.sub (owner, by * gw + bx))
  in
    if by0 > 0       then loop (bx0, bx0 + k) (fn bx => at (bx, by0 - 1)) else ();   (* above *)
    if by0 + k < gh  then loop (bx0, bx0 + k) (fn bx => at (bx, by0 + k)) else ();   (* below *)
    if bx0 > 0       then loop (by0, by0 + k) (fn by => at (bx0 - 1, by)) else ();   (* left  *)
    if bx0 + k < gw  then loop (by0, by0 + k) (fn by => at (bx0 + k, by)) else ()    (* right *)
  end

(* ---------------- similarity ---------------- *)
(* histogram distance between two leaves: 1/2 * sum_k | p_k - q_k |  (0 = same, 1 = disjoint) *)
fun histDist (hists : int array vector) (leaves : leaf vector) (a, b) =
  let
    val (la, ia) = Vector.sub (leaves, a)
    val (lb, ib) = Vector.sub (leaves, b)
    val (na, nb) = (real (sizeOf la * sizeOf la), real (sizeOf lb * sizeOf lb))   (* pixel counts *)
    val (ha, hb) = (Vector.sub (hists, la), Vector.sub (hists, lb))
    fun p k = real (Array.sub (ha, ia * bins + k)) / na
    fun q k = real (Array.sub (hb, ib * bins + k)) / nb
    fun sum (k, acc) = if k = bins then acc else sum (k + 1, acc + Real.abs (p k - q k))
  in
    0.5 * sum (0, 0.0)
  end

(* ---------------- 8. label propagation ---------------- *)

(* true if a and b differ anywhere: a parallel divide-and-conquer reduction (an "or" over i) *)
fun anyDiff (a : int array, b : int array) (lo, hi) =
  if hi - lo <= 1024 then
    let fun go i = i < hi andalso (Array.sub (a, i) <> Array.sub (b, i) orelse go (i + 1))
    in go lo end
  else
    let val mid = (lo + hi) div 2
        val (l, r) = ForkJoin.par (fn () => anyDiff (a, b) (lo, mid), fn () => anyDiff (a, b) (mid, hi))
    in l orelse r end

fun regions (hists : int array vector) (leaves : leaf vector) : int array * int =
  let
    val n = Vector.length leaves
    val owner = leafMap leaves
    fun similar (a, b) = histDist hists leaves (a, b) < mergeDelta

    (* one round: every leaf takes the smallest label of itself and its similar neighbors.
       Each task writes only its own slot of next, and only reads label: no races. *)
    fun step (label : int array) : int array =
      let
        val next = Array.array (n, 0)
        fun doLeaf i =
          let val best = ref (Array.sub (label, i))
          in
            appNeighbors leaves owner i (fn j =>
              if j <> i andalso Array.sub (label, j) < !best andalso similar (i, j)
              then best := Array.sub (label, j) else ());
            Array.update (next, i, !best)
          end
        val _ = ForkJoin.parfor grain (0, n) doLeaf

        (* shortcut: jump to my label's label (it is in the same region, and never bigger) *)
        val jumped = Array.array (n, 0)
        val _ = ForkJoin.parfor grain (0, n) (fn i =>
                  Array.update (jumped, i, Array.sub (next, Array.sub (next, i))))
      in
        jumped
      end

    fun repeat (label, rounds) =
      let val label' = step label
      in if anyDiff (label, label') (0, n) then repeat (label', rounds + 1) else (label', rounds) end

    val start = Array.array (n, 0)
    val _ = ForkJoin.parfor grain (0, n) (fn i => Array.update (start, i, i))   (* own id *)
  in
    repeat (start, 1)
  end

(* ---------------- 9. output ---------------- *)

fun i32 i = Word8Vector.fromList (List.map Word8.fromInt [i, i div 256, i div 65536, i div 16777216])

(* header w, h, numLeaves, numRegions; then per leaf: x, y, s, label *)
fun writeOut file (leaves : leaf vector) (label : int array) numRegions =
  let
    val out = BinIO.openOut file
    fun put v = BinIO.output (out, v)
    fun putLeaf (i, (lvl, idx)) =
      let val (x, y, s) = square lvl idx
      in List.app (put o i32) [x, y, s, Array.sub (label, i)] end
  in
    List.app (put o i32) [#w img, #h img, Vector.length leaves, numRegions];
    Vector.appi putLeaf leaves;
    BinIO.closeOut out
  end

(* ---------------- main ---------------- *)

fun timeMs f =
  let val t0 = Time.now ()
      val result = f ()
  in (result, LargeInt.toString (Time.toMilliseconds (Time.- (Time.now (), t0)))) end

val ((hists, leaves), splitMs) = timeMs (fn () =>
  let
    val hists  = buildPyramid ()          (* steps 2 + 3 *)
    val flags  = splitFlags hists         (* step 4 *)
    val starts = leafStarts flags         (* step 5 *)
  in
    (hists, pack starts)                  (* step 6 *)
  end)

val ((label, rounds), mergeMs) = timeMs (fn () => regions hists leaves)    (* steps 7 + 8 *)

(* a region's label is the smallest leaf id in it, so the regions are the leaves with label = own id *)
val numRegions = Vector.foldli (fn (i, _, acc) => if Array.sub (label, i) = i then acc + 1 else acc) 0 leaves

val _ = writeOut outFile leaves label numRegions

val _ = print ("leaves " ^ Int.toString (Vector.length leaves)
               ^ "  regions " ^ Int.toString numRegions
               ^ "  rounds " ^ Int.toString rounds
               ^ "  split " ^ splitMs ^ " ms  merge " ^ mergeMs ^ " ms\n")
