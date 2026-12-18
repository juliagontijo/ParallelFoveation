(* SeqBaseline.sml: fastest sequential version; the reference for speedup plots
UPDATED ALGORITHM: tile by tile 
 * count_tile  : SINGLE PASS over tile's pixels; one historgram per s_min block
 * merge_up    : parent histogram = sum of 4 children => up to whole tile
 * visit       : top-down DFS with the split rule, reading only those histograms (Z-order output)
 * avg_leaves  : average each leaf's pixels down to r x r 

why tile by tile? all the histograms of a tile fit in a few KB that are reused for the
 next tile => no image-sized histogram arrays to fill and walk 
(note that V2 needs those to share work)

main savings as opposed to the original algorithm come from combining the passes and using 
Int.quot rather than div [expensive] (ok since we are only using positive numbers)

ORIGINAL ALGORITHM
 * calc_small_sq_hist   : histogram for every s_min x s_min block
 * calc_parent_hist     : parent histogram = sum of children
 * pick_leaves          : top-down DFS w/  split rule (Z-order output)
 * avg_leaves           : average each leaf's pixels down to r x r 
 
 to run:  ./(main )baseline frame.ppm out.bin [gx gy] [s_min=8 s_max=64 bins=16 tau0=2.0 alpha=3.0 r=2]*)

structure SeqBaseline = 
struct
    (*define parameters and their types*)
    type parameters = {w: int, h: int, s_min: int, s_max: int, b: int, r: int,
                        tau0: real, alpha: real, gaze: (int * int) option}

    (*define result type*)
    type res = {leafcount: int, xVals: int array, yVals: int array, sizeVals: int array,
                tokens: Word8Array.array}

    (* HELPERS *)
    fun log2 (x : real) = Math.ln x / Math.ln 2.0
    fun intLog2 k = if k <= 1 then 0 else 1 + intLog2 (k div 2)
    fun pow2 l = Word.toInt (Word.<< (0w1, Word.fromInt l))
    (* sequential loop: f lo, f (lo+1), ..., f (hi-1) *)
    fun loop (lo, hi) f = if lo >= hi then () else (f lo; loop (lo + 1, hi) f)
    
    (* ENTROPY *)
    (* precalculate c log c table for entropy, where maxCount <= s_max^2 *)
    fun precalc_c_log maxCount = Array.tabulate (maxCount+1, fn c => 
        if c = 0 then 0.0 else real c * log2 (real c))
    
    (* entropy of the histogram in slots block*bins .. block*bins + bins-1 of h; 
    bins summed in order like V1 => result is bit-for-bit the same *)
    fun entropy (c_log: real array, bins: int, h: int array, block: int, size: int) =
        let
            val myT = real (size*size)
            val start_of_bins = block*bins
            fun bin_sum (curr_bin, acc) = 
                if curr_bin = bins then acc
                else bin_sum (curr_bin+1, acc + Array.sub(c_log, Array.sub(h, start_of_bins + curr_bin)))
        in
            log2 myT - (bin_sum (0, 0.0) / myT)
        end
    
    (* gaze distance: euclidean, gaze to nearest point of the square (0 if inside) *)
    fun gazeDist (gx, gy) (x, y, size) : real =
        (* the gaze point is either below, within, or above our curr square in either dimension*)
        let
            val dx = Int.max(Int.max(x-gx, gx-(x+size-1)), 0)
            val dy = Int.max(Int.max(y-gy, gy-(y+size-1)), 0)
        in
            Math.sqrt(real (dx*dx + dy*dy))
        end

    (* same split threshold as v1's *)
    fun threshold (p: parameters) sq =
        case #gaze p of
          NONE => #tau0 p
        | SOME g => #tau0 p * (1.0 + #alpha p * gazeDist g sq / real (Int.max (#w p, #h p)))
    
    (* TREE: TILE BY TILE (combine passe) *)
    (* returns (leaf count, xs, ys, sizes); arrays can be longer than the count *)

    (* SECOND PASS / MERGE *)

    (* DEPTH FIRST [z-order search], one quadtree per s_max tile, tiles in row-major order*)
    fun pick_leaves (p: parameters) (img: Image.image) (c_log: real array)
            : int * int array * int array * int array =
        let
            val {w, h, s_min, s_max, b, ...} = p
            val c = #c img
            val px = #px img
            val side = s_max div s_min                (* s_min blocks per tile side *)
            val num_levels = intLog2 side + 1         (* level 0 = s_min blocks ... top = the tile *)
            fun dim l = side div pow2 l               (* squares per tile side at level l *)

            (* the histograms of ONE tile, reused for every tile:
               level l is a dim l x dim l grid of squares, row-major, b bins per square *)
            val hist = Vector.tabulate (num_levels, fn l => Array.array (dim l * dim l * b, 0))
            val h_0 = Vector.sub (hist, 0)

            (* the leaves found so far; the arrays double when full *)
            val xs = ref (Array.array (1024, 0))
            val ys = ref (Array.array (1024, 0))
            val sizes = ref (Array.array (1024, 0))
            val count = ref 0
            fun grow a = Array.tabulate (2 * Array.length (!a),
                            fn i => if i < Array.length (!a) then Array.sub (!a, i) else 0)
            fun ret_square (x, y, size) =
                (if !count = Array.length (!xs) then (xs := grow xs; ys := grow ys; sizes := grow sizes)
                 else ();
                 Array.update (!xs, !count, x);
                 Array.update (!ys, !count, y);
                 Array.update (!sizes, !count, size);
                 count := !count + 1)

            (* brightness of the pixel whose first byte is px[i]: same formula as Image.bright,
               but stepping through the bytes instead of recomputing (y*w + x)*c for every pixel. *)
               
            fun byte i = Word8.toInt (Word8Vector.sub (px, i))
            fun bright i = if c = 1 then byte i
                        (* UDPDATE: Int.quot, not div: equal for numbers >= 0; mpl compiles div to a call 
                            to a shared routine and quot to one machine division; prev version had two divisions per pixel
                            => tree step ~4x slower *)
                           else Int.quot (299 * byte i + 587 * byte (i + 1) + 114 * byte (i + 2), 1000)

            (* level 0 of tile (x0, y0): row by row, s_min pixels into each block in turn *)
            fun count_tile (x0, y0) =
                let
                    fun pixels (hb, k, i) =         (* k-th pixel of a block row, bytes from i *)
                        if k = s_min then i
                        else
                            let val j = hb + Int.quot (bright i * b, 256)
                            in Array.update (h_0, j, Array.sub (h_0, j) + 1);
                               pixels (hb, k + 1, i + c)
                            end
                    fun blocks (row_start, bx, i) =  (* block bx of this row *)
                        if bx = side then ()
                        else blocks (row_start, bx + 1, pixels ((row_start + bx) * b, 0, i))
                in
                    Array.modify (fn _ => 0) h_0;
                    loop (0, s_max) (fn r =>
                        blocks ((r div s_min) * side, 0, ((y0 + r) * w + x0) * c))
                end

            (* level l from level l-1: each square's bins are the sums of its 4 children's *)
            fun merge_up l =
                let
                    val n = dim l
                    val child = Vector.sub (hist, l - 1)
                    val parent = Vector.sub (hist, l)
                    fun ch (cy, cx, bin) = Array.sub (child, (cy * 2 * n + cx) * b + bin)
                in
                    loop (0, n) (fn by =>
                        loop (0, n) (fn bx =>
                            loop (0, b) (fn bin =>
                                Array.update (parent, (by * n + bx) * b + bin,
                                    ch (2*by, 2*bx, bin) + ch (2*by, 2*bx + 1, bin)
                                    + ch (2*by + 1, 2*bx, bin) + ch (2*by + 1, 2*bx + 1, bin)))))
                end

            (* recursive dfs: square (bx, by) of level l in tile (x0, y0); children in Z-order *)
            fun visit (x0, y0) (l, bx, by) =
                let
                    val size = s_min * pow2 l
                    val x = x0 + bx * size
                    val y = y0 + by * size
                    (* split rule; short circuit entropy calculations *)
                    val split = l > 0 andalso
                        entropy (c_log, b, Vector.sub (hist, l), by * dim l + bx, size)
                         > threshold p (x, y, size)
                in
                    if split then (visit (x0, y0) (l - 1, 2 * bx, 2 * by);
                                   visit (x0, y0) (l - 1, 2 * bx + 1, 2 * by);
                                   visit (x0, y0) (l - 1, 2 * bx, 2 * by + 1);
                                   visit (x0, y0) (l - 1, 2 * bx + 1, 2 * by + 1))
                    else ret_square (x, y, size)
                end
        in
            loop (0, h div s_max) (fn t_y =>
                loop (0, w div s_max) (fn t_x =>
                    let val (x0, y0) = (t_x * s_max, t_y * s_max)
                    in
                        count_tile (x0, y0);
                        loop (1, num_levels) merge_up;
                        visit (x0, y0) (num_levels - 1, 0, 0)
                    end));
            (!count, !xs, !ys, !sizes)
        end

    (* CREATE TOKENS *)
    (* leaf i owns bytes [i*per, (i+1)*per), per = r*r*c: cell by cell (row-major), then channel, like v1 *)
    fun avg_leaves (p: parameters) (img: Image.image) (num, xs, ys, sizes) : Word8Array.array =
        let
            val {r,  ...} = p
            val c = #c img
            val per = r * r * c
            val tok = Word8Array.array (num * per, 0w0)
        in
            loop (0, num) (fn i =>
                let
                    val x = Array.sub (xs, i)
                    val y = Array.sub (ys, i)
                    val s = Array.sub (sizes, i)
                    val f = s div r
                in
                    if s mod r <> 0 then
                        Word8Vector.appi (fn (j, v) => Word8Array.update (tok, i * per + j, v))
                            (Tokenizer.tokenOf img r (x, y, s))
                    else loop (0, r) (fn t_y =>
                        loop (0, r) (fn t_x =>
                            loop (0, c) (fn ch =>
                                let
                                    val sum = ref 0
                                in
                                    loop (0, f) (fn d_y =>
                                        loop (0, f) (fn d_x =>
                                            sum := !sum + Image.channel img (x + t_x * f + d_x, y + t_y * f + d_y, ch)));
                                    Word8Array.update (tok, i * per + (t_y * r + t_x) * c + ch,
                                       Word8.fromInt (Int.quot (!sum, f * f)))
                                end)))
                end);
            tok
        end

    fun driver (p: parameters) (img: Image.image) : res =
        let
            val c_log = precalc_c_log (#s_max p * #s_max p)
            val (num, xs, ys, sizes) = pick_leaves p img c_log
            val tokens = avg_leaves p img (num, xs, ys, sizes)
        in 
            {leafcount = num, xVals = xs, yVals = ys, sizeVals = sizes, tokens = tokens}
        end

    fun ms (a, b) = LargeInt.toString (Time.toMilliseconds (Time.- (b, a)))

    (* read the frame, run the driver, write v1's .bin format through Image.writeOut *)
    fun main argv =
        let
            val {inFile, outFile, gaze, params = q, ...} = Image.args "baseline" argv
            val img = Image.readImage inFile
            val _ = if #w img mod #s_max q <> 0 orelse #h img mod #s_max q <> 0
                    then raise Fail ("width and height must be multiples of s_max=" ^ Int.toString (#s_max q))
                    else ()
            val p = {w = #w img, h = #h img, s_min = #s_min q, s_max = #s_max q, b = #bins q,
                     r = #r q, tau0 = #tau0 q, alpha = #alpha q, gaze = gaze}
            val c_log = precalc_c_log (#s_max p * #s_max p)
            (* the driver's steps, timed in two parts like v1 and v2: tree, tokens *)
            val t0 = Time.now ()
            val (leafcount, xVals, yVals, sizeVals) = pick_leaves p img c_log
            val t1 = Time.now ()
            val tokens = avg_leaves p img (leafcount, xVals, yVals, sizeVals)
            val t2 = Time.now ()
            val per = #r q * #r q * #c img
            val leaves = Vector.tabulate (leafcount, fn i =>
                            (Array.sub (xVals, i), Array.sub (yVals, i), Array.sub (sizeVals, i)))
            val toks = Array.tabulate (leafcount, fn i =>
                            Word8ArraySlice.vector (Word8ArraySlice.slice (tokens, i * per, SOME per)))
        in
            Image.writeOut outFile img leaves toks (#r q);
            print ("leaves " ^ Int.toString leafcount
                   ^ "  tree " ^ ms (t0, t1) ^ " ms  tokens " ^ ms (t1, t2) ^ " ms\n")
        end
end


(* ---------- smoke test: flat 256x256 image  (./main baseline-test) ----------
 * Entropy is 0 everywhere, so nothing splits: the image is four 128x128 tiles
 * and each one is a single leaf. Expect "leaves: 4". *)
structure SeqBaselineTest =
struct
  fun main (_ : string list) =
  let
    val n = 256
    val img : Image.image = {w = n, h = n, c = 1, px = Word8Vector.tabulate (n * n, fn _ => 0w128)}
    val p = { w = n, h = n, s_min = 8, s_max = 128, b = 32, r = 8,
        tau0 = 1.0, alpha = 1.0, gaze = SOME (100, 100) }
    val res = SeqBaseline.driver p img
  in
    print ("leaves: " ^ Int.toString (#leafcount res) ^ "\n")
  end
end