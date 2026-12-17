(* algorithm [ran through driver]
 * calc_small_sq_hist   : histogram for every s_min x s_min block
 * calc_parent_hist     : parent histogram = sum of children
 * pick_leaves          : top-down DFS w/  split rule (Z-order output)
 * avg_leaves           : average each leaf's pixels down to r x r 
 
 to run:  ./main baseline frame.ppm out.bin [gx gy] [s_min=8 s_max=64 bins=16 tau0=2.0 alpha=3.0 r=2]*)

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
    fun isPow2 k = k > 0 andalso Word.andb (Word.fromInt k, Word.fromInt (k - 1)) = 0w0
    (* sequential loop: f lo, f (lo+1), ..., f (hi-1) *)
    fun loop (lo, hi) f = if lo >= hi then () else (f lo; loop (lo + 1, hi) f)
    
    (* ENTROPY *)
    (* precalculate c log c table for entropy, where maxCount <= s_max^2 *)
    fun precalc_c_log maxCount = Array.tabulate (maxCount+1, fn c => 
        if c = 0 then 0.0 else real c * log2 (real c))
    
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
    
    (* FIRST PASS *)
    (*compute histograms at the smallest level: block size s_min x s_min*)
    (* index: (b_y * blocksWide + b_x) * b + bin *)
    fun calc_small_sq_hist (p: parameters) (img: Image.image) : int array  =
        let
            val {w, h, s_min, b, ...} = p
            val blocksWide = w div s_min
            val blocksHigh = h div s_min
            (* total bins: num squares * bins per square*)
            val hists = Array.array (blocksWide*blocksHigh*b, 0)
        in
            loop (0, h) (fn y =>
                loop (0, w) (fn x =>
                    (*look at every pixel's brightness (gray, or weighted RGB) and bin it*)
                    let
                        val myBin = Image.bright img (x, y) * b div 256
                        val b_y = y div s_min
                        val b_x = x div s_min
                        val index = (b_y * blocksWide + b_x) * b + myBin
                    in
                        Array.update(hists, index, Array.sub(hists, index)+1)
                        (*increment bin count*)
                    end));
            hists
        end

    (* SECOND PASS / MERGE *)
    fun calc_parent_hist (p: parameters) (h_0: int array) : int array array =
        let
            val {w, h, s_min, b, s_max,  ...} = p
            (* using a pyramid structure for the histogram levels where each level represents squares
            of a given size, from s_min for h_0 to s_max (the tiles) for the top level*)
            val num_levels = intLog2 (s_max div s_min) + 1
            (* each level is an array of ints*)
            val pyr = Array.array (num_levels, h_0)

            fun build l = 
                (*four squares merge to one, halving blocks-per-side dimensions at each level*)
                let 
                    val blocksWide = (w div s_min) div (pow2 l)
                    val blocksHigh = (h div s_min) div (pow2 l)
                    val childWide = blocksWide*2
                    val children_hist = Array.sub(pyr, l - 1)
                    val h_l = Array.array (blocksWide*blocksHigh*b, 0)
                in
                    loop (0, blocksHigh) (fn b_y =>
                        loop (0, blocksWide) (fn b_x => 
                            loop (0, b) (fn bin => 
                                (* for every block at level l, calc bin values from children*)
                                let
                                    fun ch d_y d_x =
                                        Array.sub (children_hist, ((2 * b_y + d_y) * childWide + (2 * b_x + d_x)) * b + bin)
                                in
                                    Array.update (h_l, (b_y * blocksWide + b_x) * b + bin,
                                            ch 0 0 + ch 0 1 + ch 1 0 + ch 1 1)
                                end)));
                    Array.update (pyr, l, h_l)
                end
        in 
            loop (1, num_levels) build;
            pyr
        end

    (* DEPTH FIRST [z-order search], one quadtree per s_max tile, tiles in row-major order*)
    fun pick_leaves (p: parameters) (pyr: int array array) (c_log: real array) : int * int array * int array * int array = 
        let
            val {w, h, s_min, s_max, b, ...} = p
            val num_levels = intLog2 (s_max div s_min) + 1
            val max_count = (w div s_min) * (h div s_min) (*case where every s_min square chosen*)
            val xs = Array.array (max_count, 0)
            val ys = Array.array (max_count, 0)
            val sizes = Array.array (max_count, 0)
            val count = ref 0 

            (* if a square does not split, add it to the record of leaves and inc counter*)
            fun ret_square (x, y, size) = (Array.update (xs, !count, x); 
                                            Array.update (ys, !count, y);
                                            Array.update (sizes, !count, size);
                                            count := !count + 1)
        
            (* recursive dfs *)
            fun visit (l, b_y, b_x) =
                let
                    val size = s_min * pow2 l 
                    val x = b_x * size
                    val y = b_y * size
                    val blocksWide = (w div s_min) div pow2 l
                    (* split rule; short circuit entropy calculations *)
                    val split = size > s_min andalso
                        entropy (c_log, b, Array.sub(pyr, l), b_y * blocksWide + b_x, size)
                         > threshold p (x, y, size)
                in 
                    if split then (visit (l - 1, 2 * b_y, 2 * b_x);        
                                    visit (l - 1, 2 * b_y,2 * b_x + 1);    
                                    visit (l - 1, 2 * b_y + 1, 2 * b_x);        
                                    visit (l - 1, 2 * b_y + 1, 2 * b_x + 1))
                    else ret_square (x, y, size)
                end
        in 
            loop (0, h div s_max) (fn t_y =>
                loop (0, w div s_max) (fn t_x => visit (num_levels - 1, t_y, t_x)));
            (!count, xs, ys, sizes)
        end
    (*compute split rule for each square*)
            (*if split true, then recurse; else append (x, y, size) to leaves*)
            (*averaging each leaf directly*)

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
                    val f = Array.sub (sizes, i) div r
                in 
                    loop (0, r) (fn t_y =>
                        loop (0, r) (fn t_x =>
                            loop (0, c) (fn ch =>
                                let
                                    val sum = ref 0
                                in
                                    loop (0, f) (fn d_y =>
                                        loop (0, f) (fn d_x =>
                                            sum := !sum + Image.channel img (x + t_x * f + d_x, y + t_y * f + d_y, ch)));
                                    Word8Array.update (tok, i * per + (t_y * r + t_x) * c + ch,
                                       Word8.fromInt (!sum div (f * f)))
                                end)))
                end
            );
            tok
        end

    fun driver (p: parameters) (img: Image.image) : res =
        let
            val c_log = precalc_c_log (#s_max p * #s_max p) 
            (*initial histograms at level 0 s_min x s_min*)

            val h_0 = calc_small_sq_hist p img
            val pyramid = calc_parent_hist p h_0
            val (num, xs, ys, sizes) = pick_leaves p pyramid c_log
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
            val p = {w = #w img, h = #h img, s_min = #s_min q, s_max = #s_max q, b = #bins q,
                     r = #r q, tau0 = #tau0 q, alpha = #alpha q, gaze = gaze}
            (* the driver's steps, timed in two parts like v1 and v2: tree (histograms + leaves), tokens *)
            val t0 = Time.now ()
            val c_log = precalc_c_log (#s_max p * #s_max p)
            val pyramid = calc_parent_hist p (calc_small_sq_hist p img)
            val (leafcount, xVals, yVals, sizeVals) = pick_leaves p pyramid c_log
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