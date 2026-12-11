(* algorithm [ran through driver]
 * calc_small_sq_hist   : histogram for every s_min x s_min block
 * calc_parent_hist     : parent histogram = sum of children
 * pick_leaves          : top-down DFS w/  split rule (Z-order output)
 * avg_leaves           : average each leaf's pixels down to r x r *)

structure SeqBaseline = 
struct
    (*define parameters and their types*)
    type parameters = {n: int, s_min: int, s_max: int, b: int, r: int,                     
                        tau: real, alpha: real, gaze: (int * int) option}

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
    
    (* gaze divided by n to make effect independent of image size*)
    fun gazeDist n gaze (x, y, size) : real = 
        case gaze of
        NONE => 0.0
        | SOME (gx, gy) => 
            (* the gaze point is either below, within, or above our curr square in either dimension*)
            let 
                val dx = Int.max(Int.max(x-gx, gx-(x+size-1)), 0)
                val dy = Int.max(Int.max(y-gy, gy-(y+size-1)), 0)
            in
                Math.sqrt(real (dx*dx + dy*dy)) / (real n)
            end
    
    (* FIRST PASS *)
    (*compute histograms at the smallest level: block size s_min x s_min*)
    (* index: (b_y * blocksPerSide + b_x) * b + bin *)
    fun calc_small_sq_hist (p: parameters) (img: Word8Array.array) : int array  = 
        let 
            val {n, s_min, b, ...} = p
            val blocksPerSide = n div s_min
            (* total bins: num squares * bins per square*)
            val hists = Array.array (blocksPerSide*blocksPerSide*b, 0)
        in 
            loop (0,n) (fn y =>
                loop (0, n) (fn x =>
                    (*look at every pixel's value and bin it*)
                    let
                        val myBin = Word8.toInt(Word8Array.sub (img, y*n+x)) * b div 256
                        val b_y = y div s_min
                        val b_x = x div s_min
                        val index = (b_y * blocksPerSide + b_x) * b + myBin
                    in
                        Array.update(hists, index, Array.sub(hists, index)+1)
                        (*increment bin count*)
                    end));
            hists
        end

    (* SECOND PASS / MERGE *)
    fun calc_parent_hist (p: parameters) (h_0: int array) : int array array =
        let
                type parameters = {n: int, s_min: int, s_max: int, b: int, r: int,                     
                        tau: real, alpha: real, gaze: (int * int) option}
            val {n, s_min, b, s_max,  ...} = p
            (* using a pyramid structure for the histogram levels where each level represents squares
            of a given size, from s_min for h_0 to n for h_{num_levels}*)
            val num_levels = intLog2 (n div s_min) + 1
            (* each level is an array of ints*)
            val pyr = Array.array (num_levels, h_0)

            fun build l = 
                (*four squares merge to one, halving blocks-per-side dimensions at each level*)
                let 
                    val blocksPerSide = (n div s_min) div (pow2 l)
                    val childBPS = blocksPerSide*2
                    val children_hist = Array.sub(pyr, l - 1)
                    val h_l = Array.array (blocksPerSide*blocksPerSide*b, 0)
                in
                    loop (0, blocksPerSide) (fn b_y =>
                        loop (0, blocksPerSide) (fn b_x => 
                            loop (0, b) (fn bin => 
                                (* for every block at level l, calc bin values from children*)
                                let
                                    fun ch d_y d_x =
                                        Array.sub (children_hist, ((2 * b_y + d_y) * childBPS + (2 * b_x + d_x)) * b + bin)
                                in
                                    Array.update (h_l, (b_y * blocksPerSide + b_x) * b + bin,
                                            ch 0 0 + ch 0 1 + ch 1 0 + ch 1 1)
                                end)));
                    Array.update (pyr, l, h_l)
                end
        in 
            loop (1, num_levels) build;
            pyr
        end

    (* DEPTH FIRST [z-order search]*)
    fun pick_leaves (p: parameters) (pyr: int array array) (c_log: real array) : int * int array * int array * int array = 
        let
                type parameters = {n: int, s_min: int, s_max: int, b: int, r: int,                     
                        tau: real, alpha: real, gaze: (int * int) option}

            val {n, s_min, s_max, b, r, tau, alpha, gaze, ...} = p
            val num_levels = intLog2 (n div s_min) + 1
            val max_count = (n div s_min) * (n div s_min) (*case where every s_min square chosen*)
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
                    val blocksPerSide = (n div s_min) div pow2 l
                    (* split rule; short circuit entropy calculations*)
                    val split = size > s_min andalso (size > s_max orelse 
                        entropy (c_log, b, Array.sub(pyr, l), b_y * blocksPerSide + b_x, size)
                         > tau * (1.0 + alpha * (gazeDist n gaze (x, y, size))))
                in 
                    if split then (visit (l - 1, 2 * b_y, 2 * b_x);        
                                    visit (l - 1, 2 * b_y,2 * b_x + 1);    
                                    visit (l - 1, 2 * b_y + 1, 2 * b_x);        
                                    visit (l - 1, 2 * b_y + 1, 2 * b_x + 1))
                    else ret_square (x, y, size)
                end
        in 
            visit (num_levels - 1, 0, 0);
            (!count, xs, ys, sizes)
        end
    (*compute split rule for each square*)
            (*if split true, then recurse; else append (x, y, size) to leaves*)
            (*averaging each leaf directly*)

    (* CREATE TOKENS *)
    fun avg_leaves (p: parameters) (img: Word8Array.array) (num, xs, ys, sizes) : Word8Array.array =
        let
            val {n, s_min, b, r,  ...} = p
            val tok = Word8Array.array (num * r * r, 0w0)
        in
            loop (0, num) (fn i =>
                let
                    val x = Array.sub (xs, i)
                    val y = Array.sub (ys, i)
                    val f = Array.sub (sizes, i) div r
                in 
                    loop (0, r) (fn t_y => 
                        loop (0, r) (fn t_x => 
                            let
                                val sum = ref 0
                            in
                                loop (0, f) (fn d_y =>
                                    loop (0, f) (fn d_x => 
                                        sum := !sum + Word8.toInt (Word8Array.sub (img, (y + t_y * f + d_y) * n + (x + t_x * f + d_x))))); 
                                Word8Array.update (tok, i * r * r + t_y * r + t_x,
                                   Word8.fromInt (!sum div (f * f)))
                            end))
                end
            );
            tok
        end
    
    fun driver (p: parameters) (img: Word8Array.array) : res = 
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
end 

(* ---------- smoke test: flat 256x256 image ----------
 * Entropy is 0 everywhere, so only the s_max rule splits: the 256 root
 * splits once into four 128x128 leaves. Expect "leaves: 4". *)
structure SeqBaselineTest =
struct
  fun main (_ : string list) =
  let
    val n = 256
    val img = Word8Array.array (n * n, 0w128)
    val p = { n = n, s_min = 8, s_max = 128, b = 32, r = 8
            , tau = 1.0, alpha = 1.0, gaze = SOME (100, 100) }
    val res = SeqBaseline.driver p img
  in
    print ("leaves: " ^ Int.toString (#leafcount res) ^ "\n")
  end
end
