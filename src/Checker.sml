(*Checker.sml: checker for tokenized output

    build:  make (driver in main.mlb)
    run:     ./main checker frame.ppm out.bin [gx gy] [s_min=8 s_max=64 bins=16 tau0=1.0 alpha=6.0 r=2]
             prints PASS or FAIL

    expecting output from programs to be as follows
        header: w, h, c, numLeaves, r = 5*4 bytes
        per leaf: x, y, s, token [r*r*c bytes] 
    leaves are returned by tiles in row major order, with Z-order splits within a tile
*)

structure Checker =
struct 
    (* HELPERS *)
    fun log2 (x : real) = Math.ln x / Math.ln 2.0
    fun intLog2 k = if k <= 1 then 0 else 1 + intLog2 (k div 2)
    fun pow2 k = if k <= 0 then 1 else 2 * pow2 (k - 1)
    fun isPow2 k =
        let fun go m = m = 1 orelse (m mod 2 = 0 andalso go (m div 2))
        in k > 0 andalso go k end    
    fun toInt s = case Int.fromString s of SOME i => i | NONE => raise Fail ("not an integer: " ^ s)
    fun toReal s = case Real.fromString s of SOME x => x | NONE => raise Fail ("not a number: " ^ s)
    (* sequential loop: f lo, f (lo+1), ..., f (hi-1) *)
    fun loop (lo, hi) f = if lo >= hi then () else (f lo; loop (lo + 1, hi) f)
    (* print a leaf's corresponding square info *)
    fun sq (x, y, s) = "(" ^ Int.toString x ^ "," ^ Int.toString y ^ ") size: " ^ Int.toString s

    (*define parameters and their types*)
    type parameters = {s_min: int, s_max: int, bins: int, tau0: real, alpha: real, r: int}
    type header = {w : int, h : int, c : int, count: int, r: int}
    (* when executing a check, need the original params/image/gaze and the output token bytes/header*)
    type checktype = {p: parameters, img: Image.image, gaze : (int * int) option,
                     bytes: Word8Vector.vector, hd: header} 

    (* leaf layout helpers *)
    (* take output files (little endian) and convert to int*)
    fun read32 (v: Word8Vector.vector, pos: int) = 
        let fun byte i = Word8.toInt (Word8Vector.sub(v, pos+i)) 
        in byte 0 + (256 * byte 1) + (65536 * byte 2) + (16777216 * byte 3)
        end
    (* each token is r*r*c bytes *)
    fun tokSize (check: checktype) : int = (#r (#p check) * #r (#p check) * #c (#img check))
    (* each leaf in data has x, y, size [ints; 4 bytes each] and a token*)
    fun leafBytes (check: checktype) : int = 12 + tokSize check 
    (* extract specific data members of leaf i [+20 offset for header]*)
    fun leafX (check: checktype) (i: int) = read32(#bytes check, 20 + (i*leafBytes check)) 
    fun leafY (check: checktype) (i: int) = read32(#bytes check, 20 + (i*leafBytes check) + 4) 
    fun leafS (check: checktype) (i: int) = read32(#bytes check, 20 + (i*leafBytes check) + 8) 
    fun getTokenByte (check: checktype) (l: int) (b: int) = 
        (* bth byte of token for lth leaf*)
        Word8.toInt(Word8Vector.sub(#bytes check, 20 + (l*leafBytes check) + 12 + b)) 

    (* CHECK RESULT *)

    (* create error log *)
    val maxErrors = 20
    val tieEps = 1.0E~9
    val errors : string list ref = ref []
    val numErrs = ref 0
    val numTies = ref 0
    (* if there is a failure, we want to log it (and up count)*)
    fun fail m = (numErrs := !numErrs + 1;
        if !numErrs <= maxErrors then 
            errors := m :: !errors
        else ())

    (* process header data *)
    fun readHeader (v: Word8Vector.vector) : header option =
        if Word8Vector.length v < 20 then (fail "file is shorter than the 20-byte header"; NONE)
        else SOME {w = read32(v, 0), h = read32(v, 4), c = read32(v, 8), count = read32(v, 12), r = read32(v, 16)}

    (* validate header data *)
    fun checkHeader (check: checktype) : bool = 
        let 
            val img = #img check
            val hd = #hd check
            val badsize = #w hd <> #w img orelse #h hd <> #h img orelse #c hd  <> #c img
            val badr = #r hd <> #r (#p check)
            val goodlength = (#count hd) > 0 andalso Word8Vector.length (#bytes check) = 20 + (#count hd)*(leafBytes check)
        in 
            if badsize then (fail ("header says " ^ Int.toString (#w hd) ^ "x" ^ Int.toString (#h hd) ^ "x" ^ Int.toString (#c hd)
                    ^ " but the image is " ^ Int.toString (#w img) ^ "x" ^ Int.toString (#h img) ^ "x" ^ Int.toString (#c img)); false)
            else if badr then (fail ("header r is not param r=" ^ Int.toString (#r (#p check))); false)
            else if not goodlength then (fail "file length does not match number of leaves"; false)
            else true 
        end
    
    (* validate that all leaves are of a proper shape: 
        1. s is a power of two 
        2. s_min <= s <= s_max 
        3. x mod s = 0 and y mod s = 0 [aligned in image]
        4. x + s <= image w and y + s <= image h [image boundaries]*)
    fun checkLeafShape (check: checktype) : bool array =
        let
            val n = #count (#hd check)
            val s_min = #s_min (#p check)
            val s_max = #s_max (#p check)
            val validShape = Array.array (n, false)
            val imgW = #w (#img check)
            val imgH = #h (#img check)
        in 
            loop (0, n) (fn i => 
                let
                    val x = leafX check i
                    val y = leafY check i 
                    val s = leafS check i 
                    val valid = isPow2 s andalso s >= s_min andalso s <= s_max
                                andalso (x mod s = 0) andalso (y mod s = 0)
                                andalso (x + s <= imgW) andalso (y + s <= imgH)
                in
                    if valid then Array.update (validShape, i, valid)
                    else fail ("leaf " ^ sq (x, y, s) ^ " has bad size or position")
                end);
            validShape
        end
    
    (* leaves need to be in a very specific order: 
        - tiles are row major; leaf is in tile is based on (x,y) position
        - local position within a tile has squares  in Z order*)
    fun zOrder (check: checktype) (x: int, y: int) : int =
        let 
            val cellsPerTile = (#s_max (#p check)) div (#s_min (#p check))
            val bits = intLog2 cellsPerTile (* bits per coord *)
            fun sum (i, acc) =
                if i >= bits then acc 
                else 
                    (* start by extracting ith bit*)
                    let
                        val yChoice = (y div pow2 i) mod 2
                        val xChoice = (x div pow2 i) mod 2
                        (* y bits mult 2 [top row before bottom row] + x => 
                            0, 1
                            2, 3 *)
                        val pos = yChoice * 2 + xChoice
                        val weight = pow2 (2*i) (* weight each by how many cells it covers *)
                    in
                        sum (i+1, acc + pos * pow2 (2*i))
                    end
        in 
            sum(0, 0)
        end
    
    fun checkLeafOrder (check: checktype) (valid: bool array) = 
        let 
            val n = #count (#hd check)
            val s_min = #s_min (#p check)
            val s_max = #s_max (#p check)
            val imgW = #w (#img check)
            val imgH = #h (#img check)
            val cellsPerTile = s_max div s_min
            val prev = ref ~1
        in
            loop (0, n) (fn i =>
                if Array.sub(valid, i) then 
                    let
                        val x = leafX check i
                        val y = leafY check i 
                        val s = leafS check i 
                        (* row major order *)
                        val tileID = (y div s_max) * (imgW div s_max) + (x div s_max)
                        (* given (x, y), (x mod s_max) div s_min => what x offset in which tile *)
                        val z = zOrder check ((x mod s_max) div s_min, (y mod s_max) div s_min)
                        val leafID = tileID * cellsPerTile * cellsPerTile + z
                    in
                        if leafID < !prev then fail "out of order"
                        else prev := leafID
                    end
                else ())
        end
    
    (* ensure that every pixel has been covered and is only touched once *)
    fun checkPixelCoverage (check: checktype) (valid: bool array) =
        let
            val n = #count (#hd check)
            val s_min = #s_min (#p check)
            val s_max = #s_max (#p check)
            val imgW = #w (#img check)
            val imgH = #h (#img check)
            val imgMap = Word8Array.array(imgW*imgH, 0w0)
            val missing = ref false
        in
            loop (0, n) (fn i =>
                if Array.sub(valid, i) then 
                    let
                        val x = leafX check i
                        val y = leafY check i 
                        val s = leafS check i 
                    in
                        loop (y, y+s) (fn py => 
                            loop (x, x+s) (fn px =>
                                let val pixID = (py*imgW)+ px
                                in 
                                    if Word8Array.sub(imgMap, pixID) <> 0w0 then 
                                        fail "overlaps"
                                    else Word8Array.update(imgMap, pixID, 0w1)
                                end)) end
                else ()); 
            loop (0, imgW*imgH) (fn p => 
                if Word8Array.sub(imgMap, p) = 0w0 then missing := true
                else ()); 
            if !missing then fail "some pixels not covered"
            else ()
        end
    
    (* check that splits occurred properly *)
    fun checkRuleSplits (check: checktype) (valid: bool array) =
        let
            val n = #count (#hd check)
            val param = #p check
            val s_min = #s_min (#p check)
            val s_max = #s_max (#p check)
            val imgW = #w (#img check)
            val imgH = #h (#img check)
            val cellsPerTile = s_max div s_min
            val levels = intLog2 cellsPerTile
            (* one "already checked" map per square size; level l has size s_min * 2^l, and
               level levels is the s_max tile, so there are levels + 1 of them *)
            val seen = Vector.tabulate (levels + 1, fn l =>
                let val size = s_min * pow2 l
                in Array.array((imgW div size) * (imgH div size), false)
                end)

            val cLogTable = Vector.tabulate (s_max * s_max + 1, fn k => 
                    if k = 0 then 0.0 else real k * log2 (real k))

            fun histogram (x, y, s) = 
                let 
                    val bins = #bins (#p check)
                    val num = Array.array (bins, 0)
                in
                  loop (y, y + s) (fn yy =>
                    loop (x, x + s) (fn xx =>
                      let val k = Image.bright (#img check) (xx, yy) * bins div 256
                      in Array.update (num, k, Array.sub (num, k) + 1) end));
                  num
                end

            fun entropy hist total = log2 (real total) - Array.foldl (fn (k, acc) 
                                        => acc + Vector.sub (cLogTable, k)) 0.0 hist / real total


            fun gazeDist (gx, gy) (x, y, size) = 
                let
                    val dx = Int.max(Int.max(x-gx, gx-(x+size-1)), 0)
                    val dy = Int.max(Int.max(y-gy, gy-(y+size-1)), 0)
                in Math.sqrt(real (dx*dx + dy*dy))
            end

            fun threshold sq =
                case (#gaze check) of
                    NONE => #tau0 param
                |   SOME g => #tau0 param * (1.0 + #alpha param * gazeDist g sq / real (Int.max (imgW, imgH)))
    
            fun calcRule (x, y, s) =
                if s <= s_min then (false, false)
                else 
                    let 
                        val e = entropy (histogram (x, y, s)) (s * s)
                        val t = threshold (x, y, s)
                    in
                        (e > t, Real.abs (e - t) <= tieEps)
                    end

            (* if entropy and threshold are equal up to rounding, either answer is accepted *)
            fun expectSplit (name, x, y, s) =
                case calcRule (x, y, s) of
                    (_, true) => numTies := !numTies + 1
                |   (true, _) => ()
                |   (false, _) => fail (name ^ " was split, but the rule says keep it whole")

            fun expectLeaf (x, y, s) =
                case calcRule (x, y, s) of
                    (_, true) => numTies := !numTies + 1
                |   (false, _) => ()
                |   (true, _) => fail ("leaf " ^ sq (x, y, s) ^ " should have been split")

        in
            loop (0, n) (fn i =>
                if Array.sub(valid, i) then 
                    let
                        val x = leafX check i
                        val y = leafY check i 
                        val s = leafS check i 
                        fun moveUp l = 
                            if l > levels then ()
                            else 
                                let
                                    val sz = s_min * pow2 l
                                    val ax = (x div sz) * sz
                                    val ay = (y div sz) * sz
                                    val idx = (ay div sz) * (imgW div sz) + (ax div sz)
                                    val sn = Vector.sub (seen, l)
                                in
                                    (if Array.sub (sn, idx) then ()
                                    else (Array.update (sn, idx, true);
                                        expectSplit ("ancestor " ^ sq (ax, ay, sz), ax, ay, sz));
                                    moveUp (l + 1))
                                end
                    in 
                        (* the leaf itself must not split; every square containing it must *)
                        expectLeaf (x, y, s);
                        moveUp (intLog2 (s div s_min) + 1) 
                    end
                else ()) 
        end

    fun checkTokens (check: checktype) (valid: bool array) = 
        let
            val n = #count (#hd check)
            val params = #p check
            val r = #r params
            val c = #c (#img check)
            val tb = r*r*c
        in
            loop (0, n) (fn i =>
                if Array.sub(valid, i) then 
                    let
                        val x = leafX check i
                        val y = leafY check i 
                        val s = leafS check i
                        (* output pixel i covers a box of the leaf, like Tokenizer.tokenOf:
                           start + i*s div r up to start + (i+1)*s div r, at least 1 px wide
                           (a leaf smaller than r, e.g. s=8 with r=14, repeats pixels) *)
                        fun first (base, i) = base + (i * s) div r
                        fun stop (base, i) = Int.max (base + ((i + 1) * s) div r, first (base, i) + 1)
                        val bad = ref false
                    in
                        loop (0, tb) (fn j =>
                            if !bad then ()
                            else
                            let
                                val (k, ch) = (j div c, j mod c)     (* output pixel k, channel ch *)
                                val (u, v) = (k mod r, k div r)      (* its column and row in the token *)
                                val (x0, x1) = (first (x, u), stop (x, u))
                                val (y0, y1) = (first (y, v), stop (y, v))
                                val sum = ref 0
                                val () = loop (y0, y1) (fn yy =>
                                        loop (x0, x1) (fn xx => sum := !sum + Image.channel (#img check) (xx, yy, ch)))
                                val want = !sum div ((x1 - x0) * (y1 - y0))
                                val got = getTokenByte check i j
                            in
                                if want = got then ()
                                else ( bad := true
                                    ; fail ("leaf " ^ Int.toString i ^ " " ^ sq (x, y, s) ^ ": token byte "
                                            ^ Int.toString j ^ " is " ^ Int.toString got ^ ", expected "
                                            ^ Int.toString want) )
                            end)
                    end
                else ())
        end

    (* RUN ALL CHECKS *)

    (* run one check and print how many errors it added *)
    fun step name f =
        let val errsBefore = !numErrs
            val () = f ()
            val added = !numErrs - errsBefore
        in
            print ("  " ^ name ^ ": " ^ (if added = 0 then "ok" else Int.toString added ^ (if added = 1 then " error" else " errors")) ^ "\n");
            added = 0
        end

    (* same arguments as the program that wrote out.bin, so the checker knows its settings and gaze *)
    fun main argv =
        let
            val {inFile, outFile, gaze, params = q, ...} = Image.args "checker" argv
            val p : parameters = {s_min = #s_min q, s_max = #s_max q, bins = #bins q,
                                  tau0 = #tau0 q, alpha = #alpha q, r = #r q}
            val img = Image.readImage inFile
            val _ = if #w img mod #s_max p <> 0 orelse #h img mod #s_max p <> 0
                    then raise Fail ("width and height must be multiples of s_max=" ^ Int.toString (#s_max p))
                    else ()
            val ins = BinIO.openIn outFile
            val bytes = BinIO.inputAll ins before BinIO.closeIn ins
            val () = print ("checking " ^ outFile ^ " against " ^ inFile ^ "\n")
            (* the later checks read leaves at offsets the header gives: stop if it is wrong *)
            val () =
                case readHeader bytes of
                    NONE => print "  header: missing\n"
                |   SOME hd =>
                        let val check = {p = p, img = img, gaze = gaze, bytes = bytes, hd = hd}
                        in
                            if not (step "header" (fn () => ignore (checkHeader check))) then ()
                            else
                                let
                                    val valid = ref (Array.array (0, false))
                                    val _ = step "leaf shapes" (fn () => valid := checkLeafShape check)
                                    val valid = !valid
                                in
                                    (* each check below skips leaves with a bad shape *)
                                    ignore (step "leaf order" (fn () => checkLeafOrder check valid));
                                    ignore (step "pixel coverage" (fn () => checkPixelCoverage check valid));
                                    ignore (step "split rule" (fn () => checkRuleSplits check valid));
                                    ignore (step "tokens" (fn () => checkTokens check valid));
                                    print ("  leaves " ^ Int.toString (#count hd) ^ "\n")
                                end
                        end
        in
            if !numTies > 0 then
                print ("  (" ^ Int.toString (!numTies) ^ " squares had entropy equal to the threshold "
                       ^ "up to rounding: either split decision was accepted)\n")
            else ();
            if !numErrs = 0 then print "PASS\n"
            else
                (print ("FAIL: " ^ Int.toString (!numErrs) ^ (if !numErrs = 1 then " error" else " errors")
                        ^ (if !numErrs > maxErrors then ", first " ^ Int.toString maxErrors ^ " shown" else "")
                        ^ "\n");
                 List.app (fn m => print ("  " ^ m ^ "\n")) (rev (!errors));
                 OS.Process.exit OS.Process.failure)
        end
end