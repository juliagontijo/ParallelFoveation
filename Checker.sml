(*Checker.sml: checker for tokenized output

    build:  make (driver in main.mlb)
    run:     ./main checker frame.ppm out.bin [gx gy] [smin=8 smax=64 bins=16 tau0=2.0 alpha=3.0 r=2]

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
        if Word8Vector.length v < 20 then (fail "expected >20 bytes im header"; NONE)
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
                    else fail "leaf not aligned with proper size and position"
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
                else 
                    ())
        end

    fun main args = 
        let
        in
            print("checker") 
        end 
end