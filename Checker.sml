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
    
    (* CHECK RESULT *)

    (*define parameters and their types*)
    type parameters = {s_min: int, s_max: int, bins: int, tau0: real, alpha: real, r: int}
    type header = {w : int, h : int, c : int, count: int, r: int}
    (* when executing a check, need the original params/image/gaze and the output token bytes/header*)
    type checktype = {p: parameters, img: Image.image, gaze : (int * int) option,
                     bytes: Word8Vector.vector, hd: header} 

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

    (* take output files (little endian) and convert to int*)
    fun read32 (v: Word8Vector.vector, pos: int) = 
        let 
            fun byte i = Word8.toInt (Word8Vector.sub(v, pos+i)) 
        in
            byte 0 + (256 * byte 1) + (65536 * byte 2) + (16777216 * byte 3)
        end

    fun readHeader (v: Word8Vector.vector) : header option =
        if Word8Vector.length v < 20 then (fail "expected >20 bytes im header"; NONE)
        else SOME {w = read32(v, 0), h = read32(v, 4), c = read32(v, 8), count = read32(v, 12), r = read32(v, 16)}

    fun checkHeader (check: checktype) : bool = 
        let 
            val img = #img check
            val hd = #hd check
            val badsize = #w hd <> #w img orelse #h hd <> #h img orelse #c hd  <> #c img
            val badr = #r hd <> #r (#p check)
            val toksize = (#r (#p check) * #r (#p check) * #c img) + 12 (*xys = 12bytes*)
            val goodlength = (#count hd) > 0 andalso Word8Vector.length (#bytes check) = 20 + (#count hd)*toksize
        in 
            if badsize then (fail ("header says " ^ Int.toString (#w hd) ^ "x" ^ Int.toString (#h hd) ^ "x" ^ Int.toString (#c hd)
                    ^ " but the image is " ^ Int.toString (#w img) ^ "x" ^ Int.toString (#h img) ^ "x" ^ Int.toString (#c img)); false)
            else if badr then (fail ("header r is not param r=" ^ Int.toString (#r (#p check))); false)
            else if not goodlength then (fail "file length does not match number of leaves"; false)
            else true 
        end

    fun main args = 
        let
        in
            print("checker") 
        end 
end