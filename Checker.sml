(*Checker.sml: checker for tokenized output

    build:  make (driver in main.mlb)
    run:     ./main checker frame.ppm out.bin [gx gy] [smin=8 smax=64 bins=16 tau0=2.0 alpha=3.0 r=2]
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

    (* IMAGE PARSER *)
    
    (* CHECK RESULT *)

    (*define parameters and their types*)
    type parameters = {s_min: int, s_max: int, bins: int, tau0: real, alpha: real, r: int}
    type image = {w : int, h : int, c : int, px : Word8Vector.vector, off : int}

    val maxErrors = 20
    val tieEps = 1.0E~9

    fun check (p : parameters) (img : image) gaze (out : Word8Vector.vector) : bool =
        let
            val {s_min, s_max, bins, tau0, alpha, r} = p
            val {w, h, c, ...} = img
        in
            false
        end
        
    fun main args = 
        let
        in
            print("checker") 
        end 
end