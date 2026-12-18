(*Image.sml: image preprocessing*)
structure Image  = 
struct
    (* HELPERS *)
    fun toInt s = case Int.fromString s of SOME i => i | NONE => raise Fail ("not an integer: " ^ s)
    fun toReal s = case Real.fromString s of SOME v => v | NONE => raise Fail ("not a number: " ^ s)

    type image = {w : int, h : int, c : int, px : Word8Vector.vector}   (* row-major, c channels *)
    fun channel ({w, c, px, ...} : image) (x, y, k) =
    Word8.toInt (Word8Vector.sub (px, (y * w + x) * c + k))

    (* brightness used by the split rule, computed on the fly: no grayscale copy of the image.
       Int.quot, not div: the same answer for numbers >= 0, but mpl compiles div (which rounds
       toward minus infinity) to a call to a shared routine and quot to one machine division;
       this runs for every pixel, so it matters (see the README, section 7) *)
    fun bright (img : image) (x, y) =
    if #c img = 1 then channel img (x, y, 0)
    else Int.quot (299 * channel img (x, y, 0) + 587 * channel img (x, y, 1)
                   + 114 * channel img (x, y, 2), 1000)

    (* PARSE IMAGE DATA *)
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
        {w = w, h = h, c = c, px = Word8VectorSlice.vector 
            (Word8VectorSlice.slice (b, !pos, SOME (w * h * c)))}
    end

    (* CONSTRUCT OUTPUT *)

    fun i32 i = Word8Vector.fromList (List.map Word8.fromInt [i, i div 256, i div 65536, i div 16777216])

    fun writeOut file (img : image) leaves toks r =
        let val out = BinIO.openOut file
            fun put v = BinIO.output (out, v)
        in
            List.app (put o i32) [#w img, #h img, #c img, Vector.length leaves, r];
            Vector.appi (fn (i, (x, y, s)) =>
                        (List.app (put o i32) [x, y, s]; put (Array.sub (toks, i)))) leaves;
            BinIO.closeOut out
        end

    (* PROCESS PARAMS *)
    (* delta: max histogram distance for two neighbors to join the same region (v3 only) *)
    type parameters = {s_min: int, s_max: int, bins: int, tau0: real, alpha: real, r: int, delta: real}
    val defaults : parameters = {s_min = 8, s_max = 64, bins = 16, tau0 = 1.0, alpha = 6.0, r = 2, delta = 0.35}

    (* r takes a patch size or a VLM name: tiny | llava | paligemma | qwen2vl (see tokenizer.sml) *)
    fun args prog argv =
        let
            val manyGazes = prog = "v4"     (* only v4 takes more than one gaze point *)
            val usage = "usage: main " ^ prog
                        ^ (if manyGazes then " frame.ppm out.bin [gx1 gy1 [gx2 gy2 ...]]"
                           else " frame.ppm out.bin [gx gy]")
                        ^ " [s_min=8 s_max=64 bins=16 tau0=1.0 alpha=6.0 r=2 delta=0.35]"
            val (opts, pos) = List.partition (fn a => CharVector.exists (fn ch => ch = #"=") a) argv
            val known = ["s_min", "s_max", "bins", "tau0", "alpha", "r", "delta"]
            val _ = List.app (fn a =>
                        let val key = hd (String.fields (fn ch => ch = #"=") a)
                        in if List.exists (fn k => k = key) known then ()
                        else raise Fail ("unknown option " ^ a ^ "\n" ^ usage) end) opts
            fun opt name default conv =
                case List.find (fn a => String.isPrefix (name ^ "=") a) opts of
                NONE => default
                | SOME a => conv (String.extract (a, size name + 1, NONE))
            val d = defaults
            val p = { s_min = opt "s_min" (#s_min d) toInt, s_max = opt "s_max" (#s_max d) toInt, 
                    bins = opt "bins" (#bins d) toInt, tau0 = opt "tau0" (#tau0 d) toReal,
                    alpha = opt "alpha" (#alpha d) toReal, r = opt "r" (#r d) Tokenizer.patchFor,
                    delta = opt "delta" (#delta d) toReal }
            (* gaze points as pairs of numbers; a pair with gx < 0 means "no gaze" and is dropped *)
            fun toPairs (gx :: gy :: more) = (toInt gx, toInt gy) :: toPairs more
              | toPairs _ = []
            val (inFile, outFile, coords) =
                case pos of
                  i :: f :: coords =>
                    if length coords mod 2 = 0 andalso (manyGazes orelse length coords <= 2)
                    then (i, f, coords) else raise Fail usage
                | _ => raise Fail usage
            val gazes = List.filter (fn (gx, _) => gx >= 0) (toPairs coords)
            val gaze = case gazes of [] => NONE | g :: _ => SOME g
        in
            {inFile = inFile, outFile = outFile, gaze = gaze, gazes = gazes, params = p}
        end
end