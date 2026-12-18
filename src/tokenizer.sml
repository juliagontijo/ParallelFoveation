(* tokenizer.sml -- turns quadtree leaves into fixed-size patches. Shared by v1 and v2.

   Every leaf (x, y, s), whatever its size s, becomes one P x P x c patch.
   Output pixel (u, v), channel ch = average of the source box

       columns  x + u*s div P  ..  x + (u+1)*s div P - 1
       rows     y + v*s div P  ..  y + (v+1)*s div P - 1

     s > P : each box holds several pixels  -> averaged       (shrink)
     s = P : each box is exactly one pixel   -> copied
     s < P : a box would be empty            -> we keep 1 pixel, so it repeats  (enlarge)

   With P = 2 ("tiny") this gives exactly the old 2 x 2 tokens, byte for byte.

   Output file (32-bit little-endian ints):
     header  w, h, c, numLeaves, P
     leaves  x, y, s, then P*P*c bytes  (pixel by pixel, row by row, channels together) *)

structure Tokenizer =
struct
  type image = {w: int, h: int, c: int, px: Word8Vector.vector}

  (* the patch side P one LLM token covers, for each VLM we support *)
  fun patchFor name =
    case name of
      "tiny"      => 2      (* our original 2 x 2 tokens (default) *)
    | "llava"     => 14     (* LLaVA-1.5: CLIP ViT-L/14, one 14 px patch = one token *)
    | "paligemma" => 14     (* PaliGemma: SigLIP so400m/14, one 14 px patch = one token *)
    | "qwen2vl"   => 28     (* Qwen2-VL / Qwen2.5-VL: 14 px patches, 2 x 2 merged = one token *)
    | other =>              (* or just a number, e.g. "16" *)
        (case Int.fromString other of
           SOME p => p
         | NONE => raise Fail ("unknown VLM " ^ other ^ ": use tiny, llava, paligemma, qwen2vl or a number"))

  (* for i = lo to hi - 1 do f i *)
  fun loop (lo, hi) f = if lo >= hi then () else (f lo; loop (lo + 1, hi) f)

  fun channel ({w, c, px, ...} : image) (x, y, k) = Word8.toInt (Word8Vector.sub (px, (y*w + x) * c + k))

  (* one leaf -> one P x P x c patch.
     Int.quot / Int.rem, not div / mod: the same answers for numbers >= 0, but mpl compiles div and mod
     to calls to a shared routine, and these run for every output byte (see Image.bright) *)
  fun tokenOf (img : image) p (x, y, s) : Word8Vector.vector =
    let
      val c = #c img
      fun first (base, i) = base + Int.quot (i * s, p)                                  (* box start *)
      fun stop  (base, i) = Int.max (base + Int.quot ((i + 1) * s, p), first (base, i) + 1)  (* box end, at least 1 px *)
      fun value j =
        let
          val (k, ch) = (Int.quot (j, c), Int.rem (j, c))   (* which output pixel, which channel *)
          val (u, v)  = (Int.rem (k, p), Int.quot (k, p))   (* output column, output row *)
          val (x0, x1) = (first (x, u), stop (x, u))
          val (y0, y1) = (first (y, v), stop (y, v))
          val sum = ref 0
        in
          loop (y0, y1) (fn yy => loop (x0, x1) (fn xx => sum := !sum + channel img (xx, yy, ch)));
          Word8.fromInt (Int.quot (!sum, (x1 - x0) * (y1 - y0)))
        end
    in
      Word8Vector.tabulate (p * p * c, value)
    end

  (* every leaf is independent: parallel map. Grain 1 because leaves differ a lot in size. *)
  fun tokens (img : image) p (leaves : (int * int * int) vector) : Word8Vector.vector array =
    let val out = Array.array (Vector.length leaves, Word8Vector.fromList [])
    in
      ForkJoin.parfor 1 (0, Vector.length leaves)
        (fn i => Array.update (out, i, tokenOf img p (Vector.sub (leaves, i))));
      out
    end

  (* 32-bit little-endian int *)
  fun i32 i = Word8Vector.fromList (List.map Word8.fromInt [i, i div 256, i div 65536, i div 16777216])

  fun writeOut file (img : image) p (leaves : (int * int * int) vector) toks =
    let
      val out = BinIO.openOut file
      fun put v = BinIO.output (out, v)
      fun putLeaf (i, (x, y, s)) = (List.app (put o i32) [x, y, s]; put (Array.sub (toks, i)))
    in
      List.app (put o i32) [#w img, #h img, #c img, Vector.length leaves, p];
      Vector.appi putLeaf leaves;
      BinIO.closeOut out
    end
end
