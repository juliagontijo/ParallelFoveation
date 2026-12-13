(* run_v3.sml: entry point of the standalone v3 binary, for timing runs (see Makefile).
   Same as "./main v3 ...", but a binary holding only v3 runs faster than the shared ./main. *)
val () = V3.main (CommandLine.arguments ())
  handle Fail msg => (print ("v3 error: " ^ msg ^ "\n"); OS.Process.exit OS.Process.failure)
