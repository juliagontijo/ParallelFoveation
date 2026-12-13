(* run_v2.sml: entry point of the standalone v2 binary, for timing runs (see Makefile).
   Same as "./main v2 ...", but a binary holding only v2 runs faster than the shared ./main. *)
val () = V2.main (CommandLine.arguments ())
  handle Fail msg => (print ("v2 error: " ^ msg ^ "\n"); OS.Process.exit OS.Process.failure)
