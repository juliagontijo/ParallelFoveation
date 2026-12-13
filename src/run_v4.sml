(* run_v4.sml: entry point of the standalone v4 binary, for timing runs (see Makefile).
   Same as "./main v4 ...", but a binary holding only v4 runs faster than the shared ./main. *)
val () = V4.main (CommandLine.arguments ())
  handle Fail msg => (print ("v4 error: " ^ msg ^ "\n"); OS.Process.exit OS.Process.failure)
