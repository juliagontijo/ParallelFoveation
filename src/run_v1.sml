(* run_v1.sml: entry point of the standalone v1 binary, for timing runs (see Makefile).
   Same as "./main v1 ...", but a binary holding only v1 runs faster than the shared ./main. *)
val () = V1.main (CommandLine.arguments ())
  handle Fail msg => (print ("v1 error: " ^ msg ^ "\n"); OS.Process.exit OS.Process.failure)
