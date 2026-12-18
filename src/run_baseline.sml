(* run_baseline.sml: entry point of the standalone baseline binary, for timing runs (see Makefile).
   Same as "./main baseline ...", built on its own like v1..v4 so all versions are timed the same way. *)
val () = SeqBaseline.main (CommandLine.arguments ())
  handle Fail msg => (print ("baseline error: " ^ msg ^ "\n"); OS.Process.exit OS.Process.failure)
