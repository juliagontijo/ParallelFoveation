(*Main.sml: single driver for everything built by main.mlb*)
val usage = "usage: main (v1 | v2 | v3 | v4 | checker | baseline | baseline-test) [args...]\n"
fun run name f rest = f rest handle Fail msg =>
    (print (name ^ " error: " ^ msg ^ "\n");  OS.Process.exit OS.Process.failure)
  | IO.Io {name = file, ...} =>
    (print (name ^ " error: cannot open " ^ file ^ "\n");  OS.Process.exit OS.Process.failure)
val () = case CommandLine.arguments () of 
        "v1" :: rest => run "v1" V1.main rest
    |   "v2" :: rest => run "v2" V2.main rest
    |   "v3" :: rest => run "v3" V3.main rest
    |   "v4" :: rest => run "v4" V4.main rest
    |   "checker" :: rest => run "checker" Checker.main rest
    |   "baseline" :: rest => run "baseline" SeqBaseline.main rest
    |   "baseline-test" :: rest => SeqBaselineTest.main rest
    | _ => (print usage; OS.Process.exit OS.Process.failure)