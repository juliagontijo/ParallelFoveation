(*Main.sml: single driver for everything build by main.mlb*)
val usage = "usage: main (v1 | checker | baseline) [args...]\n"
val () = 
    case CommandLine.arguments () of 
        "v1" :: rest => (V1.main rest handle Fail msg => 
                            (print ("v1 error: " ^ msg ^ "\n"); 
                            OS.Process.exit OS.Process.failure))
    |   "checker" :: rest => (Checker.main rest)
    |   "baseline" :: rest => (SeqBaselineTest.main rest)
    | _ => (print usage; OS.Process.exit OS.Process.failure)