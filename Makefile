MPL=mpl
FLAGS=-default-type int64 -default-type word64
SHARED=src/tokenizer.sml src/Image.sml

# sources live in src/; the binaries are written to the repo root (./main, ./v1 ... ./v4)

# ./main: every version, the baseline and the checker behind one driver (Main.sml)
main: src/*.sml src/main.mlb
	$(MPL) $(FLAGS) -output main src/main.mlb

# standalone v1..v4 and baseline for timing runs: a binary holding only one version runs faster than ./main
versions: v1 v2 v3 v4 baseline

v1 v2 v3 v4: %: src/%.mlb src/%.sml src/run_%.sml $(SHARED)
	$(MPL) $(FLAGS) -output $@ src/$@.mlb

baseline: src/baseline.mlb src/SeqBaseline.sml src/run_baseline.sml $(SHARED)
	$(MPL) $(FLAGS) -output $@ src/$@.mlb

lib:
	smlpkg sync

clean:
	rm -f main v1 v2 v3 v4 baseline
cleanbin:
	rm -f *.bin

.PHONY: lib clean cleanbin versions
