MPL=mpl
FLAGS=-default-type int64 -default-type word64
SHARED=tokenizer.sml Image.sml

# ./main: every version, the baseline and the checker behind one driver (Main.sml)
main: *.sml main.mlb
	$(MPL) $(FLAGS) -output main main.mlb

# standalone v1..v4 for timing runs: a binary holding only one version runs faster than ./main
versions: v1 v2 v3 v4

v1 v2 v3 v4: %: %.mlb %.sml run_%.sml $(SHARED)
	$(MPL) $(FLAGS) -output $@ $@.mlb

lib:
	smlpkg sync

clean:
	rm -f main v1 v2 v3 v4
cleanbin:
	rm -f *.bin

.PHONY: lib clean cleanbin versions
