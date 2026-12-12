MPL=mpl

main: *.sml main.mlb 
	$(MPL) -default-type int64 -default-type word64 -output main main.mlb

lib:
	smlpkg sync

clean:
	rm -f main
cleanbin: 
	rm -f *.bin
	
.PHONY: lib clean