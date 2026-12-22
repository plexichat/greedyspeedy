CC ?= gcc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wno-unused-function -Wno-unused-variable -Iinclude -Isrc
EXE :=
ifeq ($(OS),Windows_NT)
EXE := .exe
else
LDFLAGS ?= -pthread
endif
SRC = src/sha256.c src/dict.c src/ac.c src/pack.c src/decode.c src/train.c src/rank_data.c
OBJ = $(SRC:.c=.o)
FUZZ_SMOKE = fuzz_dict_smoke$(EXE) fuzz_pack_smoke$(EXE) fuzz_decode_smoke$(EXE)
FUZZ_PACK_SEEDS = fuzz/seeds/pack_auto.bin fuzz/seeds/pack_full.bin \
	fuzz/seeds/pack_delta.bin fuzz/seeds/pack_bitpack.bin fuzz/seeds/pack_ranked.bin

all: gs_cli$(EXE) test_gs$(EXE) gs_bench$(EXE) gs_mbs$(EXE) gs_mt$(EXE)

# developer tools (not built by default): make tools
tools: fuzz_diff$(EXE) gs_bench_chunks$(EXE)

%.o: %.c include/greedyspeedy.h src/gs_internal.h
	$(CC) $(CFLAGS) -c $< -o $@

src/train.o: src/unicode_tables.h

libgreedyspeedy.a: $(OBJ)
	ar rcs $@ $(OBJ)

gs_cli$(EXE): tools/gs_cli.c libgreedyspeedy.a
	$(CC) $(CFLAGS) tools/gs_cli.c libgreedyspeedy.a -o $@ $(LDFLAGS)

test_gs$(EXE): tests/test_gs.c libgreedyspeedy.a
	$(CC) $(CFLAGS) tests/test_gs.c libgreedyspeedy.a -o $@ $(LDFLAGS)

gs_bench$(EXE): bench/gs_bench.c libgreedyspeedy.a
	$(CC) $(CFLAGS) bench/gs_bench.c libgreedyspeedy.a -o $@ $(LDFLAGS)

gs_mbs$(EXE): bench/gs_mbs.c libgreedyspeedy.a
	$(CC) $(CFLAGS) bench/gs_mbs.c libgreedyspeedy.a -o $@ $(LDFLAGS)

gs_mt$(EXE): bench/gs_mt.c libgreedyspeedy.a
	$(CC) $(CFLAGS) bench/gs_mt.c libgreedyspeedy.a -o $@ $(LDFLAGS)

fuzz_diff$(EXE): tests/fuzz_diff.c libgreedyspeedy.a
	$(CC) $(CFLAGS) tests/fuzz_diff.c libgreedyspeedy.a -o fuzz_diff$(EXE) $(LDFLAGS)

gs_bench_chunks$(EXE): bench/gs_bench_chunks.c libgreedyspeedy.a
	$(CC) $(CFLAGS) bench/gs_bench_chunks.c libgreedyspeedy.a -o gs_bench_chunks$(EXE) $(LDFLAGS)

fuzz_dict_smoke$(EXE): fuzz/fuzz_dict.c fuzz/fuzz_driver.c fuzz/fuzz_common.h libgreedyspeedy.a
	$(CC) $(CFLAGS) -Ifuzz -DGS_FUZZ_STANDALONE fuzz/fuzz_dict.c fuzz/fuzz_driver.c libgreedyspeedy.a -o $@ $(LDFLAGS)

fuzz_pack_smoke$(EXE): fuzz/fuzz_pack.c fuzz/fuzz_driver.c fuzz/fuzz_common.h libgreedyspeedy.a
	$(CC) $(CFLAGS) -Ifuzz -DGS_FUZZ_STANDALONE fuzz/fuzz_pack.c fuzz/fuzz_driver.c libgreedyspeedy.a -o $@ $(LDFLAGS)

fuzz_decode_smoke$(EXE): fuzz/fuzz_decode.c fuzz/fuzz_driver.c fuzz/fuzz_common.h libgreedyspeedy.a
	$(CC) $(CFLAGS) -Ifuzz -DGS_FUZZ_STANDALONE fuzz/fuzz_decode.c fuzz/fuzz_driver.c libgreedyspeedy.a -o $@ $(LDFLAGS)

fuzz-smoke: $(FUZZ_SMOKE)
	./fuzz_dict_smoke$(EXE) fuzz/seeds/mini.gsdc
	./fuzz_pack_smoke$(EXE) $(FUZZ_PACK_SEEDS)
	./fuzz_decode_smoke$(EXE) $(FUZZ_PACK_SEEDS)

test: test_gs$(EXE)
	./test_gs$(EXE)

bench: gs_bench$(EXE) gs_mbs$(EXE) gs_mt$(EXE)

clean:
	rm -f $(OBJ) libgreedyspeedy.a gs_cli gs_cli.exe test_gs test_gs.exe gs_bench gs_bench.exe gs_mbs gs_mbs.exe gs_mt gs_mt.exe $(FUZZ_SMOKE) fuzz_diff fuzz_diff.exe gs_bench_chunks gs_bench_chunks.exe

.PHONY: all tools test bench fuzz-smoke clean
