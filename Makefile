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

all: gs_cli$(EXE) test_gs$(EXE) gs_bench$(EXE)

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

test: test_gs$(EXE)
	./test_gs$(EXE)

bench: gs_bench$(EXE)

clean:
	rm -f $(OBJ) libgreedyspeedy.a gs_cli gs_cli.exe test_gs test_gs.exe gs_bench gs_bench.exe

.PHONY: all test bench clean
