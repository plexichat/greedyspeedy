# greedyspeedy

`greedyspeedy` is a self-contained C11 library for BPE tokenisation, greedy
detokenisation, packed token streams, BPE training, and dictionary evaluation.
It has no third-party dependencies and works with dictionaries held in memory or
loaded from the `GSDC` binary format.

## Features

- Greedy Aho-Corasick tokenisation with a two-lane walker, dense hot rows,
  a double-array trie for cold states, and a compact sparse fallback.
- Alternative token-cover strategies: backtracking, minimal-token,
  frequency-weighted, context-weighted, and beam search.
- AVX2 and scalar detokenisation kernels selected at run time. Each token has a
  16-byte decode slot; eight tokens are decoded per batch.
- Packed token stream modes: auto, byte, full (u16 little-endian), delta,
  bitpack, and ranked.
- In-memory dictionary construction from token arrays or merge tables, plus
  canonical `GSDC` serialisation with a trailing SHA-256 integrity hash.
- BPE training with GPT-2 or whitespace pretokenisation, optional stride
  sampling, word caps, and held-out evaluation.
- Immutable dictionaries are safe for concurrent encode/decode/hash calls.
  Lazy caches (automaton and rank-slot table) are built under a spin lock.

## Build

Requirements: a C11 compiler (`gcc` or `clang`), `make` on POSIX or
`mingw32-make` on Windows, or CMake 3.16+.

```sh
make                 # builds gs_cli, test_gs, and gs_bench
make test            # runs the unit tests (1003 checks)
make bench           # builds gs_bench only
make clean
```

With CMake (MSVC, MinGW GCC, and Clang are supported):

```sh
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

With Clang:

```sh
make clean && make CC=clang && ./test_gs
```

The Makefile adds `.exe` on Windows. On x86-64, the detokeniser uses AVX2 when
the CPU supports it and falls back to the scalar loop otherwise.

## Command-line tool

```sh
# Train a dictionary and serialise it to GSDC.
./gs_cli train corpus.txt 16384 --pretok gpt2 --out dict.gsdc

# Print dictionary metadata and its canonical SHA-256.
./gs_cli dict.gsdc info
./gs_cli dict.gsdc hash

# Encode a file to space-separated u16 token ids, and decode it back.
./gs_cli dict.gsdc encode input.bin > tokens.txt
./gs_cli dict.gsdc decode tokens.txt > output.bin

# Fused encode + auto-mode pack to a packed stream.
./gs_cli dict.gsdc pack input.bin packed.bin
```

Training options: `--pretok gpt2|ws`, `--max-words N`, `--sample-bytes N`,
`--eval-heldout N`, and `--out dict.gsdc`. Sampling works in whole 1 MiB
blocks; a `--sample-bytes` value below one block can select no input.

## Library API

Include `include/greedyspeedy.h` and link `libgreedyspeedy.a`.

- Dictionary lifetime and construction: `gs_dict_from_bytes`,
  `gs_dict_from_bytes_no_ac`, `gs_dict_from_tokens`,
  `gs_dict_from_tokens_no_ac`, `gs_merge_tokens_to_dict`,
  `gs_merge_tokens_to_dict_no_ac`, `gs_dict_passthrough`,
  `gs_dict_validate`, `gs_dict_compile_ac`, `gs_dict_free`.
- Serialisation and metadata: `gs_dict_write`, `gs_dict_hash`,
  `gs_dict_manifest_field_str`, `gs_dict_manifest_field_u64`,
  `gs_token_bytes`, `gs_is_passthrough`, `gs_dict_score`.
- Tokenisation: `gs_encode_u16`, `gs_encode_u16_alloc`, `gs_encode_u32`,
  `gs_encode_u32_alloc`, `gs_encode_u16_batched`, and the fused
  `gs_encode_pack_u16`. Strategies and lookahead/beam parameters are passed in
  `gs_tokenize_options`.
- Detokenisation: `gs_decode_tokens`, `gs_decode_tokens_u32`,
  `gs_decode_u16_into`, `gs_decode_packed`, and `gs_decode_packed_into`.
  The `*_into` APIs write into a caller buffer and do not allocate. They need
  `decoded length + GS_DECODE_HEADROOM` (16 bytes) of tail room for the
  overlapping batch stores.
- Packing: `gs_pack_u16`, `gs_unpack_u16`.
- Training and evaluation: `gs_train_bpe`, `gs_train_bpe_to_dict`,
  `gs_eval_dict`, `gs_train_result_free`.
- Utilities: `gs_sha256`, `gs_last_error`, `gs_set_error`, `gs_build_ac`.

All allocation-returning APIs return buffers owned by the caller and released
with `free()`. Errors return a negative `GS_ERR_*` code and set a thread-local
message returned by `gs_last_error()`.

## Dictionary format (`GSDC`)

All multi-byte integers are little-endian. The file layout is:

| Field | Size | Description |
|---|---|---|
| magic | 4 | ASCII `GSDC` |
| flags | 1 | must be `0` |
| reserved | 1 | must be `0` |
| name_len | 2 | dictionary name length (at most 256) |
| name | `name_len` | UTF-8/byte name |
| vocab_size | 2 | total vocabulary, 256..65535 |
| merges | variable | `vocab_size - 256` records of three ULEB128 values: priority, token_a, token_b |
| manifest_len | 4 | manifest JSON length |
| manifest | `manifest_len` | JSON metadata; `name`, `vocab_size`, and `merge_count` must match |
| zdict_len | 4 | optional entropy dictionary length (at most 1 MiB) |
| zdict | `zdict_len` | optional entropy dictionary bytes |
| sha256 | 32 | SHA-256 of all preceding bytes |

Token ids `0..255` are the single bytes `0x00..0xFF`. Merge `i` creates token
id `256 + i`; its bytes are `token_a || token_b` of an earlier token/merge.
The token table is rebuilt deterministically from the merge list.

Packed token streams start with one mode byte:

| Mode | Meaning |
|---|---|
| `0x00` | full: u16 little-endian token ids |
| `0x01` | byte: raw bytes (passthrough dictionaries) |
| `0x02` | delta: first-order delta coded u16 ids |
| `0x03` | bitpack: fixed-width bit-packed token ids |
| `0x10` | ranked: u16 rank values for dictionaries with a rank table |

Mode byte `0xff` selects automatically in `gs_pack_u16` and
`gs_encode_pack_u16`.

## Tests and parity

- `test_gs` runs 1003 checks covering dictionary construction, validation,
  serialisation and hashes, encode/decode round trips, all strategies, all pack
  modes, training, evaluation, threading, and error paths.
- Differential parity was checked against the reference Rust implementation:
  - 238 combinations of two dictionaries, seven inputs, seven strategy settings,
    and pack modes produced byte-identical token lists and packed streams.
  - 33 BPE training cases (Unicode text, binary input, sampling, word caps,
    edge vocab sizes, whitespace and GPT-2 pretokenisation) produced identical
    trained dictionaries.
  - Benchmark runs verified identical token counts, packed sizes, and packed
    mode bytes for all 10 encode combinations and 50 decode combinations.

## Benchmarks

Measured on an AMD Ryzen 5 5600X (6 cores, 12 threads) on Windows, single
thread pinned to CPU 0 at high priority. C was built with GCC 16.1.0
`-O3 -std=c11` and compared with the reference Rust implementation's release
build. `QueryThreadCycleTime` counted core cycles per input byte (`cpb`); each
process warmed up, ran four timed blocks, and reported the fastest block; each
figure is the fastest of repeated alternating runs. Token counts were verified
equal in every run.

The decode table uses the zero-allocation APIs (`gs_decode_packed_into`,
`gs_decode_u16_into`). The allocation-returning wrappers (`gs_decode_tokens`,
`gs_decode_packed`) allocate and free their output with `malloc`/`free`; on
Windows the C runtime's large-block free cost can make those wrappers slower
than the reference on some inputs even when the decode kernel itself is faster.

Inputs: `enwik` = 300,000 B text, `code` = 886,879 B source sample,
`he` = 148,935 B, `ar` = 426,800 B, `req` = 674 B request text.
Dictionaries: 16k and 32k BPE code vocabularies.

### Greedy encode (CPU cycles per input byte)

| Dict | Input | C cpb | Rust cpb | C / Rust |
|---|---:|---:|---:|---:|
| code16 | enwik | 8.528 | 8.585 | 0.993 |
| code16 | code | 7.250 | 7.293 | 0.994 |
| code16 | he | 6.992 | 7.091 | 0.986 |
| code16 | ar | 7.282 | 7.309 | 0.996 |
| code16 | req | 7.937 | 9.258 | 0.857 |
| code32 | enwik | 9.407 | 9.422 | 0.998 |
| code32 | code | 7.417 | 7.460 | 0.994 |
| code32 | he | 7.023 | 7.113 | 0.987 |
| code32 | ar | 7.265 | 7.348 | 0.989 |
| code32 | req | 9.060 | 10.478 | 0.865 |

### Detokenisation (CPU cycles per decoded byte, auto pack mode)

`pack` decodes a packed stream with `gs_decode_packed_into`; `into` decodes u16
tokens with `gs_decode_u16_into`. Both are zero-allocation APIs.

| Dict | Input | C pack | Rust pack | C / Rust | C into | Rust into | C / Rust |
|---|---:|---:|---:|---:|---:|---:|---:|
| code16 | enwik | 0.893 | 0.970 | 0.921 | 0.885 | 0.960 | 0.921 |
| code16 | code | 1.532 | 1.677 | 0.914 | 1.535 | 1.649 | 0.931 |
| code16 | he | 1.625 | 1.787 | 0.909 | 1.614 | 1.769 | 0.913 |
| code16 | ar | 1.600 | 1.787 | 0.895 | 1.592 | 1.737 | 0.917 |
| code16 | req | 0.895 | 0.946 | 0.946 | 0.898 | 0.960 | 0.935 |
| code32 | enwik | 0.898 | 0.946 | 0.949 | 0.889 | 0.946 | 0.940 |
| code32 | code | 1.281 | 1.388 | 0.923 | 1.275 | 1.384 | 0.921 |
| code32 | he | 1.192 | 1.310 | 0.910 | 1.189 | 1.301 | 0.914 |
| code32 | ar | 1.170 | 1.285 | 0.910 | 1.166 | 1.268 | 0.920 |
| code32 | req | 0.771 | 0.921 | 0.838 | 0.797 | 0.925 | 0.861 |

Across all 50 dictionary/input/mode combinations, C ranked-mode token decode
(`into`) was at most 0.93× Rust, and C bitpack packed decode was 0.17-0.34×
Rust (3-6× faster).

## Repository layout

- `include/greedyspeedy.h` - public C API.
- `src/` - library sources: dictionary, Aho-Corasick, packing, decode, training,
  SHA-256, Unicode tables, and embedded rank tables.
- `tools/gs_cli.c` - command-line utility.
- `bench/gs_bench.c` - portable encode benchmark (`gs_bench <dict> <input> <iters> [strategy lookahead beam]`).
- `tests/test_gs.c` - self-contained test suite.
- `data/` - source head and tail rank-table binaries for the tables embedded
  in `src/rank_data.c`.

## License

Apache License 2.0. See `LICENSE`.
