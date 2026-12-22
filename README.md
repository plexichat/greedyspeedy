# greedyspeedy

`greedyspeedy` is a self-contained C11 library for BPE tokenisation, greedy
detokenisation, packed token streams, BPE training, and dictionary evaluation.
It has no third-party dependencies and works with dictionaries held in memory or
loaded from the `GSDC` binary format. It is designed to support tokdz's
tokenised format. Token ids are 16-bit, so dictionaries are limited by design
to vocabularies of at most 65535 tokens (`GS_MAX_VOCAB`).

## Features

- Greedy Aho-Corasick tokenisation with a 2-6 lane walker, a branchless
  CMOV select on x86-64, static dead-end cells, dense hot rows, a
  double-array trie for cold states, and a compact sparse fallback.
- Alternative token-cover strategies: backtracking, minimal-token,
  frequency-weighted, context-weighted, and beam search.
- Compact slot-table detokenisation. Each token has an 8-byte decode slot: seven
  text bytes and a length byte; an 8-byte high table holds text bytes 7..14 for
  tokens of length 8..15. Four tokens are decoded per batch. The slot table is
  padded to all 65536 u16 token ids, with unused slots marked by length 255, so
  the fast loop needs no bounds check and invalid ids or tokens longer than 15
  fall into the checked tail. The slot-table kernel is scalar; the x86-64
  passthrough path uses AVX2 when available. A loaded dictionary allocates a
  1 MiB slot table; ranked dictionaries also build a 1.125 MiB rank-slot cache
  lazily.
- Packed token stream modes: auto, byte, full (u16 little-endian), delta,
  bitpack, and ranked.
- In-memory dictionary construction from token arrays or merge tables, plus
  canonical `GSDC` serialisation with a trailing SHA-256 integrity hash.
- BPE training with GPT-2 or whitespace pretokenisation, optional stride
  sampling, word caps, and held-out evaluation.
- Worker threads for large training and evaluation inputs. `GS_TRAIN_THREADS`
  caps the worker count (1 = serial; default: online CPUs up to 8). Results
  do not depend on the thread count.
- Command-line tool for training, metadata, hashing, encoding, decoding,
  packing, unpacking, evaluation, and `-` stdin/stdout pipelines.
- Immutable dictionaries are safe for concurrent encode/decode/hash calls.
  Lazy caches (automaton and rank-slot table) are built under a spin lock.

## Build

Requirements: a C11 compiler (`gcc` or `clang`), `make` on POSIX or
`mingw32-make` on Windows, or CMake 3.16+.

```sh
make                 # builds gs_cli, test_gs, gs_bench, and gs_mbs
make test            # runs the unit tests (1059 checks)
make bench           # builds gs_bench and gs_mbs
make tools           # builds fuzz_diff and gs_bench_chunks
make fuzz-smoke      # runs the deterministic mutation smoke tests
make clean
```

With CMake (MSVC, MinGW GCC, and Clang are supported):

```sh
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
cmake --install build --config Release --prefix /usr/local
```

CMake options:

- `-DBUILD_SHARED_LIBS=ON` builds `libgreedyspeedy` as a shared library.
  Windows builds use `WINDOWS_EXPORT_ALL_SYMBOLS`.
- `-DGS_BUILD_FUZZERS=ON` builds the Clang libFuzzer targets `fuzz_dict`,
  `fuzz_pack`, and `fuzz_decode`. It is Clang only; the fuzz targets link a
  copy of the library compiled with coverage and sanitizer flags.

The install step installs `greedyspeedy.h`, the library, `gs_cli`, `gs_mbs`,
a CMake package (`find_package(greedyspeedy 1.1 CONFIG)`, target
`greedyspeedy::greedyspeedy`), and `greedyspeedy.pc` for pkg-config. The
pkg-config file uses `${pcfiledir}` so the install prefix can move.

Python 3 is needed only for `bench/run_bench.py`.

With Clang:

```sh
make clean && make CC=clang && ./test_gs
```

The Makefile adds `.exe` on Windows. On x86-64, passthrough byte extraction and
SIMD max scans use AVX2 when the CPU supports it and fall back to scalar code
otherwise. The slot-table detokeniser uses a scalar loop.

## Command-line tool

```sh
./gs_cli --help
./gs_cli --version

# Train a dictionary and serialise it to GSDC.
./gs_cli train corpus.txt 16384 --pretok gpt2 --out dict.gsdc

# Print dictionary metadata and its canonical SHA-256.
./gs_cli dict.gsdc info
./gs_cli dict.gsdc hash

# Encode a file to decimal token ids, and decode it back.
./gs_cli dict.gsdc encode input.bin > tokens.txt
./gs_cli dict.gsdc decode tokens.txt > output.bin

# Encode with another strategy, and decode it again.
./gs_cli dict.gsdc encode input.bin --strategy beam --beam 4 > tokens.txt
./gs_cli dict.gsdc decode tokens.txt > output.bin

# Fused encode + pack, then read the packed stream both ways.
./gs_cli dict.gsdc pack input.bin packed.bin --mode auto
./gs_cli dict.gsdc unpack packed.bin > tokens.txt
./gs_cli dict.gsdc decode-packed packed.bin > output.bin

# Score the dictionary on held-out bytes.
./gs_cli dict.gsdc eval input.bin

# Use `-` for stdin or stdout; binary streams pass through unchanged.
cat input.bin | ./gs_cli dict.gsdc encode - > tokens.txt
```

`encode` accepts `--strategy greedy|backtrack|minimal|weighted|context|beam`,
`--lookahead N`, and `--beam N`. `pack` accepts
`--mode auto|full|byte|delta|bitpack|ranked`. `--version` prints
`greedyspeedy 1.1.0`. `train --out -` writes the GSDC bytes to stdout and
sends the summary line to stderr. `decode` accepts only decimal token ids
separated by whitespace.

Training options: `--pretok gpt2|ws`, `--max-words N`, `--sample-bytes N`,
`--eval-heldout N`, and `--out dict.gsdc`. Sampling works in whole 1 MiB
blocks; a `--sample-bytes` value below one block can select no input.

## Library API

Include `include/greedyspeedy.h` and link `libgreedyspeedy` (static by
default, shared with `BUILD_SHARED_LIBS=ON`). The macros `GS_VERSION_MAJOR`,
`GS_VERSION_MINOR`, `GS_VERSION_PATCH`, and `GS_VERSION_STRING` give the
library version.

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
  `gs_eval_dict`, `gs_train_result_free`. Large inputs use worker threads:
  the initial pair count (at least 256 words and 1,048,576 word symbols),
  chunked word counting (samples of at least 8 MiB), and evaluation encoding
  of 1 MiB chunks (non-passthrough dictionaries with at least 4 chunks).
  `GS_TRAIN_THREADS=N` caps the worker count; `1` forces serial execution.
  Outputs are identical for every thread count.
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
| zdict_len | 4 | optional opaque metadata length (at most 1 MiB) |
| zdict | `zdict_len` | optional opaque metadata; preserved, covered by the hash, not read by encode, decode, pack, or training |
| sha256 | 32 | SHA-256 of all preceding bytes |

Token ids `0..255` are the single bytes `0x00..0xFF`. Merge `i` creates token
id `256 + i`; its bytes are `token_a || token_b` of an earlier token/merge.
The token table is rebuilt deterministically from the merge list. `zdict` is
reserved for opaque metadata: the library keeps it through load and write,
includes it in the hash, and does not interpret it.

Packed token streams start with one mode byte:

| Mode | Meaning |
|---|---|
| `0x00` | full: u16 little-endian token ids |
| `0x01` | byte: raw bytes (passthrough dictionaries) |
| `0x02` | delta: first-order delta coded u16 ids |
| `0x03` | bitpack: fixed-width bit-packed token ids |
| `0x10` | ranked: u16 rank values for dictionaries with a rank table |

Mode byte `0xff` selects automatically in `gs_pack_u16` and
`gs_encode_pack_u16`: it uses byte mode when every token id is at most 255,
otherwise delta mode when delta coding is smaller than full, otherwise full.
It never chooses bitpack or ranked; request those explicitly with `0x03` or
`0x10`.

## Tests and parity

- `test_gs` runs 1059 checks covering dictionary construction, validation,
  serialisation and hashes, encode/decode round trips, all strategies, all pack
  modes, training, evaluation, threading, parallel training and evaluation
  parity, `zdict` metadata preservation, and error paths.
- `make fuzz-smoke` runs deterministic mutation smoke tests over the GSDC
  loader (301 inputs), packed-stream unpackers (1505 inputs), and decode paths
  (1505 inputs), starting from the seeds in `fuzz/seeds/`.
- CI (`.github/workflows/ci.yml`) runs:
  - Make with GCC and Clang on Ubuntu: build, unit tests, fuzz smoke,
    developer tools, and a CLI round trip (including `train --out -` and
    malformed token input). GCC also runs a differential encode check
    (default build against `-DGS_NO_ASM`).
  - CMake on Ubuntu, Windows, and macOS: build, unit tests, and install. On
    Ubuntu it also builds and tests the shared library, builds and runs an
    installed-package consumer, and checks pkg-config.
  - A `benchmark` job on Windows builds `gs_mbs`, runs the 16-round benchmark
    over `bench/data/`, uploads `benchmark.txt`, and on pushes to `main` updates
    the README benchmark tables and runner CPU model.
  - A `decode-ab` job on Windows compares current decode against the previous
    decode baseline and uploads the paired A/B ratios. It fails if the known
    median ratio is above 1.02, the unknown median is above 0.50, the worst
    unknown case is above 0.60, or the worst known case is above 1.12.
  - An ASan/UBSan build on Ubuntu: unit tests with leak detection, the fuzz
    smoke target, and a short `fuzz_diff` run (`test_gs`, `fuzz-smoke`,
    `fuzz_diff`).
  - Clang libFuzzer runs for `fuzz_dict`, `fuzz_pack`, and `fuzz_decode`.
  - Rust bindings: `cargo test` on Ubuntu.
- Parity checks passed:
  - 238 combinations of two dictionaries, seven inputs, seven strategy settings,
    and pack modes produced byte-identical token lists and packed streams.
  - 33 BPE training cases (Unicode text, binary input, sampling, word caps,
    edge vocab sizes, whitespace and GPT-2 pretokenisation) produced identical
    trained dictionaries.
  - Benchmark runs verified token counts, packed sizes, and packed mode bytes
    for all 10 encode combinations and 50 decode combinations.
  - The unit suite compares serial and parallel training and evaluation:
    pair counting (more than 1M word symbols), chunked word counting with a
    word cap (more than 8 MiB), and evaluation encoding (more than 3 MiB).
  - `fuzz_diff` compared the new multi-lane walker with the earlier two-lane
    library on 700 random cases (and 400 cases with the small seed dictionary):
    all encode entry points produced identical hashes. The default,
    `-DGS_NO_ASM`, and `-DGS_SELECT_MASK` builds also matched each other.

## Benchmarks

All figures below are single-core measurements from the `benchmark` job in
GitHub Actions on `windows-latest` (AMD EPYC 9V74 80-Core Processor), built
with CMake in Release mode (MSVC). The benchmark process has one thread,
pinned to a single CPU core at highest priority.

Each process warms the CPU, runs four timed blocks per operation, and reports
the fastest block. Each table value is the best block over 16 pinned runs.
`Cycles/byte` is CPU core cycles per processed byte from
`QueryThreadCycleTime` (lower is better). `GB/s` is absolute throughput from
`QueryPerformanceCounter` wall-clock time, where 1 GB = 1,000,000,000 bytes
(higher is better). Absolute GB/s depends on the CPU clock; cycles/byte does
not. Token counts, decoded bytes, and packed mode bytes were checked in every
run.

The harness is in the repository. `bench/gs_mbs.c` is the single-thread
benchmark; it prints the fastest of four timed blocks for encode, packed
decode, and u16 decode, and checks unpack and decode round trips.
`bench/run_bench.py` runs each case repeatedly, checks that token count,
packed size, and pack mode stay constant, and reports the best values. The CI
`benchmark` job builds `gs_mbs` on `windows-latest`, runs all 10 cases against
`bench/data/`, uploads `benchmark.txt`, and updates the tables in this file with
`bench/update_readme.py`. Build it locally with `make bench`
and run, for example:

```sh
python3 bench/run_bench.py --runs 16 \
  --case code16 bench/data/code16.gsdc bench/data/enwik300k.bin 100 400 \
  --case code16 bench/data/code16.gsdc bench/data/code_sample.txt 40 150
```

The script sets `GS_AFF=0x1` by default, which pins the process to CPU 0 on
Windows; `--affinity ""` disables pinning. Set `GS_DECODE_UNKNOWN=1` to time
u16 decode with `expected_len = -1`; the CI A/B job uses that mode to check
the fused unknown-length path. On non-Windows systems core cycles are not
available, so `Cycles/byte` prints `n/a` and throughput uses the monotonic
clock.

The multi-thread throughput benchmark is separate: `bench/gs_mt.c` builds as
`gs_mt`. It runs worker threads over the full input with private buffers and a
shared dictionary, verifies every decoded byte, and reports aggregate GB/s
over synchronized phases. It runs three rounds by default and reports the
best phase of each operation. The tables in this README stay single-threaded;
use `gs_mt` to measure scaling on your machine:

```sh
gs_mt <dict.gsdc> <input> <threads> <enc_iters> <dec_iters> [rounds]
```

Inputs in `bench/data/`: `enwik` = 300,000 B text, `code` = 886,879 B source
sample, `he` = 148,935 B, `ar` = 426,800 B, `req` = 674 B request text.
Dictionaries: 16k and 32k BPE code vocabularies in `bench/data/`.

### Greedy encode

| Dict | Input | Cycles/byte | GB/s |
|---|---:|---:|---:|
| code16 | enwik | 4.505 | 0.574 |
| code16 | code | 4.158 | 0.621 |
| code16 | he | 3.920 | 0.661 |
| code16 | ar | 4.085 | 0.633 |
| code16 | req | 4.230 | 0.613 |
| code32 | enwik | 5.169 | 0.500 |
| code32 | code | 4.219 | 0.613 |
| code32 | he | 4.047 | 0.639 |
| code32 | ar | 4.168 | 0.621 |
| code32 | req | 4.545 | 0.570 |

### Detokenisation (auto pack mode)

`pack` decodes a packed stream with `gs_decode_packed_into`; `u16` decodes u16
tokens with `gs_decode_u16_into`. Both are zero-allocation APIs.

| Dict | Input | Pack cycles/byte | Pack GB/s | u16 cycles/byte | u16 GB/s |
|---|---:|---:|---:|---:|---:|
| code16 | enwik | 0.518 | 4.984 | 0.510 | 5.068 |
| code16 | code | 0.871 | 2.972 | 0.859 | 3.016 |
| code16 | he | 0.915 | 2.824 | 0.910 | 2.845 |
| code16 | ar | 0.879 | 2.944 | 0.880 | 2.940 |
| code16 | req | 0.486 | 5.339 | 0.492 | 5.278 |
| code32 | enwik | 0.533 | 4.857 | 0.501 | 5.144 |
| code32 | code | 0.762 | 3.390 | 0.764 | 3.381 |
| code32 | he | 0.711 | 3.630 | 0.708 | 3.654 |
| code32 | ar | 0.692 | 3.736 | 0.685 | 3.780 |
| code32 | req | 0.538 | 4.826 | 0.539 | 4.817 |

The decode table uses the zero-allocation APIs (`gs_decode_packed_into`,
`gs_decode_u16_into`). The allocation-returning wrappers (`gs_decode_tokens`,
`gs_decode_packed`) allocate and free their output with `malloc`/`free`; their
wall time includes allocator cost and is not listed here.

## Lane walker notes

The greedy encoder (`src/ac.c`) splits an input across 2-6 independent lanes and
stitches the streams at the first matching token boundary. Each trie edge is one
64-bit cell: a 16-bit owner tag, a signed rewind delta, the target row base, and
the deepest terminal token on the path to the target state. "Deepest terminal
token on the path" is a static property of a trie state, so the walker keeps no
dynamic best-match register; a dead end emits the token, rewinds, and takes the
first edge of the next token in the same step.

- The per-lane select compiles to three `cmov`s. On x86-64 GCC/Clang it is written
  as inline assembly because GCC 12 turns the equivalent ternaries into
  unpredictable branches (no speed-up at all in that form). `-DGS_NO_ASM` selects a
  ternary version and `-DGS_SELECT_MASK` a pure-arithmetic one; all three produce
  identical output.
- There is no safety tail: the unchecked loop is exact for any cursor `< n`, so the
  lane path applies from 64 bytes up (previously 2 KiB, below which the much slower
  sparse walker ran). Inputs of 64 KiB and up use six lanes; inputs from 160 bytes
  use four, and smaller ones two.
- `gs_encode_u16_batched` gives each lane its own chunk and refills lanes as chunks
  finish, so chunk lengths need not match. It needs `sum(len + 1) + 2` output slots
  and falls back to per-chunk encoding otherwise.

### Verifying changes

```sh
make tools
cc -O3 -std=c11 -Iinclude tests/fuzz_diff.c /path/to/ref/libgreedyspeedy.a -o fuzz_diff_ref
./fuzz_diff dict.gsdc sample.txt 700 11 > new.txt
./fuzz_diff_ref dict.gsdc sample.txt 700 11 > ref.txt
cmp new.txt ref.txt
./gs_bench_chunks dict.gsdc requests.bin 674 5 150 label   # distinct 674-byte chunks
```

`fuzz_diff` hashes every encode entry point (exact-size buffers, fused pack, batched
with zero/unequal chunks, undersized output). Build the reference library from an
earlier revision, or with `-DGS_NO_ASM`. Build either library with
`-fsanitize=address,undefined` to also catch out-of-bounds access.

A note on benchmarking small inputs: re-encoding one fixed request in a loop lets the
branch predictor memorise the input and reports a number several times better than
distinct requests give. Use many different chunks (`gs_bench_chunks`).

## Repository layout

- `include/greedyspeedy.h` - public C API and version macros.
- `src/` - library sources: dictionary, Aho-Corasick, packing, decode, training,
  SHA-256, Unicode tables, and embedded rank tables.
- `tools/gs_cli.c` - command-line utility.
- `bench/gs_bench.c` - portable encode benchmark (`gs_bench <dict> <input> <iters> [strategy lookahead beam]`).
- `bench/gs_mbs.c`, `bench/run_bench.py`, `bench/update_readme.py`, `bench/data/`
  - single-core cycles/byte and throughput harness, README refresh tool,
  benchmark inputs, and dictionaries used for the tables above.
- `bench/gs_mt.c` - separate multi-thread throughput benchmark.
- `bench/gs_bench_chunks.c` - encode benchmark over many distinct chunks
  (`make tools`).
- `fuzz/` - libFuzzer targets (`fuzz_dict.c`, `fuzz_pack.c`, `fuzz_decode.c`),
  shared helpers, the standalone mutation driver, and seed inputs in
  `fuzz/seeds/`.
- `tests/test_gs.c` - self-contained test suite.
- `tests/fuzz_diff.c` - differential encoder harness that hashes every encode
  entry point across random inputs (`make tools`).
- `cmake/greedyspeedyConfig.cmake.in`, `greedyspeedy.pc.in` - CMake package
  config and pkg-config templates.
- `.github/workflows/ci.yml` - CI workflow.

## License

Apache License 2.0. See `LICENSE`.

## Rust bindings

The repository also contains a Rust crate (`Cargo.toml`, `build.rs`,
`src/lib.rs`, `src/sys.rs`) exposing the safe API and raw C ABI.  The C
sources are compiled automatically by `cc`; no system library install is
required.

```toml
greedyspeedy = { git = "https://github.com/plexichat/greedyspeedy" }
```

```rust
use greedyspeedy::{Dict, TokenizeOptions};

let dict = Dict::passthrough()?;
let tokens = dict.encode_u16(b"hello", TokenizeOptions::default())?;
assert_eq!(dict.decode_u16(&tokens, 0)?, b"hello");
# Ok::<(), greedyspeedy::Error>(())
```

Run `cargo test` for the Rust API tests; CI runs them on Ubuntu. `sys` exposes
the raw C symbols for entry points not yet wrapped.
