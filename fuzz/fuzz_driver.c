/* Standalone mutation driver for the fuzz harnesses.
 *
 * Build with -DGS_FUZZ_STANDALONE together with one harness, for example:
 *   cc -DGS_FUZZ_STANDALONE fuzz/fuzz_pack.c fuzz/fuzz_driver.c libgreedyspeedy.a
 * Run: fuzz_pack_smoke [seed-file ...]
 * Without seed files a small built-in seed is mutated. With libFuzzer this
 * file compiles to an empty translation unit and the fuzzer provides main(). */
#ifdef GS_FUZZ_STANDALONE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

#define SMOKE_MUTATIONS 300
#define SMOKE_CAP (1u << 20)

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;

static uint64_t rng_next(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * 0x2545f4914f6cdd1dull;
}

static void run_seed(const uint8_t *seed, size_t len, long *count) {
    LLVMFuzzerTestOneInput(seed, len);
    (*count)++;
    uint8_t *buf = (uint8_t *)malloc(SMOKE_CAP);
    if (!buf) return;
    for (int it = 0; it < SMOKE_MUTATIONS; it++) {
        size_t n = len < SMOKE_CAP ? len : SMOKE_CAP;
        if (n) memcpy(buf, seed, n);
        int muts = 1 + (int)(rng_next() % 4);
        for (int m = 0; m < muts; m++) {
            uint64_t op = rng_next() % 4;
            if (op == 0 && n > 0) {
                buf[rng_next() % n] ^= (uint8_t)(1u << (rng_next() % 8));
            } else if (op == 1 && n > 0) {
                buf[rng_next() % n] = (uint8_t)rng_next();
            } else if (op == 2 && n < SMOKE_CAP) {
                size_t pos = n ? (size_t)(rng_next() % (n + 1)) : 0;
                memmove(buf + pos + 1, buf + pos, n - pos);
                buf[pos] = (uint8_t)rng_next();
                n++;
            } else if (op == 3 && n > 1) {
                size_t pos = (size_t)(rng_next() % n);
                memmove(buf + pos, buf + pos + 1, n - pos - 1);
                n--;
            }
        }
        LLVMFuzzerTestOneInput(buf, n);
        (*count)++;
    }
    free(buf);
}

int main(int argc, char **argv) {
    static const uint8_t default_seed[] = { 0x00, 0x01, 0x02, 0x10, 'a', 'b', 'c', 'd' };
    long count = 0;
    if (argc > 1) {
        for (int i = 1; i < argc; i++) {
            FILE *f = fopen(argv[i], "rb");
            if (!f) { fprintf(stderr, "cannot read %s\n", argv[i]); return 1; }
            size_t cap = SMOKE_CAP, n = 0;
            uint8_t *b = (uint8_t *)malloc(cap);
            if (!b) { fclose(f); return 1; }
            for (;;) {
                if (n == cap) {
                    if (cap >= SMOKE_CAP) break;
                    cap = SMOKE_CAP;
                    uint8_t *q = (uint8_t *)realloc(b, cap);
                    if (!q) { free(b); fclose(f); return 1; }
                    b = q;
                }
                size_t got = fread(b + n, 1, cap - n, f);
                n += got;
                if (got == 0) break;
            }
            fclose(f);
            run_seed(b, n, &count);
            free(b);
        }
    } else {
        run_seed(default_seed, sizeof(default_seed), &count);
    }
    printf("fuzz smoke ok: %ld inputs\n", count);
    return 0;
}
#endif
