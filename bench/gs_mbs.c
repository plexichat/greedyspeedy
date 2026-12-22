/* Single-thread benchmark for encode and zero-allocation decode.
 *
 * Measures four timed blocks per operation and reports the fastest block as
 * cycles/byte (QueryThreadCycleTime on Windows) and absolute MB/s (wall-clock
 * time, 1 MB = 1,000,000 bytes). Run the process several times and keep the
 * best block for each metric (see bench/run_bench.py).
 *
 * usage: gs_mbs <dict.gsdc> <input> <enc_iters> <dec_iters>
 * Set GS_AFF to a CPU mask (for example 0x1) to pin the process.
 * Set GS_DECODE_UNKNOWN=1 to time u16 decode with expected_len = -1.
 */
#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#  define _GNU_SOURCE
#endif
#include "greedyspeedy.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#elif defined(__linux__)
#  include <sched.h>
#endif

typedef struct {
    double cycles;   /* core cycles, valid when have_cycles != 0 */
    double ns;       /* wall-clock nanoseconds */
    int have_cycles;
} bench_stamp;

#if defined(_WIN32)
static bench_stamp stamp_now(void) {
    bench_stamp s;
    LARGE_INTEGER f, q;
    ULONG64 c = 0;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&q);
    s.ns = (double)q.QuadPart * 1e9 / (double)f.QuadPart;
    s.have_cycles = QueryThreadCycleTime(GetCurrentThread(), &c) ? 1 : 0;
    s.cycles = s.have_cycles ? (double)c : 0.0;
    return s;
}

static void pin_and_prioritise(void) {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    const char *aff = getenv("GS_AFF");
    if (aff) SetProcessAffinityMask(GetCurrentProcess(), (DWORD_PTR)strtoull(aff, NULL, 0));
}
#else
static bench_stamp stamp_now(void) {
    bench_stamp s;
    struct timespec ts;
    s.cycles = 0.0;
    s.have_cycles = 0;
#if defined(CLOCK_MONOTONIC)
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        s.ns = (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
    else
#endif
        s.ns = (double)clock() * 1e9 / (double)CLOCKS_PER_SEC;
    return s;
}

static void pin_and_prioritise(void) {
#if defined(__linux__)
    const char *aff = getenv("GS_AFF");
    if (aff) {
        unsigned long mask = strtoul(aff, NULL, 0);
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int i = 0; i < 64; i++)
            if (mask & (1ul << i)) CPU_SET(i, &set);
        sched_setaffinity(0, sizeof(set), &set);
    }
#endif
}
#endif

static void warm_cpu(void) {
    volatile unsigned long long x = 0;
    double t0 = stamp_now().ns;
    while (stamp_now().ns - t0 < 3e8) x++;
    (void)x;
}

static uint8_t *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0) { fclose(f); return NULL; }
    uint8_t *b = (uint8_t *)malloc((size_t)n ? (size_t)n : 1);
    if (!b) { fclose(f); return NULL; }
    if (n && fread(b, 1, (size_t)n, f) != (size_t)n) { free(b); fclose(f); return NULL; }
    fclose(f);
    *len = (size_t)n;
    return b;
}

static void print_rate(const char *name, double cycles, double ns, double bytes, int have_cycles) {
    printf(" %s_cpb=", name);
    if (have_cycles && cycles > 0.0) printf("%.4f", cycles / bytes);
    else printf("n/a");
    printf(" %s_mbs=%.2f", name, 1000.0 * bytes / ns);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <dict.gsdc> <input> <enc_iters> <dec_iters>\n", argv[0]);
        return 2;
    }
    size_t dl = 0, il = 0;
    uint8_t *db = read_file(argv[1], &dl);
    uint8_t *ib = read_file(argv[2], &il);
    if (!db || !ib) { fprintf(stderr, "cannot read dict or input\n"); return 1; }
    if (il == 0) { fprintf(stderr, "input is empty\n"); return 1; }
    gs_dict *d = NULL;
    int r = gs_dict_from_bytes(db, dl, &d);
    free(db);
    if (r != GS_OK) { fprintf(stderr, "load: %s\n", gs_last_error()); return 1; }

    size_t enc_iters = (size_t)atoll(argv[3]);
    size_t dec_iters = (size_t)atoll(argv[4]);
    if (enc_iters < 4) enc_iters = 4;
    if (dec_iters < 4) dec_iters = 4;
    const char *unknown_env = getenv("GS_DECODE_UNKNOWN");
    int unknown_len = unknown_env && unknown_env[0];
    int64_t u16_expected = unknown_len ? -1 : (int64_t)il;
    size_t per = enc_iters / 4, dper = dec_iters / 4;
    gs_tokenize_options opts = { GS_STRATEGY_GREEDY, 0, 1 };

    uint16_t *tok = (uint16_t *)malloc(sizeof(uint16_t) * il);
    uint8_t *dst = (uint8_t *)malloc(il + 64);
    if (!tok || !dst) { fprintf(stderr, "out of memory\n"); return 1; }

    pin_and_prioritise();
    warm_cpu();

    size_t nt = 0;
    r = gs_encode_u16(d, ib, il, &opts, tok, il, &nt);
    if (r != GS_OK) { fprintf(stderr, "%s\n", gs_last_error()); return 1; }
    uint8_t *packed = NULL;
    size_t plen = 0;
    r = gs_pack_u16(d, tok, nt, 0xff, &packed, &plen);
    if (r != GS_OK) { fprintf(stderr, "%s\n", gs_last_error()); return 1; }
    uint16_t *un = NULL;
    size_t unn = 0;
    if (gs_unpack_u16(d, packed, plen, &un, &unn) == GS_OK) {
        if (unn != nt || (nt && memcmp(un, tok, nt * sizeof(uint16_t)) != 0)) {
            fprintf(stderr, "unpack verify failed\n");
            return 1;
        }
        free(un);
    }
    if (gs_decode_packed_into(d, packed, plen, dst, il + 64, il) != GS_OK ||
        memcmp(dst, ib, il) != 0) {
        fprintf(stderr, "decode verify failed\n");
        return 1;
    }
    if (gs_decode_u16_into(d, tok, nt, dst, il + 64, u16_expected) != GS_OK ||
        memcmp(dst, ib, il) != 0) {
        fprintf(stderr, "u16 decode verify failed\n");
        return 1;
    }

    volatile unsigned long long acc = 0;
    {
        double w0 = stamp_now().ns;
        do {
            if (gs_decode_u16_into(d, tok, nt, dst, il + 64, u16_expected) != GS_OK) return 1;
            acc += dst[il - 1];
        } while (stamp_now().ns - w0 < 1e8);
    }

    double enc_best_c = 1e300, enc_best_n = 1e300;
    double pk_best_c = 1e300, pk_best_n = 1e300;
    double in_best_c = 1e300, in_best_n = 1e300;
    double bytes = (double)il * (double)per, dbytes = (double)il * (double)dper;
    int have_cycles = 1;
    for (int round = 0; round < 4; round++) {
        bench_stamp s0 = stamp_now();
        for (size_t k = 0; k < per; k++) {
            if (gs_encode_u16(d, ib, il, &opts, tok, il, &nt) != GS_OK) return 1;
            acc += tok[nt ? nt - 1 : 0];
        }
        bench_stamp s1 = stamp_now();
        if (!s0.have_cycles || !s1.have_cycles) have_cycles = 0;
        double dc = s1.cycles - s0.cycles, dn = s1.ns - s0.ns;
        if (dc > 0 && dc < enc_best_c) enc_best_c = dc;
        if (dn < enc_best_n) enc_best_n = dn;

        s0 = stamp_now();
        for (size_t k = 0; k < dper; k++) {
            if (gs_decode_packed_into(d, packed, plen, dst, il + 64, il) != GS_OK) return 1;
            acc += dst[il - 1];
        }
        s1 = stamp_now();
        if (!s0.have_cycles || !s1.have_cycles) have_cycles = 0;
        dc = s1.cycles - s0.cycles; dn = s1.ns - s0.ns;
        if (dc > 0 && dc < pk_best_c) pk_best_c = dc;
        if (dn < pk_best_n) pk_best_n = dn;

        s0 = stamp_now();
        for (size_t k = 0; k < dper; k++) {
            if (gs_decode_u16_into(d, tok, nt, dst, il + 64, u16_expected) != GS_OK) return 1;
            acc += dst[il - 1];
        }
        s1 = stamp_now();
        if (!s0.have_cycles || !s1.have_cycles) have_cycles = 0;
        dc = s1.cycles - s0.cycles; dn = s1.ns - s0.ns;
        if (dc > 0 && dc < in_best_c) in_best_c = dc;
        if (dn < in_best_n) in_best_n = dn;
    }

    printf("tokens=%zu packed=%zu mode=%02x", nt, plen, plen ? packed[0] : 0);
    print_rate("enc", enc_best_c, enc_best_n, bytes, have_cycles);
    print_rate("pk", pk_best_c, pk_best_n, dbytes, have_cycles);
    print_rate("in", in_best_c, in_best_n, dbytes, have_cycles);
    printf(" acc=%llu\n", (unsigned long long)acc);
    free(dst); free(packed); free(tok); free(ib); gs_dict_free(d);
    return 0;
}
