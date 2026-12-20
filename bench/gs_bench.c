#include "greedyspeedy.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double g_cycles_per_ns = 1.0;

static double bench_now_ns(void) {
    ULONG64 cycles = 0;
    if (QueryThreadCycleTime(GetCurrentThread(), &cycles))
        return (double)cycles / g_cycles_per_ns;
    return (double)clock() * 1e9 / (double)CLOCKS_PER_SEC;
}

/* Calibrate the thread-cycle counter against wall time.  Take the fastest
 * of several short samples so preemption only affects unused samples. */
static void bench_calibrate(void) {
    LARGE_INTEGER freq;
    QueryPerformanceFrequency(&freq);
    double best = 0.0;
    for (int k = 0; k < 5; k++) {
        LARGE_INTEGER q0, q1;
        ULONG64 c0 = 0, c1 = 0;
        QueryPerformanceCounter(&q0);
        QueryThreadCycleTime(GetCurrentThread(), &c0);
        do {
            QueryPerformanceCounter(&q1);
        } while ((double)(q1.QuadPart - q0.QuadPart) * 1e9 / (double)freq.QuadPart < 1e7);
        QueryThreadCycleTime(GetCurrentThread(), &c1);
        double ns = (double)(q1.QuadPart - q0.QuadPart) * 1e9 / (double)freq.QuadPart;
        double rate = (double)(c1 - c0) / ns;
        if (rate > best) best = rate;
    }
    if (best > 0.0) g_cycles_per_ns = best;
}
#else
static double bench_now_ns(void) {
#if defined(CLOCK_THREAD_CPUTIME_ID)
    struct timespec ts;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0)
        return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
#endif
    return (double)clock() * 1e9 / (double)CLOCKS_PER_SEC;
}
static void bench_calibrate(void) {}
#endif

static uint8_t *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    if (n < 0) { fclose(f); return NULL; }
    uint8_t *b = (uint8_t *)malloc((size_t)n ? (size_t)n : 1);
    if (!b) { fclose(f); return NULL; }
    if (n && fread(b, 1, (size_t)n, f) != (size_t)n) { free(b); fclose(f); return NULL; }
    fclose(f); *len = (size_t)n; return b;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <dict.gsdc> <input> <iters> [greedy|backtrack|minimal|weighted|context|beam] [lookahead] [beam_width]\n", argv[0]);
        return 2;
    }
    size_t dl = 0, il = 0;
    uint8_t *db = read_file(argv[1], &dl);
    uint8_t *ib = read_file(argv[2], &il);
    if (!db || !ib) { fprintf(stderr, "cannot read dict or input\n"); return 1; }
    gs_dict *d = NULL;
    int r = gs_dict_from_bytes(db, dl, &d);
    free(db);
    if (r != GS_OK) { fprintf(stderr, "%s\n", gs_last_error()); return 1; }
    size_t iters = (size_t)atoll(argv[3]);
    gs_tokenize_options opts = { GS_STRATEGY_GREEDY, 0, 1 };
    if (argc >= 5) {
        const char *s = argv[4];
        if (!strcmp(s, "backtrack")) opts.strategy = GS_STRATEGY_BACKTRACK;
        else if (!strcmp(s, "minimal")) opts.strategy = GS_STRATEGY_MINIMAL;
        else if (!strcmp(s, "weighted")) opts.strategy = GS_STRATEGY_WEIGHTED;
        else if (!strcmp(s, "context")) opts.strategy = GS_STRATEGY_CONTEXT;
        else if (!strcmp(s, "beam")) opts.strategy = GS_STRATEGY_BEAM;
    }
    if (argc >= 6) opts.lookahead = (size_t)atoll(argv[5]);
    if (argc >= 7) opts.beam_width = (size_t)atoll(argv[6]);
    uint16_t *tok = (uint16_t *)malloc(sizeof(uint16_t) * (il ? il : 1));
    size_t nt = 0, total = 0;
    bench_calibrate();
    r = gs_encode_u16(d, ib, il, &opts, tok, il, &nt);
    if (r != GS_OK) { fprintf(stderr, "%s\n", gs_last_error()); return 1; }
    if (iters < 4) iters = 4;
    size_t per = iters / 4;
    double best = 1e300;
    for (int round = 0; round < 4; round++) {
        double t0 = bench_now_ns();
        for (size_t k = 0; k < per; k++) {
            r = gs_encode_u16(d, ib, il, &opts, tok, il, &nt);
            if (r != GS_OK) { fprintf(stderr, "%s\n", gs_last_error()); return 1; }
            total += nt;
        }
        double dt = bench_now_ns() - t0;
        if (dt < best) best = dt;
    }
    double ns_per_byte = best / ((double)il * (double)per);
    printf("tokens=%zu iters=%zu total=%zu ms=%.3f ns_per_byte=%.4f\n",
           nt, iters, total, ns_per_byte * (double)il * (double)iters / 1e6, ns_per_byte);
    free(tok); free(ib); gs_dict_free(d);
    return 0;
}
