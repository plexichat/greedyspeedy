/* Multi-thread throughput benchmark for encode and zero-allocation decode.
 *
 * Each worker processes the full input with its own output buffers through a
 * shared immutable dictionary.  Workers run in synchronized phases; reported
 * GB/s is aggregate bytes processed by all workers divided by phase wall time
 * (1 GB = 1,000,000,000 bytes).  The README benchmark tables stay single-thread.
 *
 * usage: gs_mt <dict.gsdc> <input> <threads> <enc_iters> <dec_iters>
 * Each worker processes the full input, so aggregate bytes per phase are
 * input_bytes * threads * iterations.  No CPU affinity is set; run on an idle
 * machine for stable scaling.
 */
#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#  define _GNU_SOURCE
#endif
#include "greedyspeedy.h"
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#else
#  include <pthread.h>
#endif

#define MT_MAX_THREADS 64
#define MT_MAX_ROUNDS 100

#if defined(_WIN32)
typedef HANDLE mt_thread;
#else
typedef pthread_t mt_thread;
#endif

typedef struct {
#if defined(_WIN32)
    SRWLOCK lock;
    CONDITION_VARIABLE cv;
#else
    pthread_mutex_t lock;
    pthread_cond_t cv;
#endif
    int total;
    int count;
    int generation;
} mt_barrier;

static void barrier_init(mt_barrier *b, int total) {
#if defined(_WIN32)
    InitializeSRWLock(&b->lock);
    InitializeConditionVariable(&b->cv);
#else
    pthread_mutex_init(&b->lock, NULL);
    pthread_cond_init(&b->cv, NULL);
#endif
    b->total = total;
    b->count = 0;
    b->generation = 0;
}

static void barrier_destroy(mt_barrier *b) {
#if defined(_WIN32)
    (void)b;
#else
    pthread_cond_destroy(&b->cv);
    pthread_mutex_destroy(&b->lock);
#endif
}

static void barrier_wait(mt_barrier *b) {
#if defined(_WIN32)
    AcquireSRWLockExclusive(&b->lock);
    int gen = b->generation;
    if (++b->count == b->total) {
        b->count = 0;
        b->generation++;
        WakeAllConditionVariable(&b->cv);
    } else {
        while (b->generation == gen)
            SleepConditionVariableSRW(&b->cv, &b->lock, INFINITE, 0);
    }
    ReleaseSRWLockExclusive(&b->lock);
#else
    pthread_mutex_lock(&b->lock);
    int gen = b->generation;
    if (++b->count == b->total) {
        b->count = 0;
        b->generation++;
        pthread_cond_broadcast(&b->cv);
    } else {
        while (b->generation == gen)
            pthread_cond_wait(&b->cv, &b->lock);
    }
    pthread_mutex_unlock(&b->lock);
#endif
}

static double now_ns(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq;
    static int have_freq;
    if (!have_freq) {
        QueryPerformanceFrequency(&freq);
        have_freq = 1;
    }
    LARGE_INTEGER q;
    QueryPerformanceCounter(&q);
    return (double)q.QuadPart * 1e9 / (double)freq.QuadPart;
#else
    struct timespec ts;
#if defined(CLOCK_MONOTONIC)
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
#endif
    return (double)clock() * 1e9 / (double)CLOCKS_PER_SEC;
#endif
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

typedef struct {
    const gs_dict *dict;
    const uint8_t *input;
    size_t ilen;
    size_t enc_iters;
    size_t dec_iters;
    int rounds;
    int index;
    mt_barrier *bar;
    int failed;
    unsigned long long acc;
    size_t tokens;
    size_t packed;
    unsigned mode;
    double enc_start[MT_MAX_ROUNDS], enc_end[MT_MAX_ROUNDS];
    double pk_start[MT_MAX_ROUNDS], pk_end[MT_MAX_ROUNDS];
    double in_start[MT_MAX_ROUNDS], in_end[MT_MAX_ROUNDS];
} worker_ctx;

static void worker_main(worker_ctx *w) {
    uint16_t *tok = NULL;
    uint8_t *dst = NULL;
    uint8_t *packed = NULL;
    gs_tokenize_options opts = { GS_STRATEGY_GREEDY, 0, 1 };
    size_t nt = 0, plen = 0;

    if (w->ilen > (size_t)-1 / sizeof(uint16_t) - GS_DECODE_HEADROOM) {
        fprintf(stderr, "worker %d: input too large\n", w->index);
        w->failed = 1;
        goto sync;
    }
    tok = (uint16_t *)malloc(sizeof(uint16_t) * w->ilen);
    dst = (uint8_t *)malloc(w->ilen + GS_DECODE_HEADROOM);
    if (!tok || !dst) {
        fprintf(stderr, "worker %d: out of memory\n", w->index);
        w->failed = 1;
        goto sync;
    }
    if (gs_encode_u16(w->dict, w->input, w->ilen, &opts, tok, w->ilen, &nt) != GS_OK) {
        fprintf(stderr, "worker %d encode: %s\n", w->index, gs_last_error());
        w->failed = 1;
        goto sync;
    }
    if (gs_pack_u16(w->dict, tok, nt, 0xff, &packed, &plen) != GS_OK) {
        fprintf(stderr, "worker %d pack: %s\n", w->index, gs_last_error());
        w->failed = 1;
        goto sync;
    }
    uint16_t *un = NULL;
    size_t unn = 0;
    if (gs_unpack_u16(w->dict, packed, plen, &un, &unn) != GS_OK) {
        fprintf(stderr, "worker %d unpack: %s\n", w->index, gs_last_error());
        w->failed = 1;
        goto sync;
    }
    if (unn != nt || (nt && memcmp(un, tok, nt * sizeof(uint16_t)) != 0)) {
        fprintf(stderr, "worker %d unpack verify failed\n", w->index);
        free(un);
        w->failed = 1;
        goto sync;
    }
    free(un);
    if (gs_decode_packed_into(w->dict, packed, plen, dst, w->ilen + GS_DECODE_HEADROOM, w->ilen) != GS_OK ||
        memcmp(dst, w->input, w->ilen) != 0) {
        fprintf(stderr, "worker %d packed decode verify failed\n", w->index);
        w->failed = 1;
        goto sync;
    }
    if (gs_decode_u16_into(w->dict, tok, nt, dst, w->ilen + GS_DECODE_HEADROOM, (int64_t)w->ilen) != GS_OK ||
        memcmp(dst, w->input, w->ilen) != 0) {
        fprintf(stderr, "worker %d u16 decode verify failed\n", w->index);
        w->failed = 1;
        goto sync;
    }

    w->tokens = nt;
    w->packed = plen;
    w->mode = plen ? packed[0] : 0;
    {
        double w0 = now_ns();
        do {
            if (gs_encode_u16(w->dict, w->input, w->ilen, &opts, tok, w->ilen, &nt) != GS_OK ||
                gs_decode_packed_into(w->dict, packed, plen, dst, w->ilen + GS_DECODE_HEADROOM, w->ilen) != GS_OK ||
                gs_decode_u16_into(w->dict, tok, nt, dst, w->ilen + GS_DECODE_HEADROOM, (int64_t)w->ilen) != GS_OK) {
                fprintf(stderr, "worker %d warmup failed\n", w->index);
                w->failed = 1;
                break;
            }
            w->acc += dst[w->ilen - 1];
        } while (now_ns() - w0 < 1e8);
    }

sync:
    for (int round = 0; round < w->rounds; round++) {
        barrier_wait(w->bar);
        double s = now_ns();
        if (!w->failed) {
            for (size_t k = 0; k < w->enc_iters; k++) {
                if (gs_encode_u16(w->dict, w->input, w->ilen, &opts, tok, w->ilen, &nt) != GS_OK) {
                    fprintf(stderr, "worker %d encode failed\n", w->index);
                    w->failed = 1;
                    break;
                }
                w->acc += tok[nt ? nt - 1 : 0];
            }
        }
        double e = now_ns();
        w->enc_start[round] = s;
        w->enc_end[round] = e;
        barrier_wait(w->bar);

        s = now_ns();
        if (!w->failed) {
            for (size_t k = 0; k < w->dec_iters; k++) {
                if (gs_decode_packed_into(w->dict, packed, plen, dst, w->ilen + GS_DECODE_HEADROOM, w->ilen) != GS_OK) {
                    fprintf(stderr, "worker %d packed decode failed\n", w->index);
                    w->failed = 1;
                    break;
                }
                w->acc += dst[w->ilen - 1];
            }
        }
        e = now_ns();
        w->pk_start[round] = s;
        w->pk_end[round] = e;
        barrier_wait(w->bar);

        s = now_ns();
        if (!w->failed) {
            for (size_t k = 0; k < w->dec_iters; k++) {
                if (gs_decode_u16_into(w->dict, tok, nt, dst, w->ilen + GS_DECODE_HEADROOM, (int64_t)w->ilen) != GS_OK) {
                    fprintf(stderr, "worker %d u16 decode failed\n", w->index);
                    w->failed = 1;
                    break;
                }
                w->acc += dst[w->ilen - 1];
            }
        }
        e = now_ns();
        w->in_start[round] = s;
        w->in_end[round] = e;
        barrier_wait(w->bar);
    }

    free(dst);
    free(packed);
    free(tok);
}

#if defined(_WIN32)
static DWORD WINAPI worker_entry(LPVOID p) {
    worker_main((worker_ctx *)p);
    return 0;
}
#else
static void *worker_entry(void *p) {
    worker_main((worker_ctx *)p);
    return NULL;
}
#endif

int main(int argc, char **argv) {
    (void)now_ns();
    if (argc != 6 && argc != 7) {
        fprintf(stderr, "usage: %s <dict.gsdc> <input> <threads> <enc_iters> <dec_iters> [rounds]\n", argv[0]);
        return 2;
    }
    int threads = atoi(argv[3]);
    if (threads < 1 || threads > MT_MAX_THREADS) {
        fprintf(stderr, "threads must be in 1..%d\n", MT_MAX_THREADS);
        return 2;
    }
    size_t enc_iters = (size_t)atoll(argv[4]);
    size_t dec_iters = (size_t)atoll(argv[5]);
    if (enc_iters < 1) enc_iters = 1;
    if (dec_iters < 1) dec_iters = 1;
    int rounds = argc == 7 ? atoi(argv[6]) : 3;
    if (rounds < 1 || rounds > 100) {
        fprintf(stderr, "rounds must be in 1..100\n");
        return 2;
    }

    size_t dl = 0, il = 0;
    uint8_t *db = read_file(argv[1], &dl);
    uint8_t *ib = read_file(argv[2], &il);
    if (!db || !ib) { free(db); free(ib); fprintf(stderr, "cannot read dict or input\n"); return 1; }
    if (il == 0) { free(db); free(ib); fprintf(stderr, "input is empty\n"); return 1; }
    gs_dict *d = NULL;
    int r = gs_dict_from_bytes(db, dl, &d);
    free(db);
    if (r != GS_OK) { fprintf(stderr, "load: %s\n", gs_last_error()); return 1; }

    worker_ctx *work = (worker_ctx *)calloc((size_t)threads, sizeof(worker_ctx));
    mt_thread *handles = (mt_thread *)calloc((size_t)threads, sizeof(mt_thread));
    if (!work || !handles) { fprintf(stderr, "out of memory\n"); return 1; }
    mt_barrier bar;
    barrier_init(&bar, threads + 1);
    for (int i = 0; i < threads; i++) {
        work[i].dict = d;
        work[i].input = ib;
        work[i].ilen = il;
        work[i].enc_iters = enc_iters;
        work[i].dec_iters = dec_iters;
        work[i].rounds = rounds;
        work[i].index = i;
        work[i].bar = &bar;
#if defined(_WIN32)
        handles[i] = CreateThread(NULL, 0, worker_entry, &work[i], 0, NULL);
        if (!handles[i]) {
            fprintf(stderr, "cannot start worker %d\n", i);
            return 1;
        }
#else
        if (pthread_create(&handles[i], NULL, worker_entry, &work[i]) != 0) {
            fprintf(stderr, "cannot start worker %d\n", i);
            return 1;
        }
#endif
    }

    for (int round = 0; round < rounds; round++) {
        barrier_wait(&bar); /* all workers are warmed and ready */
        barrier_wait(&bar); /* encode done, packed decode starts */
        barrier_wait(&bar); /* packed decode done, u16 decode starts */
        barrier_wait(&bar); /* u16 decode done */
    }

    int failed = 0;
    for (int i = 0; i < threads; i++) {
#if defined(_WIN32)
        WaitForSingleObject(handles[i], INFINITE);
        CloseHandle(handles[i]);
#else
        pthread_join(handles[i], NULL);
#endif
        if (work[i].failed) failed = 1;
        else if (work[i].tokens != work[0].tokens || work[i].packed != work[0].packed ||
                 work[i].mode != work[0].mode) {
            fprintf(stderr, "worker %d metadata mismatch\n", i);
            failed = 1;
        }
    }
    barrier_destroy(&bar);

    if (failed) {
        free(handles);
        free(work);
        free(ib);
        gs_dict_free(d);
        return 1;
    }

    double enc_best_ns = DBL_MAX, pk_best_ns = DBL_MAX, in_best_ns = DBL_MAX;
    for (int round = 0; round < rounds; round++) {
        double es = DBL_MAX, ee = 0.0, ps = DBL_MAX, pe = 0.0, is = DBL_MAX, ie = 0.0;
        for (int i = 0; i < threads; i++) {
            if (work[i].enc_start[round] < es) es = work[i].enc_start[round];
            if (work[i].enc_end[round] > ee) ee = work[i].enc_end[round];
            if (work[i].pk_start[round] < ps) ps = work[i].pk_start[round];
            if (work[i].pk_end[round] > pe) pe = work[i].pk_end[round];
            if (work[i].in_start[round] < is) is = work[i].in_start[round];
            if (work[i].in_end[round] > ie) ie = work[i].in_end[round];
        }
        if (ee > es && ee - es < enc_best_ns) enc_best_ns = ee - es;
        if (pe > ps && pe - ps < pk_best_ns) pk_best_ns = pe - ps;
        if (ie > is && ie - is < in_best_ns) in_best_ns = ie - is;
    }
    double enc_bytes = (double)il * (double)threads * (double)enc_iters;
    double dec_bytes = (double)il * (double)threads * (double)dec_iters;
    if (enc_best_ns == DBL_MAX) enc_best_ns = 1.0;
    if (pk_best_ns == DBL_MAX) pk_best_ns = 1.0;
    if (in_best_ns == DBL_MAX) in_best_ns = 1.0;
    unsigned long long acc = 0;
    for (int i = 0; i < threads; i++) acc += work[i].acc;

    printf("threads=%d rounds=%d bytes=%zu enc_gbs=%.3f enc_bytes=%.0f "
           "pk_gbs=%.3f pk_bytes=%.0f in_gbs=%.3f in_bytes=%.0f "
           "tokens=%zu packed=%zu mode=%02x acc=%llu\n",
           threads, rounds, il,
           enc_bytes / enc_best_ns, enc_bytes,
           dec_bytes / pk_best_ns, dec_bytes,
           dec_bytes / in_best_ns, dec_bytes,
           work[0].tokens, work[0].packed, work[0].mode, acc);

    free(handles);
    free(work);
    free(ib);
    gs_dict_free(d);
    return 0;
}
