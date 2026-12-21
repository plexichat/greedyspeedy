#if defined(__APPLE__)
#  if !defined(_DARWIN_C_SOURCE)
#    define _DARWIN_C_SOURCE
#  endif
#elif !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif
#include "gs_internal.h"
#include "unicode_tables.h"
#include <math.h>
#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <pthread.h>
#  include <unistd.h>
#  if defined(__APPLE__)
#    include <sys/sysctl.h>
#  endif
#endif

#define GS_COUNT_BLOCK (4u << 20)
#define GS_COUNT_GROUP_CHUNKS 32u
#define GS_SAMPLE_BLOCK (1u << 20)
#define GS_MAX_TRAIN_INPUT (10ull << 30)
#define GS_DEFAULT_MAX_WORDS (1u << 20)
#define GS_PAIR_CAP_PER_WORD 4u
#define GS_TRAIN_MAX_THREADS 16

/* Minimal worker-thread helper for data-parallel training steps. */
typedef struct {
    void (*run)(void *arg);
    void *arg;
} gs_work;

#if defined(_WIN32)
static DWORD WINAPI gs_work_tramp(LPVOID p) {
    gs_work *w = (gs_work *)p;
    w->run(w->arg);
    gs_lane_scratch_cleanup();
    return 0;
}
#else
static void *gs_work_tramp(void *p) {
    gs_work *w = (gs_work *)p;
    w->run(w->arg);
    gs_lane_scratch_cleanup();
    return NULL;
}
#endif

/* Run works[0..n-1] on n threads (work 0 on the caller). A thread that
   cannot be created runs its work inline, so no work is ever dropped. */
static void gs_work_run(gs_work *works, int n) {
    if (n <= 0) return;
    if (n == 1) { works[0].run(works[0].arg); return; }
#if defined(_WIN32)
    HANDLE th[GS_TRAIN_MAX_THREADS];
    for (int i = 1; i < n; i++)
        th[i] = CreateThread(NULL, 0, gs_work_tramp, &works[i], 0, NULL);
    works[0].run(works[0].arg);
    for (int i = 1; i < n; i++) {
        if (th[i]) { WaitForSingleObject(th[i], INFINITE); CloseHandle(th[i]); }
        else works[i].run(works[i].arg);
    }
#else
    pthread_t th[GS_TRAIN_MAX_THREADS];
    int started[GS_TRAIN_MAX_THREADS];
    for (int i = 1; i < n; i++)
        started[i] = pthread_create(&th[i], NULL, gs_work_tramp, &works[i]) == 0;
    works[0].run(works[0].arg);
    for (int i = 1; i < n; i++) {
        if (started[i]) pthread_join(th[i], NULL);
        else works[i].run(works[i].arg);
    }
#endif
}

static int gs_hw_threads(void) {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwNumberOfProcessors > 0 ? (int)si.dwNumberOfProcessors : 1;
#elif defined(__APPLE__)
    int ncpu = 0;
    size_t sz = sizeof(ncpu);
    if (sysctlbyname("hw.ncpu", &ncpu, &sz, NULL, 0) == 0 && ncpu > 0) return ncpu;
    return 1;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
#endif
}

/* Worker count for one parallel step. GS_TRAIN_THREADS overrides the
   default (online CPUs, at most 8); 1 forces the serial path. */
static int gs_train_threads(size_t work_items) {
    int n = 0;
    const char *env = getenv("GS_TRAIN_THREADS");
    if (env && *env) {
        char *end = NULL;
        long v = strtol(env, &end, 10);
        if (end != env && v >= 1) {
            if (v > GS_TRAIN_MAX_THREADS) v = GS_TRAIN_MAX_THREADS;
            n = (int)v;
        }
    }
    if (n == 0) {
        n = gs_hw_threads();
        if (n > 8) n = 8;
    }
    if (n < 1) n = 1;
    if (work_items < 2) return 1;
    if ((size_t)n > work_items) n = (int)work_items;
    return n;
}

typedef struct {
    uint8_t *data;
    uint32_t len;
    uint64_t freq;
    uint16_t *sym;
    uint32_t slen, scap;
} train_word;

/* Odd slot step for walking one power-of-two hash table while merging it into
   another. Slot order is close to hash order, and inserting keys in ascending
   hash order makes linear probing quadratic; the scrambled walk keeps merge
   insertion order close to random. */
static size_t gs_scatter_step(size_t cap) {
    size_t step = (size_t)0x9E3779B1u & (cap - 1u);
    return step | 1u;
}

typedef struct {
    uint32_t key;
    uint64_t freq;
    uint32_t *words;      /* word indices containing this pair */
    uint32_t *widx;       /* open-address index into words: slot = pos + 1 */
    uint32_t n_words, cap_words, widx_cap;
    uint32_t mark;
    uint8_t used;
} pair_entry;

typedef struct {
    pair_entry *tab;
    size_t cap, len;
    uint32_t mark_counter;
} pair_map;

typedef struct {
    uint64_t freq;
    uint32_t key;
} heap_item;

typedef struct {
    heap_item *a;
    size_t n, cap;
} heap_t;

static uint32_t pair_key(uint16_t a, uint16_t b) {
    return ((uint32_t)a << 16) | b;
}
static uint16_t key_a(uint32_t k) { return (uint16_t)(k >> 16); }
static uint16_t key_b(uint32_t k) { return (uint16_t)(k & 0xffff); }

static uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}

static int pair_map_init(pair_map *m, size_t cap) {
    m->cap = cap; m->len = 0; m->mark_counter = 1;
    m->tab = (pair_entry *)calloc(cap, sizeof(pair_entry));
    return m->tab ? GS_OK : GS_ERR_NOMEM;
}
static void pair_map_free(pair_map *m) {
    if (!m->tab) return;
    for (size_t i = 0; i < m->cap; i++) { free(m->tab[i].words); free(m->tab[i].widx); }
    free(m->tab);
    m->tab = NULL; m->cap = m->len = 0;
}
static int pair_map_grow(pair_map *m) {
    size_t ncap = m->cap ? m->cap * 2 : 1024;
    pair_entry *nt = (pair_entry *)calloc(ncap, sizeof(pair_entry));
    if (!nt) return GS_ERR_NOMEM;
    for (size_t i = 0; i < m->cap; i++) {
        pair_entry *e = &m->tab[i];
        if (!e->used) continue;
        size_t j = hash32(e->key) & (ncap - 1);
        while (nt[j].used) j = (j + 1) & (ncap - 1);
        nt[j] = *e;
    }
    free(m->tab);
    m->tab = nt; m->cap = ncap;
    return GS_OK;
}
static pair_entry *pair_map_find(pair_map *m, uint32_t key) {
    if (!m->tab) return NULL;
    size_t j = hash32(key) & (m->cap - 1);
    for (;;) {
        pair_entry *e = &m->tab[j];
        if (!e->used) return NULL;
        if (e->key == key) return e;
        j = (j + 1) & (m->cap - 1);
    }
}
static pair_entry *pair_map_get(pair_map *m, uint32_t key, int create) {
    if (!m->tab) { if (pair_map_init(m, 1024) != GS_OK) return NULL; }
    if (create && (m->len + 1) * 10 >= m->cap * 6) {
        if (pair_map_grow(m) != GS_OK) return NULL;
    }
    size_t j = hash32(key) & (m->cap - 1);
    for (;;) {
        pair_entry *e = &m->tab[j];
        if (!e->used) {
            if (!create) return NULL;
            e->used = 1; e->key = key; e->freq = 0; e->words = NULL;
            e->widx = NULL; e->n_words = e->cap_words = e->widx_cap = 0; e->mark = 0;
            m->len++;
            return e;
        }
        if (e->key == key) return e;
        j = (j + 1) & (m->cap - 1);
    }
}

static uint32_t word_hash(uint32_t wi) { return wi * 2654435761u; }

static int pair_words_rehash(pair_entry *e, uint32_t want) {
    uint32_t nc = 8;
    while (nc < want * 2u) nc <<= 1;
    uint32_t *idx = (uint32_t *)calloc(nc, sizeof(uint32_t));
    if (!idx) return GS_ERR_NOMEM;
    uint32_t mask = nc - 1;
    for (uint32_t i = 0; i < e->n_words; i++) {
        uint32_t j = word_hash(e->words[i]) & mask;
        while (idx[j]) j = (j + 1) & mask;
        idx[j] = i + 1u;
    }
    free(e->widx);
    e->widx = idx; e->widx_cap = nc;
    return GS_OK;
}

static int pair_words_add(pair_entry *e, uint32_t wi) {
    if (e->widx_cap == 0) {
        if (pair_words_rehash(e, 4) != GS_OK) return GS_ERR_NOMEM;
    }
    uint32_t mask = e->widx_cap - 1;
    uint32_t j = word_hash(wi) & mask;
    for (;;) {
        uint32_t s = e->widx[j];
        if (!s) break;
        if (e->words[s - 1] == wi) return GS_OK;
        j = (j + 1) & mask;
    }
    if (e->n_words == e->cap_words) {
        uint32_t nc = e->cap_words ? e->cap_words * 2 : 4;
        uint32_t *q = (uint32_t *)realloc(e->words, sizeof(uint32_t) * nc);
        if (!q) return GS_ERR_NOMEM;
        e->words = q; e->cap_words = nc;
        if (pair_words_rehash(e, nc) != GS_OK) return GS_ERR_NOMEM;
        mask = e->widx_cap - 1;
        j = word_hash(wi) & mask;
        while (e->widx[j]) j = (j + 1) & mask;
    }
    e->words[e->n_words] = wi;
    e->widx[j] = e->n_words + 1u;
    e->n_words++;
    return GS_OK;
}
static void pair_words_remove(pair_entry *e, uint32_t wi) {
    if (e->widx_cap == 0 || e->n_words == 0) return;
    uint32_t mask = e->widx_cap - 1;
    uint32_t j = word_hash(wi) & mask;
    for (;;) {
        uint32_t s = e->widx[j];
        if (!s) return;
        if (e->words[s - 1] == wi) break;
        j = (j + 1) & mask;
    }
    uint32_t pos = e->widx[j] - 1u;
    uint32_t last = e->n_words - 1u;
    if (pos != last) {
        uint32_t moved = e->words[last];
        /* Locate moved's index slot before words[pos] is overwritten (the
           slot being deleted still points at words[pos] and would alias). */
        uint32_t k = word_hash(moved) & mask;
        while (e->widx[k] && e->words[e->widx[k] - 1] != moved) k = (k + 1) & mask;
        e->words[pos] = moved;
        e->widx[k] = pos + 1u;
    }
    uint32_t hole = j, k = (j + 1) & mask;
    while (e->widx[k]) {
        uint32_t home = word_hash(e->words[e->widx[k] - 1]) & mask;
        if (((hole - home) & mask) < ((k - home) & mask)) {
            e->widx[hole] = e->widx[k];
            hole = k;
        }
        k = (k + 1) & mask;
    }
    e->widx[hole] = 0;
    e->n_words--;
}

static int pair_words_append(pair_entry *e, const uint32_t *src, uint32_t n) {
    if (n == 0) return GS_OK;
    if (n > UINT32_MAX - e->n_words) return GS_ERR_NOMEM;
    uint32_t need = e->n_words + n;
    if (need > e->cap_words) {
        uint32_t nc = e->cap_words ? e->cap_words : 4u;
        while (nc < need) {
            if (nc > UINT32_MAX / 2u) { nc = need; break; }
            nc *= 2u;
        }
        uint32_t *q = (uint32_t *)realloc(e->words, sizeof(uint32_t) * (size_t)nc);
        if (!q) return GS_ERR_NOMEM;
        e->words = q; e->cap_words = nc;
    }
    memcpy(e->words + e->n_words, src, sizeof(uint32_t) * (size_t)n);
    e->n_words = need;
    return GS_OK;
}

static int affected_mark(pair_map *m, pair_entry *e, uint32_t key,
                         uint32_t **arr, size_t *n, size_t *cap) {
    if (!e || e->mark == m->mark_counter) return GS_OK;
    e->mark = m->mark_counter;
    if (*n == *cap) {
        size_t nc = *cap ? *cap * 2 : 64;
        uint32_t *q = (uint32_t *)realloc(*arr, sizeof(uint32_t) * nc);
        if (!q) return GS_ERR_NOMEM;
        *arr = q; *cap = nc;
    }
    (*arr)[(*n)++] = key;
    return GS_OK;
}

static int heap_push(heap_t *h, uint64_t freq, uint32_t key) {
    if (h->n == h->cap) {
        size_t nc = h->cap ? h->cap * 2 : 1024;
        heap_item *q = (heap_item *)realloc(h->a, sizeof(heap_item) * nc);
        if (!q) return GS_ERR_NOMEM;
        h->a = q; h->cap = nc;
    }
    size_t i = h->n++;
    heap_item it = { freq, key };
    while (i > 0) {
        size_t p = (i - 1) / 2;
        heap_item pi = h->a[p];
        int better = (it.freq > pi.freq) || (it.freq == pi.freq && it.key > pi.key);
        if (!better) break;
        h->a[i] = pi; i = p;
    }
    h->a[i] = it;
    return GS_OK;
}
static heap_item heap_pop(heap_t *h) {
    heap_item top = h->a[0];
    heap_item last = h->a[--h->n];
    size_t i = 0;
    for (;;) {
        size_t l = i * 2 + 1, r = l + 1, best = i;
        heap_item bi = last;
        if (l < h->n) {
            heap_item li = h->a[l];
            if ((li.freq > bi.freq) || (li.freq == bi.freq && li.key > bi.key)) { best = l; bi = li; }
        }
        if (r < h->n) {
            heap_item ri = h->a[r];
            if ((ri.freq > bi.freq) || (ri.freq == bi.freq && ri.key > bi.key)) { best = r; bi = ri; }
        }
        if (best == i) break;
        h->a[i] = h->a[best];
        i = best;
    }
    if (h->n > 0) h->a[i] = last;
    return top;
}

/* ---------------- Unicode classification (UTF-8 aware) ---------------- */

static int uc_in_ranges(const gs_uc_range *rs, size_t n, uint32_t cp) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = (lo + hi) >> 1;
        if (rs[mid].hi < cp) lo = mid + 1;
        else hi = mid;
    }
    return lo < n && rs[lo].lo <= cp && cp <= rs[lo].hi;
}

static int uc_is_space(uint32_t cp) {
    return cp == 0x20u || (cp >= 0x09u && cp <= 0x0Du) || cp == 0x85u || cp == 0xA0u ||
           cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u ||
           cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

/* Returns 1 on a valid UTF-8 scalar value, 0 on malformed input. */
static int utf8_decode(const uint8_t *p, size_t rem, uint32_t *cp, size_t *adv) {
    uint8_t b = p[0];
    if (b < 0x80u) { *cp = b; *adv = 1; return 1; }
    if (b >= 0xC2u && b <= 0xDFu) {
        if (rem < 2 || (p[1] & 0xC0u) != 0x80u) return 0;
        *cp = ((uint32_t)(b & 0x1Fu) << 6) | (uint32_t)(p[1] & 0x3Fu);
        *adv = 2;
        return 1;
    }
    if (b >= 0xE0u && b <= 0xEFu) {
        if (rem < 3 || (p[1] & 0xC0u) != 0x80u || (p[2] & 0xC0u) != 0x80u) return 0;
        uint32_t v = ((uint32_t)(b & 0x0Fu) << 12) | ((uint32_t)(p[1] & 0x3Fu) << 6) |
                     (uint32_t)(p[2] & 0x3Fu);
        if (v < 0x800u || (v >= 0xD800u && v <= 0xDFFFu)) return 0;
        *cp = v;
        *adv = 3;
        return 1;
    }
    if (b >= 0xF0u && b <= 0xF4u) {
        if (rem < 4 || (p[1] & 0xC0u) != 0x80u || (p[2] & 0xC0u) != 0x80u ||
            (p[3] & 0xC0u) != 0x80u) return 0;
        uint32_t v = ((uint32_t)(b & 0x07u) << 18) | ((uint32_t)(p[1] & 0x3Fu) << 12) |
                     ((uint32_t)(p[2] & 0x3Fu) << 6) | (uint32_t)(p[3] & 0x3Fu);
        if (v < 0x10000u || v > 0x10FFFFu) return 0;
        *cp = v;
        *adv = 4;
        return 1;
    }
    return 0;
}

/* 0 = other/punctuation, 1 = letter, 2 = number, 3 = whitespace */
static int uc_class(uint32_t cp) {
    if (cp < 0x80u) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return 1;
        if (cp >= '0' && cp <= '9') return 2;
        if (cp == ' ' || (cp >= 0x09u && cp <= 0x0Du)) return 3;
        return 0;
    }
    if (uc_is_space(cp)) return 3;
    if (uc_in_ranges(gs_uc_letters, GS_ARRAY_LEN(gs_uc_letters), cp)) return 1;
    if (uc_in_ranges(gs_uc_numbers, GS_ARRAY_LEN(gs_uc_numbers), cp)) return 2;
    return 0;
}

static int next_class(const uint8_t *p, size_t rem, size_t *adv) {
    uint32_t cp;
    size_t a;
    if (utf8_decode(p, rem, &cp, &a)) {
        *adv = a;
        return uc_class(cp);
    }
    *adv = 1;
    return -1;
}

static size_t contraction_len(const uint8_t *p, size_t rem) {
    if (rem >= 2 && p[0] == '\'' && (p[1] == 's' || p[1] == 't' || p[1] == 'm' || p[1] == 'd')) return 2;
    if (rem >= 3 && p[0] == '\'' &&
        ((p[1] == 'r' && p[2] == 'e') || (p[1] == 'v' && p[2] == 'e') || (p[1] == 'l' && p[2] == 'l'))) return 3;
    return 0;
}

typedef struct { const uint8_t *p; uint32_t len; } wref;

static int refs_push(wref **refs, size_t *n, size_t *cap, const uint8_t *p, size_t len) {
    if (*n == *cap) {
        size_t nc = *cap ? *cap * 2 : 1024;
        wref *q = (wref *)realloc(*refs, sizeof(wref) * nc);
        if (!q) return GS_ERR_NOMEM;
        *refs = q; *cap = nc;
    }
    (*refs)[*n].p = p;
    (*refs)[*n].len = (uint32_t)len;
    (*n)++;
    return GS_OK;
}

static int is_ws_delim(uint8_t b) {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}

/* Word splitting:
   Whitespace: split on ASCII space/tab/LF/CR only.
   GPT-2:  's|'t|'re|'ve|'m|'ll|'d| ?L+| ?N+| ?[^\sLN]+|\s+
   with Unicode letter/number/whitespace classes (UTF-8 aware). */
static int pretokenize_chunk(const uint8_t *in, size_t len, gs_pretokenizer pre,
                             wref **refs, size_t *n, size_t *cap) {
    if (pre == GS_PRETOK_WHITESPACE) {
        size_t pos = 0;
        while (pos < len) {
            while (pos < len && is_ws_delim(in[pos])) pos++;
            if (pos >= len) break;
            size_t j = pos;
            while (j < len && !is_ws_delim(in[j])) j++;
            if (refs_push(refs, n, cap, in + pos, j - pos) != GS_OK) return GS_ERR_NOMEM;
            pos = j;
        }
        return GS_OK;
    }
    size_t pos = 0;
    while (pos < len) {
        const uint8_t *p = in + pos;
        size_t rem = len - pos;
        size_t cl = contraction_len(p, rem);
        if (cl) {
            if (refs_push(refs, n, cap, p, cl) != GS_OK) return GS_ERR_NOMEM;
            pos += cl;
            continue;
        }
        /* Malformed UTF-8 is not matched by any arm of the split pattern
           (Unicode-mode byte regex): skip the byte. */
        if (next_class(p, rem, &cl) < 0) { pos++; continue; }
        if (p[0] == ' ' && rem >= 2) {
            size_t adv1 = 0;
            int cls1 = next_class(p + 1, rem - 1, &adv1);
            if (cls1 >= 0 && cls1 != 3) {
                size_t j = 1 + adv1;
                while (j < rem) {
                    size_t a = 0;
                    int c2 = next_class(p + j, rem - j, &a);
                    if (c2 != cls1) break;
                    j += a;
                }
                if (refs_push(refs, n, cap, p, j) != GS_OK) return GS_ERR_NOMEM;
                pos += j;
                continue;
            }
        }
        size_t adv = 0;
        int cls = next_class(p, rem, &adv);
        size_t j = adv;
        while (j < rem) {
            size_t a = 0;
            int c2 = next_class(p + j, rem - j, &a);
            if (c2 != cls) break;
            j += a;
        }
        if (refs_push(refs, n, cap, p, j) != GS_OK) return GS_ERR_NOMEM;
        pos += j;
    }
    return GS_OK;
}

/* ---------------- word frequency map (borrowed keys) ---------------- */

typedef struct {
    const uint8_t *p;
    uint32_t len;
    uint64_t freq;
    uint32_t used;
} wmap_ent;

typedef struct {
    wmap_ent *tab;
    size_t cap, len;
} word_map;

static uint64_t hash_bytes(const uint8_t *p, size_t len) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < len; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

static int word_map_init(word_map *m, size_t cap) {
    m->cap = cap; m->len = 0;
    m->tab = (wmap_ent *)calloc(cap, sizeof(wmap_ent));
    return m->tab ? GS_OK : GS_ERR_NOMEM;
}
static void word_map_free(word_map *m) {
    free(m->tab); m->tab = NULL; m->cap = m->len = 0;
}
static int word_map_rehash(word_map *m, size_t ncap) {
    wmap_ent *nt = (wmap_ent *)calloc(ncap, sizeof(wmap_ent));
    if (!nt) return GS_ERR_NOMEM;
    size_t mask = ncap - 1;
    for (size_t i = 0; i < m->cap; i++) {
        wmap_ent *e = &m->tab[i];
        if (!e->used) continue;
        size_t j = (size_t)hash_bytes(e->p, e->len) & mask;
        while (nt[j].used) j = (j + 1) & mask;
        nt[j] = *e;
    }
    free(m->tab);
    m->tab = nt;
    m->cap = ncap;
    return GS_OK;
}
static int word_map_grow(word_map *m) {
    return word_map_rehash(m, m->cap ? m->cap * 2 : 1024);
}
/* Grow m so that `want` entries fit without further rehashing. */
static int word_map_reserve(word_map *m, size_t want) {
    size_t cap = m->cap ? m->cap : 1024u;
    while ((uint64_t)want * 10u >= (uint64_t)cap * 7u) {
        if (cap > (SIZE_MAX >> 1)) return GS_ERR_NOMEM;
        cap <<= 1;
    }
    if (cap == m->cap) return GS_OK;
    return word_map_rehash(m, cap);
}

static wmap_ent *word_map_get(word_map *m, const uint8_t *p, uint32_t len, int create, int *oom) {
    *oom = 0;
    if (!m->tab) {
        if (!create) return NULL;
        if (word_map_init(m, 1024) != GS_OK) { *oom = 1; return NULL; }
    }
    if (create && (m->len + 1) * 10 >= m->cap * 7) {
        if (word_map_grow(m) != GS_OK) { *oom = 1; return NULL; }
    }
    size_t mask = m->cap - 1;
    size_t j = (size_t)hash_bytes(p, len) & mask;
    for (;;) {
        wmap_ent *e = &m->tab[j];
        if (!e->used) {
            if (!create) return NULL;
            e->used = 1; e->p = p; e->len = len; e->freq = 0;
            m->len++;
            return e;
        }
        if (e->len == len && (len == 0 || memcmp(e->p, p, len) == 0)) return e;
        j = (j + 1) & mask;
    }
}
static int word_map_add(word_map *m, const uint8_t *p, uint32_t len, uint64_t count) {
    int oom = 0;
    wmap_ent *e = word_map_get(m, p, len, 1, &oom);
    if (!e) return oom ? GS_ERR_NOMEM : GS_ERR_INVALID;
    e->freq += count;
    return GS_OK;
}
static const wmap_ent *word_map_find_const(const word_map *m, const uint8_t *p, uint32_t len) {
    if (!m->tab || m->len == 0) return NULL;
    size_t mask = m->cap - 1;
    size_t j = (size_t)hash_bytes(p, len) & mask;
    for (;;) {
        const wmap_ent *e = &m->tab[j];
        if (!e->used) return NULL;
        if (e->len == len && (len == 0 || memcmp(e->p, p, len) == 0)) return e;
        j = (j + 1) & mask;
    }
}

static int wmap_ent_cmp(const void *a, const void *b) {
    const wmap_ent *x = (const wmap_ent *)a, *y = (const wmap_ent *)b;
    if (x->freq != y->freq) return x->freq < y->freq ? -1 : 1;
    uint32_t ml = x->len < y->len ? x->len : y->len;
    int c = ml ? memcmp(x->p, y->p, ml) : 0;
    if (c) return c;
    return x->len < y->len ? -1 : (x->len > y->len ? 1 : 0);
}

/* Keep the top `max` words by (frequency, bytes) — total order. */
static int word_map_cap(word_map *m, size_t max) {
    if (m->len <= max) return GS_OK;
    size_t n = 0;
    wmap_ent *items = (wmap_ent *)malloc(sizeof(wmap_ent) * m->len);
    if (!items) return GS_ERR_NOMEM;
    for (size_t i = 0; i < m->cap; i++) if (m->tab[i].used) items[n++] = m->tab[i];
    qsort(items, n, sizeof(wmap_ent), wmap_ent_cmp);
    size_t drop = n - max;
    size_t keep = n - drop;
    wmap_ent *nt = (wmap_ent *)calloc(m->cap, sizeof(wmap_ent));
    if (!nt) { free(items); return GS_ERR_NOMEM; }
    size_t mask = m->cap - 1;
    for (size_t i = 0; i < keep; i++) {
        wmap_ent *e = &items[drop + i];
        size_t j = (size_t)hash_bytes(e->p, e->len) & mask;
        while (nt[j].used) j = (j + 1) & mask;
        nt[j] = *e;
    }
    free(m->tab);
    m->tab = nt;
    m->len = keep;
    free(items);
    return GS_OK;
}

static int count_chunk(word_map *m, const uint8_t *in, size_t len, gs_pretokenizer pre) {
    wref *refs = NULL; size_t n = 0, cap = 0;
    if (pretokenize_chunk(in, len, pre, &refs, &n, &cap) != GS_OK) { free(refs); return GS_ERR_NOMEM; }
    int r = GS_OK;
    for (size_t i = 0; i < n; i++) {
        r = word_map_add(m, refs[i].p, refs[i].len, 1);
        if (r != GS_OK) break;
    }
    free(refs);
    return r;
}

static int recount_chunk(word_map *out, const word_map *survivors,
                         const uint8_t *in, size_t len, gs_pretokenizer pre) {
    wref *refs = NULL; size_t n = 0, cap = 0;
    if (pretokenize_chunk(in, len, pre, &refs, &n, &cap) != GS_OK) { free(refs); return GS_ERR_NOMEM; }
    int r = GS_OK;
    for (size_t i = 0; i < n; i++) {
        if (word_map_find_const(survivors, refs[i].p, refs[i].len)) {
            r = word_map_add(out, refs[i].p, refs[i].len, 1);
            if (r != GS_OK) break;
        }
    }
    free(refs);
    return r;
}

#define GS_COUNT_CHUNKS_PER_WORKER 4u

typedef struct {
    const uint8_t *sample;
    size_t sample_len;
    gs_pretokenizer pre;
    size_t chunk, chunk_end;    /* range [chunk, chunk_end) */
    const word_map *survivors;  /* NULL: count all words; else recount only survivors */
    word_map map;
    int rc;
} count_task;

static void count_task_run(void *p) {
    count_task *t = (count_task *)p;
    for (size_t c = t->chunk; c < t->chunk_end; c++) {
        size_t off = c * GS_COUNT_BLOCK;
        size_t clen = t->sample_len - off < GS_COUNT_BLOCK ? t->sample_len - off : GS_COUNT_BLOCK;
        int r = t->survivors
                    ? recount_chunk(&t->map, t->survivors, t->sample + off, clen, t->pre)
                    : count_chunk(&t->map, t->sample + off, clen, t->pre);
        if (r != GS_OK) { t->rc = r; return; }
    }
}

/* Count (or recount) chunks [c0..c1) into acc. Parallel mode gives each worker
   a run of chunks and merges the workers' local maps in worker order, so word
   frequencies and the word set match the serial loop. Recounts are cheap and
   always run serially. */
static int count_chunks_parallel(word_map *acc, const uint8_t *sample, size_t sample_len,
                                 gs_pretokenizer pre, size_t c0, size_t c1,
                                 const word_map *survivors, int nthreads) {
    if (survivors) nthreads = 1;
    if (nthreads > GS_TRAIN_MAX_THREADS) nthreads = GS_TRAIN_MAX_THREADS;
    if (nthreads <= 1) {
        for (size_t c = c0; c < c1; c++) {
            size_t off = c * GS_COUNT_BLOCK;
            size_t clen = sample_len - off < GS_COUNT_BLOCK ? sample_len - off : GS_COUNT_BLOCK;
            int r = survivors ? recount_chunk(acc, survivors, sample + off, clen, pre)
                              : count_chunk(acc, sample + off, clen, pre);
            if (r != GS_OK) return r;
        }
        return GS_OK;
    }
    int r = GS_OK;
    size_t window = (size_t)nthreads * GS_COUNT_CHUNKS_PER_WORKER;
    for (size_t w = c0; w < c1 && r == GS_OK; w += window) {
        size_t we = w + window;
        if (we > c1) we = c1;
        count_task tasks[GS_TRAIN_MAX_THREADS];
        gs_work works[GS_TRAIN_MAX_THREADS];
        memset(tasks, 0, sizeof(tasks));
        int n = 0;
        size_t pos = w;
        for (int i = 0; i < nthreads && pos < we; i++) {
            size_t ce = pos + GS_COUNT_CHUNKS_PER_WORKER;
            if (ce > we) ce = we;
            tasks[n].sample = sample;
            tasks[n].sample_len = sample_len;
            tasks[n].pre = pre;
            tasks[n].chunk = pos;
            tasks[n].chunk_end = ce;
            tasks[n].survivors = NULL;
            tasks[n].rc = GS_OK;
            works[n].run = count_task_run;
            works[n].arg = &tasks[n];
            n++;
            pos = ce;
        }
        gs_work_run(works, n);
        size_t want = acc->len;
        for (int i = 0; i < n; i++) {
            if (tasks[i].rc != GS_OK) { r = tasks[i].rc; break; }
            if (tasks[i].map.len > SIZE_MAX - want) { r = GS_ERR_NOMEM; break; }
            want += tasks[i].map.len;
        }
        if (r == GS_OK && want > acc->len && word_map_reserve(acc, want) != GS_OK)
            r = GS_ERR_NOMEM;
        for (int i = 0; i < n && r == GS_OK; i++) {
            word_map *lm = &tasks[i].map;
            size_t step = lm->cap ? gs_scatter_step(lm->cap) : 0;
            size_t j = 0;
            for (size_t visit = 0; visit < lm->cap; visit++, j = (j + step) & (lm->cap - 1u)) {
                wmap_ent *e = &lm->tab[j];
                if (!e->used) continue;
                r = word_map_add(acc, e->p, e->len, e->freq);
                if (r != GS_OK) break;
            }
        }
        for (int i = 0; i < n; i++) word_map_free(&tasks[i].map);
    }
    return r;
}

static int count_chunks_bounded(word_map *acc, const uint8_t *sample, size_t sample_len,
                                gs_pretokenizer pre, size_t max_words,
                                int *pruned_out) {
    *pruned_out = 0;
    if (sample_len == 0) return GS_OK;
    size_t n_chunks = (sample_len + GS_COUNT_BLOCK - 1u) / GS_COUNT_BLOCK;
    /* Below two full chunks the thread start-up and merge cost outweigh the
       gain, so keep small samples on the serial path. */
    int ntw = sample_len >= 2u * GS_COUNT_BLOCK ? gs_train_threads(n_chunks) : 1;
    if (ntw > 4) ntw = 4;
    if (max_words == 0 || n_chunks <= GS_COUNT_GROUP_CHUNKS) {
        int r = count_chunks_parallel(acc, sample, sample_len, pre, 0, n_chunks, NULL, ntw);
        if (r != GS_OK) return r;
        if (max_words > 0 && acc->len > max_words) {
            r = word_map_cap(acc, max_words);
            if (r != GS_OK) return r;
            /* recount survivors exactly */
            word_map surv = *acc;
            word_map out = {0};
            r = count_chunks_parallel(&out, sample, sample_len, pre, 0, n_chunks, &surv, ntw);
            if (r != GS_OK) { word_map_free(&out); return r; }
            word_map_free(acc);
            *acc = out;
        }
        return GS_OK;
    }
    int pruned = 0;
    for (size_t g = 0; g < n_chunks; g += GS_COUNT_GROUP_CHUNKS) {
        size_t ge = g + GS_COUNT_GROUP_CHUNKS;
        if (ge > n_chunks) ge = n_chunks;
        word_map grp = {0};
        int r = count_chunks_parallel(&grp, sample, sample_len, pre, g, ge, NULL, ntw);
        if (r != GS_OK) { word_map_free(&grp); return r; }
        if (grp.len > SIZE_MAX - acc->len) { word_map_free(&grp); return GS_ERR_NOMEM; }
        size_t want = acc->len + grp.len;
        if (want > acc->len && word_map_reserve(acc, want) != GS_OK) {
            word_map_free(&grp);
            return GS_ERR_NOMEM;
        }
        if (grp.cap) {
            size_t grp_step = gs_scatter_step(grp.cap), gj = 0;
            for (size_t visit = 0; visit < grp.cap; visit++, gj = (gj + grp_step) & (grp.cap - 1u)) {
                wmap_ent *e = &grp.tab[gj];
                if (!e->used) continue;
                r = word_map_add(acc, e->p, e->len, e->freq);
                if (r != GS_OK) { word_map_free(&grp); return r; }
            }
        }
        word_map_free(&grp);
        if (acc->len > max_words * 2u) {
            int r2 = word_map_cap(acc, max_words);
            if (r2 != GS_OK) return r2;
            pruned = 1;
        }
    }
    if (acc->len > max_words) {
        int r = word_map_cap(acc, max_words);
        if (r != GS_OK) return r;
        pruned = 1;
    }
    if (pruned) {
        word_map surv = *acc;
        word_map out = {0};
        int r = count_chunks_parallel(&out, sample, sample_len, pre, 0, n_chunks, &surv, ntw);
        if (r != GS_OK) { word_map_free(&out); return r; }
        word_map_free(acc);
        *acc = out;
    }
    *pruned_out = pruned;
    return GS_OK;
}

/* ---------------- pair index helpers ---------------- */

/* Per-occurrence pair accounting, mirroring the reference trainer's word
   deltas: subtract every current window once, merge, add every new window
   once.  Both passes are O(word length) with O(1) pair/word-set updates,
   so very long words (minified code, data blobs) stay linear. */
static int remove_word_pairs(pair_map *m, train_word *w, uint32_t wi,
                             uint32_t **affected, size_t *an, size_t *acap) {
    const uint16_t *sym = w->sym;
    uint32_t slen = w->slen;
    for (uint32_t i = 0; i + 1 < slen; i++) {
        uint32_t key = pair_key(sym[i], sym[i + 1]);
        pair_entry *e = pair_map_find(m, key);
        if (!e) continue;
        e->freq = e->freq > w->freq ? e->freq - w->freq : 0;
        pair_words_remove(e, wi);
        if (affected_mark(m, e, key, affected, an, acap) != GS_OK) return GS_ERR_NOMEM;
    }
    return GS_OK;
}
static int add_word_pairs(pair_map *m, train_word *w, uint32_t wi,
                          const uint32_t *tok_lens, uint32_t max_len,
                          uint32_t **affected, size_t *an, size_t *acap) {
    const uint16_t *sym = w->sym;
    uint32_t slen = w->slen;
    for (uint32_t i = 0; i + 1 < slen; i++) {
        uint32_t key = pair_key(sym[i], sym[i + 1]);
        if (tok_lens) {
            uint16_t xa = key_a(key), xb = key_b(key);
            if (tok_lens[xa] + tok_lens[xb] > max_len) continue;
        }
        pair_entry *e = pair_map_get(m, key, 1);
        if (!e) return GS_ERR_NOMEM;
        e->freq += w->freq;
        if (pair_words_add(e, wi) != GS_OK) return GS_ERR_NOMEM;
        if (affected_mark(m, e, key, affected, an, acap) != GS_OK) return GS_ERR_NOMEM;
    }
    return GS_OK;
}

typedef struct {
    train_word *words;
    uint32_t begin, end;
    pair_map map;
    int rc;
} pair_count_task;

static void pair_count_task_run(void *p) {
    pair_count_task *t = (pair_count_task *)p;
    for (uint32_t wi = t->begin; wi < t->end; wi++) {
        train_word *w = &t->words[wi];
        for (uint32_t i = 0; i + 1 < w->slen; i++) {
            uint32_t key = pair_key(w->sym[i], w->sym[i + 1]);
            pair_entry *e = pair_map_get(&t->map, key, 1);
            if (!e) { t->rc = GS_ERR_NOMEM; return; }
            e->freq += w->freq;
            if (pair_words_add(e, wi) != GS_OK) { t->rc = GS_ERR_NOMEM; return; }
        }
    }
}

/* Initial pair count over all words. In parallel mode each worker counts a
   contiguous word range into its own map; maps are merged in word-range
   order, so pair frequencies and per-pair word lists match the serial loop. */
static int build_initial_pairs(pair_map *pm, train_word *words, uint32_t nwords, int nt) {
    if (nt <= 1) {
        uint32_t *affected = NULL;
        size_t an = 0, acap = 0;
        int r = GS_OK;
        for (uint32_t wi = 0; wi < nwords; wi++) {
            r = add_word_pairs(pm, &words[wi], wi, NULL, 0, &affected, &an, &acap);
            if (r != GS_OK) break;
        }
        free(affected);
        return r;
    }
    if (nt > GS_TRAIN_MAX_THREADS) nt = GS_TRAIN_MAX_THREADS;
    pair_count_task tasks[GS_TRAIN_MAX_THREADS];
    gs_work works[GS_TRAIN_MAX_THREADS];
    memset(tasks, 0, sizeof(tasks));
    uint32_t per = nwords / (uint32_t)nt;
    uint32_t rem = nwords % (uint32_t)nt;
    uint32_t pos = 0;
    for (int i = 0; i < nt; i++) {
        uint32_t cnt = per + ((uint32_t)i < rem ? 1u : 0u);
        tasks[i].words = words;
        tasks[i].begin = pos;
        tasks[i].end = pos + cnt;
        tasks[i].rc = GS_OK;
        pos += cnt;
        works[i].run = pair_count_task_run;
        works[i].arg = &tasks[i];
    }
    gs_work_run(works, nt);
    int r = GS_OK;
    for (int i = 0; i < nt; i++) {
        if (tasks[i].rc != GS_OK) { r = tasks[i].rc; break; }
    }
    for (int i = 0; i < nt && r == GS_OK; i++) {
        pair_map *lm = &tasks[i].map;
        size_t step = lm->cap ? gs_scatter_step(lm->cap) : 0;
        size_t j = 0;
        for (size_t visit = 0; visit < lm->cap; visit++, j = (j + step) & (lm->cap - 1u)) {
            pair_entry *le = &lm->tab[j];
            if (!le->used) continue;
            pair_entry *ge = pair_map_get(pm, le->key, 1);
            if (!ge) { r = GS_ERR_NOMEM; break; }
            ge->freq += le->freq;
            if (pair_words_append(ge, le->words, le->n_words) != GS_OK) {
                r = GS_ERR_NOMEM;
                break;
            }
        }
    }
    if (r == GS_OK) {
        for (size_t j = 0; j < pm->cap; j++) {
            pair_entry *e = &pm->tab[j];
            if (!e->used || e->n_words == 0 || e->widx_cap != 0) continue;
            if (pair_words_rehash(e, e->n_words) != GS_OK) { r = GS_ERR_NOMEM; break; }
        }
    }
    for (int i = 0; i < nt; i++) pair_map_free(&tasks[i].map);
    return r;
}

typedef struct {
    uint32_t key;
    uint64_t freq;
} pair_rank_item;

static int pair_rank_cmp(const void *a, const void *b) {
    const pair_rank_item *x = (const pair_rank_item *)a, *y = (const pair_rank_item *)b;
    if (x->freq != y->freq) return x->freq < y->freq ? -1 : 1;
    return x->key < y->key ? -1 : (x->key > y->key ? 1 : 0);
}

static int pair_map_cap(pair_map *m, size_t max) {
    size_t live = 0;
    for (size_t i = 0; i < m->cap; i++) if (m->tab[i].used && m->tab[i].freq > 0) live++;
    if (live <= max) return GS_OK;
    pair_rank_item *items = (pair_rank_item *)malloc(sizeof(pair_rank_item) * live);
    if (!items) return GS_ERR_NOMEM;
    size_t n = 0;
    for (size_t i = 0; i < m->cap; i++) {
        pair_entry *e = &m->tab[i];
        if (e->used && e->freq > 0) { items[n].key = e->key; items[n].freq = e->freq; n++; }
    }
    qsort(items, n, sizeof(pair_rank_item), pair_rank_cmp);
    size_t drop = n - max;
    for (size_t i = 0; i < drop; i++) {
        pair_entry *e = pair_map_find(m, items[i].key);
        if (e) { e->freq = 0; e->n_words = 0; }
    }
    free(items);
    return GS_OK;
}

/* Stride sampling mirror of the reference trainer: keep block `i` of
   `total` when the sampling quantum advances across it. */
/* floor((a * b) / d) without requiring a compiler 128-bit integer type.
   In stride_keep, a <= total, b < total and d = total, so the quotient
   fits in 64 bits and the high product word is below d. */
static uint64_t muldiv_floor_u64(uint64_t a, uint64_t b, uint64_t d) {
#if defined(__SIZEOF_INT128__)
    return (uint64_t)(((unsigned __int128)a * (unsigned __int128)b) / d);
#elif defined(_MSC_VER) && defined(_M_X64)
    uint64_t hi = 0;
    uint64_t lo = _umul128(a, b, &hi);
    uint64_t q = 0, r = hi;
    for (int k = 63; k >= 0; k--) {
        uint64_t bit = (lo >> (unsigned)k) & 1u;
        uint64_t nr = (r << 1) | bit;
        if (nr >= d) { nr -= d; q |= (uint64_t)1 << (unsigned)k; }
        r = nr;
    }
    return q;
#else
    uint64_t a0 = (uint32_t)a, a1 = a >> 32;
    uint64_t b0 = (uint32_t)b, b1 = b >> 32;
    uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (uint32_t)p01 + (uint32_t)p10;
    uint64_t lo = (p00 & 0xffffffffu) | (mid << 32);
    uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    uint64_t q = 0, r = hi;
    for (int k = 63; k >= 0; k--) {
        uint64_t bit = (lo >> (unsigned)k) & 1u;
        uint64_t nr = (r << 1) | bit;
        if (nr >= d) { nr -= d; q |= (uint64_t)1 << (unsigned)k; }
        r = nr;
    }
    return q;
#endif
}

static int stride_keep(uint64_t i, uint64_t total, uint64_t cap) {
    if (cap == 0 || total <= cap) return 1;
    return muldiv_floor_u64(i, cap, total) != muldiv_floor_u64(i + 1, cap, total);
}

/* ---------------- public training API ---------------- */

int gs_train_bpe(const uint8_t *input, size_t input_len,
                 const gs_train_options *opts,
                 gs_train_result *result, gs_train_stats *stats) {
    if (result) memset(result, 0, sizeof(*result));
    if (stats) memset(stats, 0, sizeof(*stats));
    if (!input || !result) return GS_ERR_INVALID;
    gs_train_options o;
    memset(&o, 0, sizeof(o));
    o.vocab_size = GS_BASE_VOCAB;
    o.min_pair_freq = 2;
    o.max_token_len = 4096;
    o.pretokenizer = GS_PRETOK_GPT2;
    if (opts) o = *opts;
    if (o.vocab_size < GS_BASE_VOCAB)
        return gs_set_error(GS_ERR_INVALID, "vocab size %u must be at least %u",
                            o.vocab_size, GS_BASE_VOCAB);
    if (o.vocab_size > GS_MAX_VOCAB)
        return gs_set_error(GS_ERR_INVALID, "vocab size %u exceeds max %u",
                            o.vocab_size, GS_MAX_VOCAB);
    if (o.min_pair_freq < 2) o.min_pair_freq = 2;
    if (o.max_token_len == 0) o.max_token_len = 4096;
    if (o.max_token_len > GS_MAX_TOKEN_LEN) o.max_token_len = GS_MAX_TOKEN_LEN;
    if (o.pretokenizer != GS_PRETOK_WHITESPACE) o.pretokenizer = GS_PRETOK_GPT2;

    size_t total_in = input_len;
    if ((uint64_t)total_in > GS_MAX_TRAIN_INPUT) total_in = (size_t)GS_MAX_TRAIN_INPUT;

    /* Sampled buffer: the input itself when no sampling is needed. */
    uint8_t *sample_buf = NULL;
    const uint8_t *sample = input;
    size_t sample_len = total_in;
    uint64_t total_read = 0;
    if (o.sample_bytes > 0 && (uint64_t)total_in > o.sample_bytes) {
        uint64_t cap = o.sample_bytes;
        size_t out_len = 0;
        sample_buf = (uint8_t *)malloc((size_t)cap ? (size_t)cap : 1u);
        if (!sample_buf) return GS_ERR_NOMEM;
        uint64_t blocks = 0;
        for (size_t off = 0; off < total_in; ) {
            size_t blen = total_in - off < GS_SAMPLE_BLOCK ? total_in - off : GS_SAMPLE_BLOCK;
            total_read += blen;
            int keep = stride_keep(blocks, (uint64_t)total_in, cap);
            blocks++;
            if (keep) {
                if (out_len + blen > (size_t)cap) {
                    size_t room = (size_t)cap - out_len;
                    if (room > blen) room = blen;
                    memcpy(sample_buf + out_len, input + off, room);
                    out_len += room;
                    break;
                }
                memcpy(sample_buf + out_len, input + off, blen);
                out_len += blen;
            }
            off += blen;
            if (total_read >= GS_MAX_TRAIN_INPUT) break;
            if (out_len >= (size_t)cap) break;
        }
        sample = sample_buf;
        sample_len = out_len;
    }

    const uint8_t *heldout = NULL;
    size_t heldout_len = 0;
    if (o.eval_heldout_bytes > 0 && (uint64_t)sample_len > o.eval_heldout_bytes + 2u) {
        heldout_len = (size_t)o.eval_heldout_bytes;
        sample_len -= heldout_len;
        heldout = sample + sample_len;
    }

    uint32_t merge_target = o.vocab_size - GS_BASE_VOCAB;
    gs_merge *merges = (gs_merge *)calloc(merge_target ? merge_target : 1u, sizeof(gs_merge));
    if (!merges) { free(sample_buf); return GS_ERR_NOMEM; }
    uint32_t nm = 0;
    int r = GS_OK;

    if (sample_len < 2 || merge_target == 0) {
        result->merges = merges;
        result->merge_count = 0;
        result->vocab_size = GS_BASE_VOCAB;
        if (stats) {
            stats->bytes_in = sample_len;
            stats->merges = 0;
        }
        if (heldout_len) {
            gs_dict *td = NULL;
            if (gs_merge_tokens_to_dict("trained", NULL, 0, NULL, 0, NULL, 0, &td) == GS_OK && td) {
                gs_eval_result ev;
                if (gs_eval_dict(td, heldout, heldout_len, &ev) == GS_OK && stats) {
                    stats->heldout_bytes = ev.heldout_bytes;
                    stats->heldout_tokens = ev.tokens;
                    stats->heldout_fertility = ev.fertility;
                }
                gs_dict_free(td);
            }
        }
        free(sample_buf);
        return GS_OK;
    }

    /* ---- count unique words ---- */
    word_map wm = {0};
    int pruned = 0;
    r = count_chunks_bounded(&wm, sample, sample_len, o.pretokenizer, o.max_words, &pruned);
    if (r != GS_OK) { word_map_free(&wm); free(merges); free(sample_buf); return r; }

    size_t nwords = wm.len;
    train_word *words = (train_word *)calloc(nwords ? nwords : 1u, sizeof(train_word));
    if (!words) { word_map_free(&wm); free(merges); free(sample_buf); return GS_ERR_NOMEM; }
    size_t wi_fill = 0;
    uint64_t total_syms = 0;
    for (size_t i = 0; i < wm.cap; i++) {
        wmap_ent *e = &wm.tab[i];
        if (!e->used) continue;
        train_word *w = &words[wi_fill];
        w->len = e->len;
        w->data = (uint8_t *)malloc(e->len ? e->len : 1u);
        if (!w->data) { r = GS_ERR_NOMEM; goto cleanup_words; }
        if (e->len) memcpy(w->data, e->p, e->len);
        w->freq = e->freq;
        w->slen = e->len; w->scap = e->len;
        w->sym = (uint16_t *)malloc(sizeof(uint16_t) * (e->len ? e->len : 1u));
        if (!w->sym) { r = GS_ERR_NOMEM; goto cleanup_words; }
        for (uint32_t k = 0; k < e->len; k++) w->sym[k] = w->data[k];
        total_syms += e->len;
        wi_fill++;
    }
    word_map_free(&wm);
    nwords = wi_fill;

    pair_map pm;
    memset(&pm, 0, sizeof(pm));
    if (pair_map_init(&pm, 1u << 16) != GS_OK) { r = GS_ERR_NOMEM; goto cleanup_words; }
    uint32_t *affected = NULL; size_t an = 0, acap = 0;
    {
        /* Small word tables finish faster serially; only split the initial
           pair count when there is at least one million symbols of work. */
        int init_threads = (nwords >= 256 && total_syms >= (1u << 20))
                               ? gs_train_threads(nwords) : 1;
        if (build_initial_pairs(&pm, words, nwords, init_threads) != GS_OK) {
            r = GS_ERR_NOMEM; goto cleanup_pm;
        }
    }

    size_t max_pairs = 0;
    if (o.max_words > 0) {
        uint64_t mp = (uint64_t)o.max_words * GS_PAIR_CAP_PER_WORD;
        if (mp < (1u << 20)) mp = 1u << 20;
        max_pairs = (size_t)mp;
    }
    if (max_pairs > 0) {
        if (pair_map_cap(&pm, max_pairs) != GS_OK) { r = GS_ERR_NOMEM; goto cleanup_pm; }
    }

    uint32_t *tok_lens = (uint32_t *)calloc(65536, sizeof(uint32_t));
    heap_t heap = {0};
    if (!tok_lens) { r = GS_ERR_NOMEM; goto cleanup_pm; }
    for (uint32_t i = 0; i < GS_BASE_VOCAB; i++) tok_lens[i] = 1;
    for (size_t i = 0; i < pm.cap; i++) {
        pair_entry *e = &pm.tab[i];
        if (e->used && e->freq >= o.min_pair_freq) {
            uint16_t xa = key_a(e->key), xb = key_b(e->key);
            if (tok_lens[xa] + tok_lens[xb] > o.max_token_len) continue;
            if (heap_push(&heap, e->freq, e->key) != GS_OK) { r = GS_ERR_NOMEM; goto cleanup_heap; }
        }
    }

    uint64_t total_words = nwords;
    while (nm < merge_target && heap.n > 0) {
        heap_item it = heap_pop(&heap);
        pair_entry *e = pair_map_find(&pm, it.key);
        if (!e || e->freq != it.freq || it.freq < o.min_pair_freq) continue;
        uint16_t a = key_a(it.key), b = key_b(it.key);
        if (tok_lens[a] == 0 || tok_lens[b] == 0) continue;
        uint32_t new_len = tok_lens[a] + tok_lens[b];
        if (new_len > o.max_token_len) {
            e->freq = 0;
            continue;
        }
        uint16_t new_id = (uint16_t)(GS_BASE_VOCAB + nm);
        tok_lens[new_id] = new_len;
        merges[nm].priority = (uint16_t)nm;
        merges[nm].token_a = a;
        merges[nm].token_b = b;
        merges[nm].new_token = new_id;
        nm++;

        uint32_t *snapshot = NULL; uint32_t nsnap = e->n_words;
        if (nsnap) {
            snapshot = (uint32_t *)malloc(sizeof(uint32_t) * nsnap);
            if (!snapshot) { r = GS_ERR_NOMEM; goto cleanup_heap; }
            memcpy(snapshot, e->words, sizeof(uint32_t) * nsnap);
        }
        pm.mark_counter++;
        if (pm.mark_counter == 0) pm.mark_counter = 1;
        an = 0;
        for (uint32_t si = 0; si < nsnap; si++) {
            uint32_t wi = snapshot[si];
            train_word *w = &words[wi];
            if (remove_word_pairs(&pm, w, wi, &affected, &an, &acap) != GS_OK) {
                free(snapshot); r = GS_ERR_NOMEM; goto cleanup_heap;
            }
            uint32_t outn = 0;
            for (uint32_t k = 0; k < w->slen;) {
                if (k + 1 < w->slen && w->sym[k] == a && w->sym[k + 1] == b) {
                    w->sym[outn++] = new_id;
                    k += 2;
                } else {
                    w->sym[outn++] = w->sym[k++];
                }
            }
            w->slen = outn;
            if (add_word_pairs(&pm, w, wi, tok_lens, o.max_token_len, &affected, &an, &acap) != GS_OK) {
                free(snapshot); r = GS_ERR_NOMEM; goto cleanup_heap;
            }
        }
        free(snapshot);
        for (size_t ai = 0; ai < an; ai++) {
            uint32_t key = affected[ai];
            pair_entry *ae = pair_map_find(&pm, key);
            if (!ae) continue;
            uint16_t xa = key_a(key), xb = key_b(key);
            if (tok_lens[xa] == 0 || tok_lens[xb] == 0) continue;
            if (tok_lens[xa] + tok_lens[xb] > o.max_token_len) { ae->freq = 0; continue; }
            if (ae->freq >= o.min_pair_freq) {
                if (heap_push(&heap, ae->freq, key) != GS_OK) { r = GS_ERR_NOMEM; goto cleanup_heap; }
            }
        }
        if ((nm & 255u) == 0 && heap.n > pm.len * 2u + 8192u) {
            size_t hn = heap.n;
            heap.n = 0;
            for (size_t i = 0; i < pm.cap; i++) {
                pair_entry *pe = &pm.tab[i];
                if (!pe->used || pe->freq < o.min_pair_freq) continue;
                uint16_t xa = key_a(pe->key), xb = key_b(pe->key);
                if (tok_lens[xa] + tok_lens[xb] > o.max_token_len) continue;
                if (heap_push(&heap, pe->freq, pe->key) != GS_OK) { r = GS_ERR_NOMEM; goto cleanup_heap; }
            }
            (void)hn;
        }
    }

    result->merges = merges;
    result->merge_count = nm;
    result->vocab_size = (uint16_t)(GS_BASE_VOCAB + nm);
    if (stats) {
        stats->bytes_in = sample_len;
        stats->words = total_words;
        stats->merges = nm;
    }
    merges = NULL;
    if (heldout_len > 0) {
        gs_dict *td = NULL;
        if (gs_merge_tokens_to_dict("trained", result->merges, result->merge_count,
                                    NULL, 0, NULL, 0, &td) == GS_OK && td) {
            gs_eval_result ev;
            if (gs_eval_dict(td, heldout, heldout_len, &ev) == GS_OK && stats) {
                stats->heldout_bytes = ev.heldout_bytes;
                stats->heldout_tokens = ev.tokens;
                stats->heldout_fertility = ev.fertility;
            }
            gs_dict_free(td);
        }
    }

cleanup_heap:
    free(tok_lens);
    free(heap.a);
cleanup_pm:
    free(affected);
    pair_map_free(&pm);
cleanup_words:
    for (size_t i = 0; i < nwords; i++) { free(words[i].data); free(words[i].sym); }
    free(words);
    free(merges);
    free(sample_buf);
    if (r != GS_OK && result) { memset(result, 0, sizeof(*result)); }
    return r;
}

void gs_train_result_free(gs_train_result *r) {
    if (!r) return;
    free(r->merges);
    memset(r, 0, sizeof(*r));
}

int gs_train_bpe_to_dict(const char *name,
                         const uint8_t *input, size_t input_len,
                         const gs_train_options *opts,
                         gs_dict **out, gs_train_stats *stats) {
    if (!out) return GS_ERR_INVALID;
    *out = NULL;
    gs_train_result tr;
    gs_train_stats st;
    int r = gs_train_bpe(input, input_len, opts, &tr, &st);
    if (r != GS_OK) return r;
    r = gs_merge_tokens_to_dict(name ? name : "trained", tr.merges, tr.merge_count,
                                NULL, 0, NULL, 0, out);
    if (stats) *stats = st;
    gs_train_result_free(&tr);
    return r;
}

typedef struct {
    const gs_dict *d;
    const uint8_t *heldout;
    size_t len, chunk, begin, end;
    uint64_t *hist;
    int rc;
} eval_task;

static void eval_task_run(void *p) {
    eval_task *t = (eval_task *)p;
    for (size_t c = t->begin; c < t->end; c++) {
        size_t off = c * t->chunk;
        size_t clen = t->len - off < t->chunk ? t->len - off : t->chunk;
        uint16_t *toks = NULL; size_t nt = 0;
        int r = gs_encode_u16_alloc(t->d, t->heldout + off, clen, NULL, &toks, &nt);
        if (r != GS_OK) { t->rc = r; return; }
        for (size_t i = 0; i < nt; i++) t->hist[toks[i]]++;
        free(toks);
    }
    t->rc = GS_OK;
}

int gs_eval_dict(const gs_dict *d, const uint8_t *heldout, size_t len,
                 gs_eval_result *out) {
    if (!d || !heldout || !out) return GS_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    if (len == 0) return gs_set_error(GS_ERR_INVALID, "eval: empty held-out slice");
    uint32_t vocab = d->vocab_size;
    uint32_t merges = d->merge_count;
    uint32_t *rank = (uint32_t *)malloc(sizeof(uint32_t) * (vocab ? vocab : 1u));
    uint64_t *hist = (uint64_t *)calloc(vocab ? vocab : 1u, sizeof(uint64_t));
    if (!rank || !hist) { free(rank); free(hist); return GS_ERR_NOMEM; }
    for (uint32_t i = 0; i < vocab; i++) rank[i] = UINT32_MAX;
    for (uint32_t i = 0; i < 256u && i < vocab; i++) rank[i] = 0;
    /* Rank = position in priority order (1-based). */
    if (merges > 0) {
        uint32_t *order = (uint32_t *)malloc(sizeof(uint32_t) * merges);
        if (!order) { free(rank); free(hist); return GS_ERR_NOMEM; }
        for (uint32_t i = 0; i < merges; i++) order[i] = i;
        /* Bottom-up index sort by priority (merges are normally already sorted). */
        int sorted = 1;
        for (uint32_t i = 1; i < merges; i++) {
            if (d->merges[i - 1].priority > d->merges[i].priority) { sorted = 0; break; }
        }
        if (!sorted) {
            /* Merge sort (stable, deterministic). */
            uint32_t *tmp = (uint32_t *)malloc(sizeof(uint32_t) * merges);
            if (!tmp) { free(order); free(rank); free(hist); return GS_ERR_NOMEM; }
            for (uint32_t w = 1; w < merges; w <<= 1) {
                for (uint32_t lo = 0; lo < merges; lo += 2u * w) {
                    uint32_t mid = lo + w < merges ? lo + w : merges;
                    uint32_t hi = lo + 2u * w < merges ? lo + 2u * w : merges;
                    uint32_t a = lo, b = mid, k = lo;
                    while (a < mid && b < hi) {
                        if (d->merges[order[a]].priority <= d->merges[order[b]].priority)
                            tmp[k++] = order[a++];
                        else
                            tmp[k++] = order[b++];
                    }
                    while (a < mid) tmp[k++] = order[a++];
                    while (b < hi) tmp[k++] = order[b++];
                }
                uint32_t *sw = order; order = tmp; tmp = sw;
            }
            free(tmp);
        }
        for (uint32_t r = 0; r < merges; r++) {
            uint32_t nt = d->merges[order[r]].new_token;
            if (nt < vocab) rank[nt] = r + 1u;
        }
        free(order);
    }

    int r = GS_OK;
    size_t chunk = 1u << 20;
    size_t n_chunks = (len + chunk - 1u) / chunk;
    /* Split only large, non-passthrough slices: two chunks per worker keeps
       thread start-up small next to the encode work. */
    int nthreads = 1;
    if (!gs_is_passthrough(d) && n_chunks >= 4) {
        nthreads = gs_train_threads(n_chunks / 2);
        if (nthreads > 8) nthreads = 8;
    }
    if (nthreads <= 1) {
        for (size_t off = 0; off < len; off += chunk) {
            size_t clen = len - off < chunk ? len - off : chunk;
            uint16_t *toks = NULL; size_t nt = 0;
            r = gs_encode_u16_alloc(d, heldout + off, clen, NULL, &toks, &nt);
            if (r != GS_OK) break;
            for (size_t i = 0; i < nt; i++) hist[toks[i]]++;
            free(toks);
        }
    } else {
        eval_task tasks[GS_TRAIN_MAX_THREADS];
        gs_work works[GS_TRAIN_MAX_THREADS];
        uint64_t *hists[GS_TRAIN_MAX_THREADS];
        memset(tasks, 0, sizeof(tasks));
        memset(hists, 0, sizeof(hists));
        int started = 0;
        for (int i = 0; i < nthreads; i++) {
            size_t b = n_chunks * (size_t)i / (size_t)nthreads;
            size_t e2 = n_chunks * (size_t)(i + 1) / (size_t)nthreads;
            tasks[i].d = d;
            tasks[i].heldout = heldout;
            tasks[i].len = len;
            tasks[i].chunk = chunk;
            tasks[i].begin = b;
            tasks[i].end = e2;
            tasks[i].rc = GS_OK;
            tasks[i].hist = (uint64_t *)calloc(vocab ? vocab : 1u, sizeof(uint64_t));
            if (!tasks[i].hist) { r = GS_ERR_NOMEM; break; }
            hists[i] = tasks[i].hist;
            works[i].run = eval_task_run;
            works[i].arg = &tasks[i];
            started++;
        }
        if (r == GS_OK) {
            gs_work_run(works, started);
            for (int i = 0; i < started; i++) {
                if (tasks[i].rc != GS_OK) { r = tasks[i].rc; break; }
                for (uint32_t id = 0; id < vocab; id++) hist[id] += tasks[i].hist[id];
            }
        }
        for (int i = 0; i < started; i++) free(hists[i]);
    }
    if (r != GS_OK) { free(rank); free(hist); return r; }

    uint64_t total_tokens = 0;
    for (uint32_t i = 0; i < vocab; i++) total_tokens += hist[i];
    if (total_tokens == 0) {
        free(rank); free(hist);
        return gs_set_error(GS_ERR_INVALID, "eval: held-out encoded to zero tokens");
    }
    double fertility = (double)len / (double)total_tokens;

    uint64_t *rank_matches = (uint64_t *)calloc((size_t)merges + 1u, sizeof(uint64_t));
    uint64_t *rank_bytes = (uint64_t *)calloc((size_t)merges + 1u, sizeof(uint64_t));
    if (!rank_matches || !rank_bytes) {
        free(rank); free(hist); free(rank_matches); free(rank_bytes);
        return GS_ERR_NOMEM;
    }
    for (uint32_t id = 0; id < vocab; id++) {
        uint64_t c = hist[id];
        if (!c) continue;
        uint32_t rk = rank[id];
        if (rk == UINT32_MAX || rk > merges) rk = merges;
        size_t blen = d->token_len[id];
        rank_matches[rk] += c;
        rank_bytes[rk] += c * (uint64_t)blen;
    }
    out->heldout_bytes = len;
    out->tokens = total_tokens;
    out->fertility = fertility;
    size_t bounds[4]; uint32_t nb = 0;
    static const size_t fixed_cuts[3] = { 1024u, 4096u, 16384u };
    for (int i = 0; i < 3; i++) if (fixed_cuts[i] < merges) bounds[nb++] = fixed_cuts[i];
    bounds[nb++] = merges;
    uint64_t cum_m = 0, cum_b = 0;
    uint32_t prev = 0;
    for (uint32_t k = 0; k < nb; k++) {
        size_t n = bounds[k];
        for (size_t rk = prev; rk <= n && rk <= merges; rk++) {
            cum_m += rank_matches[rk];
            cum_b += rank_bytes[rk];
        }
        prev = (uint32_t)n + 1u;
        out->cutoff_merges[k] = n;
        out->cutoff_match_pct[k] = 100.0 * (double)cum_m / (double)total_tokens;
        out->cutoff_byte_pct[k] = 100.0 * (double)cum_b / (double)len;
        out->n_cutoffs = k + 1u;
    }
    free(rank); free(hist); free(rank_matches); free(rank_bytes);
    return GS_OK;
}
