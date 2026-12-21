#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif
#include "gs_internal.h"

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <malloc.h>
#elif defined(__linux__)
#  include <sys/mman.h>
#endif

typedef struct {
    uint32_t h[8];
    uint64_t bits;
    uint8_t block[64];
    size_t used;
} sha256_ctx;

static const uint32_t K256[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

static void sha256_block(sha256_ctx *c, const uint8_t *p) {
    uint32_t w[64], a, b, cc, d, e, f, g, h;
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)p[i*4] << 24) | ((uint32_t)p[i*4+1] << 16) |
               ((uint32_t)p[i*4+2] << 8) | (uint32_t)p[i*4+3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr(w[i-15],7) ^ rotr(w[i-15],18) ^ (w[i-15] >> 3);
        uint32_t s1 = rotr(w[i-2],17) ^ rotr(w[i-2],19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    a=c->h[0]; b=c->h[1]; cc=c->h[2]; d=c->h[3];
    e=c->h[4]; f=c->h[5]; g=c->h[6]; h=c->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr(e,6) ^ rotr(e,11) ^ rotr(e,25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + S1 + ch + K256[i] + w[i];
        uint32_t S0 = rotr(a,2) ^ rotr(a,13) ^ rotr(a,22);
        uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + maj;
        h=g; g=f; f=e; e=d+t1; d=cc; cc=b; b=a; a=t1+t2;
    }
    c->h[0]+=a; c->h[1]+=b; c->h[2]+=cc; c->h[3]+=d;
    c->h[4]+=e; c->h[5]+=f; c->h[6]+=g; c->h[7]+=h;
}

static void sha256_init(sha256_ctx *c) {
    c->h[0]=0x6a09e667u; c->h[1]=0xbb67ae85u; c->h[2]=0x3c6ef372u; c->h[3]=0xa54ff53au;
    c->h[4]=0x510e527fu; c->h[5]=0x9b05688cu; c->h[6]=0x1f83d9abu; c->h[7]=0x5be0cd19u;
    c->bits = 0; c->used = 0;
}

static void sha256_update(sha256_ctx *c, const uint8_t *p, size_t n) {
    c->bits += (uint64_t)n * 8;
    if (c->used) {
        size_t take = 64 - c->used;
        if (take > n) take = n;
        memcpy(c->block + c->used, p, take);
        c->used += take; p += take; n -= take;
        if (c->used == 64) { sha256_block(c, c->block); c->used = 0; }
    }
    while (n >= 64) { sha256_block(c, p); p += 64; n -= 64; }
    if (n) { memcpy(c->block, p, n); c->used = n; }
}

static void sha256_final(sha256_ctx *c, uint8_t out[32]) {
    uint64_t bits = c->bits;
    c->block[c->used++] = 0x80;
    if (c->used > 56) {
        memset(c->block + c->used, 0, 64 - c->used);
        sha256_block(c, c->block);
        c->used = 0;
    }
    memset(c->block + c->used, 0, 56 - c->used);
    for (int i = 0; i < 8; i++) c->block[56 + i] = (uint8_t)(bits >> (56 - i*8));
    sha256_block(c, c->block);
    for (int i = 0; i < 8; i++) {
        out[i*4]   = (uint8_t)(c->h[i] >> 24);
        out[i*4+1] = (uint8_t)(c->h[i] >> 16);
        out[i*4+2] = (uint8_t)(c->h[i] >> 8);
        out[i*4+3] = (uint8_t)c->h[i];
    }
}

void gs_sha256(const uint8_t *data, size_t len, uint8_t out[32]) {
    sha256_ctx c;
    sha256_init(&c);
    sha256_update(&c, data, len);
    sha256_final(&c, out);
}

/* Aligned / huge-page-eligible allocation */
void *gs_aligned_alloc(size_t size, size_t align, int zero_init) {
    if (size == 0) return NULL;
    if (align < 64) align = 64;
    void *p = NULL;
#if defined(_WIN32)
    p = _aligned_malloc(size, align);
    if (!p && align > 64) p = _aligned_malloc(size, 64);
    if (p && zero_init) memset(p, 0, size);
#else
    size_t rounded = (size + align - 1) & ~(align - 1);
    if (posix_memalign(&p, align, rounded) != 0) {
        p = NULL;
        if (align > 64 && posix_memalign(&p, 64, (size + 63u) & ~63u) != 0)
            return NULL;
    }
#  if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (p && align >= GS_HUGE_PAGE_ALIGN && size >= GS_HUGE_PAGE_ALIGN) {
        (void)madvise(p, rounded, MADV_HUGEPAGE);
    }
#  endif
    if (p && zero_init) memset(p, 0, size);
#endif
    return p;
}

void *gs_aligned_alloc_filled_u64(size_t count, uint64_t value) {
    if (count == 0) return NULL;
    if (count > SIZE_MAX / sizeof(uint64_t)) return NULL;
    size_t bytes = count * sizeof(uint64_t);
    uint64_t *p = (uint64_t *)gs_aligned_alloc(bytes, GS_HUGE_PAGE_ALIGN, 0);
    if (!p) return NULL;
    for (size_t i = 0; i < count; i++) p[i] = value;
    return p;
}

void gs_aligned_free(void *p) {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

/* Runtime CPU feature detection (cached in static volatile ints) */
static int g_cpu_probed = 0;
static int g_has_avx2 = 0;
static int g_has_bmi2 = 0;
static int g_has_ssse3 = 0;

static void probe_cpu(void) {
    if (g_cpu_probed) return;
#if GS_ARCH_X86_64
#  if defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    int max_leaf = info[0];
    if (max_leaf >= 1) {
        __cpuid(info, 1);
        g_has_ssse3 = (info[2] & (1 << 9)) != 0;
        int osxsave = (info[2] & (1 << 27)) != 0;
        int avx = (info[2] & (1 << 28)) != 0;
        if (osxsave && avx && max_leaf >= 7) {
            unsigned long long xcr0 = _xgetbv(0);
            if ((xcr0 & 0x6) == 0x6) {
                __cpuidex(info, 7, 0);
                g_has_avx2 = (info[1] & (1 << 5)) != 0;
                g_has_bmi2 = (info[1] & (1 << 8)) != 0;
            }
        }
    }
#  elif defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    g_has_ssse3 = __builtin_cpu_supports("ssse3") ? 1 : 0;
    g_has_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
    g_has_bmi2 = __builtin_cpu_supports("bmi2") ? 1 : 0;
#  endif
#endif
    g_cpu_probed = 1;
}

int gs_has_avx2(void) { if (!g_cpu_probed) probe_cpu(); return g_has_avx2; }
int gs_has_bmi2(void) { if (!g_cpu_probed) probe_cpu(); return g_has_bmi2; }
int gs_has_ssse3(void) { if (!g_cpu_probed) probe_cpu(); return g_has_ssse3; }

/* CPU cache topology detection for dense-hot row budgeting */
#if defined(_WIN32)
static int64_t detect_cache_windows(uint8_t level) {
    DWORD len = 0;
    if (GetLogicalProcessorInformationEx(RelationCache, NULL, &len)) return 0;
    if (len == 0) return 0;
    uint8_t *buf = (uint8_t *)malloc(len);
    if (!buf) return 0;
    if (!GetLogicalProcessorInformationEx(RelationCache, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
        free(buf);
        return 0;
    }
    int64_t best = 0;
    DWORD off = 0;
    while (off + 8 <= len) {
        DWORD rel = gs_rd32(buf + off);
        DWORD total = gs_rd32(buf + off + 4);
        if (total < 8) break;
        if (rel == (DWORD)RelationCache && off + 16 <= len) {
            uint8_t lvl = buf[off + 8];
            if (lvl == level) {
                int64_t sz = (int64_t)gs_rd32(buf + off + 12);
                if (sz > best) best = sz;
            }
        }
        off += total;
    }
    free(buf);
    return best;
}
#elif defined(__linux__)
static int64_t detect_cache_linux(int index) {
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/size", index);
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char buf[64];
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    if (n == 0) return 0;
    buf[n] = 0;
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ')) buf[--n] = 0;
    if (n < 2) return 0;
    char unit = buf[n - 1];
    int64_t mult = 1;
    if (unit == 'K') { mult = 1024; buf[n - 1] = 0; }
    else if (unit == 'M') { mult = 1024 * 1024; buf[n - 1] = 0; }
    else if (unit == 'G') { mult = 1024LL * 1024 * 1024; buf[n - 1] = 0; }
    char *end = NULL;
    long long v = strtoll(buf, &end, 10);
    if (!end || *end != 0 || v <= 0) return 0;
    return (int64_t)v * mult;
}
#endif

static int64_t g_l2_bytes = 0;
static int64_t g_l3_bytes = 0;

int64_t gs_l2_cache_bytes(void) {
    if (g_l2_bytes > 0) return g_l2_bytes;
    int64_t v = 0;
#if defined(_WIN32)
    v = detect_cache_windows(2);
#elif defined(__linux__)
    v = detect_cache_linux(2);
#endif
    if (v <= 0) v = 256 * 1024;
    g_l2_bytes = v;
    return v;
}

int64_t gs_l3_cache_bytes(void) {
    if (g_l3_bytes > 0) return g_l3_bytes;
    int64_t v = 0;
#if defined(_WIN32)
    v = detect_cache_windows(3);
#elif defined(__linux__)
    v = detect_cache_linux(3);
#endif
    if (v <= 0) v = 12 * 1024 * 1024;
    g_l3_bytes = v;
    return v;
}

uint32_t gs_default_hot_states(uint32_t total_states) {
    if (total_states == 0) return 1024u;
    int64_t l2 = gs_l2_cache_bytes();
    int64_t l3 = gs_l3_cache_bytes();
    int64_t row_bytes = 1028; /* matches HOT_ROW_BYTES budget model */
    int64_t l3_budget = (l3 * 45 / 100) / row_bytes;
    int64_t l2_budget = (l2 * 3 / 4) / row_bytes;
    int64_t num_hot = l3_budget;
    if (num_hot < l2_budget) num_hot = l2_budget;
    if (num_hot < 1) num_hot = 1;
    if ((uint64_t)num_hot > (uint64_t)total_states) num_hot = (int64_t)total_states;
    return (uint32_t)num_hot;
}

/* shared small helpers */
int gs_buf_reserve(gs_buf *b, size_t extra) {
    if (extra > SIZE_MAX - b->len) return GS_ERR_NOMEM;
    size_t need = b->len + extra;
    if (need <= b->cap) return GS_OK;
    size_t cap = b->cap ? b->cap : 64;
    while (cap < need) {
        if (cap > (SIZE_MAX >> 1)) { cap = need; break; }
        cap <<= 1;
    }
    uint8_t *p = (uint8_t *)realloc(b->data, cap);
    if (!p) return GS_ERR_NOMEM;
    b->data = p; b->cap = cap;
    return GS_OK;
}
int gs_buf_put(gs_buf *b, const void *p, size_t n) {
    int r = gs_buf_reserve(b, n); if (r) return r;
    if (n) memcpy(b->data + b->len, p, n);
    b->len += n;
    return GS_OK;
}
int gs_buf_put_u8(gs_buf *b, uint8_t v) { return gs_buf_put(b, &v, 1); }
int gs_buf_put_u16(gs_buf *b, uint16_t v) { uint8_t t[2]; gs_wr16(t,v); return gs_buf_put(b,t,2); }
int gs_buf_put_u32(gs_buf *b, uint32_t v) { uint8_t t[4]; gs_wr32(t,v); return gs_buf_put(b,t,4); }
int gs_buf_put_uleb(gs_buf *b, uint64_t v) {
    uint8_t t[10]; size_t n = 0;
    do { uint8_t x = (uint8_t)(v & 0x7f); v >>= 7; if (v) x |= 0x80; t[n++] = x; } while (v);
    return gs_buf_put(b, t, n);
}
void gs_buf_free(gs_buf *b) { free(b->data); b->data = NULL; b->len = b->cap = 0; }

/* SWAR 5-byte LEB128 fast path (mirrors uleb5_swar). */
GS_ALWAYS_INLINE int uleb5_swar(const uint8_t *data, size_t len, size_t pos,
                                uint64_t *val_out, size_t *step_out) {
    if (pos + 8 > len) return 0;
    uint64_t raw = gs_rd64(data + pos);
    const uint64_t CONT = 0x0000008080808080ull;
    uint64_t term = ~raw & CONT;
    if (term == 0) return 0;
    uint64_t low = term & (0ull - term);
    uint64_t keep = low - 1u;
    size_t n = (size_t)((gs_ctz64(low) >> 3) + 1u);
    raw &= keep;
    uint64_t v = (raw & 0x7full)
               | ((raw >> 1) & 0x0000000000003f80ull)
               | ((raw >> 2) & 0x00000000001fc000ull)
               | ((raw >> 3) & 0x000000000fe00000ull)
               | ((raw >> 4) & 0x00000007f0000000ull);
    *val_out = v;
    *step_out = n;
    return 1;
}

int gs_uleb_next(const uint8_t *data, size_t len, size_t *pos, uint64_t *out) {
    uint64_t v = 0;
    size_t step = 0;
    if (uleb5_swar(data, len, *pos, &v, &step)) {
        *pos += step;
        *out = v;
        return GS_OK;
    }
    v = 0;
    for (unsigned i = 0; i < 10; i++) {
        if (*pos >= len) return GS_ERR_INVALID;
        uint8_t b = data[(*pos)++];
        if (i == 9 && b > 1) return GS_ERR_INVALID;
        v |= (uint64_t)(b & 0x7f) << (7u * i);
        if (!(b & 0x80)) { *out = v; return GS_OK; }
    }
    return GS_ERR_INVALID;
}

char *gs_xstrdup(const char *s) {
    if (!s) s = "";
    size_t n = strlen(s);
    char *p = (char *)malloc(n + 1);
    if (!p) return NULL;
    memcpy(p, s, n + 1);
    return p;
}
