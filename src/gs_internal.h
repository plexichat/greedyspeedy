#ifndef GS_INTERNAL_H
#define GS_INTERNAL_H

#include "greedyspeedy.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <limits.h>

#define GS_ARRAY_LEN(a) (sizeof(a) / sizeof((a)[0]))

/* Acquire/release atomics and a spin lock for lazily built shared tables. */
#if defined(__GNUC__) || defined(__clang__)
#  define GS_ATOMIC_LOAD_ACQ(p) __atomic_load_n((p), __ATOMIC_ACQUIRE)
#  define GS_ATOMIC_STORE_REL(p, v) __atomic_store_n((p), (v), __ATOMIC_RELEASE)
static inline void gs_spin_lock(volatile char *l) {
    while (__atomic_exchange_n(l, 1, __ATOMIC_ACQUIRE)) {
        while (__atomic_load_n(l, __ATOMIC_RELAXED)) { }
    }
}
static inline void gs_spin_unlock(volatile char *l) {
    __atomic_store_n(l, 0, __ATOMIC_RELEASE);
}
#else
#  define GS_ATOMIC_LOAD_ACQ(p) (*(p))
#  define GS_ATOMIC_STORE_REL(p, v) (*(p) = (v))
static inline void gs_spin_lock(volatile char *l) { while (*l) { } *l = 1; }
static inline void gs_spin_unlock(volatile char *l) { *l = 0; }
#endif

/* Portable compiler hints & thread-local storage */
#if defined(_MSC_VER)
#  define GS_THREAD_LOCAL __declspec(thread)
#  define GS_NOINLINE __declspec(noinline)
#  define GS_ALWAYS_INLINE __forceinline
#  define GS_RESTRICT __restrict
#  define GS_LIKELY(x) (x)
#  define GS_UNLIKELY(x) (x)
#  include <intrin.h>
#else
#  define GS_THREAD_LOCAL _Thread_local
#  define GS_NOINLINE __attribute__((noinline))
#  define GS_ALWAYS_INLINE static inline __attribute__((always_inline))
#  define GS_RESTRICT __restrict__
#  define GS_LIKELY(x) __builtin_expect(!!(x), 1)
#  define GS_UNLIKELY(x) __builtin_expect(!!(x), 0)
#endif

#if defined(__x86_64__) || defined(_M_X64)
#  define GS_ARCH_X86_64 1
#else
#  define GS_ARCH_X86_64 0
#endif

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#  define GS_LITTLE_ENDIAN 1
#elif defined(_WIN32) || defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__)
#  define GS_LITTLE_ENDIAN 1
#else
#  define GS_LITTLE_ENDIAN 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#  if GS_ARCH_X86_64
#    define GS_TARGET_AVX2 __attribute__((target("avx2")))
#    define GS_TARGET_BMI2 __attribute__((target("bmi2")))
#    define GS_TARGET_SSSE3 __attribute__((target("ssse3")))
#  else
#    define GS_TARGET_AVX2
#    define GS_TARGET_BMI2
#    define GS_TARGET_SSSE3
#  endif
#else
#  define GS_TARGET_AVX2
#  define GS_TARGET_BMI2
#  define GS_TARGET_SSSE3
#endif

static inline uint16_t gs_rd16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
#if GS_LITTLE_ENDIAN
    return v;
#else
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
#endif
}
static inline uint32_t gs_rd32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
#if GS_LITTLE_ENDIAN
    return v;
#else
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
#endif
}
static inline uint64_t gs_rd64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
#if GS_LITTLE_ENDIAN
    return v;
#else
    return (uint64_t)p[0] | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16) |
           ((uint64_t)p[3] << 24) | ((uint64_t)p[4] << 32) | ((uint64_t)p[5] << 40) |
           ((uint64_t)p[6] << 48) | ((uint64_t)p[7] << 56);
#endif
}
static inline void gs_wr16(uint8_t *p, uint16_t v) {
#if GS_LITTLE_ENDIAN
    memcpy(p, &v, sizeof(v));
#else
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
#endif
}
static inline void gs_wr32(uint8_t *p, uint32_t v) {
#if GS_LITTLE_ENDIAN
    memcpy(p, &v, sizeof(v));
#else
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
#endif
}
static inline void gs_wr64(uint8_t *p, uint64_t v) {
#if GS_LITTLE_ENDIAN
    memcpy(p, &v, sizeof(v));
#else
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
    p[4] = (uint8_t)(v >> 32); p[5] = (uint8_t)(v >> 40);
    p[6] = (uint8_t)(v >> 48); p[7] = (uint8_t)(v >> 56);
#endif
}

static inline uint32_t gs_clz32(uint32_t v) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    return _BitScanReverse(&idx, v) ? (31u - (uint32_t)idx) : 32u;
#else
    return v ? (uint32_t)__builtin_clz(v) : 32u;
#endif
}
static inline uint32_t gs_ctz64(uint64_t v) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
#  if defined(_M_X64)
    return _BitScanForward64(&idx, v) ? (uint32_t)idx : 64u;
#  else
    if ((uint32_t)v) { _BitScanForward(&idx, (uint32_t)v); return (uint32_t)idx; }
    if ((uint32_t)(v >> 32)) { _BitScanForward(&idx, (uint32_t)(v >> 32)); return 32u + (uint32_t)idx; }
    return 64u;
#  endif
#else
    return v ? (uint32_t)__builtin_ctzll(v) : 64u;
#endif
}
static inline uint32_t gs_ilog2_u32(uint32_t v) {
    return 31u - gs_clz32(v);
}

/* Portable aligned / huge-page-friendly allocation */
#define GS_HUGE_PAGE_ALIGN (2u << 20)
void *gs_aligned_alloc(size_t size, size_t align, int zero_init);
void *gs_aligned_alloc_filled_u64(size_t count, uint64_t value);
void gs_aligned_free(void *p);

/* Decode slot table layout: two 65536-entry regions of padded 8-byte slots.
 * Slot bytes 0..6 hold the first 7 token bytes and byte 7 holds the length
 * (0..15, 255 = escape/invalid).  The high region holds bytes 7..14 for
 * tokens with length 8..15. */
#define GS_SLOT_BYTES 8u
#define GS_SLOT_LO_BYTES ((size_t)65536u * GS_SLOT_BYTES)
#define GS_SLOT_HI_OFF GS_SLOT_LO_BYTES
#define GS_SLOT_TABLE_BYTES (GS_SLOT_LO_BYTES * 2u)

/* Runtime CPU feature detection (cached after first probe) */
int gs_has_avx2(void);
int gs_has_bmi2(void);
int gs_has_ssse3(void);

/* Release the calling thread's cached lane scratch buffer. */
void gs_lane_scratch_cleanup(void);

/* CPU cache topology & default hot-state count */
int64_t gs_l2_cache_bytes(void);
int64_t gs_l3_cache_bytes(void);
uint32_t gs_default_hot_states(uint32_t total_states);

typedef struct {
    uint8_t *data;
    size_t len, cap;
} gs_buf;

int gs_buf_reserve(gs_buf *b, size_t extra);
int gs_buf_put(gs_buf *b, const void *p, size_t n);
int gs_buf_put_u8(gs_buf *b, uint8_t v);
int gs_buf_put_u16(gs_buf *b, uint16_t v);
int gs_buf_put_u32(gs_buf *b, uint32_t v);
int gs_buf_put_uleb(gs_buf *b, uint64_t v);
void gs_buf_free(gs_buf *b);

int gs_uleb_next(const uint8_t *data, size_t len, size_t *pos, uint64_t *out);
char *gs_xstrdup(const char *s);

typedef struct {
    int32_t output;
    int32_t fail;
    int32_t depth;
} gs_ac_state;

typedef struct {
    int32_t next;
    uint8_t byte;
} gs_ac_trans;

struct gs_ac {
    gs_ac_state *states;
    size_t n_states;

    uint8_t alpha_map[256];
    int32_t alpha_size;
    uint32_t *trans_start;
    uint16_t *trans_count;
    gs_ac_trans *trans_data;
    size_t n_trans;

    int32_t root_row[256];
    int32_t max_depth;

    uint16_t *dense_next;   /* rows * 257, values next_state+1 (aligned) */
    uint64_t *dense_term;   /* one bit per cell (aligned) */
    int32_t dense_hot_threshold;
    uint32_t dense_row_stride;

    uint64_t *compact_single; /* one per state: low16 byte+1, upper packed cell */
    int32_t *root2;           /* 65536 packed cells, or NULL */
    int root2_valid;

    uint32_t *primary_term;   /* (token<<16)|depth, 0 if not terminal */

    int32_t *dat_base;
    uint64_t *dat_cell;
    size_t dat_size;

    uint64_t *lane_cell;
    size_t lane_len;
    uint32_t lane_root;
    uint8_t *lane_tok_len;    /* 65536 */
    uint8_t singleton[256];
};

/* Lazy rank-indexed decode slot table (owned by gs_dict, freed in gs_dict_free). */
struct gs_rank_slots {
    uint8_t *blob;
    size_t slot_bytes;
    size_t rank_count;
};
void gs_rank_slots_free(gs_rank_slots *rs);

/* AC helpers shared between ac.c, pack.c, and dict.c */
int32_t gs_ac_direct_next(const gs_ac *ac, int32_t state, uint8_t byte);
size_t gs_ac_tokenise_to_u16(const gs_dict *d, const uint8_t *input, size_t len,
                             const gs_tokenize_options *opt,
                             uint16_t *out, size_t out_cap);
size_t gs_ac_tokenise_into_packed(const gs_ac *ac, const uint8_t *input, size_t len,
                                  uint8_t *body);
void gs_ac_free(gs_ac *ac);

/* SIMD pack/unpack helpers shared between pack.c and decode.c */
uint16_t gs_max_u16_simd(const uint8_t *src, size_t n);
size_t gs_bitunpack16_simd(const uint8_t *src, uint16_t *out,
                           size_t tokens, size_t bytes_left, size_t width);

/* Vocab build helper used by dict.c */
int gs_rebuild_vocab(gs_dict *d);

#endif
