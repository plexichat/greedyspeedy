#include "gs_internal.h"
#include "rank_internal.h"

#if GS_ARCH_X86_64
#  include <immintrin.h>
#endif

#define GS_RANK_SLOT_MIN_TOKENS 1024u

#if defined(__GNUC__) || defined(__clang__)
#  define GS_DECODE_ALIGN __attribute__((aligned(64)))
#else
#  define GS_DECODE_ALIGN
#endif

void gs_rank_slots_free(gs_rank_slots *rs) {
    if (!rs) return;
    free(rs->blob);
    free(rs);
}

static volatile char g_rank_slots_lock;

static const gs_rank_slots *get_rank_slots(const gs_dict *d) {
    gs_rank_slots *rs = GS_ATOMIC_LOAD_ACQ((gs_rank_slots **)&d->rank_slots);
    if (rs) return rs;
    gs_spin_lock(&g_rank_slots_lock);
    rs = GS_ATOMIC_LOAD_ACQ((gs_rank_slots **)&d->rank_slots);
    if (!rs) {
        const uint16_t *inv = gs_rank_inv_for(d->name ? d->name : "");
        size_t vocab = d->vocab_size;
        size_t rank_count = 1;
        for (size_t r = 0; r < 65536u; r++) {
            if ((size_t)inv[r] < vocab) rank_count = r + 1u;
        }
        /* Padded to every u16 rank: unused ranks carry length 255. */
        size_t slot_bytes = GS_SLOT_TABLE_BYTES;
        uint8_t *blob = (uint8_t *)calloc(slot_bytes + (size_t)65536u * 2u, 1);
        rs = (gs_rank_slots *)malloc(sizeof(gs_rank_slots));
        if (!blob || !rs) { free(blob); free(rs); rs = NULL; }
        else {
            for (size_t r = 0; r < 65536u; r++) blob[r * GS_SLOT_BYTES + 7u] = 255u;
            for (size_t r = 0; r < rank_count; r++) {
                uint16_t id = inv[r];
                gs_wr16(blob + slot_bytes + r * 2u, id);
                if ((size_t)id < vocab) {
                    memcpy(blob + r * GS_SLOT_BYTES,
                           d->slot_table + (size_t)id * GS_SLOT_BYTES, GS_SLOT_BYTES);
                    memcpy(blob + GS_SLOT_HI_OFF + r * GS_SLOT_BYTES,
                           d->slot_table + GS_SLOT_HI_OFF + (size_t)id * GS_SLOT_BYTES,
                           GS_SLOT_BYTES);
                }
            }
            rs->blob = blob;
            rs->slot_bytes = slot_bytes;
            rs->rank_count = rank_count;
            /* Lazily cached on the dict (matches OnceLock<RankSlotTable>). */
            GS_ATOMIC_STORE_REL((gs_rank_slots **)&((gs_dict *)d)->rank_slots, rs);
        }
    }
    gs_spin_unlock(&g_rank_slots_lock);
    return rs;
}

/* ---------------- SIMD passthrough byte extraction ---------------- */

#if GS_ARCH_X86_64
static GS_TARGET_AVX2 void store_low_bytes_avx2(const uint8_t *src, uint8_t *dst, size_t n) {
    const __m256i mask256 = _mm256_set_epi8(
        -1,-1,-1,-1,-1,-1,-1,-1, 14,12,10,8,6,4,2,0,
        -1,-1,-1,-1,-1,-1,-1,-1, 14,12,10,8,6,4,2,0);
    const __m128i mask128 = _mm_set_epi8(
        -1,-1,-1,-1,-1,-1,-1,-1, 14,12,10,8,6,4,2,0);
    size_t i = 0;
    while (i + 16u <= n) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i * 2u));
        __m256i s = _mm256_shuffle_epi8(v, mask256);
        __m256i p = _mm256_permute4x64_epi64(s, 0x88);
        _mm_storeu_si128((__m128i *)(dst + i), _mm256_castsi256_si128(p));
        i += 16u;
    }
    while (i + 8u <= n) {
        __m128i v = _mm_loadu_si128((const __m128i *)(src + i * 2u));
        __m128i s = _mm_shuffle_epi8(v, mask128);
        _mm_storel_epi64((__m128i *)(dst + i), s);
        i += 8u;
    }
    for (; i < n; i++) dst[i] = src[i * 2u];
}
#endif

static void store_low_bytes(const uint8_t *src, uint8_t *dst, size_t n) {
#if GS_ARCH_X86_64
    if (n >= 8u && gs_has_avx2()) {
        store_low_bytes_avx2(src, dst, n);
        return;
    }
#endif
    for (size_t i = 0; i < n; i++) dst[i] = src[i * 2u];
}

/* ---------------- length computation helpers ---------------- */

static int compute_decoded_len_impl(const gs_dict *d, const void *ptr, size_t n_tokens,
                                    int le16, size_t *out_len) {
    const size_t vocab = d->vocab_size;
    const uint8_t *tlens = d->token_lens;
    const gs_token_desc *descs = d->descs;
    const uint8_t *data = d->data;
    const size_t dlen = d->data_len;
    const uint8_t *bytes = (const uint8_t *)ptr;
    const uint16_t *tokens = (const uint16_t *)ptr;
    uint64_t total = 0;
    for (size_t i = 0; i < n_tokens; i++) {
        uint16_t tid = le16 ? gs_rd16(bytes + i * 2u) : tokens[i];
        if ((size_t)tid >= vocab)
            return gs_set_error(GS_ERR_INVALID, "invalid token id %u (max %u)", tid, (unsigned)(vocab - 1u));
        size_t tl = tlens[tid];
        if (tl < 5u) {
            total += tl;
        } else if (tl < 255u) {
            uint32_t off = descs[tid].len_offset >> 8;
            if ((size_t)off + (tl - 4u) > dlen)
                return gs_set_error(GS_ERR_INVALID, "token %u data offset out of bounds", tid);
            total += tl;
        } else {
            uint32_t stored_len = descs[tid].len_offset & 0xffu;
            uint32_t off = descs[tid].len_offset >> 8;
            if (stored_len == 0 && off != 0) {
                if ((size_t)off + 2u > dlen)
                    return gs_set_error(GS_ERR_INVALID, "token %u sentinel offset out of bounds", tid);
                size_t actual = gs_rd16(data + off);
                if ((size_t)off + 2u + actual > dlen)
                    return gs_set_error(GS_ERR_INVALID, "token %u sentinel data out of bounds", tid);
                total += actual;
            } else {
                size_t rem = stored_len > 4u ? (size_t)(stored_len - 4u) : 0u;
                if (rem && (size_t)off + rem > dlen)
                    return gs_set_error(GS_ERR_INVALID, "token %u data offset out of bounds", tid);
                total += stored_len;
            }
        }
        if (total > GS_MAX_DECODE_BYTES)
            return gs_set_error(GS_ERR_INVALID, "decode expansion exceeds MAX_DECODE_BYTES");
    }
    *out_len = (size_t)total;
    return GS_OK;
}

/* Fast length sum over token_lens: one byte load per token with four
 * independent accumulators and no per-token data branches.  Out-of-range ids
 * and escapes (length 255) fall back to the fully checked implementation,
 * which validates and computes escape lengths. */
static inline size_t len_token_id(const uint8_t *p, size_t i, int le16) {
    uint16_t v;
    memcpy(&v, p + i * 2u, sizeof(v));
#if !GS_LITTLE_ENDIAN
    if (le16)
        return gs_rd16(p + i * 2u);
#else
    (void)le16;
#endif
    return v;
}

static int compute_len_slots(const gs_dict *d, const uint8_t *tid_ptr, size_t n_tokens,
                             int le16, size_t *out_len) {
    const uint8_t *tlens = d->token_lens;
    const size_t vocab = d->vocab_size;
    if (!tlens)
        return compute_decoded_len_impl(d, tid_ptr, n_tokens, le16, out_len);
    uint64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    size_t i = 0;
    for (; i + 3u < n_tokens; i += 4u) {
        size_t id0 = len_token_id(tid_ptr, i, le16);
        size_t id1 = len_token_id(tid_ptr, i + 1u, le16);
        size_t id2 = len_token_id(tid_ptr, i + 2u, le16);
        size_t id3 = len_token_id(tid_ptr, i + 3u, le16);
        if (GS_UNLIKELY(id0 >= vocab || id1 >= vocab || id2 >= vocab || id3 >= vocab))
            return compute_decoded_len_impl(d, tid_ptr, n_tokens, le16, out_len);
        size_t l0 = tlens[id0];
        size_t l1 = tlens[id1];
        size_t l2 = tlens[id2];
        size_t l3 = tlens[id3];
        if (GS_UNLIKELY((l0 | l1 | l2 | l3) >= 255u))
            return compute_decoded_len_impl(d, tid_ptr, n_tokens, le16, out_len);
        t0 += l0;
        t1 += l1;
        t2 += l2;
        t3 += l3;
    }
    for (; i < n_tokens; i++) {
        size_t id = len_token_id(tid_ptr, i, le16);
        if (GS_UNLIKELY(id >= vocab))
            return compute_decoded_len_impl(d, tid_ptr, n_tokens, le16, out_len);
        size_t l = tlens[id];
        if (GS_UNLIKELY(l >= 255u))
            return compute_decoded_len_impl(d, tid_ptr, n_tokens, le16, out_len);
        t0 += l;
    }
    uint64_t total = t0 + t1 + t2 + t3;
    if (total > GS_MAX_DECODE_BYTES)
        return gs_set_error(GS_ERR_INVALID, "decode expansion exceeds MAX_DECODE_BYTES");
    *out_len = (size_t)total;
    return GS_OK;
}

static int compute_decoded_len_u16(const gs_dict *d, const uint16_t *tokens, size_t n_tokens,
                                   size_t *out_len) {
    return compute_len_slots(d, (const uint8_t *)tokens, n_tokens, 0, out_len);
}

static int compute_decoded_len_le(const gs_dict *d, const uint8_t *body, size_t n_tokens,
                                  size_t *out_len) {
    return compute_len_slots(d, body, n_tokens, 1, out_len);
}

/* ---------------- escape copy helper ---------------- */

GS_ALWAYS_INLINE int copy_escape_token(const gs_token_desc *descs, const uint32_t *inline4,
                                       const uint8_t *data, size_t dlen,
                                       size_t tid, uint8_t *out, size_t *pos, size_t limit) {
    uint32_t lo = descs[tid].len_offset;
    uint32_t stored_len = lo & 0xffu;
    uint32_t off = lo >> 8;
    if (stored_len == 0 && off != 0) {
        if ((size_t)off + 2u > dlen)
            return gs_set_error(GS_ERR_INVALID, "token %zu sentinel offset out of bounds", tid);
        size_t actual_len = gs_rd16(data + off);
        if ((size_t)off + 2u + actual_len > dlen)
            return gs_set_error(GS_ERR_INVALID, "token %zu sentinel data out of bounds", tid);
        if (*pos + actual_len > limit)
            return gs_set_error(GS_ERR_INVALID, "decoded output exceeds expected length");
        memcpy(out + *pos, data + off + 2u, actual_len);
        *pos += actual_len;
    } else {
        size_t rem = stored_len > 4u ? (size_t)(stored_len - 4u) : 0u;
        if (rem && (size_t)off + rem > dlen)
            return gs_set_error(GS_ERR_INVALID, "token %zu data offset out of bounds", tid);
        if (*pos + stored_len > limit)
            return gs_set_error(GS_ERR_INVALID, "decoded output exceeds expected length");
        gs_wr32(out + *pos, inline4[tid]);
        if (rem) memcpy(out + *pos + 4u, data + off, rem);
        *pos += stored_len;
    }
    return GS_OK;
}

/* ---------------- scalar fallback loop (with +16 headroom) ---------------- */

static int decode_full_loop_checked(const gs_dict *d, const uint8_t *tid_ptr,
                                    size_t num_tokens, uint8_t *out_ptr, size_t limit,
                                    int exact_known) {
    const size_t vocab = d->vocab_size;
    const uint8_t *tlens = d->token_lens;
    const uint32_t *inline4 = d->inline4;
    const gs_token_desc *descs = d->descs;
    const uint8_t *data = d->data;
    const size_t dlen = d->data_len;

    size_t pos = 0;
    for (size_t i = 0; i < num_tokens; i++) {
        size_t tid = gs_rd16(tid_ptr + i * 2u);
        if (GS_UNLIKELY(tid >= vocab))
            return gs_set_error(GS_ERR_INVALID, "invalid token id %zu (max %zu)", tid, vocab - 1u);
        size_t raw_len = tlens[tid];
        if (raw_len <= 4u) {
            gs_wr32(out_ptr + pos, inline4[tid]);
            pos += raw_len;
            if (GS_UNLIKELY(pos > limit))
                return gs_set_error(GS_ERR_INVALID, "decoded output exceeds expected length");
        } else if (raw_len < 255u) {
            uint32_t off = descs[tid].len_offset >> 8;
            if (GS_UNLIKELY((size_t)off + (raw_len - 4u) > dlen))
                return gs_set_error(GS_ERR_INVALID, "token %zu data offset out of bounds", tid);
            if (GS_UNLIKELY(pos + raw_len > limit))
                return gs_set_error(GS_ERR_INVALID, "decoded output exceeds expected length");
            gs_wr32(out_ptr + pos, inline4[tid]);
            memcpy(out_ptr + pos + 4u, data + off, raw_len - 4u);
            pos += raw_len;
        } else {
            int r = copy_escape_token(descs, inline4, data, dlen, tid, out_ptr, &pos, limit);
            if (r != GS_OK) return r;
        }
    }
    if (exact_known) {
        if (pos != limit)
            return gs_set_error(GS_ERR_INVALID, "decoded output length %zu != expected %zu", pos, limit);
    } else if (pos > limit) {
        return gs_set_error(GS_ERR_INVALID, "decode destination slice lacks tail headroom");
    }
    return GS_OK;
}

/* ---------------- 4-token slot-table decode loop ---------------- */

/* Cold path for the batch loop: handles the final tokens, lengths 8..15 via
 * the high slot table, escapes (length byte 255), and batch fall-through on a
 * bound failure.  Advances *ip and *posp until up to 8 tokens are consumed, a
 * token is out of range, an error occurs, or the end is reached. */
static GS_NOINLINE int decode_slots_tail(const uint8_t *GS_RESTRICT slots,
                                         const uint8_t *GS_RESTRICT raw_ids, size_t rank_count,
                                         const gs_dict *GS_RESTRICT d,
                                         const uint8_t *GS_RESTRICT tid_ptr,
                                         size_t *ip, size_t num_tokens,
                                         uint8_t *GS_RESTRICT out_ptr, size_t *posp, size_t limit) {
    const int ranked = (raw_ids != NULL);
    const size_t vocab = d->vocab_size;
    const size_t bound = ranked ? rank_count : vocab;
    const gs_token_desc *descs = d->descs;
    const uint32_t *inline4 = d->inline4;
    const uint8_t *data = d->data;
    const size_t dlen = d->data_len;
    size_t i = *ip;
    size_t pos = *posp;
    size_t scalar_end = (i + 8u < num_tokens) ? (i + 8u) : num_tokens;
    int r = GS_OK;

    while (i < scalar_end) {
        if (GS_UNLIKELY(pos > limit)) {
            r = gs_set_error(GS_ERR_INVALID, "decoded output exceeds expected length");
            break;
        }
        size_t id = gs_rd16(tid_ptr + i * 2u);
        if (GS_UNLIKELY(id >= bound)) {
            if (ranked)
                r = gs_set_error(GS_ERR_INVALID, "invalid rank %zu (max %zu)", id, rank_count - 1u);
            else
                r = gs_set_error(GS_ERR_INVALID, "invalid token id %zu (max %zu)", id, vocab - 1u);
            break;
        }
        size_t tid = id;
        if (ranked) {
            tid = gs_rd16(raw_ids + id * 2u);
            if (GS_UNLIKELY(tid >= vocab)) {
                r = gs_set_error(GS_ERR_INVALID, "invalid token id %zu (max %zu)", tid, vocab - 1u);
                break;
            }
        }
        size_t len = slots[(size_t)id * GS_SLOT_BYTES + 7u];
        if (len > 7u) {
            if (len == 255u) {
                r = copy_escape_token(descs, inline4, data, dlen, tid, out_ptr, &pos, limit);
                i++;
                if (r != GS_OK) break;
                continue;
            }
            uint64_t q = gs_rd64(slots + (size_t)id * GS_SLOT_BYTES);
            uint64_t h = gs_rd64(slots + GS_SLOT_HI_OFF + (size_t)id * GS_SLOT_BYTES);
            gs_wr64(out_ptr + pos, q);
            gs_wr64(out_ptr + pos + 7u, h);
            pos += len;
            i++;
            continue;
        }
        gs_wr64(out_ptr + pos, gs_rd64(slots + (size_t)id * GS_SLOT_BYTES));
        pos += len;
        i++;
    }
    *ip = i;
    *posp = pos;
    return r;
}

typedef struct {
    const uint8_t *tp;
    const uint8_t *tend;
    uint8_t *op;
    const uint8_t *oend;
} decode_slots_state;

/* Leaf batch loop: no calls, so both bounds and the slot pointers stay in
 * registers.  Two loop versions are provided and selected per call by the
 * average token length (decoded length / token count), which correlates
 * with the fraction of long (8..15 byte) tokens:
 *
 *  - decode_slots_fast_long: single path with per-token high-table
 *    branches.  Best when long tokens are common (English text, ~9%):
 *    a batch-level short/long branch would mispredict on ~32% of batches.
 *  - decode_slots_fast_short: batch-level short/long split with an inline
 *    high-table path.  Best when long tokens are rare (source code, ~1%):
 *    the batch branch is then almost always taken the same way and the
 *    per-token branches of the long version cost more than they save.
 *
 * Both versions issue all four slot loads up front (memory-level
 * parallelism), handle lengths 8..15 inline instead of bailing to the
 * tail, and return at token end, at the output-bound region, or when a
 * batch contains an escape / invalid slot (length 255); the caller
 * finishes with the checked tail.  The bound checks use the worst-case
 * batch output (4*15=60 bytes plus headroom slack), so overlapping stores
 * never leave the destination.  High-table ids are re-read from tp (still
 * pointing at this batch) so the token ids stay out of the register set
 * on the common all-short path. */
GS_DECODE_ALIGN static GS_NOINLINE void decode_slots_fast_long(const uint8_t *GS_RESTRICT slots,
                                                                decode_slots_state *st) {
    const uint8_t *tp = st->tp;
    const uint8_t *tend = st->tend;
    uint8_t *op = st->op;
    const uint8_t *oend = st->oend;
    uintptr_t safe = (uintptr_t)oend - 76u;
    for (size_t b = (size_t)(tend - tp) >> 3; b && (uintptr_t)op <= safe; b--, tp += 8u) {
        uint32_t w0 = gs_rd32(tp), w1 = gs_rd32(tp + 4u);
        size_t id0 = (uint16_t)w0, id1 = w0 >> 16;
        size_t id2 = (uint16_t)w1, id3 = w1 >> 16;
        uint64_t q0 = gs_rd64(slots + id0 * GS_SLOT_BYTES);
        uint64_t q1 = gs_rd64(slots + id1 * GS_SLOT_BYTES);
        uint64_t q2 = gs_rd64(slots + id2 * GS_SLOT_BYTES);
        uint64_t q3 = gs_rd64(slots + id3 * GS_SLOT_BYTES);
        size_t lens_or = (size_t)((q0 | q1 | q2 | q3) >> 56);
        if (GS_UNLIKELY(lens_or > 15u))
            break;
        uint8_t *p = op;
        gs_wr64(p, q0);
        size_t l0 = (size_t)(q0 >> 56);
        if (GS_UNLIKELY(l0 > 7u))
            gs_wr64(p + 7u, gs_rd64(slots + GS_SLOT_HI_OFF + (size_t)gs_rd16(tp) * GS_SLOT_BYTES));
        p += l0;
        gs_wr64(p, q1);
        size_t l1 = (size_t)(q1 >> 56);
        if (GS_UNLIKELY(l1 > 7u))
            gs_wr64(p + 7u, gs_rd64(slots + GS_SLOT_HI_OFF + (size_t)gs_rd16(tp + 2u) * GS_SLOT_BYTES));
        p += l1;
        gs_wr64(p, q2);
        size_t l2 = (size_t)(q2 >> 56);
        if (GS_UNLIKELY(l2 > 7u))
            gs_wr64(p + 7u, gs_rd64(slots + GS_SLOT_HI_OFF + (size_t)gs_rd16(tp + 4u) * GS_SLOT_BYTES));
        p += l2;
        gs_wr64(p, q3);
        size_t l3 = (size_t)(q3 >> 56);
        if (GS_UNLIKELY(l3 > 7u))
            gs_wr64(p + 7u, gs_rd64(slots + GS_SLOT_HI_OFF + (size_t)gs_rd16(tp + 6u) * GS_SLOT_BYTES));
        op = p + l3;
    }
    st->tp = tp;
    st->op = op;
}

GS_DECODE_ALIGN static GS_NOINLINE void decode_slots_fast_short(const uint8_t *GS_RESTRICT slots,
                                                                 decode_slots_state *st) {
    const uint8_t *tp = st->tp;
    const uint8_t *tend = st->tend;
    uint8_t *op = st->op;
    const uint8_t *oend = st->oend;
    uintptr_t safe28 = (uintptr_t)oend - 28u;
    uintptr_t safe60 = (uintptr_t)oend - 60u;
    for (size_t b = (size_t)(tend - tp) >> 3; b; b--, tp += 8u) {
        uint32_t w0 = gs_rd32(tp), w1 = gs_rd32(tp + 4u);
        size_t id0 = (uint16_t)w0, id1 = w0 >> 16;
        size_t id2 = (uint16_t)w1, id3 = w1 >> 16;
        uint64_t q0 = gs_rd64(slots + id0 * GS_SLOT_BYTES);
        uint64_t q1 = gs_rd64(slots + id1 * GS_SLOT_BYTES);
        uint64_t q2 = gs_rd64(slots + id2 * GS_SLOT_BYTES);
        uint64_t q3 = gs_rd64(slots + id3 * GS_SLOT_BYTES);
        size_t lens_or = (size_t)((q0 | q1 | q2 | q3) >> 56);
        if (GS_LIKELY(lens_or <= 7u && (uintptr_t)op <= safe28)) {
            uint8_t *p = op;
            gs_wr64(p, q0);
            p += (size_t)(q0 >> 56);
            gs_wr64(p, q1);
            p += (size_t)(q1 >> 56);
            gs_wr64(p, q2);
            p += (size_t)(q2 >> 56);
            gs_wr64(p, q3);
            op = p + (size_t)(q3 >> 56);
            continue;
        }
        if (lens_or <= 15u && (uintptr_t)op <= safe60) {
            uint8_t *p = op;
            gs_wr64(p, q0);
            size_t l0 = (size_t)(q0 >> 56);
            if (GS_UNLIKELY(l0 > 7u))
                gs_wr64(p + 7u, gs_rd64(slots + GS_SLOT_HI_OFF + (size_t)gs_rd16(tp) * GS_SLOT_BYTES));
            p += l0;
            gs_wr64(p, q1);
            size_t l1 = (size_t)(q1 >> 56);
            if (GS_UNLIKELY(l1 > 7u))
                gs_wr64(p + 7u, gs_rd64(slots + GS_SLOT_HI_OFF + (size_t)gs_rd16(tp + 2u) * GS_SLOT_BYTES));
            p += l1;
            gs_wr64(p, q2);
            size_t l2 = (size_t)(q2 >> 56);
            if (GS_UNLIKELY(l2 > 7u))
                gs_wr64(p + 7u, gs_rd64(slots + GS_SLOT_HI_OFF + (size_t)gs_rd16(tp + 4u) * GS_SLOT_BYTES));
            p += l2;
            gs_wr64(p, q3);
            size_t l3 = (size_t)(q3 >> 56);
            if (GS_UNLIKELY(l3 > 7u))
                gs_wr64(p + 7u, gs_rd64(slots + GS_SLOT_HI_OFF + (size_t)gs_rd16(tp + 6u) * GS_SLOT_BYTES));
            op = p + l3;
            continue;
        }
        break;
    }
    st->tp = tp;
    st->op = op;
}

/* Decodes 4 tokens per batch from padded decode slots.  `slots` is indexed
 * either by raw token id (raw_ids == NULL) or by rank; every u16 index is
 * valid.  Byte 7 of each slot is the token length; lengths 0..7 use the low
 * slot table, lengths 8..15 also use the high table, and invalid ids or
 * longer tokens fall into the checked tail.  Stores write 8 bytes with
 * overlap; callers guarantee 16 bytes of tail headroom. */
static int decode_slots_scalar_loop(const uint8_t *GS_RESTRICT slots,
                                    const uint8_t *GS_RESTRICT raw_ids, size_t rank_count,
                                    const gs_dict *GS_RESTRICT d,
                                    const uint8_t *GS_RESTRICT tid_ptr, size_t num_tokens,
                                    uint8_t *GS_RESTRICT out_ptr, size_t limit,
                                    int exact_known) {
    decode_slots_state st;
    st.tp = tid_ptr;
    st.tend = tid_ptr + num_tokens * 2u;
    st.op = out_ptr;
    st.oend = out_ptr + limit;
    /* Average token length predicts the long-token fraction: above ~3
     * bytes/token the per-token-branch loop wins, below it the
     * batch-split loop wins.  With an exact length this is one
     * multiply+compare; for fused (unknown-length) decodes the first
     * tokens are sampled instead (which also warms the slot cache). */
    int use_long;
    if (exact_known) {
        use_long = (limit > 3u * num_tokens);
    } else {
        size_t sample = num_tokens < 24u ? num_tokens : 24u;
        size_t sum = 0;
        for (size_t k = 0; k < sample; k++) {
            size_t l = slots[(size_t)gs_rd16(tid_ptr + k * 2u) * GS_SLOT_BYTES + 7u];
            sum += (l > 15u ? 16u : l);
        }
        use_long = (sum > 3u * sample);
    }
    for (;;) {
        if (use_long)
            decode_slots_fast_long(slots, &st);
        else
            decode_slots_fast_short(slots, &st);
        size_t i = (size_t)(st.tp - tid_ptr) / 2u;
        size_t pos = (size_t)(st.op - out_ptr);
        int r = decode_slots_tail(slots, raw_ids, rank_count, d, tid_ptr,
                                  &i, num_tokens, out_ptr, &pos, limit);
        if (r != GS_OK) return r;
        st.op = out_ptr + pos;
        if (i >= num_tokens) break;
        st.tp = tid_ptr + i * 2u;
    }
    if (exact_known) {
        if (st.op != out_ptr + limit)
            return gs_set_error(GS_ERR_INVALID, "decoded output length %zu != expected %zu",
                                (size_t)(st.op - out_ptr), limit);
    } else if (st.op > out_ptr + limit) {
        return gs_set_error(GS_ERR_INVALID, "decode destination slice lacks tail headroom");
    }
    return GS_OK;
}

static int decode_slots_loop(const uint8_t *GS_RESTRICT slots,
                             const uint8_t *GS_RESTRICT raw_ids, size_t rank_count,
                             const gs_dict *GS_RESTRICT d,
                             const uint8_t *GS_RESTRICT tid_ptr, size_t num_tokens,
                             uint8_t *GS_RESTRICT out_ptr, size_t limit,
                             int exact_known) {
    return decode_slots_scalar_loop(slots, raw_ids, rank_count, d, tid_ptr, num_tokens, out_ptr, limit, exact_known);
}

GS_DECODE_ALIGN static int decode_le_into_slice(const gs_dict *d, const uint8_t *tid_ptr, size_t num_tokens,
                                uint8_t *dst, size_t dst_cap, size_t expected_len,
                                int exact_known) {
    if (expected_len > GS_MAX_DECODE_BYTES)
        return gs_set_error(GS_ERR_INVALID, "decode expansion exceeds MAX_DECODE_BYTES");
    if (dst_cap < expected_len + GS_DECODE_HEADROOM)
        return gs_set_error(GS_ERR_INVALID, "decode destination slice lacks tail headroom");
    if (num_tokens == 0) {
        if (expected_len != 0)
            return gs_set_error(GS_ERR_INVALID, "decoded output length 0 != expected %zu", expected_len);
        return GS_OK;
    }
    if (d->slot_table)
        return decode_slots_loop(d->slot_table, NULL, 0, d, tid_ptr, num_tokens, dst, expected_len, exact_known);
    return decode_full_loop_checked(d, tid_ptr, num_tokens, dst, expected_len, exact_known);
}

/* ---------------- public decode entry points ---------------- */

int gs_decode_u16_into(const gs_dict *d, const uint16_t *tokens, size_t n_tokens,
                       uint8_t *dst, size_t dst_cap, int64_t expected_len) {
    if (!d) return GS_ERR_INVALID;
    if (expected_len > (int64_t)GS_MAX_DECODE_BYTES)
        return gs_set_error(GS_ERR_INVALID, "decode expansion exceeds MAX_DECODE_BYTES");
    if (n_tokens == 0) {
        if (expected_len > 0)
            return gs_set_error(GS_ERR_INVALID, "decoded output length 0 != expected %lld",
                                (long long)expected_len);
        return GS_OK;
    }
    if (!tokens || !dst) return GS_ERR_INVALID;

    size_t exact;
    int exact_known;
    if (expected_len > 0) {
        exact = (size_t)expected_len;
        exact_known = 1;
    } else if (gs_is_passthrough(d)) {
        exact = n_tokens;
        exact_known = 1;
    } else if (dst_cap >= GS_DECODE_HEADROOM) {
        /* Fused unknown-length decode: skip the separate length pass and
         * decode directly against the destination capacity (capped at
         * MAX_DECODE_BYTES).  The loop bounds-checks and validates tokens
         * as it goes, so no precomputed length is needed. */
        exact = dst_cap - GS_DECODE_HEADROOM;
        if (exact > GS_MAX_DECODE_BYTES)
            exact = GS_MAX_DECODE_BYTES;
        exact_known = 0;
    } else {
        return gs_set_error(GS_ERR_INVALID, "decode destination slice too small");
    }
    if (exact_known && exact > GS_MAX_DECODE_BYTES)
        return gs_set_error(GS_ERR_INVALID, "decode expansion exceeds MAX_DECODE_BYTES");

    if (gs_is_passthrough(d)) {
        if (n_tokens != exact)
            return gs_set_error(GS_ERR_INVALID, "decoded output length %zu != expected %zu",
                                n_tokens, exact);
        if (dst_cap < n_tokens)
            return gs_set_error(GS_ERR_INVALID, "decode destination slice too small");
        uint16_t mx = gs_max_u16_simd((const uint8_t *)tokens, n_tokens);
        if (mx >= 256u)
            return gs_set_error(GS_ERR_INVALID, "token id %u out of passthrough range (max 255)", mx);
        store_low_bytes((const uint8_t *)tokens, dst, n_tokens);
        return GS_OK;
    }

#if GS_LITTLE_ENDIAN
    return decode_le_into_slice(d, (const uint8_t *)tokens, n_tokens, dst, dst_cap, exact, exact_known);
#else
    if (dst_cap < exact + GS_DECODE_HEADROOM)
        return gs_set_error(GS_ERR_INVALID, "decode destination slice lacks tail headroom");
    uint8_t *tmp = (uint8_t *)malloc(n_tokens * 2u);
    if (!tmp) return GS_ERR_NOMEM;
    for (size_t i = 0; i < n_tokens; i++) gs_wr16(tmp + i * 2u, tokens[i]);
    int r = decode_full_loop_checked(d, tmp, n_tokens, dst, exact, exact_known);
    free(tmp);
    return r;
#endif
}

int gs_decode_tokens(const gs_dict *d, const uint16_t *tokens, size_t n_tokens,
                     int64_t expected_len, uint8_t **out, size_t *out_len) {
    if (!out || !out_len) return GS_ERR_INVALID;
    *out = NULL;
    *out_len = 0;
    if (!d) return GS_ERR_INVALID;
    if (expected_len > (int64_t)GS_MAX_DECODE_BYTES)
        return gs_set_error(GS_ERR_INVALID, "decode expansion exceeds MAX_DECODE_BYTES");
    if (n_tokens == 0) {
        if (expected_len > 0)
            return gs_set_error(GS_ERR_INVALID, "decoded output length 0 != expected %lld",
                                (long long)expected_len);
        return GS_OK;
    }
    if (!tokens) return GS_ERR_INVALID;

    size_t exact = 0;
    if (expected_len > 0) {
        exact = (size_t)expected_len;
    } else {
        int r = compute_decoded_len_u16(d, tokens, n_tokens, &exact);
        if (r != GS_OK) return r;
    }
    uint8_t *buf = (uint8_t *)malloc(exact + GS_DECODE_HEADROOM);
    if (!buf) return GS_ERR_NOMEM;
    int r = gs_decode_u16_into(d, tokens, n_tokens, buf, exact + GS_DECODE_HEADROOM, exact);
    if (r != GS_OK) { free(buf); return r; }
    *out = buf;
    *out_len = exact;
    return GS_OK;
}

int gs_decode_tokens_u32(const gs_dict *d, const uint32_t *tokens, size_t n_tokens,
                         int64_t expected_len, uint8_t **out, size_t *out_len) {
    if (!out || !out_len) return GS_ERR_INVALID;
    *out = NULL;
    *out_len = 0;
    if (n_tokens == 0) {
        if (expected_len > 0)
            return gs_set_error(GS_ERR_INVALID, "decoded output length 0 != expected %lld",
                                (long long)expected_len);
        return GS_OK;
    }
    if (!tokens) return GS_ERR_INVALID;
    uint16_t *tmp = (uint16_t *)malloc(sizeof(uint16_t) * n_tokens);
    if (!tmp) return GS_ERR_NOMEM;
    for (size_t i = 0; i < n_tokens; i++) {
        if (tokens[i] > 65535u) {
            free(tmp);
            return gs_set_error(GS_ERR_INVALID, "token id %u exceeds u16 range (max 65535)", tokens[i]);
        }
        tmp[i] = (uint16_t)tokens[i];
    }
    int r = gs_decode_tokens(d, tmp, n_tokens, expected_len, out, out_len);
    free(tmp);
    return r;
}

int gs_decode_packed_into(const gs_dict *d, const uint8_t *packed, size_t packed_len,
                          uint8_t *dst, size_t dst_cap, size_t expected_len) {
    if (!d || !dst) return GS_ERR_INVALID;
    if (packed_len == 0) {
        if (expected_len != 0)
            return gs_set_error(GS_ERR_INVALID, "decoded output length 0 != expected %zu", expected_len);
        return GS_OK;
    }
    if (!packed || packed_len < 2u)
        return gs_set_error(GS_ERR_INVALID, "packed data too short");
    if (expected_len > GS_MAX_DECODE_BYTES)
        return gs_set_error(GS_ERR_INVALID, "decode expansion exceeds MAX_DECODE_BYTES");

    uint8_t mode = packed[0];
    const uint8_t *body = packed + 1;
    size_t blen = packed_len - 1u;

    if (mode == 0x01) {
        if (blen != expected_len)
            return gs_set_error(GS_ERR_INVALID, "byte-mode decoded size %zu != expected %zu",
                                blen, expected_len);
        if (dst_cap < expected_len)
            return gs_set_error(GS_ERR_INVALID, "decode destination slice too small");
        if (blen) memcpy(dst, body, blen);
        return GS_OK;
    }
    if (mode == 0x00) {
        if (blen & 1u) return gs_set_error(GS_ERR_INVALID, "full mode packed data has odd length");
        return decode_le_into_slice(d, body, blen / 2u, dst, dst_cap, expected_len, 1);
    }
    if (mode == 0x10) {
        if (blen & 1u) return gs_set_error(GS_ERR_INVALID, "ranked mode packed data has odd length");
        size_t n_tokens = blen / 2u;
        if (n_tokens <= GS_RANK_SLOT_MIN_TOKENS) {
            const uint16_t *inv = gs_rank_inv_for(d->name ? d->name : "");
            uint8_t raw[GS_RANK_SLOT_MIN_TOKENS * 2u];
            for (size_t i = 0; i < n_tokens; i++) gs_wr16(raw + i * 2u, inv[gs_rd16(body + i * 2u)]);
            return decode_le_into_slice(d, raw, n_tokens, dst, dst_cap, expected_len, 1);
        }
        if (d->slot_table) {
            if (dst_cap < expected_len + GS_DECODE_HEADROOM)
                return gs_set_error(GS_ERR_INVALID, "decode destination slice lacks tail headroom");
            const gs_rank_slots *rs = get_rank_slots(d);
            if (rs) {
                return decode_slots_loop(rs->blob, rs->blob + rs->slot_bytes, rs->rank_count,
                                         d, body, n_tokens, dst, expected_len, 1);
            }
        }
        /* Large ranked stream without a slot table (or slot build failed):
           fall through to the generic unpack-and-decode path. */
    }

    uint16_t *tokens = NULL;
    size_t nt = 0;
    int r = gs_unpack_u16(d, packed, packed_len, &tokens, &nt);
    if (r != GS_OK) return r;
    r = gs_decode_u16_into(d, tokens, nt, dst, dst_cap, expected_len);
    free(tokens);
    return r;
}

int gs_decode_packed(const gs_dict *d, const uint8_t *packed, size_t packed_len,
                     int64_t expected_len, uint8_t **out, size_t *out_len) {
    if (!out || !out_len) return GS_ERR_INVALID;
    *out = NULL;
    *out_len = 0;
    if (!d) return GS_ERR_INVALID;
    if (expected_len > (int64_t)GS_MAX_DECODE_BYTES)
        return gs_set_error(GS_ERR_INVALID, "decode expansion exceeds MAX_DECODE_BYTES");
    if (packed_len == 0) {
        if (expected_len > 0)
            return gs_set_error(GS_ERR_INVALID, "decoded output length 0 != expected %lld",
                                (long long)expected_len);
        return GS_OK;
    }
    if (!packed || packed_len < 2u)
        return gs_set_error(GS_ERR_INVALID, "packed data too short");

    uint8_t mode = packed[0];
    const uint8_t *body = packed + 1;
    size_t blen = packed_len - 1u;

    if (mode == 0x01) {
        if (expected_len > 0 && blen != (size_t)expected_len)
            return gs_set_error(GS_ERR_INVALID, "byte-mode decoded size %zu != expected %lld",
                                blen, (long long)expected_len);
        if (blen > GS_MAX_DECODE_BYTES)
            return gs_set_error(GS_ERR_INVALID, "decode expansion exceeds MAX_DECODE_BYTES");
        uint8_t *buf = (uint8_t *)malloc(blen ? blen : 1u);
        if (!buf) return GS_ERR_NOMEM;
        if (blen) memcpy(buf, body, blen);
        *out = buf;
        *out_len = blen;
        return GS_OK;
    }

    if (mode == 0x00) {
        if (blen & 1u) return gs_set_error(GS_ERR_INVALID, "full mode packed data has odd length");
        size_t nt = blen / 2u;
        size_t exact = 0;
        if (expected_len > 0) {
            exact = (size_t)expected_len;
        } else {
            int r = compute_decoded_len_le(d, body, nt, &exact);
            if (r != GS_OK) return r;
        }
        uint8_t *buf = (uint8_t *)malloc(exact + GS_DECODE_HEADROOM);
        if (!buf) return GS_ERR_NOMEM;
        int r = decode_le_into_slice(d, body, nt, buf, exact + GS_DECODE_HEADROOM, exact, 1);
        if (r != GS_OK) { free(buf); return r; }
        *out = buf;
        *out_len = exact;
        return GS_OK;
    }

    if (mode == 0x10) {
        if (blen & 1u) return gs_set_error(GS_ERR_INVALID, "ranked mode packed data has odd length");
        size_t nt = blen / 2u;
        if (nt >= GS_RANK_SLOT_MIN_TOKENS && d->slot_table) {
            const gs_rank_slots *rs = get_rank_slots(d);
            if (rs) {
                size_t exact = 0;
                if (expected_len > 0) {
                    exact = (size_t)expected_len;
                } else {
                    const uint8_t *raw_ids = rs->blob + rs->slot_bytes;
                    uint64_t total = 0;
                    for (size_t i = 0; i < nt; i++) {
                        size_t rank = gs_rd16(body + i * 2u);
                        if (rank >= rs->rank_count)
                            return gs_set_error(GS_ERR_INVALID, "invalid rank %zu", rank);
                        size_t tid = gs_rd16(raw_ids + rank * 2u);
                        if (tid >= d->vocab_size)
                            return gs_set_error(GS_ERR_INVALID, "invalid token id %zu", tid);
                        size_t tl = d->token_lens[tid];
                        if (tl < 255u) total += tl;
                        else {
                            uint32_t sl = d->descs[tid].len_offset & 0xffu;
                            uint32_t off = d->descs[tid].len_offset >> 8;
                            total += (sl == 0 && off != 0) ? (size_t)gs_rd16(d->data + off) : (size_t)sl;
                        }
                        if (total > GS_MAX_DECODE_BYTES)
                            return gs_set_error(GS_ERR_INVALID, "decode expansion exceeds MAX_DECODE_BYTES");
                    }
                    exact = (size_t)total;
                }
                uint8_t *buf = (uint8_t *)malloc(exact + GS_DECODE_HEADROOM);
                if (!buf) return GS_ERR_NOMEM;
                int r = decode_slots_loop(rs->blob, rs->blob + rs->slot_bytes, rs->rank_count,
                                          d, body, nt, buf, exact, 1);
                if (r != GS_OK) { free(buf); return r; }
                *out = buf;
                *out_len = exact;
                return GS_OK;
            }
        }
    }

    uint16_t *tokens = NULL;
    size_t nt = 0;
    int r = gs_unpack_u16(d, packed, packed_len, &tokens, &nt);
    if (r != GS_OK) return r;
    r = gs_decode_tokens(d, tokens, nt, expected_len, out, out_len);
    free(tokens);
    return r;
}
