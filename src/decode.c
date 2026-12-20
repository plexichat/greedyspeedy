#include "gs_internal.h"
#include "rank_internal.h"

#if GS_ARCH_X86_64
#  include <immintrin.h>
#endif

#define GS_RANK_SLOT_MIN_TOKENS 1024u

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
        size_t ranks = rank_count + 1u; /* +1 poison guard slot */
        size_t slot_bytes = ranks * 16u;
        uint8_t *blob = (uint8_t *)calloc(slot_bytes + ranks * 2u, 1);
        rs = (gs_rank_slots *)malloc(sizeof(gs_rank_slots));
        if (!blob || !rs) { free(blob); free(rs); rs = NULL; }
        else {
            for (size_t r = 0; r < rank_count; r++) {
                uint16_t id = inv[r];
                gs_wr16(blob + slot_bytes + r * 2u, id);
                if ((size_t)id < vocab) {
                    memcpy(blob + r * 16u, d->slot_table + (size_t)id * 16u, 16u);
                } else {
                    blob[r * 16u + 15u] = 255u;
                }
            }
            /* Defensive guard slot */
            blob[rank_count * 16u + 15u] = 255u;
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

static void prefetch_dict_tables(const gs_dict *d) {
#if GS_ARCH_X86_64
    size_t dn = d->vocab_size < 4096u ? d->vocab_size : 4096u;
    for (size_t i = 0; i < dn; i += 512u) {
        _mm_prefetch((const char *)(d->descs + i), _MM_HINT_T0);
    }
    size_t dl = d->data_len < 8192u ? d->data_len : 8192u;
    for (size_t i = 0; i < dl; i += 512u) {
        _mm_prefetch((const char *)(d->data + i), _MM_HINT_T0);
    }
#elif defined(__GNUC__) || defined(__clang__)
    size_t dn = d->vocab_size < 4096u ? d->vocab_size : 4096u;
    for (size_t i = 0; i < dn; i += 512u) __builtin_prefetch(d->descs + i, 0, 3);
    size_t dl = d->data_len < 8192u ? d->data_len : 8192u;
    for (size_t i = 0; i < dl; i += 512u) __builtin_prefetch(d->data + i, 0, 3);
#else
    (void)d;
#endif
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

static int compute_decoded_len_u16(const gs_dict *d, const uint16_t *tokens, size_t n_tokens,
                                   size_t *out_len) {
    return compute_decoded_len_impl(d, tokens, n_tokens, 0, out_len);
}

static int compute_decoded_len_le(const gs_dict *d, const uint8_t *body, size_t n_tokens,
                                  size_t *out_len) {
    return compute_decoded_len_impl(d, body, n_tokens, 1, out_len);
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
                                    size_t num_tokens, uint8_t *out_ptr, size_t limit) {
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
    if (pos != limit)
        return gs_set_error(GS_ERR_INVALID, "decoded output length %zu != expected %zu", pos, limit);
    return GS_OK;
}

/* ---------------- 8-token slot-table decode loop ---------------- */

/* Cold path shared by the scalar and AVX2 batch loops: handles the final
 * < 8 tokens, escapes (length byte 255), and batch fall-through on a bound
 * failure.  Advances *ip and *posp until 8 tokens are consumed, a token is
 * out of range, an escape is decoded, or the end is reached. */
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
        const uint8_t *sp = slots + id * 16u;
        size_t len = sp[15];
        if (len == 255u) {
            r = copy_escape_token(descs, inline4, data, dlen, tid, out_ptr, &pos, limit);
            i++;
            break;
        }
        gs_wr64(out_ptr + pos, gs_rd64(sp));
        if (len > 8u) gs_wr64(out_ptr + pos + 8u, gs_rd64(sp + 8u));
        pos += len;
        i++;
    }
    *ip = i;
    *posp = pos;
    return r;
}

/* Decodes 8 tokens per batch from 16-byte slot entries.  `slots` is indexed
 * either by raw token id (raw_ids == NULL, bound = vocab) or by rank
 * (raw_ids maps rank -> raw token id, bound = rank_count).  Stores write up
 * to 16 bytes with overlap; callers guarantee 16 bytes of tail headroom. */
static int decode_slots_scalar_loop(const uint8_t *GS_RESTRICT slots,
                                    const uint8_t *GS_RESTRICT raw_ids, size_t rank_count,
                                    const gs_dict *GS_RESTRICT d,
                                    const uint8_t *GS_RESTRICT tid_ptr, size_t num_tokens,
                                    uint8_t *GS_RESTRICT out_ptr, size_t limit) {
    const int ranked = (raw_ids != NULL);
    const size_t vocab = d->vocab_size;
    const size_t bound = ranked ? rank_count : vocab;

    size_t pos = 0;
    size_t i = 0;
    for (;;) {
        while (i + 8u <= num_tokens) {
            size_t id0 = gs_rd16(tid_ptr + (i + 0u) * 2u);
            size_t id1 = gs_rd16(tid_ptr + (i + 1u) * 2u);
            size_t id2 = gs_rd16(tid_ptr + (i + 2u) * 2u);
            size_t id3 = gs_rd16(tid_ptr + (i + 3u) * 2u);
            size_t id4 = gs_rd16(tid_ptr + (i + 4u) * 2u);
            size_t id5 = gs_rd16(tid_ptr + (i + 5u) * 2u);
            size_t id6 = gs_rd16(tid_ptr + (i + 6u) * 2u);
            size_t id7 = gs_rd16(tid_ptr + (i + 7u) * 2u);

            size_t m01 = id0 > id1 ? id0 : id1;
            size_t m23 = id2 > id3 ? id2 : id3;
            size_t m45 = id4 > id5 ? id4 : id5;
            size_t m67 = id6 > id7 ? id6 : id7;
            size_t m03 = m01 > m23 ? m01 : m23;
            size_t m47 = m45 > m67 ? m45 : m67;
            if (GS_UNLIKELY((m03 > m47 ? m03 : m47) >= bound)) break;

            const uint8_t *s0 = slots + id0 * 16u;
            const uint8_t *s1 = slots + id1 * 16u;
            const uint8_t *s2 = slots + id2 * 16u;
            const uint8_t *s3 = slots + id3 * 16u;
            const uint8_t *s4 = slots + id4 * 16u;
            const uint8_t *s5 = slots + id5 * 16u;
            const uint8_t *s6 = slots + id6 * 16u;
            const uint8_t *s7 = slots + id7 * 16u;

            size_t l0 = s0[15];
            size_t l1 = s1[15];
            size_t l2 = s2[15];
            size_t l3 = s3[15];
            size_t l4 = s4[15];
            size_t l5 = s5[15];
            size_t l6 = s6[15];
            size_t l7 = s7[15];

            size_t lens_or = l0 | l1 | l2 | l3 | l4 | l5 | l6 | l7;
            size_t sum = (l0 + l1) + (l2 + l3) + (l4 + l5) + (l6 + l7);
            if (GS_LIKELY(lens_or <= 15u && pos + sum <= limit)) {
                uint8_t *p = out_ptr + pos;
                if (lens_or <= 8u) {
                    gs_wr64(p, gs_rd64(s0)); p += l0;
                    gs_wr64(p, gs_rd64(s1)); p += l1;
                    gs_wr64(p, gs_rd64(s2)); p += l2;
                    gs_wr64(p, gs_rd64(s3)); p += l3;
                    gs_wr64(p, gs_rd64(s4)); p += l4;
                    gs_wr64(p, gs_rd64(s5)); p += l5;
                    gs_wr64(p, gs_rd64(s6)); p += l6;
                    gs_wr64(p, gs_rd64(s7));
                } else {
                    gs_wr64(p, gs_rd64(s0)); gs_wr64(p + 8u, gs_rd64(s0 + 8u)); p += l0;
                    gs_wr64(p, gs_rd64(s1)); gs_wr64(p + 8u, gs_rd64(s1 + 8u)); p += l1;
                    gs_wr64(p, gs_rd64(s2)); gs_wr64(p + 8u, gs_rd64(s2 + 8u)); p += l2;
                    gs_wr64(p, gs_rd64(s3)); gs_wr64(p + 8u, gs_rd64(s3 + 8u)); p += l3;
                    gs_wr64(p, gs_rd64(s4)); gs_wr64(p + 8u, gs_rd64(s4 + 8u)); p += l4;
                    gs_wr64(p, gs_rd64(s5)); gs_wr64(p + 8u, gs_rd64(s5 + 8u)); p += l5;
                    gs_wr64(p, gs_rd64(s6)); gs_wr64(p + 8u, gs_rd64(s6 + 8u)); p += l6;
                    gs_wr64(p, gs_rd64(s7)); gs_wr64(p + 8u, gs_rd64(s7 + 8u));
                }
                pos += sum;
                i += 8u;
                continue;
            }
            break;
        }
        int r = decode_slots_tail(slots, raw_ids, rank_count, d, tid_ptr,
                                  &i, num_tokens, out_ptr, &pos, limit);
        if (r != GS_OK) return r;
        if (i >= num_tokens) break;
    }
    if (pos != limit)
        return gs_set_error(GS_ERR_INVALID, "decoded output length %zu != expected %zu", pos, limit);
    return GS_OK;
}

#if GS_ARCH_X86_64 && GS_LITTLE_ENDIAN
static GS_TARGET_AVX2 int decode_slots_avx2_loop(const uint8_t *GS_RESTRICT slots,
                                                 const uint8_t *GS_RESTRICT raw_ids,
                                                 size_t rank_count,
                                                 const gs_dict *GS_RESTRICT d,
                                                 const uint8_t *GS_RESTRICT tid_ptr,
                                                 size_t num_tokens,
                                                 uint8_t *GS_RESTRICT out_ptr, size_t limit) {
    const int ranked = (raw_ids != NULL);
    const size_t vocab = d->vocab_size;
    const size_t bound = ranked ? rank_count : vocab;
    const uint8_t *tp = tid_ptr;
    const uint8_t *tend = tid_ptr + num_tokens * 2u;
    uint8_t *op = out_ptr;
    const uint8_t *oend = out_ptr + limit;
    size_t i = 0;
    size_t pos = 0;

    for (;;) {
        while (tp + 16u <= tend) {
            size_t id0 = gs_rd16(tp + 0u);
            size_t id1 = gs_rd16(tp + 2u);
            size_t id2 = gs_rd16(tp + 4u);
            size_t id3 = gs_rd16(tp + 6u);
            size_t id4 = gs_rd16(tp + 8u);
            size_t id5 = gs_rd16(tp + 10u);
            size_t id6 = gs_rd16(tp + 12u);
            size_t id7 = gs_rd16(tp + 14u);

            size_t m01 = id0 > id1 ? id0 : id1;
            size_t m23 = id2 > id3 ? id2 : id3;
            size_t m45 = id4 > id5 ? id4 : id5;
            size_t m67 = id6 > id7 ? id6 : id7;
            size_t m03 = m01 > m23 ? m01 : m23;
            size_t m47 = m45 > m67 ? m45 : m67;
            if (GS_UNLIKELY((m03 > m47 ? m03 : m47) >= bound)) break;

            __m128i s0 = _mm_loadu_si128((const __m128i *)(slots + id0 * 16u));
            __m128i s1 = _mm_loadu_si128((const __m128i *)(slots + id1 * 16u));
            __m128i s2 = _mm_loadu_si128((const __m128i *)(slots + id2 * 16u));
            __m128i s3 = _mm_loadu_si128((const __m128i *)(slots + id3 * 16u));
            __m128i s4 = _mm_loadu_si128((const __m128i *)(slots + id4 * 16u));
            __m128i s5 = _mm_loadu_si128((const __m128i *)(slots + id5 * 16u));
            __m128i s6 = _mm_loadu_si128((const __m128i *)(slots + id6 * 16u));
            __m128i s7 = _mm_loadu_si128((const __m128i *)(slots + id7 * 16u));

            size_t l0 = (uint8_t)_mm_extract_epi8(s0, 15);
            size_t l1 = (uint8_t)_mm_extract_epi8(s1, 15);
            size_t l2 = (uint8_t)_mm_extract_epi8(s2, 15);
            size_t l3 = (uint8_t)_mm_extract_epi8(s3, 15);
            size_t l4 = (uint8_t)_mm_extract_epi8(s4, 15);
            size_t l5 = (uint8_t)_mm_extract_epi8(s5, 15);
            size_t l6 = (uint8_t)_mm_extract_epi8(s6, 15);
            size_t l7 = (uint8_t)_mm_extract_epi8(s7, 15);

            size_t lens_or = l0 | l1 | l2 | l3 | l4 | l5 | l6 | l7;
            size_t sum = (l0 + l1) + (l2 + l3) + (l4 + l5) + (l6 + l7);
            if (GS_LIKELY(lens_or <= 15u && op + sum <= oend)) {
                uint8_t *p = op;
                if (lens_or <= 8u) {
                    _mm_storel_epi64((__m128i *)p, s0); p += l0;
                    _mm_storel_epi64((__m128i *)p, s1); p += l1;
                    _mm_storel_epi64((__m128i *)p, s2); p += l2;
                    _mm_storel_epi64((__m128i *)p, s3); p += l3;
                    _mm_storel_epi64((__m128i *)p, s4); p += l4;
                    _mm_storel_epi64((__m128i *)p, s5); p += l5;
                    _mm_storel_epi64((__m128i *)p, s6); p += l6;
                    _mm_storel_epi64((__m128i *)p, s7);
                } else {
                    _mm_storeu_si128((__m128i *)p, s0); p += l0;
                    _mm_storeu_si128((__m128i *)p, s1); p += l1;
                    _mm_storeu_si128((__m128i *)p, s2); p += l2;
                    _mm_storeu_si128((__m128i *)p, s3); p += l3;
                    _mm_storeu_si128((__m128i *)p, s4); p += l4;
                    _mm_storeu_si128((__m128i *)p, s5); p += l5;
                    _mm_storeu_si128((__m128i *)p, s6); p += l6;
                    _mm_storeu_si128((__m128i *)p, s7);
                }
                op += sum;
                tp += 16u;
                continue;
            }
            break;
        }
        i = (size_t)(tp - tid_ptr) / 2u;
        pos = (size_t)(op - out_ptr);
        int r = decode_slots_tail(slots, raw_ids, rank_count, d, tid_ptr,
                                  &i, num_tokens, out_ptr, &pos, limit);
        if (r != GS_OK) return r;
        if (i >= num_tokens) break;
        tp = tid_ptr + i * 2u;
        op = out_ptr + pos;
    }
    if (pos != limit)
        return gs_set_error(GS_ERR_INVALID, "decoded output length %zu != expected %zu", pos, limit);
    return GS_OK;
}
#endif

static int decode_slots_loop(const uint8_t *GS_RESTRICT slots,
                             const uint8_t *GS_RESTRICT raw_ids, size_t rank_count,
                             const gs_dict *GS_RESTRICT d,
                             const uint8_t *GS_RESTRICT tid_ptr, size_t num_tokens,
                             uint8_t *GS_RESTRICT out_ptr, size_t limit) {
#if GS_ARCH_X86_64 && GS_LITTLE_ENDIAN
    if (gs_has_avx2())
        return decode_slots_avx2_loop(slots, raw_ids, rank_count, d, tid_ptr, num_tokens, out_ptr, limit);
#endif
    return decode_slots_scalar_loop(slots, raw_ids, rank_count, d, tid_ptr, num_tokens, out_ptr, limit);
}

static int decode_le_into_slice(const gs_dict *d, const uint8_t *tid_ptr, size_t num_tokens,
                                uint8_t *dst, size_t dst_cap, size_t expected_len) {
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
        return decode_slots_loop(d->slot_table, NULL, 0, d, tid_ptr, num_tokens, dst, expected_len);
    return decode_full_loop_checked(d, tid_ptr, num_tokens, dst, expected_len);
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
    if (expected_len > 0) {
        exact = (size_t)expected_len;
    } else if (gs_is_passthrough(d)) {
        exact = n_tokens;
    } else {
        int r = compute_decoded_len_u16(d, tokens, n_tokens, &exact);
        if (r != GS_OK) return r;
    }
    if (exact > GS_MAX_DECODE_BYTES)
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

    prefetch_dict_tables(d);
#if GS_LITTLE_ENDIAN
    return decode_le_into_slice(d, (const uint8_t *)tokens, n_tokens, dst, dst_cap, exact);
#else
    if (dst_cap < exact + GS_DECODE_HEADROOM)
        return gs_set_error(GS_ERR_INVALID, "decode destination slice lacks tail headroom");
    uint8_t *tmp = (uint8_t *)malloc(n_tokens * 2u);
    if (!tmp) return GS_ERR_NOMEM;
    for (size_t i = 0; i < n_tokens; i++) gs_wr16(tmp + i * 2u, tokens[i]);
    int r = decode_full_loop_checked(d, tmp, n_tokens, dst, exact);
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
        prefetch_dict_tables(d);
        return decode_le_into_slice(d, body, blen / 2u, dst, dst_cap, expected_len);
    }
    if (mode == 0x10) {
        if (blen & 1u) return gs_set_error(GS_ERR_INVALID, "ranked mode packed data has odd length");
        size_t n_tokens = blen / 2u;
        if (n_tokens <= GS_RANK_SLOT_MIN_TOKENS) {
            const uint16_t *inv = gs_rank_inv_for(d->name ? d->name : "");
            uint8_t raw[GS_RANK_SLOT_MIN_TOKENS * 2u];
            for (size_t i = 0; i < n_tokens; i++) gs_wr16(raw + i * 2u, inv[gs_rd16(body + i * 2u)]);
            prefetch_dict_tables(d);
            return decode_le_into_slice(d, raw, n_tokens, dst, dst_cap, expected_len);
        }
        if (d->slot_table) {
            if (dst_cap < expected_len + GS_DECODE_HEADROOM)
                return gs_set_error(GS_ERR_INVALID, "decode destination slice lacks tail headroom");
            const gs_rank_slots *rs = get_rank_slots(d);
            if (rs) {
                prefetch_dict_tables(d);
                return decode_slots_loop(rs->blob, rs->blob + rs->slot_bytes, rs->rank_count,
                                         d, body, n_tokens, dst, expected_len);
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
        prefetch_dict_tables(d);
        int r = decode_le_into_slice(d, body, nt, buf, exact + GS_DECODE_HEADROOM, exact);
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
                prefetch_dict_tables(d);
                int r = decode_slots_loop(rs->blob, rs->blob + rs->slot_bytes, rs->rank_count,
                                          d, body, nt, buf, exact);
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
