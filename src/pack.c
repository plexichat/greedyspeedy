#include "gs_internal.h"
#include "rank_internal.h"

#if GS_ARCH_X86_64
#  include <immintrin.h>
#endif

extern const uint8_t gs_rank_code_head[65536];
extern const uint8_t gs_rank_code32_head[65536];
extern const uint8_t gs_rank_shared_tail[65536];

static uint16_t g_rank16_fwd[65536], g_rank16_inv[65536];
static uint16_t g_rank32_fwd[65536], g_rank32_inv[65536];
static int g_rank_ready = 0;
static volatile char g_rank_init_lock;

static void init_rank_tables(void) {
    if (GS_ATOMIC_LOAD_ACQ(&g_rank_ready)) return;
    gs_spin_lock(&g_rank_init_lock);
    if (!GS_ATOMIC_LOAD_ACQ(&g_rank_ready)) {
        for (int i = 0; i < 32768; i++) {
            g_rank16_fwd[i] = gs_rd16(gs_rank_code_head + (size_t)i * 2u);
            g_rank32_fwd[i] = gs_rd16(gs_rank_code32_head + (size_t)i * 2u);
        }
        for (int i = 0; i < 32768; i++) {
            uint16_t r = gs_rd16(gs_rank_shared_tail + (size_t)i * 2u);
            g_rank16_fwd[32768 + i] = r;
            g_rank32_fwd[32768 + i] = r;
        }
        for (uint32_t raw = 0; raw < 65536u; raw++) {
            g_rank16_inv[g_rank16_fwd[raw]] = (uint16_t)raw;
            g_rank32_inv[g_rank32_fwd[raw]] = (uint16_t)raw;
        }
        GS_ATOMIC_STORE_REL(&g_rank_ready, 1);
    }
    gs_spin_unlock(&g_rank_init_lock);
}

int gs_has_rank_table(const char *dict_name) {
    return dict_name && (strcmp(dict_name, "bpe-code-16k") == 0 ||
                         strcmp(dict_name, "bpe-code-32k") == 0);
}

const uint16_t *gs_rank_fwd_for(const char *dict_name) {
    init_rank_tables();
    if (dict_name && strcmp(dict_name, "bpe-code-32k") == 0) return g_rank32_fwd;
    return g_rank16_fwd;
}

const uint16_t *gs_rank_inv_for(const char *dict_name) {
    init_rank_tables();
    if (dict_name && strcmp(dict_name, "bpe-code-32k") == 0) return g_rank32_inv;
    return g_rank16_inv;
}

/* ---------------- SIMD helpers (runtime-dispatched AVX2 / BMI2) ---------------- */

#if GS_ARCH_X86_64
static GS_TARGET_AVX2 uint16_t max_u16_avx2(const uint8_t *src, size_t n) {
    __m256i maxv = _mm256_setzero_si256();
    size_t i = 0;
    while (i + 16u <= n) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i * 2u));
        maxv = _mm256_max_epu16(maxv, v);
        i += 16u;
    }
    __m128i lo = _mm256_castsi256_si128(maxv);
    __m128i hi = _mm256_extracti128_si256(maxv, 1);
    __m128i m128 = _mm_max_epu16(lo, hi);
    uint16_t lanes[8];
    _mm_storeu_si128((__m128i *)lanes, m128);
    uint16_t best = 0;
    for (int k = 0; k < 8; k++) if (lanes[k] > best) best = lanes[k];
    for (; i < n; i++) {
        uint16_t v = gs_rd16(src + i * 2u);
        if (v > best) best = v;
    }
    return best;
}

static GS_TARGET_AVX2 int all_bytes_avx2(const uint16_t *src, size_t n) {
    const __m256i limit = _mm256_set1_epi16(255);
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();
    size_t i = 0;
    while (i + 64u <= n) {
        acc0 = _mm256_max_epu16(acc0, _mm256_loadu_si256((const __m256i *)(src + i)));
        acc1 = _mm256_max_epu16(acc1, _mm256_loadu_si256((const __m256i *)(src + i + 16)));
        acc2 = _mm256_max_epu16(acc2, _mm256_loadu_si256((const __m256i *)(src + i + 32)));
        acc3 = _mm256_max_epu16(acc3, _mm256_loadu_si256((const __m256i *)(src + i + 48)));
        i += 64u;
        __m256i acc = _mm256_max_epu16(_mm256_max_epu16(acc0, acc1), _mm256_max_epu16(acc2, acc3));
        __m256i clipped = _mm256_min_epu16(acc, limit);
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi16(acc, clipped)) != -1) return 0;
    }
    while (i + 16u <= n) {
        acc0 = _mm256_max_epu16(acc0, _mm256_loadu_si256((const __m256i *)(src + i)));
        i += 16u;
    }
    __m256i acc = _mm256_max_epu16(_mm256_max_epu16(acc0, acc1), _mm256_max_epu16(acc2, acc3));
    __m256i clipped = _mm256_min_epu16(acc, limit);
    if (_mm256_movemask_epi8(_mm256_cmpeq_epi16(acc, clipped)) != -1) return 0;
    for (; i < n; i++) if (src[i] >= 256u) return 0;
    return 1;
}

static GS_TARGET_BMI2 void pack_bits_bmi2(const uint16_t *tokens, size_t n,
                                          uint8_t *dst, size_t width) {
    uint64_t acc = 0;
    size_t bits = 0;
    for (size_t i = 0; i < n; i++) {
        acc |= (uint64_t)tokens[i] << bits;
        bits += width;
        while (bits >= 8u) {
            *dst++ = (uint8_t)acc;
            acc >>= 8;
            bits -= 8u;
        }
    }
    if (bits > 0) *dst = (uint8_t)acc;
}

typedef struct {
    uint8_t shuf[17][32];
    uint32_t shift[17][8];
    uint32_t wmask[17];
    int ready;
} bitunpack_tables;

static bitunpack_tables g_bu_tabs;
static volatile char g_bu_init_lock;

static void init_bitunpack_tables(void) {
    if (GS_ATOMIC_LOAD_ACQ(&g_bu_tabs.ready)) return;
    gs_spin_lock(&g_bu_init_lock);
    if (!GS_ATOMIC_LOAD_ACQ(&g_bu_tabs.ready)) {
        for (size_t w = 1; w <= 16; w++) {
            g_bu_tabs.wmask[w] = (w == 16) ? 0xffffu : ((1u << w) - 1u);
            for (size_t t = 0; t < 8; t++) {
                size_t start_bit = t * w;
                size_t start_byte = start_bit / 8u;
                size_t shamt = start_bit % 8u;
                size_t nbytes = (shamt + w + 7u) / 8u;
                g_bu_tabs.shift[w][t] = (uint32_t)shamt;
                for (size_t j = 0; j < 4; j++) {
                    g_bu_tabs.shuf[w][t * 4u + j] = (j < nbytes) ? (uint8_t)(start_byte + j) : 0x80u;
                }
            }
        }
        GS_ATOMIC_STORE_REL(&g_bu_tabs.ready, 1);
    }
    gs_spin_unlock(&g_bu_init_lock);
}

static GS_TARGET_AVX2 size_t bitunpack16_avx2(const uint8_t *src, uint16_t *out,
                                              size_t tokens, size_t bytes_left, size_t width) {
    init_bitunpack_tables();
    __m256i shuf = _mm256_loadu_si256((const __m256i *)g_bu_tabs.shuf[width]);
    __m256i shift = _mm256_loadu_si256((const __m256i *)g_bu_tabs.shift[width]);
    __m256i wmask = _mm256_set1_epi32((int)g_bu_tabs.wmask[width]);

    size_t by_count = tokens / 16u;
    size_t by_bytes = (bytes_left >= width + 16u) ? ((bytes_left - width - 16u) / (2u * width) + 1u) : 0u;
    size_t groups = by_count < by_bytes ? by_count : by_bytes;
    for (size_t i = 0; i < groups; i++) {
        __m256i lo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)src));
        __m256i hi = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(src + width)));
        __m256i a = _mm256_and_si256(_mm256_srlv_epi32(_mm256_shuffle_epi8(lo, shuf), shift), wmask);
        __m256i b = _mm256_and_si256(_mm256_srlv_epi32(_mm256_shuffle_epi8(hi, shuf), shift), wmask);
        __m256i p = _mm256_permute4x64_epi64(_mm256_packus_epi32(a, b), 0xD8);
        _mm256_storeu_si256((__m256i *)out, p);
        src += 2u * width;
        out += 16u;
    }
    return groups * 16u;
}
#endif

uint16_t gs_max_u16_simd(const uint8_t *src, size_t n) {
#if GS_ARCH_X86_64
    if (n >= 16u && gs_has_avx2()) return max_u16_avx2(src, n);
#endif
    uint16_t best = 0;
    for (size_t i = 0; i < n; i++) {
        uint16_t v = gs_rd16(src + i * 2u);
        if (v > best) best = v;
    }
    return best;
}

size_t gs_bitunpack16_simd(const uint8_t *src, uint16_t *out,
                           size_t tokens, size_t bytes_left, size_t width) {
#if GS_ARCH_X86_64 && GS_LITTLE_ENDIAN
    if (tokens >= 16u && gs_has_avx2()) {
        return bitunpack16_avx2(src, out, tokens, bytes_left, width);
    }
#else
    (void)src; (void)out; (void)tokens; (void)bytes_left; (void)width;
#endif
    return 0;
}

static int all_tokens_byte(const uint16_t *tokens, size_t n) {
#if GS_ARCH_X86_64
    if (n >= 16u && gs_has_avx2()) return all_bytes_avx2(tokens, n);
#endif
    for (size_t i = 0; i < n; i++) if (tokens[i] > 255u) return 0;
    return 1;
}

static void pack_bits_scalar(const uint16_t *tokens, size_t n, uint8_t *dst, size_t width) {
    uint64_t acc = 0;
    size_t bits = 0;
    for (size_t i = 0; i < n; i++) {
        acc |= (uint64_t)tokens[i] << bits;
        bits += width;
        while (bits >= 8u) {
            *dst++ = (uint8_t)acc;
            acc >>= 8;
            bits -= 8u;
        }
    }
    if (bits > 0) *dst = (uint8_t)acc;
}

/* ---------------- 8-token coalesced ranked encoding ---------------- */

static void pack_ranked_into(const uint16_t *fwd, const uint16_t *tokens, size_t n, uint8_t *out) {
    out[0] = 0x10;
    uint8_t *dst = out + 1;
    size_t i = 0;
#if GS_LITTLE_ENDIAN
    while (i + 8u <= n) {
        uint64_t w0 = gs_rd64((const uint8_t *)(tokens + i));
        uint64_t w1 = gs_rd64((const uint8_t *)(tokens + i + 4u));
        uint64_t o0 = (uint64_t)fwd[w0 & 0xffffu]
                    | ((uint64_t)fwd[(w0 >> 16) & 0xffffu] << 16)
                    | ((uint64_t)fwd[(w0 >> 32) & 0xffffu] << 32)
                    | ((uint64_t)fwd[(w0 >> 48) & 0xffffu] << 48);
        uint64_t o1 = (uint64_t)fwd[w1 & 0xffffu]
                    | ((uint64_t)fwd[(w1 >> 16) & 0xffffu] << 16)
                    | ((uint64_t)fwd[(w1 >> 32) & 0xffffu] << 32)
                    | ((uint64_t)fwd[(w1 >> 48) & 0xffffu] << 48);
        gs_wr64(dst + i * 2u, o0);
        gs_wr64(dst + (i + 4u) * 2u, o1);
        i += 8u;
    }
#endif
    for (; i < n; i++) gs_wr16(dst + i * 2u, fwd[tokens[i]]);
}

static void rank_slots_in_place(uint8_t *body, size_t n, const uint16_t *fwd) {
    size_t i = 0;
#if GS_LITTLE_ENDIAN
    while (i + 8u <= n) {
        uint64_t w0 = gs_rd64(body + i * 2u);
        uint64_t w1 = gs_rd64(body + (i + 4u) * 2u);
        uint64_t o0 = (uint64_t)fwd[w0 & 0xffffu]
                    | ((uint64_t)fwd[(w0 >> 16) & 0xffffu] << 16)
                    | ((uint64_t)fwd[(w0 >> 32) & 0xffffu] << 32)
                    | ((uint64_t)fwd[(w0 >> 48) & 0xffffu] << 48);
        uint64_t o1 = (uint64_t)fwd[w1 & 0xffffu]
                    | ((uint64_t)fwd[(w1 >> 16) & 0xffffu] << 16)
                    | ((uint64_t)fwd[(w1 >> 32) & 0xffffu] << 32)
                    | ((uint64_t)fwd[(w1 >> 48) & 0xffffu] << 48);
        gs_wr64(body + i * 2u, o0);
        gs_wr64(body + (i + 4u) * 2u, o1);
        i += 8u;
    }
#endif
    for (; i < n; i++) {
        uint16_t raw = gs_rd16(body + i * 2u);
        gs_wr16(body + i * 2u, fwd[raw]);
    }
}

static int raw_stream_may_take_other_mode(const uint8_t *body, size_t n) {
    if (n == 0) return 1;
    size_t head = n < 8u ? n : 8u;
    int all_byte = 1;
    for (size_t i = 0; i < head; i++) {
        if (gs_rd16(body + i * 2u) >= 256u) { all_byte = 0; break; }
    }
    if (all_byte) {
        for (size_t i = head; i < n; i++) {
            if (gs_rd16(body + i * 2u) >= 256u) { all_byte = 0; break; }
        }
        if (all_byte) return 1;
    }
    if (n <= 16u) return 1;
    int32_t prev = (int32_t)gs_rd16(body);
    for (size_t i = 1; i < 16u; i++) {
        int32_t cur = (int32_t)gs_rd16(body + i * 2u);
        int32_t delta = cur - prev;
        uint32_t uv = ((uint32_t)delta << 1) ^ (uint32_t)(delta >> 31);
        if (uv >= 0x80u) return 0;
        prev = cur;
    }
    return 1;
}

/* ---------------- delta / bitpack / full helpers ---------------- */

static int put_signed_varint(gs_buf *b, int32_t v) {
    uint32_t uv = ((uint32_t)v << 1) ^ (uint32_t)(v >> 31);
    if (uv < 0x80u) return gs_buf_put_u8(b, (uint8_t)uv);
    uint8_t tmp[5];
    size_t n = 0;
    while (uv >= 0x80u) {
        tmp[n++] = (uint8_t)(uv | 0x80u);
        uv >>= 7;
    }
    tmp[n++] = (uint8_t)uv;
    return gs_buf_put(b, tmp, n);
}

static int try_delta(const uint16_t *tok, size_t n, uint8_t **out, size_t *out_len) {
    if (n < 2u) return 0;
    int all_small = 1;
    size_t pre = n < 16u ? n : 16u;
    for (size_t i = 1; i < pre; i++) {
        int32_t delta = (int32_t)tok[i] - (int32_t)tok[i - 1];
        uint32_t uv = ((uint32_t)delta << 1) ^ (uint32_t)(delta >> 31);
        if (uv >= 0x80u) { all_small = 0; break; }
    }
    if (!all_small && n > 16u) return 0;
    gs_buf b = {0};
    size_t threshold = n * 2u + 1u;
    if (gs_buf_reserve(&b, threshold) || gs_buf_put_u8(&b, 0x02) || gs_buf_put_u16(&b, tok[0])) {
        gs_buf_free(&b);
        return 0;
    }
    for (size_t i = 1; i < n; i++) {
        int32_t delta = (int32_t)tok[i] - (int32_t)tok[i - 1];
        if (put_signed_varint(&b, delta) || b.len >= threshold) {
            gs_buf_free(&b);
            return 0;
        }
    }
    *out = b.data;
    *out_len = b.len;
    return 1;
}

static int try_bitpack(const uint16_t *tok, size_t n, uint8_t **out, size_t *out_len) {
    if (n == 0 || n > UINT32_MAX) return 0;
    uint16_t max_id = gs_max_u16_simd((const uint8_t *)tok, n);
    size_t width = max_id ? (size_t)(32u - gs_clz32((uint32_t)max_id)) : 1u;
    if (width >= 16u) return 0;
    size_t need = (n * width + 7u) / 8u;
    if (6u + need > n * 2u) return 0;
    uint8_t *buf = (uint8_t *)malloc(6u + need);
    if (!buf) return 0;
    buf[0] = 0x03;
    buf[1] = (uint8_t)width;
    gs_wr32(buf + 2, (uint32_t)n);
#if GS_ARCH_X86_64
    if (gs_has_bmi2()) pack_bits_bmi2(tok, n, buf + 6, width);
    else pack_bits_scalar(tok, n, buf + 6, width);
#else
    pack_bits_scalar(tok, n, buf + 6, width);
#endif
    *out = buf;
    *out_len = 6u + need;
    return 1;
}

int gs_pack_u16(const gs_dict *d, const uint16_t *tokens, size_t n_tokens,
                uint8_t mode_byte, uint8_t **out, size_t *out_len) {
    if (!out || !out_len) return GS_ERR_INVALID;
    *out = NULL;
    *out_len = 0;
    if (n_tokens == 0) return GS_OK;
    if (!tokens) return GS_ERR_INVALID;
    if (mode_byte != 0x00 && mode_byte != 0x01 && mode_byte != 0x02 &&
        mode_byte != 0x03 && mode_byte != 0x10 && mode_byte != 0xff) {
        return gs_set_error(GS_ERR_INVALID, "unsupported pack mode byte 0x%02x", mode_byte);
    }

    int need_byte_check = (mode_byte != 0x10 && mode_byte != 0x03);
    if (!need_byte_check) {
        size_t head = n_tokens < 8u ? n_tokens : 8u;
        need_byte_check = 1;
        for (size_t i = 0; i < head; i++) if (tokens[i] > 255u) { need_byte_check = 0; break; }
    }
    int all_byte = need_byte_check ? all_tokens_byte(tokens, n_tokens) : 0;
    if (mode_byte == 0x01 && !all_byte)
        return gs_set_error(GS_ERR_INVALID, "byte mode token exceeds 255");

    uint8_t effective;
    if (mode_byte == 0x01 || all_byte) {
        effective = 0x01;
    } else if (mode_byte == 0x02 || mode_byte == 0xff) {
        uint8_t *tmp = NULL;
        size_t tlen = 0;
        if (try_delta(tokens, n_tokens, &tmp, &tlen)) { *out = tmp; *out_len = tlen; return GS_OK; }
        effective = 0x00;
    } else if (mode_byte == 0x03) {
        uint8_t *tmp = NULL;
        size_t tlen = 0;
        if (try_bitpack(tokens, n_tokens, &tmp, &tlen)) { *out = tmp; *out_len = tlen; return GS_OK; }
        effective = 0x00;
    } else if (mode_byte == 0x10) {
        if (d && gs_has_rank_table(d->name)) {
            uint8_t *tmp = NULL;
            size_t tlen = 0;
            if (try_delta(tokens, n_tokens, &tmp, &tlen)) { *out = tmp; *out_len = tlen; return GS_OK; }
            effective = 0x10;
        } else {
            effective = 0x00;
        }
    } else {
        effective = 0x00;
    }

    if (effective == 0x01) {
        uint8_t *buf = (uint8_t *)malloc(1u + n_tokens);
        if (!buf) return GS_ERR_NOMEM;
        buf[0] = 0x01;
        for (size_t i = 0; i < n_tokens; i++) buf[1u + i] = (uint8_t)tokens[i];
        *out = buf;
        *out_len = 1u + n_tokens;
        return GS_OK;
    }
    if (effective == 0x00) {
        if (n_tokens > (SIZE_MAX - 1u) / 2u) return GS_ERR_NOMEM;
        uint8_t *buf = (uint8_t *)malloc(1u + n_tokens * 2u);
        if (!buf) return GS_ERR_NOMEM;
        buf[0] = 0x00;
#if GS_LITTLE_ENDIAN
        memcpy(buf + 1, tokens, n_tokens * 2u);
#else
        for (size_t i = 0; i < n_tokens; i++) gs_wr16(buf + 1u + i * 2u, tokens[i]);
#endif
        *out = buf;
        *out_len = 1u + n_tokens * 2u;
        return GS_OK;
    }
    if (n_tokens > (SIZE_MAX - 1u) / 2u) return GS_ERR_NOMEM;
    uint8_t *buf = (uint8_t *)malloc(1u + n_tokens * 2u);
    if (!buf) return GS_ERR_NOMEM;
    pack_ranked_into(gs_rank_fwd_for(d->name), tokens, n_tokens, buf);
    *out = buf;
    *out_len = 1u + n_tokens * 2u;
    return GS_OK;
}

/* Fused encode + pack directly into one buffer (mirrors pack_ranked_direct_from_input
   and pack_auto_direct_from_input). */
int gs_encode_pack_u16(const gs_dict *d, const uint8_t *in, size_t len,
                       const gs_tokenize_options *opts, uint8_t mode_byte,
                       uint8_t **out, size_t *out_len) {
    if (!d || !out || !out_len) return GS_ERR_INVALID;
    *out = NULL;
    *out_len = 0;
    if (len == 0) return GS_OK;
    if (len > GS_MAX_ENCODE_BYTES)
        return gs_set_error(GS_ERR_INVALID, "input length exceeds MAX_ENCODE_BYTES");

    gs_tokenize_options o = opts ? *opts : (gs_tokenize_options){ GS_STRATEGY_GREEDY, 0, 1 };
    int can_fuse = (!gs_is_passthrough(d) && d->ac != NULL &&
                    o.strategy == GS_STRATEGY_GREEDY && o.lookahead == 0 &&
                    (mode_byte == 0x00 || mode_byte == 0xff || mode_byte == 0x10));
    if (can_fuse) {
        uint8_t *buf = (uint8_t *)malloc(1u + len * 2u);
        if (!buf) return GS_ERR_NOMEM;
        size_t n = gs_ac_tokenise_into_packed(d->ac, in, len, buf + 1);
        if (n > 0 && !raw_stream_may_take_other_mode(buf + 1, n)) {
            if (mode_byte == 0x10 && gs_has_rank_table(d->name)) {
                rank_slots_in_place(buf + 1, n, gs_rank_fwd_for(d->name));
                buf[0] = 0x10;
            } else {
                buf[0] = 0x00;
            }
            *out = buf;
            *out_len = 1u + n * 2u;
            return GS_OK;
        }
        /* Rare byte/delta/short stream: fall back cleanly through gs_pack_u16. */
        uint16_t *toks = (uint16_t *)malloc((n ? n : 1u) * sizeof(uint16_t));
        if (!toks) { free(buf); return GS_ERR_NOMEM; }
        for (size_t i = 0; i < n; i++) toks[i] = gs_rd16(buf + 1u + i * 2u);
        free(buf);
        int r = gs_pack_u16(d, toks, n, mode_byte, out, out_len);
        free(toks);
        return r;
    }

    uint16_t *toks = NULL;
    size_t nt = 0;
    int r = gs_encode_u16_alloc(d, in, len, opts, &toks, &nt);
    if (r != GS_OK) return r;
    r = gs_pack_u16(d, toks, nt, mode_byte, out, out_len);
    free(toks);
    return r;
}

/* ---------------- unpack ---------------- */

static int unpack_full(const uint8_t *body, size_t blen, uint16_t **out, size_t *out_len) {
    if (blen & 1u) return gs_set_error(GS_ERR_INVALID, "full mode packed data has odd length");
    size_t n = blen / 2u;
    uint16_t *t = (uint16_t *)malloc(sizeof(uint16_t) * (n ? n : 1u));
    if (!t) return GS_ERR_NOMEM;
#if GS_LITTLE_ENDIAN
    if (n) memcpy(t, body, n * 2u);
#else
    for (size_t i = 0; i < n; i++) t[i] = gs_rd16(body + i * 2u);
#endif
    *out = t;
    *out_len = n;
    return GS_OK;
}

static int unpack_delta(const uint8_t *body, size_t blen, uint16_t **out, size_t *out_len) {
    if (blen < 2u) return gs_set_error(GS_ERR_INVALID, "delta body too short");
    size_t cap = blen / 2u + 2u;
    uint16_t *t = (uint16_t *)malloc(sizeof(uint16_t) * cap);
    if (!t) return GS_ERR_NOMEM;
    size_t n = 0;
    uint16_t first = gs_rd16(body);
    t[n++] = first;
    int32_t prev = first;
    size_t pos = 2u;
    while (pos < blen) {
        uint32_t uv = 0;
        unsigned shift = 0;
        int done = 0;
        for (int i = 0; i < 5 && pos < blen; i++) {
            uint8_t byte = body[pos++];
            if (i == 4 && (byte & 0x7fu) > 0x0fu) {
                free(t);
                return gs_set_error(GS_ERR_INVALID, "delta varint overflow");
            }
            uv |= (uint32_t)(byte & 0x7fu) << shift;
            if (!(byte & 0x80u)) { done = 1; break; }
            shift += 7u;
        }
        if (!done) { free(t); return gs_set_error(GS_ERR_INVALID, "delta truncated varint"); }
        int32_t delta = (int32_t)(uv >> 1) ^ -(int32_t)(uv & 1u);
        prev = (int32_t)((uint32_t)prev + (uint32_t)delta);
        if (n == cap) {
            cap *= 2u;
            uint16_t *q = (uint16_t *)realloc(t, sizeof(uint16_t) * cap);
            if (!q) { free(t); return GS_ERR_NOMEM; }
            t = q;
        }
        t[n++] = (uint16_t)prev;
    }
    *out = t;
    *out_len = n;
    return GS_OK;
}

static int unpack_bitpack(const uint8_t *body, size_t blen, uint16_t **out, size_t *out_len) {
    if (blen < 5u) return gs_set_error(GS_ERR_INVALID, "bitpack body too short");
    size_t width = body[0];
    if (width == 0 || width > 16u) return gs_set_error(GS_ERR_INVALID, "invalid bitpack width");
    uint32_t count = gs_rd32(body + 1);
    size_t need = ((size_t)count * width + 7u) / 8u;
    if (blen - 5u != need) return gs_set_error(GS_ERR_INVALID, "bitpack length mismatch");
    uint16_t *t = (uint16_t *)malloc(sizeof(uint16_t) * (count ? count : 1u));
    if (!t) return GS_ERR_NOMEM;

    size_t done = gs_bitunpack16_simd(body + 5, t, count, need, width);
    size_t pos = 5u + (done * width) / 8u;
    uint64_t mask = (width == 16u) ? UINT64_MAX : ((1ull << width) - 1ull);
    uint64_t acc = 0;
    size_t bits = 0;
    for (size_t i = done; i < count; i++) {
        while (bits < width) {
            if (pos >= blen) { free(t); return gs_set_error(GS_ERR_INVALID, "bitpack truncated"); }
            acc |= (uint64_t)body[pos++] << bits;
            bits += 8u;
        }
        t[i] = (uint16_t)(acc & mask);
        acc >>= width;
        bits -= width;
    }
    *out = t;
    *out_len = count;
    return GS_OK;
}

static int unpack_ranked(const gs_dict *d, const uint8_t *body, size_t blen,
                         uint16_t **out, size_t *out_len) {
    if (blen & 1u) return gs_set_error(GS_ERR_INVALID, "ranked mode packed data has odd length");
    const uint16_t *inv = gs_rank_inv_for(d ? d->name : "");
    size_t n = blen / 2u;
    uint16_t *t = (uint16_t *)malloc(sizeof(uint16_t) * (n ? n : 1u));
    if (!t) return GS_ERR_NOMEM;
    for (size_t i = 0; i < n; i++) t[i] = inv[gs_rd16(body + i * 2u)];
    *out = t;
    *out_len = n;
    return GS_OK;
}

int gs_unpack_u16(const gs_dict *d, const uint8_t *packed, size_t packed_len,
                  uint16_t **out, size_t *out_len) {
    if (!out || !out_len) return GS_ERR_INVALID;
    *out = NULL;
    *out_len = 0;
    if (packed_len == 0) return GS_OK;
    if (!packed || packed_len < 2u) return gs_set_error(GS_ERR_INVALID, "packed data too short");
    uint8_t mode = packed[0];
    const uint8_t *body = packed + 1;
    size_t blen = packed_len - 1u;
    switch (mode) {
        case 0x01: {
            uint16_t *t = (uint16_t *)malloc(sizeof(uint16_t) * (blen ? blen : 1u));
            if (!t) return GS_ERR_NOMEM;
            for (size_t i = 0; i < blen; i++) t[i] = body[i];
            *out = t;
            *out_len = blen;
            return GS_OK;
        }
        case 0x00: return unpack_full(body, blen, out, out_len);
        case 0x02: return unpack_delta(body, blen, out, out_len);
        case 0x03: return unpack_bitpack(body, blen, out, out_len);
        case 0x10: return unpack_ranked(d, body, blen, out, out_len);
        default: return gs_set_error(GS_ERR_INVALID, "unknown packed mode byte: %02x", mode);
    }
}
