#include "gs_internal.h"
#include <ctype.h>

static const uint8_t GS_DICT_MAGIC[4] = { 'G', 'S', 'D', 'C' };

static GS_THREAD_LOCAL char g_last_error[512];

const char *gs_last_error(void) { return g_last_error[0] ? g_last_error : ""; }

int gs_set_error(int code, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_last_error, sizeof(g_last_error), fmt, ap);
    va_end(ap);
    return code;
}

static uint8_t *xmemdup(const uint8_t *p, size_t n) {
    uint8_t *q = (uint8_t *)malloc(n ? n : 1);
    if (!q) return NULL;
    if (n) memcpy(q, p, n);
    return q;
}

static int hexval(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void hex_encode(const uint8_t *p, size_t n, char *out) {
    static const char h[] = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        out[i * 2] = h[p[i] >> 4];
        out[i * 2 + 1] = h[p[i] & 15];
    }
    out[n * 2] = 0;
}

static const uint8_t *json_find_value(const uint8_t *json, size_t len,
                                      const char *key, size_t *vlen) {
    size_t klen = strlen(key);
    for (size_t i = 0; i + klen + 2 <= len; i++) {
        if (json[i] != '"') continue;
        size_t j = 1;
        while (j <= klen && i + j < len && json[i + j] == (uint8_t)key[j - 1]) j++;
        if (j != klen + 1 || i + j >= len || json[i + j] != '"') continue;
        size_t p = i + j + 1;
        while (p < len && (json[p] == ' ' || json[p] == '\t' || json[p] == '\r' || json[p] == '\n')) p++;
        if (p >= len || json[p] != ':') continue;
        p++;
        while (p < len && (json[p] == ' ' || json[p] == '\t' || json[p] == '\r' || json[p] == '\n')) p++;
        if (p >= len) return NULL;
        size_t start = p;
        if (json[p] == '"') {
            p++;
            while (p < len) {
                if (json[p] == '\\') { p += 2; continue; }
                if (json[p] == '"') { p++; break; }
                p++;
            }
        } else if (json[p] == '{' || json[p] == '[') {
            int depth = 0;
            while (p < len) {
                if (json[p] == '"') {
                    p++;
                    while (p < len) {
                        if (json[p] == '\\') { p += 2; continue; }
                        if (json[p] == '"') { p++; break; }
                        p++;
                    }
                    continue;
                }
                if (json[p] == '{' || json[p] == '[') depth++;
                else if (json[p] == '}' || json[p] == ']') {
                    depth--;
                    if (depth == 0) { p++; break; }
                }
                p++;
            }
        } else {
            while (p < len && json[p] != ',' && json[p] != '}' && json[p] != ']' &&
                   json[p] != ' ' && json[p] != '\t' && json[p] != '\r' && json[p] != '\n') p++;
        }
        *vlen = p - start;
        return json + start;
    }
    return NULL;
}

int gs_dict_manifest_field_str(const uint8_t *json, size_t len,
                               const char *key, char *out, size_t out_cap) {
    size_t vl = 0;
    const uint8_t *v = json_find_value(json, len, key, &vl);
    if (!v || vl < 2 || v[0] != '"' || v[vl - 1] != '"') return GS_ERR_INVALID;
    size_t o = 0;
    for (size_t i = 1; i + 1 < vl; i++) {
        uint8_t c = v[i];
        if (c == '\\' && i + 2 < vl) {
            i++;
            c = v[i];
            switch (c) {
                case 'n': c = '\n'; break;
                case 'r': c = '\r'; break;
                case 't': c = '\t'; break;
                case 'b': c = '\b'; break;
                case 'f': c = '\f'; break;
                case 'u': {
                    if (i + 4 >= vl) return GS_ERR_INVALID;
                    unsigned cp = 0;
                    for (int k = 0; k < 4; k++) {
                        int h = hexval(v[i + 1 + k]);
                        if (h < 0) return GS_ERR_INVALID;
                        cp = (cp << 4) | (unsigned)h;
                    }
                    i += 4;
                    c = cp < 128 ? (uint8_t)cp : '?';
                    break;
                }
                default: break;
            }
        }
        if (o + 1 < out_cap) out[o++] = (char)c;
    }
    if (out_cap) out[o] = 0;
    return GS_OK;
}

int gs_dict_manifest_field_u64(const uint8_t *json, size_t len,
                               const char *key, uint64_t *out) {
    size_t vl = 0;
    const uint8_t *v = json_find_value(json, len, key, &vl);
    if (!v || vl == 0 || v[0] == '"' || v[0] == '-') return GS_ERR_INVALID;
    uint64_t x = 0;
    size_t i = 0;
    while (i < vl && v[i] >= '0' && v[i] <= '9') {
        x = x * 10u + (uint64_t)(v[i] - '0');
        i++;
    }
    if (i == 0) return GS_ERR_INVALID;
    *out = x;
    return GS_OK;
}

static void free_vocab_fields(gs_dict *d) {
    free(d->data); d->data = NULL; d->data_len = d->data_cap = 0;
    free(d->descs); d->descs = NULL;
    free(d->token_arena); d->token_arena = NULL;
    free(d->token_off); d->token_off = NULL;
    free(d->token_len); d->token_len = NULL;
    d->arena_len = 0;
    free(d->token_lens); d->token_lens = NULL;
    free(d->slot_table); d->slot_table = NULL;
    free(d->inline4); d->inline4 = NULL;
    gs_rank_slots_free(d->rank_slots);
    d->rank_slots = NULL;
}

static int build_descriptors_from_arena(gs_dict *d, uint8_t *arena, size_t arena_len,
                                        uint32_t *offs, uint32_t *lens) {
    uint32_t n = d->vocab_size;
    free_vocab_fields(d);
    d->token_arena = arena;
    d->arena_len = arena_len;
    d->token_off = offs;
    d->token_len = lens;

    d->descs = (gs_token_desc *)calloc(n ? n : 1, sizeof(gs_token_desc));
    d->token_lens = (uint8_t *)calloc(n ? n : 1, 1);
    /* Padded to every u16 id so the decode fast loop needs no bounds check;
     * unused entries carry length 255 and fall into the checked tail path. */
    d->slot_table = (uint8_t *)calloc(GS_SLOT_TABLE_BYTES, 1);
    d->inline4 = (uint32_t *)calloc(n ? n : 1, sizeof(uint32_t));
    if (!d->descs || !d->token_lens || !d->slot_table || !d->inline4) {
        free_vocab_fields(d);
        return GS_ERR_NOMEM;
    }

    for (uint32_t id = 0; id < n; id++) {
        uint32_t len = lens[id];
        if (len > GS_MAX_TOKEN_LEN) {
            free_vocab_fields(d);
            return gs_set_error(GS_ERR_INVALID, "token %u length %u exceeds max %u",
                                id, len, GS_MAX_TOKEN_LEN);
        }
        const uint8_t *ts = arena + offs[id];
        gs_token_desc *desc = &d->descs[id];
        memset(desc, 0, sizeof(*desc));
        uint32_t il = len < 4 ? len : 4;
        if (il) memcpy(desc->inline4, ts, il);
        uint32_t stored_len, stored_off = 0;
        if (len > 255) {
            size_t need = d->data_len + 2u + (size_t)len;
            if (need < d->data_len || need > (size_t)(UINT32_MAX >> 8)) {
                free_vocab_fields(d);
                return gs_set_error(GS_ERR_INVALID, "token string arena too large");
            }
            if (need > d->data_cap) {
                size_t nc = d->data_cap ? d->data_cap : 64;
                while (nc < need) nc *= 2;
                uint8_t *q = (uint8_t *)realloc(d->data, nc);
                if (!q) { free_vocab_fields(d); return GS_ERR_NOMEM; }
                d->data = q;
                d->data_cap = nc;
            }
            stored_len = 0;
            stored_off = (uint32_t)d->data_len;
            gs_wr16(d->data + d->data_len, (uint16_t)len);
            memcpy(d->data + d->data_len + 2, ts, len);
            d->data_len += 2u + len;
        } else if (len > 4) {
            size_t need = d->data_len + (size_t)(len - 4);
            if (need < d->data_len || need > (size_t)(UINT32_MAX >> 8)) {
                free_vocab_fields(d);
                return gs_set_error(GS_ERR_INVALID, "token string arena too large");
            }
            if (need > d->data_cap) {
                size_t nc = d->data_cap ? d->data_cap : 64;
                while (nc < need) nc *= 2;
                uint8_t *q = (uint8_t *)realloc(d->data, nc);
                if (!q) { free_vocab_fields(d); return GS_ERR_NOMEM; }
                d->data = q;
                d->data_cap = nc;
            }
            stored_len = len;
            stored_off = (uint32_t)d->data_len;
            memcpy(d->data + d->data_len, ts + 4, len - 4);
            d->data_len += len - 4;
        } else {
            stored_len = len;
        }
        desc->len_offset = stored_len | (stored_off << 8);
        d->token_lens[id] = (uint8_t)(len < 255 ? len : 255);
        d->inline4[id] = gs_rd32(desc->inline4);
        size_t cp = len < 7 ? len : 7;
        if (cp) memcpy(d->slot_table + (size_t)id * GS_SLOT_BYTES, ts, cp);
        d->slot_table[(size_t)id * GS_SLOT_BYTES + 7u] = len <= 15 ? (uint8_t)len : 255;
        if (len > 7u && len <= 15u)
            memcpy(d->slot_table + GS_SLOT_HI_OFF + (size_t)id * GS_SLOT_BYTES,
                   ts + 7u, len - 7u);
    }
    for (uint32_t id = n; id < 65536u; id++)
        d->slot_table[(size_t)id * GS_SLOT_BYTES + 7u] = 255u;

    int base_ok = 1;
    uint32_t lim = n < GS_BASE_VOCAB ? n : GS_BASE_VOCAB;
    for (uint32_t i = 0; i < lim; i++) {
        if (lens[i] != 1 || offs[i] >= arena_len || arena[offs[i]] != (uint8_t)i) {
            base_ok = 0;
            break;
        }
    }
    d->base_identity = base_ok;
    return GS_OK;
}

static int validate_merges_graph(uint32_t n, const gs_merge *merges, uint32_t merge_count) {
    if (n < GS_BASE_VOCAB)
        return gs_set_error(GS_ERR_INVALID, "vocab size %u < base %u", n, GS_BASE_VOCAB);
    if (merge_count != n - GS_BASE_VOCAB)
        return gs_set_error(GS_ERR_INVALID, "merge table size %u != vocab %u - %u",
                            merge_count, n, GS_BASE_VOCAB);

    uint64_t seen[1024];
    memset(seen, 0, sizeof(seen));
    for (uint32_t i = 0; i < merge_count; i++) {
        const gs_merge *m = &merges[i];
        uint32_t expected_new = GS_BASE_VOCAB + i;
        if (m->token_a >= n || m->token_b >= n || m->new_token >= n)
            return gs_set_error(GS_ERR_INVALID, "merge %u token ref out of bounds (vocab %u)", i, n);
        if (m->new_token != expected_new)
            return gs_set_error(GS_ERR_INVALID, "merge %u new_token %u != expected %u",
                                i, m->new_token, expected_new);
        uint64_t bit = 1ull << (m->priority & 63);
        if (seen[m->priority >> 6] & bit)
            return gs_set_error(GS_ERR_INVALID, "merge priority %u is not unique", m->priority);
        seen[m->priority >> 6] |= bit;
    }

    /* Iterative white/gray/black DFS cycle check */
    uint8_t *color = (uint8_t *)calloc(n, 1);
    uint16_t *st_tok = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)(n + 1));
    uint8_t *st_phase = (uint8_t *)malloc((size_t)(n + 1));
    if (!color || !st_tok || !st_phase) {
        free(color); free(st_tok); free(st_phase);
        return GS_ERR_NOMEM;
    }
    for (uint32_t start = 0; start < n; start++) {
        if (color[start] != 0) continue;
        size_t sn = 0;
        color[start] = 1;
        st_tok[sn] = (uint16_t)start;
        st_phase[sn] = 0;
        sn++;
        while (sn) {
            uint16_t tok = st_tok[sn - 1];
            if (st_phase[sn - 1] == 0) {
                st_phase[sn - 1] = 1;
                if (tok >= GS_BASE_VOCAB) {
                    const gs_merge *m = &merges[tok - GS_BASE_VOCAB];
                    uint16_t kids[2] = { m->token_a, m->token_b };
                    for (int k = 0; k < 2; k++) {
                        uint16_t ch = kids[k];
                        if (color[ch] == 1) {
                            free(color); free(st_tok); free(st_phase);
                            return gs_set_error(GS_ERR_INVALID, "cycle detected at token %u -> %u", tok, ch);
                        }
                        if (color[ch] == 0) {
                            color[ch] = 1;
                            st_tok[sn] = ch;
                            st_phase[sn] = 0;
                            sn++;
                        }
                    }
                }
            } else {
                color[tok] = 2;
                sn--;
            }
        }
    }
    free(color);
    free(st_tok);
    free(st_phase);
    return GS_OK;
}

int gs_rebuild_vocab(gs_dict *d) {
    uint32_t n = d->vocab_size;
    int vr = validate_merges_graph(n, d->merges, d->merge_count);
    if (vr != GS_OK) return vr;

    uint32_t *offs = (uint32_t *)calloc(n, sizeof(uint32_t));
    uint32_t *lens = (uint32_t *)calloc(n, sizeof(uint32_t));
    if (!offs || !lens) { free(offs); free(lens); return GS_ERR_NOMEM; }

    size_t arena_cap = (size_t)n + 64u;
    size_t arena_len = 0;
    uint8_t *arena = (uint8_t *)malloc(arena_cap);
    if (!arena) { free(offs); free(lens); return GS_ERR_NOMEM; }

    for (uint32_t i = 0; i < GS_BASE_VOCAB; i++) {
        offs[i] = (uint32_t)arena_len;
        lens[i] = 1;
        arena[arena_len++] = (uint8_t)i;
    }

    /* Fast path: priorities are already non-decreasing (the common case). */
    int sorted_prio = 1;
    for (uint32_t i = 1; i < d->merge_count; i++) {
        if (d->merges[i - 1].priority > d->merges[i].priority) {
            sorted_prio = 0;
            break;
        }
    }
    uint32_t *order = NULL;
    if (!sorted_prio) {
        order = (uint32_t *)malloc(sizeof(uint32_t) * (d->merge_count ? d->merge_count : 1));
        uint32_t *cnt = (uint32_t *)calloc(65536, sizeof(uint32_t));
        if (!order || !cnt) {
            free(order); free(cnt); free(arena); free(offs); free(lens);
            return GS_ERR_NOMEM;
        }
        for (uint32_t i = 0; i < d->merge_count; i++) cnt[d->merges[i].priority]++;
        uint32_t acc = 0;
        for (uint32_t i = 0; i < 65536; i++) { uint32_t c = cnt[i]; cnt[i] = acc; acc += c; }
        for (uint32_t i = 0; i < d->merge_count; i++) order[cnt[d->merges[i].priority]++] = i;
        free(cnt);
    }

    for (uint32_t oi = 0; oi < d->merge_count; oi++) {
        uint32_t i = order ? order[oi] : oi;
        const gs_merge *m = &d->merges[i];
        uint16_t a = m->token_a, b = m->token_b;
        if (lens[a] == 0 || lens[b] == 0) {
            free(order); free(arena); free(offs); free(lens);
            return gs_set_error(GS_ERR_INVALID, "token %u depends on unresolvable token", m->new_token);
        }
        uint64_t total = (uint64_t)lens[a] + (uint64_t)lens[b];
        if (total > GS_MAX_TOKEN_LEN || total > UINT32_MAX) {
            free(order); free(arena); free(offs); free(lens);
            return gs_set_error(GS_ERR_INVALID, "token %u expands to %llu bytes, exceeding limit %u",
                                m->new_token, (unsigned long long)total, GS_MAX_TOKEN_LEN);
        }
        if (total > SIZE_MAX - arena_len) {
            free(order); free(arena); free(offs); free(lens);
            return GS_ERR_NOMEM;
        }
        size_t need = arena_len + (size_t)total;
        if (need > arena_cap) {
            size_t nc = arena_cap;
            while (nc < need) {
                if (nc > (SIZE_MAX >> 1)) { nc = need; break; }
                nc *= 2;
            }
            uint8_t *q = (uint8_t *)realloc(arena, nc);
            if (!q) { free(order); free(arena); free(offs); free(lens); return GS_ERR_NOMEM; }
            arena = q;
            arena_cap = nc;
        }
        offs[m->new_token] = (uint32_t)arena_len;
        lens[m->new_token] = (uint32_t)total;
        memcpy(arena + arena_len, arena + offs[a], lens[a]);
        arena_len += lens[a];
        memcpy(arena + arena_len, arena + offs[b], lens[b]);
        arena_len += lens[b];
    }
    free(order);

    for (uint32_t i = GS_BASE_VOCAB; i < n; i++) {
        if (lens[i] == 0) {
            free(arena); free(offs); free(lens);
            return gs_set_error(GS_ERR_INVALID, "token %u has no expansion path", i);
        }
    }

    return build_descriptors_from_arena(d, arena, arena_len, offs, lens);
}

int gs_dict_validate(const gs_dict *d) {
    if (!d) return gs_set_error(GS_ERR_INVALID, "null dict");
    if (d->vocab_size < GS_BASE_VOCAB)
        return gs_set_error(GS_ERR_INVALID, "vocab size %u < base %u", d->vocab_size, GS_BASE_VOCAB);
    if (d->zdict_len > (1u << 20))
        return gs_set_error(GS_ERR_INVALID, "zdict length %zu exceeds max", d->zdict_len);
    if (!d->token_arena || !d->token_off || !d->token_len || !d->descs ||
        !d->token_lens || !d->slot_table || !d->inline4)
        return gs_set_error(GS_ERR_INVALID, "dict vocab tables incomplete");
    for (uint32_t i = 0; i < GS_BASE_VOCAB; i++) {
        if (d->token_len[i] != 1 || d->token_off[i] >= d->arena_len ||
            d->token_arena[d->token_off[i]] != (uint8_t)i) {
            return gs_set_error(GS_ERR_INVALID, "base token %u must map to single byte 0x%02x", i, i);
        }
    }
    if (d->merge_count > 0 || d->vocab_size > GS_BASE_VOCAB) {
        int vr = validate_merges_graph(d->vocab_size, d->merges, d->merge_count);
        if (vr != GS_OK) return vr;
        for (uint32_t i = 0; i < d->merge_count; i++) {
            const gs_merge *m = &d->merges[i];
            uint32_t la = d->token_len[m->token_a];
            uint32_t lb = d->token_len[m->token_b];
            uint32_t ln = d->token_len[m->new_token];
            if (la + lb != ln)
                return gs_set_error(GS_ERR_INVALID, "token %u len %u != %u + %u",
                                    m->new_token, ln, la, lb);
            if (memcmp(d->token_arena + d->token_off[m->new_token],
                       d->token_arena + d->token_off[m->token_a], la) != 0 ||
                memcmp(d->token_arena + d->token_off[m->new_token] + la,
                       d->token_arena + d->token_off[m->token_b], lb) != 0) {
                return gs_set_error(GS_ERR_INVALID, "token %u strings do not match merge table",
                                    m->new_token);
            }
        }
    }
    return GS_OK;
}

const uint8_t *gs_token_bytes(const gs_dict *d, uint16_t token, size_t *len_out) {
    if (!d || token >= d->vocab_size) { if (len_out) *len_out = 0; return NULL; }
    if (len_out) *len_out = d->token_len[token];
    return d->token_arena + d->token_off[token];
}

int gs_is_passthrough(const gs_dict *d) {
    return d && d->vocab_size == GS_BASE_VOCAB && d->merge_count == 0;
}

void gs_dict_free(gs_dict *d) {
    if (!d) return;
    free(d->name);
    free(d->merges);
    free_vocab_fields(d);
    free(d->manifest);
    free(d->zdict);
    gs_ac_free(d->ac);
    free(d);
}

static int build_from_tokens_inner(const char *name,
                                   const gs_bytes *tokens, uint32_t vocab_size,
                                   const gs_merge *merges, uint32_t merge_count,
                                   const uint8_t *zdict, size_t zdict_len,
                                   int compile_ac, gs_dict **out) {
    if (!out) return GS_ERR_INVALID;
    *out = NULL;
    if (!tokens || vocab_size < GS_BASE_VOCAB || vocab_size > GS_MAX_VOCAB)
        return gs_set_error(GS_ERR_INVALID, "vocab_size %u out of range [%u..%u]",
                            vocab_size, GS_BASE_VOCAB, GS_MAX_VOCAB);
    if (zdict_len > (1u << 20))
        return gs_set_error(GS_ERR_INVALID, "zdict length exceeds max");
    if (merges && merge_count != vocab_size - GS_BASE_VOCAB)
        return gs_set_error(GS_ERR_INVALID, "merge_count %u != vocab_size %u - 256",
                            merge_count, vocab_size);

    size_t total = 0;
    for (uint32_t i = 0; i < vocab_size; i++) {
        if (tokens[i].len > GS_MAX_TOKEN_LEN)
            return gs_set_error(GS_ERR_INVALID, "token %u exceeds max length", i);
        if (tokens[i].len && !tokens[i].data)
            return gs_set_error(GS_ERR_INVALID, "token %u has null data", i);
        if (tokens[i].len > SIZE_MAX - total) return GS_ERR_NOMEM;
        total += tokens[i].len;
    }

    uint32_t *offs = (uint32_t *)calloc(vocab_size, sizeof(uint32_t));
    uint32_t *lens = (uint32_t *)calloc(vocab_size, sizeof(uint32_t));
    uint8_t *arena = (uint8_t *)malloc(total ? total : 1);
    if (!offs || !lens || !arena) {
        free(offs); free(lens); free(arena);
        return GS_ERR_NOMEM;
    }
    size_t cur = 0;
    for (uint32_t i = 0; i < vocab_size; i++) {
        offs[i] = (uint32_t)cur;
        lens[i] = (uint32_t)tokens[i].len;
        if (tokens[i].len) memcpy(arena + cur, tokens[i].data, tokens[i].len);
        cur += tokens[i].len;
    }

    gs_dict *d = (gs_dict *)calloc(1, sizeof(gs_dict));
    if (!d) { free(offs); free(lens); free(arena); return GS_ERR_NOMEM; }
    d->name = gs_xstrdup(name ? name : "in-memory");
    if (!d->name) { free(offs); free(lens); free(arena); free(d); return GS_ERR_NOMEM; }
    d->vocab_size = (uint16_t)vocab_size;
    if (merges && merge_count) {
        d->merge_count = merge_count;
        d->merges = (gs_merge *)malloc((size_t)merge_count * sizeof(gs_merge));
        if (!d->merges) { free(offs); free(lens); free(arena); gs_dict_free(d); return GS_ERR_NOMEM; }
        memcpy(d->merges, merges, (size_t)merge_count * sizeof(gs_merge));
    }
    if (zdict && zdict_len) {
        d->zdict = xmemdup(zdict, zdict_len);
        if (!d->zdict) { free(offs); free(lens); free(arena); gs_dict_free(d); return GS_ERR_NOMEM; }
        d->zdict_len = zdict_len;
    }

    int r = build_descriptors_from_arena(d, arena, cur, offs, lens);
    if (r != GS_OK) { gs_dict_free(d); return r; }
    if (merges) {
        r = gs_dict_validate(d);
        if (r != GS_OK) { gs_dict_free(d); return r; }
    }
    if (compile_ac && !gs_is_passthrough(d)) {
        r = gs_dict_compile_ac(d);
        if (r != GS_OK) { gs_dict_free(d); return r; }
    }
    *out = d;
    return GS_OK;
}

int gs_dict_from_tokens(const char *name,
                        const gs_bytes *tokens, uint32_t vocab_size,
                        const gs_merge *merges, uint32_t merge_count,
                        const uint8_t *zdict, size_t zdict_len,
                        gs_dict **out) {
    return build_from_tokens_inner(name, tokens, vocab_size, merges, merge_count,
                                   zdict, zdict_len, 1, out);
}

int gs_dict_from_tokens_no_ac(const char *name,
                              const gs_bytes *tokens, uint32_t vocab_size,
                              const gs_merge *merges, uint32_t merge_count,
                              const uint8_t *zdict, size_t zdict_len,
                              gs_dict **out) {
    return build_from_tokens_inner(name, tokens, vocab_size, merges, merge_count,
                                   zdict, zdict_len, 0, out);
}

int gs_dict_passthrough(gs_dict **out) {
    return gs_merge_tokens_to_dict_no_ac("binary-passthrough", NULL, 0, NULL, 0, NULL, 0, out);
}

static int merge_tokens_to_dict_inner(const char *name,
                                      const gs_merge *merges, uint32_t merge_count,
                                      const uint8_t *manifest, size_t manifest_len,
                                      const uint8_t *zdict, size_t zdict_len,
                                      int compile_ac, gs_dict **out) {
    if (!out) return GS_ERR_INVALID;
    *out = NULL;
    if (merge_count + GS_BASE_VOCAB > GS_MAX_VOCAB)
        return gs_set_error(GS_ERR_INVALID, "vocab too large");
    if (merge_count && !merges)
        return gs_set_error(GS_ERR_INVALID, "null merges with nonzero merge_count");
    if (zdict_len > (1u << 20))
        return gs_set_error(GS_ERR_INVALID, "zdict length exceeds max");

    gs_dict *d = (gs_dict *)calloc(1, sizeof(gs_dict));
    if (!d) return GS_ERR_NOMEM;
    d->name = gs_xstrdup(name ? name : "");
    if (!d->name) { free(d); return GS_ERR_NOMEM; }
    d->vocab_size = (uint16_t)(GS_BASE_VOCAB + merge_count);
    d->merge_count = merge_count;
    d->merges = (gs_merge *)calloc(merge_count ? merge_count : 1, sizeof(gs_merge));
    if (!d->merges) { free(d->name); free(d); return GS_ERR_NOMEM; }
    if (merge_count) memcpy(d->merges, merges, (size_t)merge_count * sizeof(gs_merge));
    if (manifest && manifest_len) {
        d->manifest = xmemdup(manifest, manifest_len);
        if (!d->manifest) { gs_dict_free(d); return GS_ERR_NOMEM; }
        d->manifest_len = manifest_len;
    }
    if (zdict && zdict_len) {
        d->zdict = xmemdup(zdict, zdict_len);
        if (!d->zdict) { gs_dict_free(d); return GS_ERR_NOMEM; }
        d->zdict_len = zdict_len;
    }
    int r = gs_rebuild_vocab(d);
    if (r == GS_OK && compile_ac && !gs_is_passthrough(d)) r = gs_dict_compile_ac(d);
    if (r != GS_OK) { gs_dict_free(d); return r; }
    *out = d;
    return GS_OK;
}

int gs_merge_tokens_to_dict(const char *name,
                            const gs_merge *merges, uint32_t merge_count,
                            const uint8_t *manifest, size_t manifest_len,
                            const uint8_t *zdict, size_t zdict_len,
                            gs_dict **out) {
    return merge_tokens_to_dict_inner(name, merges, merge_count, manifest, manifest_len,
                                      zdict, zdict_len, 1, out);
}

int gs_merge_tokens_to_dict_no_ac(const char *name,
                                  const gs_merge *merges, uint32_t merge_count,
                                  const uint8_t *manifest, size_t manifest_len,
                                  const uint8_t *zdict, size_t zdict_len,
                                  gs_dict **out) {
    return merge_tokens_to_dict_inner(name, merges, merge_count, manifest, manifest_len,
                                      zdict, zdict_len, 0, out);
}

/* Canonical greedyspeedy in-memory binary format ("GSDC"). */
int gs_dict_from_bytes_no_ac(const uint8_t *data, size_t len, gs_dict **out) {
    if (!out) return GS_ERR_INVALID;
    *out = NULL;
    if (!data || len < 50)
        return gs_set_error(GS_ERR_INVALID, "dict too short: %zu bytes", len);
    if (memcmp(data, GS_DICT_MAGIC, 4) != 0)
        return gs_set_error(GS_ERR_INVALID, "bad dict magic");
    if (data[4] != 0)
        return gs_set_error(GS_ERR_INVALID, "unsupported flags 0x%02x", data[4]);
    if (data[5] != 0)
        return gs_set_error(GS_ERR_INVALID, "unsupported reserved byte 0x%02x", data[5]);
    size_t pos = 6;
    uint16_t name_len = gs_rd16(data + pos); pos += 2;
    if (name_len > 256)
        return gs_set_error(GS_ERR_INVALID, "dict name length exceeds max");
    if (len < pos + name_len + 2)
        return gs_set_error(GS_ERR_INVALID, "dict truncated in header");
    char *name = (char *)malloc((size_t)name_len + 1);
    if (!name) return GS_ERR_NOMEM;
    memcpy(name, data + pos, name_len);
    name[name_len] = 0;
    pos += name_len;
    uint16_t vocab_size = gs_rd16(data + pos); pos += 2;
    if (vocab_size < GS_BASE_VOCAB) {
        free(name);
        return gs_set_error(GS_ERR_INVALID, "vocab size %u < base %u", vocab_size, GS_BASE_VOCAB);
    }
    uint32_t merge_count = (uint32_t)vocab_size - GS_BASE_VOCAB;
    gs_merge *merges = (gs_merge *)calloc(merge_count ? merge_count : 1, sizeof(gs_merge));
    if (!merges) { free(name); return GS_ERR_NOMEM; }
    size_t merges_off = pos;
    for (uint32_t i = 0; i < merge_count; i++) {
        uint64_t rank, a, b;
        if (gs_uleb_next(data, len, &pos, &rank) ||
            gs_uleb_next(data, len, &pos, &a) ||
            gs_uleb_next(data, len, &pos, &b)) {
            free(name); free(merges);
            return gs_set_error(GS_ERR_INVALID, "dict truncated in merges");
        }
        if (rank > 65535u) {
            free(name); free(merges);
            return gs_set_error(GS_ERR_INVALID, "merge rank out of range");
        }
        if (a >= vocab_size || b >= vocab_size) {
            free(name); free(merges);
            return gs_set_error(GS_ERR_INVALID, "merge token ref out of bounds");
        }
        merges[i].priority = (uint16_t)rank;
        merges[i].token_a = (uint16_t)a;
        merges[i].token_b = (uint16_t)b;
        merges[i].new_token = (uint16_t)(GS_BASE_VOCAB + i);
    }
    if (pos - merges_off > (1u << 24)) {
        free(name); free(merges);
        return gs_set_error(GS_ERR_INVALID, "merge section too large");
    }
    if (len < pos + 4) {
        free(name); free(merges);
        return gs_set_error(GS_ERR_INVALID, "dict truncated before manifest");
    }
    uint32_t manifest_len = gs_rd32(data + pos); pos += 4;
    if (manifest_len > (1u << 24)) {
        free(name); free(merges);
        return gs_set_error(GS_ERR_INVALID, "manifest too large");
    }
    if (len < pos + (size_t)manifest_len + 4 + 32) {
        free(name); free(merges);
        return gs_set_error(GS_ERR_INVALID, "dict truncated in manifest");
    }
    const uint8_t *mjson = data + pos;
    {
        char mname[512];
        uint64_t mvocab = 0, mmerge = 0;
        int r1 = gs_dict_manifest_field_str(mjson, manifest_len, "name", mname, sizeof(mname));
        int r2 = gs_dict_manifest_field_u64(mjson, manifest_len, "vocab_size", &mvocab);
        int r3 = gs_dict_manifest_field_u64(mjson, manifest_len, "merge_count", &mmerge);
        if (r1 || strcmp(mname, name) != 0) {
            free(name); free(merges);
            return gs_set_error(GS_ERR_INVALID, "dict manifest name mismatch");
        }
        if (r2 || mvocab != vocab_size) {
            free(name); free(merges);
            return gs_set_error(GS_ERR_INVALID, "dict manifest vocab mismatch");
        }
        if (r3 || mmerge != merge_count) {
            free(name); free(merges);
            return gs_set_error(GS_ERR_INVALID, "dict manifest merge count mismatch");
        }
    }
    pos += manifest_len;
    if (len < pos + 4) {
        free(name); free(merges);
        return gs_set_error(GS_ERR_INVALID, "dict truncated before zdict");
    }
    uint32_t zdict_len = gs_rd32(data + pos); pos += 4;
    if (zdict_len > (1u << 20)) {
        free(name); free(merges);
        return gs_set_error(GS_ERR_INVALID, "zdict length exceeds max");
    }
    if (len < pos + (size_t)zdict_len + 32) {
        free(name); free(merges);
        return gs_set_error(GS_ERR_INVALID, "dict truncated in zdict section");
    }
    const uint8_t *zptr = data + pos;
    pos += zdict_len;

    uint64_t mzdlen = 0;
    if (gs_dict_manifest_field_u64(mjson, manifest_len, "dict_len", &mzdlen) == GS_OK) {
        if (mzdlen != zdict_len) {
            free(name); free(merges);
            return gs_set_error(GS_ERR_INVALID, "manifest zdict len mismatch");
        }
    }
    {
        char msha[256];
        if (gs_dict_manifest_field_str(mjson, manifest_len, "dict_sha256", msha, sizeof(msha)) == GS_OK && msha[0]) {
            uint8_t got[32];
            char want[65];
            gs_sha256(zptr, zdict_len, got);
            hex_encode(got, 32, want);
            if (strcmp(want, msha) != 0) {
                free(name); free(merges);
                return gs_set_error(GS_ERR_INVALID, "bundled zdict SHA-256 mismatch");
            }
        }
    }
    {
        uint8_t got[32];
        gs_sha256(data, pos, got);
        if (memcmp(got, data + pos, 32) != 0) {
            free(name); free(merges);
            return gs_set_error(GS_ERR_INVALID, "dict SHA mismatch");
        }
        if (pos + 32 != len) {
            free(name); free(merges);
            return gs_set_error(GS_ERR_INVALID, "dict has trailing bytes past integrity hash");
        }
    }

    gs_dict *d = (gs_dict *)calloc(1, sizeof(gs_dict));
    if (!d) { free(name); free(merges); return GS_ERR_NOMEM; }
    d->name = name;
    d->vocab_size = vocab_size;
    d->merge_count = merge_count;
    d->merges = merges;
    d->manifest = xmemdup(mjson, manifest_len);
    d->manifest_len = manifest_len;
    d->zdict = zdict_len ? xmemdup(zptr, zdict_len) : NULL;
    d->zdict_len = zdict_len;
    if (!d->manifest || (zdict_len && !d->zdict)) {
        gs_dict_free(d);
        return gs_set_error(GS_ERR_NOMEM, "out of memory");
    }
    int r = gs_rebuild_vocab(d);
    if (r != GS_OK) { gs_dict_free(d); return r; }
    *out = d;
    return GS_OK;
}

int gs_dict_from_bytes(const uint8_t *data, size_t len, gs_dict **out) {
    int r = gs_dict_from_bytes_no_ac(data, len, out);
    if (r != GS_OK) return r;
    if (!gs_is_passthrough(*out)) {
        r = gs_dict_compile_ac(*out);
        if (r != GS_OK) { gs_dict_free(*out); *out = NULL; return r; }
    }
    return GS_OK;
}

static int json_escape_put(gs_buf *out, const char *s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        unsigned char c = *p;
        char esc[8];
        size_t n = 0;
        if (c == '"' || c == '\\') { esc[0] = '\\'; esc[1] = (char)c; n = 2; }
        else if (c == '\n') { memcpy(esc, "\\n", 2); n = 2; }
        else if (c == '\r') { memcpy(esc, "\\r", 2); n = 2; }
        else if (c == '\t') { memcpy(esc, "\\t", 2); n = 2; }
        else if (c == '\b') { memcpy(esc, "\\b", 2); n = 2; }
        else if (c == '\f') { memcpy(esc, "\\f", 2); n = 2; }
        else if (c < 0x20u) { n = (size_t)snprintf(esc, sizeof(esc), "\\u%04x", c); }
        else { esc[0] = (char)c; n = 1; }
        if (gs_buf_put(out, esc, n)) return GS_ERR_NOMEM;
    }
    return GS_OK;
}

static int make_default_manifest(const gs_dict *d, const uint8_t *zdict, size_t zdict_len,
                                 gs_buf *out) {
    char tail[768];
    char sha[65];
    sha[0] = 0;
    if (zdict_len) {
        uint8_t h[32];
        gs_sha256(zdict, zdict_len, h);
        hex_encode(h, 32, sha);
    }
    static const char head[] = "{\"schema\":1,\"name\":\"";
    if (gs_buf_put(out, head, sizeof(head) - 1u)) return GS_ERR_NOMEM;
    int er = json_escape_put(out, d->name ? d->name : "");
    if (er != GS_OK) return er;
    int n = snprintf(tail, sizeof(tail),
        "\",\"vocab_size\":%u,\"merge_count\":%u,"
        "\"computed_at\":\"\",\"version\":\"\","
        "\"total_bytes\":0,\"streams\":[],\"licenses\":[],\"corpora\":[],"
        "\"zdict\":{\"method\":\"\",\"zstd_version\":\"\",\"dict_len\":%zu,"
        "\"dict_sha256\":\"%s\",\"sample_bytes\":0,\"samples\":0}}",
        d->vocab_size, d->merge_count, zdict_len, sha);
    if (n < 0 || (size_t)n >= sizeof(tail))
        return gs_set_error(GS_ERR_INVALID, "manifest too large");
    if (gs_buf_put(out, tail, (size_t)n)) return GS_ERR_NOMEM;
    return GS_OK;
}

int gs_dict_write(const gs_dict *d, const uint8_t *manifest, size_t manifest_len,
                  const uint8_t *zdict, size_t zdict_len,
                  uint8_t **out, size_t *out_len) {
    if (!out || !out_len) return GS_ERR_INVALID;
    *out = NULL;
    *out_len = 0;
    if (!d || !d->name) return GS_ERR_INVALID;
    size_t nlen = strlen(d->name);
    if (nlen > 256) return gs_set_error(GS_ERR_INVALID, "dict name too long");
    if (d->vocab_size < GS_BASE_VOCAB) return gs_set_error(GS_ERR_INVALID, "vocab too small");
    if ((uint32_t)d->vocab_size != GS_BASE_VOCAB + d->merge_count)
        return gs_set_error(GS_ERR_INVALID, "vocab/merge mismatch");
    if (zdict_len > (1u << 20)) return gs_set_error(GS_ERR_INVALID, "zdict too long");
    for (uint32_t i = 0; i < d->merge_count; i++) {
        if (d->merges[i].new_token != GS_BASE_VOCAB + i)
            return gs_set_error(GS_ERR_INVALID, "merge order mismatch");
    }
    gs_buf b = {0};
    int r = GS_OK;
    if (gs_buf_put(&b, GS_DICT_MAGIC, 4) || gs_buf_put_u8(&b, 0) || gs_buf_put_u8(&b, 0) ||
        gs_buf_put_u16(&b, (uint16_t)nlen) ||
        gs_buf_put(&b, d->name, nlen) || gs_buf_put_u16(&b, d->vocab_size)) {
        r = GS_ERR_NOMEM;
        goto done;
    }
    for (uint32_t i = 0; i < d->merge_count; i++) {
        const gs_merge *m = &d->merges[i];
        if (gs_buf_put_uleb(&b, m->priority) || gs_buf_put_uleb(&b, m->token_a) ||
            gs_buf_put_uleb(&b, m->token_b)) {
            r = GS_ERR_NOMEM;
            goto done;
        }
    }
    if (manifest && manifest_len) {
        if (manifest_len > (1u << 24)) { r = gs_set_error(GS_ERR_INVALID, "manifest too large"); goto done; }
        if (gs_buf_put_u32(&b, (uint32_t)manifest_len) || gs_buf_put(&b, manifest, manifest_len)) {
            r = GS_ERR_NOMEM;
            goto done;
        }
    } else {
        gs_buf m = {0};
        r = make_default_manifest(d, zdict, zdict_len, &m);
        if (r == GS_OK) {
            if (m.len > (1u << 24) || gs_buf_put_u32(&b, (uint32_t)m.len) ||
                gs_buf_put(&b, m.data, m.len)) r = GS_ERR_NOMEM;
        }
        gs_buf_free(&m);
        if (r != GS_OK) goto done;
    }
    if (gs_buf_put_u32(&b, (uint32_t)zdict_len) ||
        (zdict_len && gs_buf_put(&b, zdict, zdict_len))) {
        r = GS_ERR_NOMEM;
        goto done;
    }
    uint8_t hash[32];
    gs_sha256(b.data, b.len, hash);
    if (gs_buf_put(&b, hash, 32)) { r = GS_ERR_NOMEM; goto done; }
    *out = b.data;
    *out_len = b.len;
    b.data = NULL;
done:
    gs_buf_free(&b);
    return r;
}

int gs_dict_hash(const gs_dict *d, uint8_t out[32]) {
    uint8_t *buf = NULL;
    size_t len = 0;
    int r = gs_dict_write(d, d->manifest, d->manifest_len, d->zdict, d->zdict_len, &buf, &len);
    if (r != GS_OK) return r;
    gs_sha256(buf, len, out);
    free(buf);
    return GS_OK;
}
