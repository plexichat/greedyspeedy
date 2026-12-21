#include "gs_internal.h"
#include <math.h>

#define HOT_ROW_STRIDE 257u
#define LANE_EMPTY_CHECK ((1ull << 24) - 1)
#define LANE_BASE_LIMIT (1ull << 23)
#define LANE_MAX_TOKEN_LEN 255u
#define LANE_TAIL (LANE_MAX_TOKEN_LEN + 1u)
#define LANE_MIN_INPUT (2u * 1024u)
#define LANES 2u

typedef struct {
    uint32_t parent;
    uint8_t byte;
    uint32_t child;
} raw_edge;

typedef struct {
    uint64_t key;
    uint32_t id;
} order_ent;

GS_ALWAYS_INLINE const uint8_t *ac_tok(const gs_dict *d, uint32_t id, size_t *len) {
    *len = d->token_len[id];
    return d->token_arena + d->token_off[id];
}

static int order_cmp_full(const void *a, const void *b, const gs_dict *d) {
    const order_ent *x = (const order_ent *)a, *y = (const order_ent *)b;
    if (x->key != y->key) return x->key < y->key ? -1 : 1;
    size_t la, lb;
    const uint8_t *pa = ac_tok(d, x->id, &la), *pb = ac_tok(d, y->id, &lb);
    size_t m = la < lb ? la : lb;
    int c = m ? memcmp(pa, pb, m) : 0;
    if (c) return c;
    if (la != lb) return la < lb ? -1 : 1;
    return x->id < y->id ? -1 : (x->id > y->id ? 1 : 0);
}

static GS_THREAD_LOCAL const gs_dict *g_sort_dict;
static int order_cmp_ctx(const void *a, const void *b) {
    return order_cmp_full(a, b, g_sort_dict);
}

/* 4-pass 16-bit LSD radix sort for state ordering. */
static int radix_sort_order(order_ent *order, size_t on, const gs_dict *d) {
    if (on <= 1) return GS_OK;
    order_ent *buf = (order_ent *)malloc(sizeof(order_ent) * on);
    uint32_t *counts = (uint32_t *)malloc(sizeof(uint32_t) * 65536u);
    if (!buf || !counts) { free(buf); free(counts); return GS_ERR_NOMEM; }

    order_ent *src = order;
    order_ent *dst = buf;
    for (int pass = 0; pass < 4; pass++) {
        memset(counts, 0, sizeof(uint32_t) * 65536u);
        unsigned shift = (unsigned)pass * 16u;
        for (size_t i = 0; i < on; i++) counts[(src[i].key >> shift) & 0xffffu]++;
        uint32_t pos = 0;
        for (size_t i = 0; i < 65536u; i++) {
            uint32_t t = counts[i];
            counts[i] = pos;
            pos += t;
        }
        for (size_t i = 0; i < on; i++) {
            uint32_t dig = (uint32_t)((src[i].key >> shift) & 0xffffu);
            dst[counts[dig]++] = src[i];
        }
        order_ent *tmp = src; src = dst; dst = tmp;
    }
    /* Four swaps leave sorted data back in `order`. */
    free(counts);
    free(buf);

    /* Repair equal-8-byte-prefix runs using full lexicographic comparison + id. */
    size_t rs = 0;
    while (rs < on) {
        size_t re = rs + 1;
        while (re < on && order[re].key == order[rs].key) re++;
        if (re - rs > 1) {
            g_sort_dict = d;
            qsort(order + rs, re - rs, sizeof(order_ent), order_cmp_ctx);
        }
        rs = re;
    }
    return GS_OK;
}

static int trans_find(const gs_ac *ac, uint32_t state, uint8_t byte, int32_t *out) {
    uint32_t off = ac->trans_start[state];
    uint32_t cnt = ac->trans_count[state];
    const gs_ac_trans *ts = ac->trans_data + off;
    int lo = 0, hi = (int)cnt - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        uint8_t mb = ts[mid].byte;
        if (mb < byte) lo = mid + 1;
        else if (mb > byte) hi = mid - 1;
        else { *out = ts[mid].next; return GS_OK; }
    }
    return GS_ERR_INVALID;
}

GS_ALWAYS_INLINE int32_t dat_lookup_inline(const gs_ac *ac, int32_t state, int32_t col) {
    size_t idx = (size_t)(ac->dat_base[state] + col);
    if (GS_UNLIKELY(idx >= ac->dat_size)) return -1;
    uint64_t c = ac->dat_cell[idx];
    return ((uint32_t)(c >> 32) == (uint32_t)state) ? (int32_t)(uint32_t)c : -1;
}

int32_t gs_ac_direct_next(const gs_ac *ac, int32_t state, uint8_t byte) {
    if (!ac || state < 0 || (size_t)state >= ac->n_states) return -1;
    if (state == 0) {
        int32_t n = ac->root_row[byte];
        return n == 0 ? -1 : n;
    }
    if (ac->dat_cell) {
        return dat_lookup_inline(ac, state, (int32_t)ac->alpha_map[byte]);
    }
    int32_t n;
    if (trans_find(ac, (uint32_t)state, byte, &n) == GS_OK) return n;
    return -1;
}

static int32_t ac_follow_fail(const gs_ac *ac, int32_t start, uint8_t byte) {
    int32_t cur = start;
    while (cur != 0) {
        int32_t ns;
        if (trans_find(ac, (uint32_t)cur, byte, &ns) == GS_OK) return ns;
        cur = ac->states[cur].fail;
    }
    int32_t n = ac->root_row[byte];
    return n == 0 ? 0 : n;
}

static int build_dat(gs_ac *ac) {
    size_t total_edges = ac->n_trans;
    size_t est = total_edges * 2u + (size_t)ac->alpha_size + 1u;
    if (est < 256u) est = 256u;
    size_t guard = (size_t)ac->alpha_size + 1u;
    int32_t *base = (int32_t *)calloc(ac->n_states ? ac->n_states : 1u, sizeof(int32_t));
    uint64_t *cell = (uint64_t *)malloc((est + guard) * sizeof(uint64_t));
    if (!base || !cell) { free(base); free(cell); return GS_ERR_NOMEM; }
    for (size_t i = 0; i < est; i++) cell[i] = UINT64_MAX;
    for (size_t i = est; i < est + guard; i++) cell[i] = 0;
    size_t next_free = 1;
    int placed_any = 0;
    size_t n = ac->n_states;
    const gs_ac_trans *td = ac->trans_data;
    const uint8_t *amap = ac->alpha_map;
    for (size_t s = 0; s < n; s++) {
        uint32_t off = ac->trans_start[s];
        uint32_t cnt = ac->trans_count[s];
        if (!cnt) continue;
        if (placed_any) next_free++;
        size_t b;
        for (;;) {
            b = next_free;
            int ok = 1;
            for (uint32_t i = 0; i < cnt; i++) {
                size_t idx = b + amap[td[off + i].byte];
                if (cell[idx] != UINT64_MAX) { ok = 0; break; }
            }
            if (ok) break;
            next_free++;
            if (next_free >= est) {
                free(base); free(cell);
                return gs_set_error(GS_ERR_INVALID, "DAT overflow");
            }
        }
        placed_any = 1;
        base[s] = (int32_t)b;
        for (uint32_t i = 0; i < cnt; i++) {
            const gs_ac_trans *t = &td[off + i];
            cell[b + amap[t->byte]] = ((uint64_t)s << 32) | (uint32_t)t->next;
        }
    }
    ac->dat_base = base;
    ac->dat_cell = cell;
    ac->dat_size = est;
    return GS_OK;
}

static int ac_reorder_bfs(gs_ac *ac, uint32_t *scratch, uint32_t *depth, size_t max_depth) {
    size_t n = ac->n_states;
    if (n <= 1) return GS_OK;

    uint32_t *subtree = (uint32_t *)calloc(n, sizeof(uint32_t));
    uint32_t *counts = (uint32_t *)calloc(n + 1u, sizeof(uint32_t));
    uint32_t *order = (uint32_t *)calloc(n, sizeof(uint32_t));
    uint32_t *new_order = (uint32_t *)calloc(n, sizeof(uint32_t));
    gs_ac_state *nstates = (gs_ac_state *)malloc(sizeof(gs_ac_state) * n);
    uint32_t *nstart = (uint32_t *)malloc(sizeof(uint32_t) * n);
    uint16_t *ncount = (uint16_t *)malloc(sizeof(uint16_t) * n);
    gs_ac_trans *ndata = (gs_ac_trans *)malloc(sizeof(gs_ac_trans) * (ac->n_trans ? ac->n_trans : 1u));
    if (!subtree || !counts || !order || !new_order || !nstates || !nstart || !ncount || !ndata) {
        free(subtree); free(counts); free(order); free(new_order);
        free(nstates); free(nstart); free(ncount); free(ndata);
        return GS_ERR_NOMEM;
    }

    /* Subtree sizes in reverse creation index order (parent < child). */
    for (size_t s = n; s-- > 1;) {
        uint32_t total = 1;
        uint32_t off = ac->trans_start[s], cnt = ac->trans_count[s];
        for (uint32_t j = 0; j < cnt; j++)
            total += subtree[(uint32_t)ac->trans_data[off + j].next];
        subtree[s] = total;
    }
    /* Pass 1: stable counting sort by descending subtree size. */
    for (size_t s = 1; s < n; s++) counts[n - subtree[s]]++;
    uint32_t sum = 0;
    for (size_t c = 0; c <= n; c++) { uint32_t v = counts[c]; counts[c] = sum; sum += v; }
    for (size_t s = 1; s < n; s++) {
        uint32_t r = (uint32_t)(n - subtree[s]);
        scratch[counts[r]++] = (uint32_t)s;
    }
    /* Pass 2: stable counting sort by ascending depth. */
    memset(counts, 0, sizeof(uint32_t) * (max_depth + 1u));
    for (size_t i = 0; i + 1 < n; i++) counts[depth[scratch[i]]]++;
    sum = 0;
    for (size_t c = 0; c <= max_depth; c++) { uint32_t v = counts[c]; counts[c] = sum; sum += v; }
    for (size_t i = 0; i + 1 < n; i++) {
        uint32_t s = scratch[i];
        order[counts[depth[s]]++] = s;
    }

    new_order[0] = 0;
    nstates[0] = ac->states[0];
    for (size_t i = 0; i + 1 < n; i++) {
        uint32_t old = order[i];
        new_order[old] = (uint32_t)i + 1u;
        nstates[i + 1] = ac->states[old];
    }
    for (size_t i = 0; i < n; i++) {
        nstates[i].fail = (int32_t)new_order[(uint32_t)nstates[i].fail];
    }
    uint32_t acc = 0;
    for (size_t old = 0; old < n; old++) {
        uint32_t nw = new_order[old];
        nstart[nw] = acc;
        uint32_t off = ac->trans_start[old], cnt = ac->trans_count[old];
        ncount[nw] = (uint16_t)cnt;
        for (uint32_t i = 0; i < cnt; i++) {
            ndata[acc].byte = ac->trans_data[off + i].byte;
            ndata[acc].next = (int32_t)new_order[(uint32_t)ac->trans_data[off + i].next];
            acc++;
        }
    }

    free(ac->states); free(ac->trans_start); free(ac->trans_count); free(ac->trans_data);
    ac->states = nstates;
    ac->trans_start = nstart;
    ac->trans_count = ncount;
    ac->trans_data = ndata;
    ac->n_trans = acc;

    free(subtree); free(counts); free(order); free(new_order);
    return GS_OK;
}

static int build_ac_from_dict(gs_dict *d, uint32_t hot_override) {
    gs_ac *ac = (gs_ac *)calloc(1, sizeof(gs_ac));
    if (!ac) return GS_ERR_NOMEM;
    size_t vocab_n = d->vocab_size;
    order_ent *order = (order_ent *)malloc(sizeof(order_ent) * (vocab_n ? vocab_n : 1u));
    if (!order) { free(ac); return GS_ERR_NOMEM; }
    size_t on = 0;
    for (uint32_t id = 0; id < vocab_n; id++) {
        size_t len = d->token_len[id];
        if (!len) continue;
        const uint8_t *t = d->token_arena + d->token_off[id];
        uint8_t keyb[8] = {0};
        size_t n = len < 8 ? len : 8;
        memcpy(keyb, t, n);
        uint64_t key = 0;
        for (int k = 0; k < 8; k++) key = (key << 8) | keyb[k];
        order[on].key = key;
        order[on].id = id;
        on++;
    }
    if (radix_sort_order(order, on, d) != GS_OK) {
        free(order); free(ac);
        return GS_ERR_NOMEM;
    }

    size_t state_cap = d->arena_len + 1u;
    gs_ac_state *states = (gs_ac_state *)malloc(sizeof(gs_ac_state) * state_cap);
    raw_edge *raw = (raw_edge *)malloc(sizeof(raw_edge) * (d->arena_len ? d->arena_len : 1u));
    uint32_t *path = (uint32_t *)malloc(sizeof(uint32_t) * (d->arena_len + 2u));
    uint8_t seen[256];
    memset(seen, 0, sizeof(seen));
    if (!states || !raw || !path) {
        free(order); free(states); free(raw); free(path); free(ac);
        return GS_ERR_NOMEM;
    }
    size_t n_states = 1;
    states[0].output = -1;
    states[0].fail = 0;
    states[0].depth = 0;
    size_t n_edges = 0;
    size_t path_len = 1;
    path[0] = 0;
    uint32_t prev_id = UINT32_MAX;
    for (size_t oi = 0; oi < on; oi++) {
        uint32_t id = order[oi].id;
        size_t len;
        const uint8_t *t = ac_tok(d, id, &len);
        seen[t[0]] = 1;
        size_t common = 0;
        if (prev_id != UINT32_MAX) {
            size_t plen;
            const uint8_t *pt = ac_tok(d, prev_id, &plen);
            size_t lim = plen < len ? plen : len;
            while (common < lim && pt[common] == t[common]) common++;
        }
        path_len = common + 1;
        uint32_t cur = path[common];
        for (size_t k = common; k < len; k++) {
            uint32_t child = (uint32_t)n_states++;
            states[child].output = -1;
            states[child].fail = 0;
            states[child].depth = 0;
            raw[n_edges].parent = cur;
            raw[n_edges].byte = t[k];
            raw[n_edges].child = child;
            n_edges++;
            path[path_len++] = child;
            cur = child;
        }
        states[cur].output = (int32_t)id;
        states[cur].depth = (int32_t)len;
        if ((int32_t)len > ac->max_depth) ac->max_depth = (int32_t)len;
        prev_id = id;
    }
    free(order);
    free(path);

    /* Group edges by parent (creation order preserves ascending byte order). */
    uint16_t *trans_count = (uint16_t *)calloc(n_states, sizeof(uint16_t));
    uint32_t *trans_start = (uint32_t *)calloc(n_states, sizeof(uint32_t));
    gs_ac_trans *trans_data = (gs_ac_trans *)malloc(sizeof(gs_ac_trans) * (n_edges ? n_edges : 1u));
    uint32_t *cursor = (uint32_t *)malloc(sizeof(uint32_t) * n_states);
    if (!trans_count || !trans_start || !trans_data || !cursor) {
        free(states); free(raw); free(trans_count); free(trans_start);
        free(trans_data); free(cursor); free(ac);
        return GS_ERR_NOMEM;
    }
    for (size_t i = 0; i < n_edges; i++) trans_count[raw[i].parent]++;
    uint32_t acc = 0;
    for (size_t i = 0; i < n_states; i++) { trans_start[i] = acc; cursor[i] = acc; acc += trans_count[i]; }
    for (size_t i = 0; i < n_edges; i++) {
        uint32_t slot = cursor[raw[i].parent]++;
        trans_data[slot].byte = raw[i].byte;
        trans_data[slot].next = (int32_t)raw[i].child;
    }
    free(raw);
    free(cursor);

    /* Packed alphabet */
    int used = 0;
    for (int i = 0; i < 256; i++) used += seen[i];
    if (used >= 255) {
        for (int i = 0; i < 256; i++) ac->alpha_map[i] = (uint8_t)i;
        ac->alpha_size = 256;
    } else {
        int sz = 1;
        for (int i = 0; i < 256; i++) if (seen[i]) ac->alpha_map[i] = (uint8_t)(sz++);
        ac->alpha_size = sz;
    }

    ac->states = states;
    ac->n_states = n_states;
    ac->trans_start = trans_start;
    ac->trans_count = trans_count;
    ac->trans_data = trans_data;
    ac->n_trans = n_edges;

    memset(ac->root_row, 0, sizeof(ac->root_row));
    for (uint32_t i = 0; i < trans_count[0]; i++) {
        gs_ac_trans *t = &trans_data[trans_start[0] + i];
        ac->root_row[t->byte] = t->next;
    }

    /* Fused fail-link BFS + trie depth computation (reused by reorder). */
    uint32_t *bfs_q = (uint32_t *)malloc(sizeof(uint32_t) * n_states);
    uint32_t *bfs_depth = (uint32_t *)calloc(n_states, sizeof(uint32_t));
    if (!bfs_q || !bfs_depth) {
        free(bfs_q); free(bfs_depth);
        gs_ac_free(ac);
        return GS_ERR_NOMEM;
    }
    size_t qh = 0, qt = 0, max_trie_depth = 0;
    bfs_q[qt++] = 0;
    while (qh < qt) {
        uint32_t cur = bfs_q[qh++];
        uint32_t dcur = bfs_depth[cur] + 1u;
        uint32_t off = trans_start[cur], cnt = trans_count[cur];
        for (uint32_t j = 0; j < cnt; j++) {
            const gs_ac_trans *t = &trans_data[off + j];
            uint32_t child = (uint32_t)t->next;
            int32_t fail = (cur == 0) ? 0 : ac_follow_fail(ac, states[cur].fail, t->byte);
            states[child].fail = fail;
            if (states[child].output == -1) {
                states[child].output = states[fail].output;
                states[child].depth = states[fail].depth;
            }
            bfs_depth[child] = dcur;
            if (dcur > max_trie_depth) max_trie_depth = dcur;
            bfs_q[qt++] = child;
        }
    }

    /* Reorder states by (depth asc, subtree desc, index asc). */
    int rr = ac_reorder_bfs(ac, bfs_q, bfs_depth, max_trie_depth);
    free(bfs_q);
    free(bfs_depth);
    if (rr != GS_OK) { gs_ac_free(ac); return rr; }

    states = ac->states;
    n_states = ac->n_states;
    trans_start = ac->trans_start;
    trans_count = ac->trans_count;
    trans_data = ac->trans_data;
    n_edges = ac->n_trans;

    ac->primary_term = (uint32_t *)gs_aligned_alloc(sizeof(uint32_t) * n_states, GS_HUGE_PAGE_ALIGN, 1);
    ac->compact_single = (uint64_t *)gs_aligned_alloc(sizeof(uint64_t) * n_states, GS_HUGE_PAGE_ALIGN, 1);
    if (!ac->primary_term || !ac->compact_single) { gs_ac_free(ac); return GS_ERR_NOMEM; }

    /* Fused primary_term + root_row + singleton build in one BFS sweep. */
    {
        uint32_t *q2 = (uint32_t *)malloc(sizeof(uint32_t) * n_states);
        uint32_t *dep = (uint32_t *)calloc(n_states, sizeof(uint32_t));
        if (!q2 || !dep) { free(q2); free(dep); gs_ac_free(ac); return GS_ERR_NOMEM; }
        memset(ac->root_row, 0, sizeof(ac->root_row));
        memset(ac->singleton, 0, sizeof(ac->singleton));
        size_t qh2 = 0, qt2 = 0;
        q2[qt2++] = 0;
        while (qh2 < qt2) {
            uint32_t s = q2[qh2++];
            uint32_t ds = dep[s];
            if (states[s].output >= 0 && (uint32_t)states[s].depth == ds) {
                ac->primary_term[s] = ((uint32_t)states[s].output << 16) | ((uint32_t)states[s].depth & 0xffu);
            }
            uint32_t off = trans_start[s], cnt = trans_count[s];
            for (uint32_t j = 0; j < cnt; j++) {
                const gs_ac_trans *t = &trans_data[off + j];
                uint32_t ns = (uint32_t)t->next;
                if (s == 0) {
                    ac->root_row[t->byte] = t->next;
                    if (trans_count[ns] == 0) ac->singleton[t->byte] = 1;
                }
                if (ns != 0 && dep[ns] == 0) {
                    dep[ns] = ds + 1u;
                    q2[qt2++] = ns;
                }
            }
        }
        free(q2);
        free(dep);
    }

    /* Dense hot rows (cache-budgeted via L2/L3 detection). */
    {
        size_t hot = hot_override ? (size_t)hot_override : (size_t)gs_default_hot_states((uint32_t)n_states);
        if (hot > n_states) hot = n_states;
        if (hot < 1) hot = 1;
        ac->dense_hot_threshold = (int32_t)hot;
        ac->dense_row_stride = HOT_ROW_STRIDE;
        size_t cells = hot * HOT_ROW_STRIDE;
        size_t term_words = (cells + 63u) / 64u;
        ac->dense_next = (uint16_t *)gs_aligned_alloc(cells * sizeof(uint16_t), GS_HUGE_PAGE_ALIGN, 1);
        ac->dense_term = (uint64_t *)gs_aligned_alloc(term_words * sizeof(uint64_t), GS_HUGE_PAGE_ALIGN, 1);
        if (!ac->dense_next || !ac->dense_term) { gs_ac_free(ac); return GS_ERR_NOMEM; }

        for (size_t s = 0; s < hot; s++) {
            uint32_t off = trans_start[s], cnt = trans_count[s];
            for (uint32_t i = 0; i < cnt; i++) {
                const gs_ac_trans *t = &trans_data[off + i];
                uint32_t ns = (uint32_t)t->next;
                if (ns >= 65535u) {
                    gs_ac_free(ac);
                    return gs_set_error(GS_ERR_INVALID, "AC state index exceeds dense u16 plane");
                }
                size_t idx = s * HOT_ROW_STRIDE + t->byte;
                ac->dense_next[idx] = (uint16_t)(ns + 1u);
                if (ac->primary_term[ns]) ac->dense_term[idx >> 6] |= 1ull << (idx & 63);
            }
        }
        for (size_t s = 1; s < n_states; s++) {
            if (trans_count[s] == 1) {
                const gs_ac_trans *t = &trans_data[trans_start[s]];
                uint32_t ns = (uint32_t)t->next;
                uint32_t packed = (ns << 1) | (ac->primary_term[ns] ? 1u : 0u);
                ac->compact_single[s] = ((uint64_t)packed << 16) | ((uint64_t)t->byte + 1u);
            }
        }
    }

    /* 2-byte root shortcut table (root2) */
    {
        int ok = 1;
        int32_t *r2 = (int32_t *)gs_aligned_alloc(sizeof(int32_t) * 65536u, GS_HUGE_PAGE_ALIGN, 0);
        if (!r2) { gs_ac_free(ac); return GS_ERR_NOMEM; }
        for (uint32_t b = 0; b < 256u && ok; b++) {
            uint16_t n1 = ac->dense_next[b];
            uint32_t ns1 = n1 ? (uint32_t)n1 - 1u : 0u;
            if (ns1 == 0 || (size_t)ns1 >= (size_t)ac->dense_hot_threshold ||
                ac->primary_term[ns1] != ((b << 16) | 1u)) {
                ok = 0;
                break;
            }
            size_t base1 = (size_t)ns1 * HOT_ROW_STRIDE;
            for (uint32_t c = 0; c < 256u; c++) {
                size_t idx = base1 + c;
                uint16_t n = ac->dense_next[idx];
                uint32_t ns = n ? (uint32_t)n - 1u : 0u;
                uint32_t term = (uint32_t)((ac->dense_term[idx >> 6] >> (idx & 63)) & 1ull);
                r2[b * 256u + c] = ns ? (int32_t)((ns << 1) | term) : 0;
            }
        }
        if (ok) { ac->root2 = r2; ac->root2_valid = 1; }
        else { gs_aligned_free(r2); ac->root2 = NULL; ac->root2_valid = 0; }
    }

    /* Double-array trie (cold-state O(1) lookup) */
    {
        int r = build_dat(ac);
        if (r != GS_OK) { gs_ac_free(ac); return r; }
    }

    /* Multi-lane cell table (single dependent load per byte) */
    if (ac->root2_valid && ac->alpha_size == 256 && ac->dat_base) {
        uint8_t *tl = (uint8_t *)calloc(65536u, 1);
        if (!tl) { gs_ac_free(ac); return GS_ERR_NOMEM; }
        int lane_ok = 1;
        for (size_t s = 0; s < n_states; s++) {
            uint32_t pt = ac->primary_term[s];
            if (!pt) continue;
            int depth = states[s].depth;
            if (depth <= 0 || depth > (int)LANE_MAX_TOKEN_LEN) { lane_ok = 0; break; }
            tl[pt >> 16] = (uint8_t)depth;
        }
        uint32_t *bases = (uint32_t *)calloc(n_states, sizeof(uint32_t));
        if (!bases) { free(tl); gs_ac_free(ac); return GS_ERR_NOMEM; }
        uint32_t max_base = 0;
        for (size_t s = 0; s < n_states; s++) {
            int32_t b = ac->dat_base[s];
            bases[s] = b > 0 ? (uint32_t)b : 0u;
            if (bases[s] > max_base) max_base = bases[s];
        }
        /* Shift all bases down by the root base (always 1) so the root row
         * starts at offset 0.  The guard row at the end is the dead-end
         * sentinel for states without outgoing trie edges. */
        uint64_t len = (uint64_t)max_base + 256u + 1u;
        if (lane_ok && len < LANE_BASE_LIMIT && bases[0] == 1u) {
            uint32_t guard = max_base + 255u;
            uint64_t slen = (uint64_t)guard + 256u;
            uint64_t *cell = (uint64_t *)gs_aligned_alloc_filled_u64((size_t)slen, LANE_EMPTY_CHECK << 40);
            if (!cell) { free(bases); free(tl); gs_ac_free(ac); return GS_ERR_NOMEM; }
            for (size_t s = 0; s < n_states; s++) {
                uint32_t b = bases[s];
                if (!b) continue;
                uint32_t sb = b - 1u;
                uint32_t off = trans_start[s], cnt = trans_count[s];
                for (uint32_t j = 0; j < cnt; j++) {
                    const gs_ac_trans *t = &trans_data[off + j];
                    uint32_t ns = (uint32_t)t->next;
                    uint32_t nb = bases[ns];
                    uint64_t next_base = nb ? (uint64_t)(nb - 1u) : (uint64_t)guard;
                    uint32_t pt = ac->primary_term[ns];
                    uint64_t term = pt != 0 ? 1ull : 0ull;
                    uint64_t token = pt >> 16;
                    cell[(size_t)sb + t->byte] = ((uint64_t)sb << 40) | (next_base << 17) | (term << 16) | token;
                }
            }
            ac->lane_cell = cell;
            ac->lane_len = (size_t)slen;
            ac->lane_root = 0;
            ac->lane_tok_len = tl;
            tl = NULL;
        }
        free(bases);
        free(tl);
    }

    d->ac = ac;
    return GS_OK;
}

int gs_build_ac(gs_dict *d, uint32_t hot_override) {
    if (!d) return GS_ERR_INVALID;
    if (d->ac) { gs_ac_free(d->ac); d->ac = NULL; }
    return build_ac_from_dict(d, hot_override);
}

int gs_dict_compile_ac(gs_dict *d) {
    if (!d) return GS_ERR_INVALID;
    if (gs_is_passthrough(d)) return GS_OK;
    return gs_build_ac(d, 0);
}

void gs_ac_free(gs_ac *ac) {
    if (!ac) return;
    free(ac->states);
    free(ac->trans_start);
    free(ac->trans_count);
    free(ac->trans_data);
    gs_aligned_free(ac->dense_next);
    gs_aligned_free(ac->dense_term);
    gs_aligned_free(ac->compact_single);
    gs_aligned_free(ac->root2);
    gs_aligned_free(ac->primary_term);
    free(ac->dat_base);
    free(ac->dat_cell);
    gs_aligned_free(ac->lane_cell);
    free(ac->lane_tok_len);
    free(ac);
}

/* ---------------- multi-lane greedy tokenizer ---------------- */

typedef struct {
    size_t i;
    size_t base;
    uint64_t best;
} gs_lane;

GS_ALWAYS_INLINE size_t lane_pos(const gs_lane *l) { return l->i; }

GS_ALWAYS_INLINE gs_lane lane_at(size_t pos) {
    gs_lane l;
    l.i = pos;
    l.base = 0;
    l.best = ((uint64_t)pos) << 16;
    return l;
}

GS_ALWAYS_INLINE int lane_step(gs_lane *l, const uint64_t *GS_RESTRICT cells,
                               const uint8_t *GS_RESTRICT input,
                               size_t n, uint16_t *tok) {
    if (l->i < n) {
        size_t byte = input[l->i];
        uint64_t c = cells[l->base + byte];
        if ((c >> 40) == l->base) {
            l->i++;
            l->base = (size_t)((c >> 17) & 0x7fffffull);
            if (c & 0x10000ull) l->best = ((uint64_t)l->i << 16) | (c & 0xffffull);
            return 0;
        }
    }
    l->i = (size_t)(l->best >> 16);
    l->base = 0;
    *tok = (uint16_t)(l->best & 0xffffull);
    return 1;
}

/* Branch-free dead-end-fused step.  The root row is at cells[0..255]. */
GS_ALWAYS_INLINE size_t lane_step_fast(gs_lane *l, const uint64_t *GS_RESTRICT cells,
                                       const uint8_t *GS_RESTRICT input,
                                       uint16_t *tok_out) {
    size_t byte = input[l->i];
    uint64_t c = cells[l->base + byte];
    int hit = ((c >> 40) == l->base);

    size_t token_end = (size_t)(l->best >> 16);
    *tok_out = (uint16_t)(l->best & 0xffffull);
    size_t rbyte = input[token_end];
    uint64_t r = cells[rbyte];

    size_t i_hit = l->i + 1u;
    size_t base_hit = (size_t)((c >> 17) & 0x7fffffull);
    uint64_t cand = ((uint64_t)i_hit << 16) | (c & 0xffffull);
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__ILP32__)
    /* Keep the three miss selections on a single flags dependency. GCC
     * otherwise emits unpredictable branches for equivalent ternaries. */
    uint64_t best = l->best;
    size_t miss = token_end + 1;
    uint64_t fallback = (miss << 16) | (uint16_t)r;
    uint64_t parent = c >> 40;
    __asm__("test {$65536, %[cell]|%[cell], 65536}\n\t"
            "cmovnz {%[cand], %[best]|%[best], %[cand]}\n\t"
            "cmp {%[parent], %[base]|%[base], %[parent]}\n\t"
            "cmovne {%[root], %[cell]|%[cell], %[root]}\n\t"
            "cmovne {%[miss], %[pos]|%[pos], %[miss]}\n\t"
            "cmovne {%[fallback], %[best]|%[best], %[fallback]}"
            : [cell] "+&r"(c), [pos] "+&r"(i_hit), [best] "+&r"(best)
            : [cand] "r"(cand), [parent] "r"(parent), [base] "r"(l->base),
              [root] "r"(r), [miss] "r"(miss), [fallback] "r"(fallback)
            : "cc");
    l->i = i_hit;
    l->base = (c >> 17) & 0x7fffffull;
    l->best = best;
#else
    uint64_t term = 0ull - (uint64_t)((c & 0x10000ull) != 0);
    uint64_t best_hit = (l->best & ~term) | (cand & term);

    size_t i_miss = token_end + 1u;
    size_t base_miss = (size_t)((r >> 17) & 0x7fffffull);
    uint64_t best_miss = ((uint64_t)i_miss << 16) | (r & 0xffffull);

    uint64_t m = 0ull - (uint64_t)hit;
    l->i = (size_t)(((uint64_t)i_hit & m) | ((uint64_t)i_miss & ~m));
    l->base = (size_t)(((uint64_t)base_hit & m) | ((uint64_t)base_miss & ~m));
    l->best = (best_hit & m) | (best_miss & ~m);
#endif
    return (size_t)(!hit);
}

/*
 * Extracted plain non-inlined function so (i, base, best, w0, w1, stop0, stop1,
 * in_ptr, root_row) stay register-resident without spilling.
 */
static GS_NOINLINE void lane_interleave(
    const uint64_t *GS_RESTRICT cells,
    const uint8_t *GS_RESTRICT input, size_t n,
    uint16_t *w0_start, uint16_t *w1_start,
    gs_lane *l0_out, gs_lane *l1_out,
    uint16_t **w0_out, uint16_t **w1_out) {
    size_t split1 = n / LANES;
    size_t stop1 = (n > LANE_TAIL) ? (n - LANE_TAIL) : 0;
    gs_lane l0 = lane_at(0);
    gs_lane l1 = lane_at(split1);
    uint16_t *w0 = w0_start;
    uint16_t *w1 = w1_start;

    for (;;) {
        uint16_t t0, t1;
        size_t e0 = lane_step_fast(&l0, cells, input, &t0);
        gs_wr16((uint8_t *)w0, t0);
        w0 += e0;
        size_t e1 = lane_step_fast(&l1, cells, input, &t1);
        gs_wr16((uint8_t *)w1, t1);
        w1 += e1;
        if (lane_pos(&l0) >= split1 || lane_pos(&l1) >= stop1) break;
    }
    while (!(l0.base == 0 && lane_pos(&l0) >= split1)) {
        uint16_t tok;
        if (lane_step(&l0, cells, input, n, &tok)) {
            gs_wr16((uint8_t *)w0, tok);
            w0++;
        }
    }
    while (!(l1.base == 0 && lane_pos(&l1) >= n)) {
        uint16_t tok;
        if (lane_step(&l1, cells, input, n, &tok)) {
            gs_wr16((uint8_t *)w1, tok);
            w1++;
        }
    }
    *l0_out = l0;
    *l1_out = l1;
    *w0_out = w0;
    *w1_out = w1;
}

static GS_NOINLINE void lane_interleave_chunks(
    const uint64_t *GS_RESTRICT cells,
    const uint8_t *GS_RESTRICT p0, const uint8_t *GS_RESTRICT p1, size_t n,
    uint16_t *w0_start, uint16_t *w1_start,
    size_t *c0_out, size_t *c1_out) {
    gs_lane l0 = lane_at(0);
    gs_lane l1 = lane_at(0);
    uint16_t *w0 = w0_start;
    uint16_t *w1 = w1_start;

    for (;;) {
        uint16_t t0, t1;
        size_t e0 = lane_step_fast(&l0, cells, p0, &t0);
        gs_wr16((uint8_t *)w0, t0);
        w0 += e0;
        size_t e1 = lane_step_fast(&l1, cells, p1, &t1);
        gs_wr16((uint8_t *)w1, t1);
        w1 += e1;
        if (lane_pos(&l0) >= n || lane_pos(&l1) >= n) break;
    }
    while (!(l0.base == 0 && lane_pos(&l0) >= n)) {
        uint16_t tok;
        if (lane_step(&l0, cells, p0, n, &tok)) {
            gs_wr16((uint8_t *)w0, tok);
            w0++;
        }
    }
    while (!(l1.base == 0 && lane_pos(&l1) >= n)) {
        uint16_t tok;
        if (lane_step(&l1, cells, p1, n, &tok)) {
            gs_wr16((uint8_t *)w1, tok);
            w1++;
        }
    }
    *c0_out = (size_t)(w0 - w0_start);
    *c1_out = (size_t)(w1 - w1_start);
}

static GS_THREAD_LOCAL uint16_t *g_lane_scratch = NULL;
static GS_THREAD_LOCAL size_t g_lane_scratch_cap = 0;

static uint16_t *lane_scratch_get(size_t need) {
    if (g_lane_scratch_cap < need) {
        size_t nc = need ? need : 1u;
        uint16_t *q = (uint16_t *)realloc(g_lane_scratch, sizeof(uint16_t) * nc);
        if (!q) return NULL;
        g_lane_scratch = q;
        g_lane_scratch_cap = nc;
    }
    return g_lane_scratch;
}

static void join_tokens(const gs_ac *ac, const uint8_t *input, size_t len,
                        uint16_t *out, size_t *out_n, size_t dst_idx, size_t pos,
                        const uint16_t *out1, size_t w1n, size_t q) {
    /* Merge lane 1 into lane 0 output, aligning via lane_tok_len. */
    const uint8_t *tok_len = ac->lane_tok_len;
    const uint64_t *cells = ac->lane_cell;

    size_t idx = 0;
    while (pos <= len) {
        while (q < pos) {
            if (idx >= w1n) goto done;
            q += tok_len[out1[idx++]];
        }
        if (q == pos) {
            size_t rest = w1n - idx;
            if (rest) {
                memcpy(out + dst_idx, out1 + idx, rest * sizeof(uint16_t));
                dst_idx += rest;
            }
            break;
        }
        gs_lane l = lane_at(pos);
        uint16_t tok = 0;
        while (!lane_step(&l, cells, input, len, &tok)) {}
        gs_wr16((uint8_t *)(out + dst_idx), tok);
        dst_idx++;
        pos = lane_pos(&l);
    }
done:
    *out_n = dst_idx;
}

static GS_NOINLINE int greedy_lane_tokenise(const gs_ac *ac, const uint8_t *input, size_t len,
                                uint16_t *out, size_t *out_n) {
    if (!ac->lane_cell || !ac->lane_tok_len || len < LANE_MIN_INPUT)
        return 0;
    size_t split1 = len / LANES;
    size_t stop1 = (len > LANE_TAIL) ? (len - LANE_TAIL) : 0;
    if (stop1 <= split1) return 0;

    uint16_t *out1 = lane_scratch_get(len - split1);
    if (!out1) return 0;

    gs_lane l0, l1;
    uint16_t *w0_end = NULL, *w1_end = NULL;
    lane_interleave(ac->lane_cell, input, len,
                    out, out1, &l0, &l1, &w0_end, &w1_end);

    size_t dst_idx = (size_t)(w0_end - out);
    size_t w1n = (size_t)(w1_end - out1);

    join_tokens(ac, input, len, out, out_n, dst_idx, lane_pos(&l0), out1, w1n, split1);
    return 1;
}

#ifdef GS_PARALLEL_GREEDY
#include <pthread.h>
typedef struct {
    const gs_ac *ac;
    const uint8_t *input;
    size_t len;
    uint16_t *out;
    size_t count;
    int ok;
} lane_job;

static void *run_lane_job(void *arg) {
    lane_job *job = (lane_job *)arg;
    job->ok = greedy_lane_tokenise(job->ac, job->input, job->len, job->out, &job->count);
    free(g_lane_scratch);
    g_lane_scratch = NULL;
    g_lane_scratch_cap = 0;
    return NULL;
}

static int parallel_greedy(const gs_ac *ac, const uint8_t *input, size_t len,
                           uint16_t *out, size_t *out_n) {
    size_t split = len / 2;
    uint16_t *tmp = (uint16_t *)malloc((len - split) * sizeof(uint16_t));
    if (!tmp) return 0;
    lane_job job = {ac, input + split, len - split, tmp, 0, 0};
    pthread_t worker;
    if (pthread_create(&worker, NULL, run_lane_job, &job)) {
        free(tmp);
        return 0;
    }
    size_t n = 0, pos = split;
    int ok = greedy_lane_tokenise(ac, input, split, out, &n);
    pthread_join(worker, NULL);
    if (ok && job.ok) {
        /* Revisit every start that could have matched across the cut. */
        while (n && split - pos < LANE_MAX_TOKEN_LEN)
            pos -= ac->lane_tok_len[gs_rd16((const uint8_t *)(out + --n))];
        join_tokens(ac, input, len, out, out_n, n, pos, tmp, job.count, split);
    }
    free(tmp);
    return ok && job.ok;

}

#endif

/* ---------------- sparse dense-hot greedy walker ---------------- */

GS_ALWAYS_INLINE void dense_read_at(const uint16_t *GS_RESTRICT dense_next,
                                    const uint64_t *GS_RESTRICT term_base,
                                    size_t bit, uint8_t byte,
                                    int32_t *ns_out, int *term_out) {
    size_t idx = bit + (size_t)byte;
    *ns_out = (int32_t)dense_next[idx] - 1;
    *term_out = (int)((term_base[idx >> 6] >> (idx & 63)) & 1ull);
}

/* Exact mirror of AhoCorasick::sparse_tokenise_inner with singleton fast-forward,
   root2 2-byte shortcut, speculative 3rd byte, compact_single, DAT, dense rows. */
static GS_NOINLINE void sparse_greedy_tokenise(const gs_ac *GS_RESTRICT ac,
                                               const uint8_t *GS_RESTRICT input, size_t len,
                                               uint16_t *GS_RESTRICT out, size_t *out_n) {
    if (len == 0) { *out_n = 0; return; }

    const uint16_t *dense_next = ac->dense_next;
    const uint64_t *term_base0 = ac->dense_term;
    const uint64_t *compact_single = ac->compact_single;
    const uint32_t *primary = ac->primary_term;
    const uint8_t *singleton = ac->singleton;
    const int32_t *root2 = (ac->root2_valid && ac->root2 != NULL) ? ac->root2 : NULL;
    const size_t dense_thresh =
        (dense_next != NULL && term_base0 != NULL && ac->dense_hot_threshold > 0)
            ? (size_t)ac->dense_hot_threshold : 0;

    size_t bit = 0;
    size_t i = 0;
    size_t scan_start = 0;
    int32_t state = 0;
    int32_t best_token = -1;
    size_t best_end = 0;
    uint16_t *op = out;

#define GS_SET_STATE(ns_expr) do { \
    int32_t _ns = (ns_expr); \
    state = _ns; \
    bit = (size_t)_ns * HOT_ROW_STRIDE; \
} while (0)

#define GS_EMIT(tok_expr) do { \
    gs_wr16((uint8_t *)op, (uint16_t)(tok_expr)); \
    op++; \
} while (0)

    for (;;) {
        if (i >= len) {
            if (best_token != -1) {
                GS_EMIT(best_token);
                scan_start = best_end;
            } else {
                GS_EMIT(input[scan_start]);
                scan_start++;
            }
            if (scan_start >= len) break;
            i = scan_start;
            best_token = -1;
            best_end = scan_start;
            GS_SET_STATE(0);
            continue;
        }

        if (root2 != NULL && state == 0) {
            if (scan_start == i && singleton[input[i]]) {
                size_t j = i + 1u;
                while (j < len && singleton[input[j]]) j++;
                for (size_t k = i; k < j; k++) GS_EMIT(input[k]);
                scan_start = j;
                i = j;
                best_token = -1;
                best_end = j;
                GS_SET_STATE(0);
                if (i >= len) break;
            }
            if (i + 1u < len) {
                for (;;) {
                    int32_t v2 = root2[(size_t)input[i] * 256u + (size_t)input[i + 1u]];
                    int32_t ns2 = v2 >> 1;
                    if (ns2 > 0) {
                        GS_SET_STATE(ns2);
                        best_token = (int32_t)input[i];
                        best_end = i + 1u;
                        if (v2 & 1) {
                            best_token = (int32_t)(primary[state] >> 16);
                            best_end = i + 2u;
                        }
                        i += 2u;
                        break;
                    }
                    GS_EMIT(input[i]);
                    scan_start = i + 1u;
                    i = scan_start;
                    best_token = -1;
                    best_end = scan_start;
                    if (i + 1u >= len) break;
                }
            }
            if (i + 1u < len) continue;
        }

        if (i >= len) continue;

        if ((size_t)state < dense_thresh) {
            uint64_t compact = (state == 0) ? 0ull : compact_single[state];
            uint64_t key = (uint64_t)input[i] + 1ull;
            int32_t ns;
            int is_term;
            if (compact && (compact & 0xffffull) == key) {
                uint32_t v = (uint32_t)(compact >> 16);
                ns = (int32_t)(v >> 1);
                is_term = (int)(v & 1u);
            } else {
                dense_read_at(dense_next, term_base0, bit, input[i], &ns, &is_term);
            }
            if (ns > 0) {
                GS_SET_STATE(ns);
                i++;
                if (is_term) {
                    best_token = (int32_t)(primary[state] >> 16);
                    best_end = i;
                }
                /* Speculative 2nd byte */
                if (i < len && (size_t)state < dense_thresh) {
                    int32_t ns2; int is_term2;
                    dense_read_at(dense_next, term_base0, bit, input[i], &ns2, &is_term2);
                    if (ns2 > 0) {
                        GS_SET_STATE(ns2);
                        i++;
                        if (is_term2) {
                            best_token = (int32_t)(primary[state] >> 16);
                            best_end = i;
                        }
                        /* Speculative 3rd byte */
                        if (i < len && (size_t)state < dense_thresh) {
                            int32_t ns3; int is_term3;
                            dense_read_at(dense_next, term_base0, bit, input[i], &ns3, &is_term3);
                            if (ns3 > 0) {
                                GS_SET_STATE(ns3);
                                i++;
                                if (is_term3) {
                                    best_token = (int32_t)(primary[state] >> 16);
                                    best_end = i;
                                }
                                continue;
                            }
                        }
                        continue;
                    }
                }
                continue;
            }
        } else {
            uint64_t compact = compact_single[state];
            if (compact) {
                if ((compact & 0xffffull) == (uint64_t)input[i] + 1ull) {
                    uint32_t v = (uint32_t)(compact >> 16);
                    GS_SET_STATE((int32_t)(v >> 1));
                    i++;
                    if (v & 1u) {
                        best_token = (int32_t)(primary[state] >> 16);
                        best_end = i;
                    }
                    continue;
                }
            } else {
                int32_t ns = -1;
                const uint64_t *dat_cell = ac->dat_cell;
                if (dat_cell) {
                    const int32_t *dat_base = ac->dat_base;
                    const uint8_t *alpha_map = ac->alpha_map;
                    size_t idx = (size_t)(dat_base[state] + (int32_t)alpha_map[input[i]]);
                    if (idx < ac->dat_size) {
                        uint64_t c = dat_cell[idx];
                        if ((uint32_t)(c >> 32) == (uint32_t)state) ns = (int32_t)(uint32_t)c;
                    }
                } else {
                    (void)trans_find(ac, (uint32_t)state, input[i], &ns);
                }
                if (ns > 0) {
                    GS_SET_STATE(ns);
                    i++;
                    int32_t pt = primary[state];
                    if (pt) {
                        best_token = (int32_t)(pt >> 16);
                        best_end = i;
                    }
                    continue;
                }
            }
        }

        if (best_token != -1) {
            GS_EMIT(best_token);
            scan_start = best_end;
        } else {
            GS_EMIT(input[scan_start]);
            scan_start++;
        }
        i = scan_start;
        best_token = -1;
        best_end = scan_start;
        GS_SET_STATE(0);
    }

#undef GS_SET_STATE
#undef GS_EMIT
    *out_n = (size_t)(op - out);
}

static void greedy_tokenise(const gs_ac *ac, const uint8_t *input, size_t len,
                            uint16_t *out, size_t *out_n) {
#ifdef GS_PARALLEL_GREEDY
    if (len >= 262144 && ac->lane_cell && parallel_greedy(ac, input, len, out, out_n)) return;
#endif
    if (greedy_lane_tokenise(ac, input, len, out, out_n)) return;
    sparse_greedy_tokenise(ac, input, len, out, out_n);
}

size_t gs_ac_tokenise_into_packed(const gs_ac *ac, const uint8_t *input, size_t len,
                                  uint8_t *body) {
    if (!ac || !len) return 0;
    size_t n = 0;
    greedy_tokenise(ac, input, len, (uint16_t *)body, &n);
    return n;
}

/* ---------------- alternative token-cover search strategies ---------------- */

typedef void (*prefix_cb)(uint16_t token, size_t len, void *ctx);

GS_ALWAYS_INLINE void for_each_prefix(const gs_ac *ac, const uint8_t *input, size_t len,
                                      size_t pos, size_t max_len, prefix_cb cb, void *ctx) {
    size_t stop = (len - pos < max_len) ? len : (pos + max_len);
    int32_t state = 0;
    int found = 0;
    for (size_t i = pos; i < stop; i++) {
        state = gs_ac_direct_next(ac, state, input[i]);
        if (state < 0) break;
        size_t consumed = i - pos + 1u;
        const gs_ac_state *st = &ac->states[state];
        if (st->output >= 0 && (size_t)st->depth == consumed) {
            cb((uint16_t)st->output, consumed, ctx);
            found = 1;
        }
    }
    if (!found && pos < len) cb(input[pos], 1, ctx);
}

static size_t longest_prefix(const gs_ac *ac, const uint8_t *input, size_t len,
                             size_t pos, size_t max_len) {
    size_t stop = (len - pos < max_len) ? len : (pos + max_len);
    int32_t state = 0;
    size_t longest = 0;
    for (size_t i = pos; i < stop; i++) {
        state = gs_ac_direct_next(ac, state, input[i]);
        if (state < 0) break;
        size_t consumed = i - pos + 1u;
        const gs_ac_state *st = &ac->states[state];
        if (st->output >= 0 && (size_t)st->depth == consumed) longest = consumed;
    }
    return longest ? longest : 1u;
}

typedef struct {
    const gs_ac *ac;
    const uint8_t *input;
    size_t len;
    size_t max_depth;
    size_t horizon;
    uint16_t best_token;
    size_t best_len;
    size_t best_score;
    size_t pos;
    uint64_t *cache_keys;
    uint32_t *cache_vals;
    uint8_t *cache_evict;
} la_ctx;

static void la_visit(uint16_t token, size_t tlen, void *vctx) {
    la_ctx *c = (la_ctx *)vctx;
    size_t remaining = c->horizon > tlen ? c->horizon - tlen : 0;
    size_t next = 0;
    if (remaining > 0 && c->pos + tlen < c->len) {
        size_t target_pos = c->pos + tlen;
        size_t ml = remaining < c->max_depth ? remaining : c->max_depth;
        size_t set = target_pos & 63u;
        size_t way0 = set * 2u;
        size_t way1 = way0 + 1u;
        if (c->cache_keys[way0] == (uint64_t)target_pos) {
            next = (size_t)c->cache_vals[way0];
        } else if (c->cache_keys[way1] == (uint64_t)target_pos) {
            next = (size_t)c->cache_vals[way1];
        } else {
            next = longest_prefix(c->ac, c->input, c->len, target_pos, ml);
            size_t way = way0 + (size_t)c->cache_evict[set];
            c->cache_keys[way] = (uint64_t)target_pos;
            c->cache_vals[way] = (uint32_t)next;
            c->cache_evict[set] ^= 1u;
        }
    }
    size_t score = tlen + next;
    if (score > c->best_score || (score == c->best_score && tlen > c->best_len)) {
        c->best_score = score;
        c->best_token = token;
        c->best_len = tlen;
    }
}

static void lookahead_tokenise(const gs_ac *ac, const uint8_t *input, size_t len,
                               size_t lookahead, uint16_t *out, size_t *out_n) {
    size_t max_depth = (size_t)(ac->max_depth > 1 ? ac->max_depth : 1);
    size_t horizon = lookahead ? lookahead : 1u;
    uint64_t cache_keys[128];
    uint32_t cache_vals[128];
    uint8_t cache_evict[64];
    for (size_t k = 0; k < 128; k++) cache_keys[k] = UINT64_MAX;
    memset(cache_vals, 0, sizeof(cache_vals));
    memset(cache_evict, 0, sizeof(cache_evict));

    size_t on = 0, pos = 0;
    while (pos < len) {
        la_ctx c;
        c.ac = ac; c.input = input; c.len = len;
        c.max_depth = max_depth; c.horizon = horizon;
        c.best_token = input[pos]; c.best_len = 1; c.best_score = 1;
        c.pos = pos;
        c.cache_keys = cache_keys; c.cache_vals = cache_vals; c.cache_evict = cache_evict;
        for_each_prefix(ac, input, len, pos, max_depth, la_visit, &c);
        out[on++] = c.best_token;
        pos += c.best_len;
    }
    *out_n = on;
}

typedef enum { COST_TOKENS, COST_FREQUENCY, COST_CONTEXT } search_cost;

GS_ALWAYS_INLINE uint64_t search_edge_cost(search_cost cost, uint16_t prev, uint16_t tok, int has_prev) {
    switch (cost) {
        case COST_TOKENS: return 1;
        case COST_FREQUENCY: return 1024ull + (uint64_t)gs_ilog2_u32((uint32_t)tok + 2u) * 48ull;
        case COST_CONTEXT: {
            uint64_t rank = 1024ull + (uint64_t)gs_ilog2_u32((uint32_t)tok + 2u) * 40ull;
            if (has_prev) {
                uint32_t diff = (uint32_t)(prev > tok ? prev - tok : tok - prev);
                rank += (uint64_t)gs_ilog2_u32(diff + 1u) * 24ull;
            }
            return rank;
        }
    }
    return 1;
}

typedef struct {
    uint64_t score;
    uint32_t prev_pos;
    uint8_t prev_lane;
    uint16_t token;
} search_node;

static GS_THREAD_LOCAL search_node *g_search_arena = NULL;
static GS_THREAD_LOCAL size_t g_search_arena_cap = 0;

static search_node *search_arena_get(size_t count) {
    if (g_search_arena_cap < count) {
        size_t nc = g_search_arena_cap ? g_search_arena_cap : 1024u;
        while (nc < count) nc *= 2u;
        search_node *q = (search_node *)realloc(g_search_arena, nc * sizeof(search_node));
        if (!q) return NULL;
        g_search_arena = q;
        g_search_arena_cap = nc;
    }
    for (size_t i = 0; i < count; i++) {
        g_search_arena[i].score = UINT64_MAX;
        g_search_arena[i].prev_pos = 0;
        g_search_arena[i].prev_lane = 0;
        g_search_arena[i].token = 0;
    }
    return g_search_arena;
}

typedef struct {
    search_node *nodes;
    size_t width;
    uint64_t score;
    uint32_t pos;
    uint8_t lane;
    uint16_t prev_token;
    int has_prev;
    search_cost cost;
} dp_visit_ctx;

static void dp_visit(uint16_t token, size_t tlen, void *vctx) {
    dp_visit_ctx *c = (dp_visit_ctx *)vctx;
    size_t end = (size_t)c->pos + tlen;
    uint64_t add = search_edge_cost(c->cost, c->prev_token, token, c->has_prev);
    uint64_t score = (c->score > UINT64_MAX - add) ? UINT64_MAX : (c->score + add);
    search_node *base = c->nodes + end * c->width;
    size_t at = c->width;
    for (size_t lane = 0; lane < c->width; lane++) {
        if (score < base[lane].score) { at = lane; break; }
    }
    if (at == c->width) return;
    for (size_t lane = c->width - 1u; lane > at; lane--) base[lane] = base[lane - 1u];
    base[at].score = score;
    base[at].prev_pos = c->pos;
    base[at].prev_lane = c->lane;
    base[at].token = token;
}

static void search_block(const gs_ac *ac, const uint8_t *input, size_t len,
                         size_t width, search_cost cost, uint16_t *out, size_t *out_n) {
    if (!len) { *out_n = 0; return; }
    if (width < 1) width = 1;
    if (width > 8) width = 8;
    size_t node_count = (len + 1u) * width;
    search_node *nodes = search_arena_get(node_count);
    if (!nodes) { *out_n = 0; return; }
    nodes[0].score = 0;
    size_t max_depth = (size_t)(ac->max_depth > 1 ? ac->max_depth : 1);
    for (size_t pos = 0; pos < len; pos++) {
        for (size_t lane = 0; lane < width; lane++) {
            search_node cur = nodes[pos * width + lane];
            if (cur.score == UINT64_MAX) break;
            dp_visit_ctx c;
            c.nodes = nodes; c.width = width; c.score = cur.score;
            c.pos = (uint32_t)pos; c.lane = (uint8_t)lane;
            c.prev_token = cur.token; c.has_prev = (pos != 0); c.cost = cost;
            for_each_prefix(ac, input, len, pos, max_depth, dp_visit, &c);
        }
    }
    size_t rn = 0;
    size_t pos = len, lane = 0;
    while (pos > 0) {
        search_node node = nodes[pos * width + lane];
        out[rn++] = node.token;
        pos = node.prev_pos;
        lane = node.prev_lane;
    }
    for (size_t a = 0, b = rn; a + 1 < b; ) {
        b--;
        uint16_t t = out[a];
        out[a] = out[b];
        out[b] = t;
        a++;
    }
    *out_n = rn;
}

static void search_chunked(const gs_ac *ac, const uint8_t *input, size_t len,
                           size_t block_bytes, size_t width, search_cost cost,
                           uint16_t *out, size_t *out_n) {
    size_t md = (size_t)(ac->max_depth > 1 ? ac->max_depth : 1);
    if (block_bytes < md) block_bytes = md;
    size_t on = 0, pos = 0;
    while (pos < len) {
        size_t blen = (len - pos < block_bytes) ? (len - pos) : block_bytes;
        size_t tn = 0;
        search_block(ac, input + pos, blen, width, cost, out + on, &tn);
        on += tn;
        pos += blen;
    }
    *out_n = on;
}

static void tokenise_ac_u16(const gs_ac *ac, const uint8_t *input, size_t len,
                            const gs_tokenize_options *opt,
                            uint16_t *out, size_t *out_n) {
    gs_tokenize_options o = opt ? *opt : (gs_tokenize_options){ GS_STRATEGY_GREEDY, 0, 1 };
    if (!len) { *out_n = 0; return; }
    if (o.strategy == GS_STRATEGY_GREEDY && o.lookahead == 0) {
        greedy_tokenise(ac, input, len, out, out_n);
    } else if (o.strategy == GS_STRATEGY_GREEDY) {
        lookahead_tokenise(ac, input, len, o.lookahead, out, out_n);
    } else if (o.strategy == GS_STRATEGY_BACKTRACK) {
        search_chunked(ac, input, len, o.lookahead > 64 ? o.lookahead : 64, 1, COST_TOKENS, out, out_n);
    } else if (o.strategy == GS_STRATEGY_MINIMAL) {
        search_block(ac, input, len, 1, COST_TOKENS, out, out_n);
    } else if (o.strategy == GS_STRATEGY_WEIGHTED) {
        search_block(ac, input, len, 1, COST_FREQUENCY, out, out_n);
    } else if (o.strategy == GS_STRATEGY_CONTEXT) {
        size_t w = o.beam_width > 2 ? o.beam_width : 2;
        search_block(ac, input, len, w, COST_CONTEXT, out, out_n);
    } else {
        size_t w = o.beam_width >= 1 ? o.beam_width : 1;
        search_chunked(ac, input, len, 64u * 1024u, w, COST_CONTEXT, out, out_n);
    }
}

size_t gs_ac_tokenise_to_u16(const gs_dict *d, const uint8_t *input, size_t len,
                             const gs_tokenize_options *opt,
                             uint16_t *out, size_t out_cap) {
    if (!d || !len || out_cap == 0) return 0;
    if (gs_is_passthrough(d)) {
        size_t n = len < out_cap ? len : out_cap;
        for (size_t i = 0; i < n; i++) out[i] = input[i];
        return n;
    }
    if (!d->ac) return 0;
    if (out_cap >= len) {
        size_t n = 0;
        tokenise_ac_u16(d->ac, input, len, opt, out, &n);
        return n;
    }
    uint16_t *tmp = (uint16_t *)malloc(sizeof(uint16_t) * len);
    if (!tmp) return 0;
    size_t n = 0;
    tokenise_ac_u16(d->ac, input, len, opt, tmp, &n);
    size_t cp = n < out_cap ? n : out_cap;
    if (cp) memcpy(out, tmp, cp * sizeof(uint16_t));
    free(tmp);
    return cp;
}

static int encode_u16_alloc_internal(const gs_dict *d, const uint8_t *in, size_t len,
                                     const gs_tokenize_options *opt,
                                     uint16_t **out, size_t *out_len) {
    *out = NULL;
    *out_len = 0;
    if (len > GS_MAX_ENCODE_BYTES)
        return gs_set_error(GS_ERR_INVALID, "input length exceeds MAX_ENCODE_BYTES");
    if (!len) return GS_OK;
    uint16_t *buf = (uint16_t *)malloc(sizeof(uint16_t) * len);
    if (!buf) return GS_ERR_NOMEM;
    size_t n = 0;
    if (gs_is_passthrough(d)) {
        for (size_t i = 0; i < len; i++) buf[i] = in[i];
        n = len;
    } else {
        if (!d->ac) { free(buf); return gs_set_error(GS_ERR_INVALID, "Aho-Corasick automaton not compiled"); }
        tokenise_ac_u16(d->ac, in, len, opt, buf, &n);
    }
    *out = buf;
    *out_len = n;
    return GS_OK;
}

int gs_encode_u16_alloc(const gs_dict *d, const uint8_t *in, size_t len,
                        const gs_tokenize_options *opts,
                        uint16_t **out, size_t *out_len) {
    if (!d || !out || !out_len) return GS_ERR_INVALID;
    return encode_u16_alloc_internal(d, in, len, opts, out, out_len);
}

int gs_encode_u16(const gs_dict *d, const uint8_t *in, size_t len,
                  const gs_tokenize_options *opts,
                  uint16_t *out, size_t out_cap, size_t *out_len) {
    if (!d) return GS_ERR_INVALID;
    if (len > GS_MAX_ENCODE_BYTES)
        return gs_set_error(GS_ERR_INVALID, "input length exceeds MAX_ENCODE_BYTES");
    if (!len) { if (out_len) *out_len = 0; return GS_OK; }
    if (out_cap >= len) {
        if (gs_is_passthrough(d)) {
            for (size_t i = 0; i < len; i++) out[i] = in[i];
            if (out_len) *out_len = len;
            return GS_OK;
        }
        if (!d->ac) return gs_set_error(GS_ERR_INVALID, "Aho-Corasick automaton not compiled");
        size_t n = 0;
        tokenise_ac_u16(d->ac, in, len, opts, out, &n);
        if (out_len) *out_len = n;
        return GS_OK;
    }
    uint16_t *tmp = NULL;
    size_t n = 0;
    int r = encode_u16_alloc_internal(d, in, len, opts, &tmp, &n);
    if (r != GS_OK) return r;
    if (out_len) *out_len = n;
    if (n > out_cap) { free(tmp); return gs_set_error(GS_ERR_INVALID, "output buffer too small"); }
    if (n) memcpy(out, tmp, n * sizeof(uint16_t));
    free(tmp);
    return GS_OK;
}

int gs_encode_u32_alloc(const gs_dict *d, const uint8_t *in, size_t len,
                        uint32_t **out, size_t *out_len) {
    if (!out || !out_len) return GS_ERR_INVALID;
    *out = NULL;
    *out_len = 0;
    uint16_t *tmp = NULL;
    size_t n = 0;
    int r = encode_u16_alloc_internal(d, in, len, NULL, &tmp, &n);
    if (r != GS_OK) return r;
    uint32_t *res = (uint32_t *)malloc(sizeof(uint32_t) * (n ? n : 1u));
    if (!res) { free(tmp); return GS_ERR_NOMEM; }
    for (size_t i = 0; i < n; i++) res[i] = tmp[i];
    free(tmp);
    *out = res;
    *out_len = n;
    return GS_OK;
}

int gs_encode_u32(const gs_dict *d, const uint8_t *in, size_t len,
                  uint32_t *out, size_t out_cap, size_t *out_len) {
    uint32_t *tmp = NULL;
    size_t n = 0;
    int r = gs_encode_u32_alloc(d, in, len, &tmp, &n);
    if (r != GS_OK) return r;
    if (out_len) *out_len = n;
    if (n > out_cap) { free(tmp); return gs_set_error(GS_ERR_INVALID, "output buffer too small"); }
    if (n) memcpy(out, tmp, n * sizeof(uint32_t));
    free(tmp);
    return GS_OK;
}

/* 2-lane interleaved batched chunk tokenization (exact mirror of tokenise_append_u16_batched). */
int gs_encode_u16_batched(const gs_dict *d, const gs_chunk *chunks, size_t n_chunks,
                          const gs_tokenize_options *opts,
                          uint16_t *out, size_t out_cap, size_t *out_len,
                          size_t *counts, size_t counts_cap) {
    if (!d) return GS_ERR_INVALID;
    if (out_len) *out_len = 0;
    if (n_chunks == 0) return GS_OK;
    for (size_t i = 0; i < n_chunks; i++) {
        if (chunks[i].len > GS_MAX_ENCODE_BYTES)
            return gs_set_error(GS_ERR_INVALID, "chunk too long");
    }
    if (gs_is_passthrough(d)) {
        size_t on = 0;
        for (size_t i = 0; i < n_chunks; i++) {
            size_t cl = chunks[i].len;
            if (on + cl > out_cap) return gs_set_error(GS_ERR_INVALID, "output buffer too small");
            for (size_t k = 0; k < cl; k++) out[on + k] = chunks[i].data[k];
            on += cl;
            if (counts && i < counts_cap) counts[i] = cl;
        }
        if (out_len) *out_len = on;
        return GS_OK;
    }
    if (!d->ac) return gs_set_error(GS_ERR_INVALID, "Aho-Corasick automaton not compiled");

    gs_tokenize_options o = opts ? *opts : (gs_tokenize_options){ GS_STRATEGY_GREEDY, 0, 1 };
    const gs_ac *ac = d->ac;
    int can_lane = (o.strategy == GS_STRATEGY_GREEDY && o.lookahead == 0 &&
                    ac->lane_cell != NULL);
    size_t on = 0;
    size_t i = 0;
    if (can_lane) {
        size_t max_len = 0;
        for (size_t k = 0; k < n_chunks; k++) if (chunks[k].len > max_len) max_len = chunks[k].len;
        while (i + 2u <= n_chunks) {
            size_t n0 = chunks[i].len, n1 = chunks[i + 1].len;
            if (n0 > 0 && n0 == n1 && on + n0 * 2u <= out_cap) {
                uint16_t *scratch = lane_scratch_get(n1);
                if (scratch) {
                    size_t c0 = 0, c1 = 0;
                    lane_interleave_chunks(ac->lane_cell,
                                           chunks[i].data, chunks[i + 1].data, n0,
                                           out + on, scratch, &c0, &c1);
                    memcpy(out + on + c0, scratch, c1 * sizeof(uint16_t));
                    if (counts && i < counts_cap) counts[i] = c0;
                    if (counts && i + 1 < counts_cap) counts[i + 1] = c1;
                    on += c0 + c1;
                    i += 2u;
                    continue;
                }
            }
            break;
        }
    }
    for (; i < n_chunks; i++) {
        size_t cl = chunks[i].len;
        if (cl == 0) {
            if (counts && i < counts_cap) counts[i] = 0;
            continue;
        }
        size_t tn = 0;
        if (out_cap - on >= cl) {
            tokenise_ac_u16(ac, chunks[i].data, cl, &o, out + on, &tn);
        } else {
            uint16_t *tmp = (uint16_t *)malloc(sizeof(uint16_t) * cl);
            if (!tmp) return GS_ERR_NOMEM;
            tokenise_ac_u16(ac, chunks[i].data, cl, &o, tmp, &tn);
            if (on + tn > out_cap) { free(tmp); return gs_set_error(GS_ERR_INVALID, "output buffer too small"); }
            memcpy(out + on, tmp, tn * sizeof(uint16_t));
            free(tmp);
        }
        on += tn;
        if (counts && i < counts_cap) counts[i] = tn;
    }
    if (out_len) *out_len = on;
    return GS_OK;
}

double gs_dict_score(const gs_dict *d, const uint8_t *sample, size_t len) {
    if (!d || (!sample && len > 0)) {
        gs_set_error(GS_ERR_INVALID, "invalid score arguments");
        return NAN;
    }
    if (len == 0) return 0.0;
    uint16_t *tok = NULL;
    size_t nt = 0;
    if (gs_encode_u16_alloc(d, sample, len, NULL, &tok, &nt) != GS_OK) return NAN;
    free(tok);
    return (double)nt / (double)len;
}
