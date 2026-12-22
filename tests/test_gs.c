#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "greedyspeedy.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#endif

static int failures = 0;
static int checks = 0;
#define CHECK(cond) do { \
    checks++; \
    if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
} while (0)

static const char *kText =
    "the quick brown fox jumps over the lazy dog. the quick brown fox. banana bandana ananas";

static void roundtrip_and_pack(const gs_dict *d, const uint8_t *data, size_t len,
                               const gs_tokenize_options *opts) {
    uint16_t *tok = NULL;
    size_t nt = 0;
    int r = gs_encode_u16_alloc(d, data, len, opts, &tok, &nt);
    CHECK(r == GS_OK);
    if (r != GS_OK) return;
    if (len > 0) CHECK(nt > 0);
    uint8_t *dec = NULL;
    size_t dn = 0;
    CHECK(gs_decode_tokens(d, tok, nt, (int64_t)len, &dec, &dn) == GS_OK);
    CHECK(dn == len && (len == 0 || memcmp(dec, data, len) == 0));
    free(dec);

    uint8_t modes[] = { 0xff, 0x00, 0x02, 0x03, 0x10 };
    for (size_t mi = 0; mi < sizeof(modes); mi++) {
        uint8_t *pk = NULL;
        size_t pkl = 0;
        CHECK(gs_pack_u16(d, tok, nt, modes[mi], &pk, &pkl) == GS_OK);
        if (pkl == 0) { free(pk); continue; }
        uint16_t *un = NULL;
        size_t unn = 0;
        CHECK(gs_unpack_u16(d, pk, pkl, &un, &unn) == GS_OK);
        CHECK(unn == nt && (nt == 0 || memcmp(un, tok, nt * sizeof(uint16_t)) == 0));
        free(un);
        uint8_t *pd = NULL;
        size_t pdn = 0;
        CHECK(gs_decode_packed(d, pk, pkl, (int64_t)len, &pd, &pdn) == GS_OK);
        CHECK(pdn == len && (len == 0 || memcmp(pd, data, len) == 0));
        free(pd);
        uint8_t *into = (uint8_t *)malloc(len + GS_DECODE_HEADROOM + 1);
        CHECK(into != NULL);
        CHECK(gs_decode_packed_into(d, pk, pkl, into, len + GS_DECODE_HEADROOM, len) == GS_OK);
        CHECK(len == 0 || memcmp(into, data, len) == 0);
        free(into);
        free(pk);
    }
    free(tok);
}

/* ---------------------------------------------------------------- */

static void test_sha256(void) {
    uint8_t h[32];
    gs_sha256((const uint8_t *)"abc", 3, h);
    static const uint8_t want_abc[32] = {
        0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,
        0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad
    };
    CHECK(memcmp(h, want_abc, 32) == 0);
    gs_sha256((const uint8_t *)"", 0, h);
    static const uint8_t want_empty[32] = {
        0xe3,0xb0,0xc4,0x42,0x98,0xfc,0x1c,0x14,0x9a,0xfb,0xf4,0xc8,0x99,0x6f,0xb9,0x24,
        0x27,0xae,0x41,0xe4,0x64,0x9b,0x93,0x4c,0xa4,0x95,0x99,0x1b,0x78,0x52,0xb8,0x55
    };
    CHECK(memcmp(h, want_empty, 32) == 0);
}

static void test_passthrough_dict(void) {
    gs_dict *d = NULL;
    CHECK(gs_dict_passthrough(&d) == GS_OK);
    if (!d) return;
    CHECK(gs_is_passthrough(d));
    CHECK(gs_dict_validate(d) == GS_OK);
    const char *s = "hello world\x00\xff";
    size_t slen = 13;
    uint16_t *tok = NULL; size_t nt = 0;
    CHECK(gs_encode_u16_alloc(d, (const uint8_t *)s, slen, NULL, &tok, &nt) == GS_OK);
    CHECK(nt == slen);
    if (nt == slen) for (size_t i = 0; i < nt; i++) CHECK(tok[i] == (uint8_t)s[i]);
    uint8_t *dec = NULL; size_t dn = 0;
    CHECK(gs_decode_tokens(d, tok, nt, (int64_t)slen, &dec, &dn) == GS_OK);
    CHECK(dn == slen && memcmp(dec, s, slen) == 0);
    uint8_t pbuf[16];
    CHECK(gs_decode_u16_into(d, tok, nt, pbuf, sizeof(pbuf), -1) == GS_OK);
    CHECK(memcmp(pbuf, s, slen) == 0);
    free(tok); free(dec);
    /* empty input roundtrip */
    CHECK(gs_encode_u16_alloc(d, (const uint8_t *)"", 0, NULL, &tok, &nt) == GS_OK);
    CHECK(nt == 0);
    free(tok);
    CHECK(gs_decode_tokens(d, NULL, 0, -1, &dec, &dn) == GS_OK);
    CHECK(dn == 0 && dec == NULL);
    roundtrip_and_pack(d, (const uint8_t *)s, slen, NULL);
    gs_dict_free(d);
}

static int build_mini_from_tokens(gs_dict **out, const char *name, int corrupt) {
    uint8_t bytes[256];
    gs_bytes toks[260];
    for (int i = 0; i < 256; i++) { bytes[i] = (uint8_t)i; toks[i].data = &bytes[i]; toks[i].len = 1; }
    static const char *t256 = "ab", *t257 = "cd", *t258 = "abcd", *t259 = "ef";
    toks[256] = (gs_bytes){ (const uint8_t *)t256, 2 };
    toks[257] = (gs_bytes){ (const uint8_t *)t257, 2 };
    toks[258] = (gs_bytes){ (const uint8_t *)(corrupt ? "abce" : t258), corrupt ? 4u : 4u };
    toks[259] = (gs_bytes){ (const uint8_t *)t259, 2 };
    gs_merge merges[4] = {
        { 0, 'a', 'b', 256 },
        { 1, 'c', 'd', 257 },
        { 2, 256, 257, 258 },
        { 3, 'e', 'f', 259 },
    };
    return gs_dict_from_tokens(name, toks, 260, merges, 4, NULL, 0, out);
}

static void test_in_memory_tokens_dict(void) {
    gs_dict *d = NULL;
    CHECK(build_mini_from_tokens(&d, "mini", 0) == GS_OK);
    if (!d) return;
    CHECK(!gs_is_passthrough(d));
    CHECK(gs_dict_validate(d) == GS_OK);
    CHECK(strcmp(d->name, "mini") == 0);
    CHECK(d->vocab_size == 260 && d->merge_count == 4);

    size_t tl = 0;
    const uint8_t *tb = gs_token_bytes(d, 258, &tl);
    CHECK(tb && tl == 4 && memcmp(tb, "abcd", 4) == 0);
    CHECK(gs_token_bytes(d, 260, &tl) == NULL && tl == 0);

    /* greedy longest-match tokenisation */
    uint16_t *tok = NULL; size_t nt = 0;
    CHECK(gs_encode_u16_alloc(d, (const uint8_t *)"abcdef", 6, NULL, &tok, &nt) == GS_OK);
    CHECK(nt == 2 && tok && tok[0] == 258 && tok[1] == 259);
    uint8_t *dec = NULL; size_t dn = 0;
    CHECK(gs_decode_tokens(d, tok, nt, -1, &dec, &dn) == GS_OK);
    CHECK(dn == 6 && memcmp(dec, "abcdef", 6) == 0);
    free(dec);
    /* u32 encode mirrors u16 */
    uint32_t *t32 = NULL; size_t n32 = 0;
    CHECK(gs_encode_u32_alloc(d, (const uint8_t *)"abcdef", 6, &t32, &n32) == GS_OK);
    CHECK(n32 == 2 && t32 && t32[0] == 258 && t32[1] == 259);
    free(t32);
    /* u32 decode mirrors u16 */
    uint32_t t32in[2] = { 258, 259 };
    CHECK(gs_decode_tokens_u32(d, t32in, 2, 6, &dec, &dn) == GS_OK);
    CHECK(dn == 6 && memcmp(dec, "abcdef", 6) == 0);
    free(dec);
    uint32_t tbad32[1] = { 70000 };
    CHECK(gs_decode_tokens_u32(d, tbad32, 1, -1, &dec, &dn) == GS_ERR_INVALID);

    /* into-slice decode: <= 0 expected_len derives the decoded length */
    uint8_t ibuf[32];
    memset(ibuf, 0, sizeof(ibuf));
    CHECK(gs_decode_u16_into(d, tok, nt, ibuf, sizeof(ibuf), -1) == GS_OK);
    CHECK(memcmp(ibuf, "abcdef", 6) == 0);
    CHECK(gs_decode_u16_into(d, tok, nt, ibuf, sizeof(ibuf), 0) == GS_OK);
    CHECK(memcmp(ibuf, "abcdef", 6) == 0);
    CHECK(gs_decode_u16_into(d, tok, nt, ibuf, sizeof(ibuf), 5) == GS_ERR_INVALID);
    CHECK(gs_decode_u16_into(d, tok, nt, ibuf, 4, -1) == GS_ERR_INVALID);
    for (size_t cap = 6; cap < 6 + GS_DECODE_HEADROOM; cap++)
        CHECK(gs_decode_u16_into(d, tok, nt, ibuf, cap, -1) == GS_ERR_INVALID);
    memset(ibuf, 0, sizeof(ibuf));
    CHECK(gs_decode_u16_into(d, tok, nt, ibuf, 6 + GS_DECODE_HEADROOM, -1) == GS_OK);
    CHECK(memcmp(ibuf, "abcdef", 6) == 0);
    CHECK(gs_decode_u16_into(d, tok, nt, ibuf, sizeof(ibuf), (int64_t)GS_MAX_DECODE_BYTES + 1) == GS_ERR_INVALID);

    /* caller-buffer encode, including capacity failure */
    uint16_t out[4];
    size_t on = 0;
    CHECK(gs_encode_u16(d, (const uint8_t *)"xabcdyef", 8, NULL, out, 4, &on) == GS_OK);
    CHECK(on == 4 && out[0] == 'x' && out[1] == 258 && out[2] == 'y' && out[3] == 259);
    CHECK(gs_encode_u16(d, (const uint8_t *)"abcdef", 6, NULL, out, 1, &on) == GS_ERR_INVALID);

    /* invalid token ids / size mismatches */
    uint16_t bad[2] = { 258, 999 };
    CHECK(gs_decode_tokens(d, bad, 2, -1, &dec, &dn) == GS_ERR_INVALID);
    CHECK(gs_decode_tokens(d, tok, nt, 5, &dec, &dn) == GS_ERR_INVALID);
    CHECK(gs_decode_tokens(d, tok, nt, -1, NULL, &dn) == GS_ERR_INVALID);
    free(tok);

    /* batched chunk tokenisation */
    gs_chunk chunks[2] = { { (const uint8_t *)"abcdef", 6 }, { (const uint8_t *)"xef", 3 } };
    uint16_t batch[8]; size_t bn = 0, counts[2] = { 0, 0 };
    CHECK(gs_encode_u16_batched(d, chunks, 2, NULL, batch, 8, &bn, counts, 2) == GS_OK);
    CHECK(bn == 4 && counts[0] == 2 && counts[1] == 2);
    CHECK(batch[0] == 258 && batch[1] == 259 && batch[2] == 'x' && batch[3] == 259);

    /* score = tokens / bytes */
    double sc = gs_dict_score(d, (const uint8_t *)"abcdef", 6);
    CHECK(fabs(sc - 2.0 / 6.0) < 1e-12);

    /* all strategies roundtrip and are internally consistent */
    gs_tokenize_options strategies[] = {
        { GS_STRATEGY_GREEDY, 0, 1 },
        { GS_STRATEGY_BACKTRACK, 4, 1 },
        { GS_STRATEGY_MINIMAL, 0, 1 },
        { GS_STRATEGY_WEIGHTED, 0, 1 },
        { GS_STRATEGY_CONTEXT, 0, 2 },
        { GS_STRATEGY_BEAM, 0, 4 },
    };
    for (size_t i = 0; i < sizeof(strategies) / sizeof(strategies[0]); i++) {
        roundtrip_and_pack(d, (const uint8_t *)"xabcdefabcdyef!", 16, &strategies[i]);
    }

    /* serialization roundtrip + hash stability */
    uint8_t *ser = NULL; size_t slen = 0;
    CHECK(gs_dict_write(d, NULL, 0, NULL, 0, &ser, &slen) == GS_OK);
    CHECK(slen > 50 && ser && memcmp(ser, "GSDC", 4) == 0);
    uint8_t h1[32], h2[32];
    CHECK(gs_dict_hash(d, h1) == GS_OK);
    gs_dict *d2 = NULL;
    CHECK(gs_dict_from_bytes(ser, slen, &d2) == GS_OK);
    if (d2) {
        CHECK(gs_dict_validate(d2) == GS_OK);
        CHECK(strcmp(d2->name, "mini") == 0);
        CHECK(d2->vocab_size == d->vocab_size && d2->merge_count == d->merge_count);
        CHECK(gs_dict_hash(d2, h2) == GS_OK && memcmp(h1, h2, 32) == 0);
        uint16_t *t2 = NULL; size_t n2 = 0;
        CHECK(gs_encode_u16_alloc(d2, (const uint8_t *)"abcdef", 6, NULL, &t2, &n2) == GS_OK);
        CHECK(n2 == 2 && t2 && t2[0] == 258 && t2[1] == 259);
        free(t2);
        gs_dict_free(d2);
    }
    /* corrupted / truncated / foreign bytes are rejected */
    if (slen > 60) {
        uint8_t *badbuf = (uint8_t *)malloc(slen);
        memcpy(badbuf, ser, slen);
        badbuf[0] = 'X';
        gs_dict *dx = NULL;
        CHECK(gs_dict_from_bytes(badbuf, slen, &dx) != GS_OK && dx == NULL);
        memcpy(badbuf, ser, slen);
        CHECK(gs_dict_from_bytes(badbuf, slen - 10, &dx) != GS_OK);
        free(badbuf);
    }
    free(ser);

    /* merge-table constructor derives identical token strings/hash */
    gs_merge merges[4] = {
        { 0, 'a', 'b', 256 }, { 1, 'c', 'd', 257 },
        { 2, 256, 257, 258 }, { 3, 'e', 'f', 259 },
    };
    gs_dict *dm = NULL;
    CHECK(gs_merge_tokens_to_dict("mini", merges, 4, NULL, 0, NULL, 0, &dm) == GS_OK);
    if (dm) {
        uint8_t h3[32];
        CHECK(gs_dict_validate(dm) == GS_OK);
        CHECK(gs_dict_hash(dm, h3) == GS_OK && memcmp(h1, h3, 32) == 0);
        size_t l = 0;
        const uint8_t *b = gs_token_bytes(dm, 258, &l);
        CHECK(b && l == 4 && memcmp(b, "abcd", 4) == 0);
        gs_dict_free(dm);
    }
    /* no-ac constructors still validate and decode */
    gs_dict *dno = NULL;
    CHECK(gs_dict_from_tokens_no_ac("mini", NULL, 260, NULL, 0, NULL, 0, &dno) == GS_ERR_INVALID);
    gs_dict_free(d);
    /* inconsistent token strings with merge table must fail */
    d = NULL;
    CHECK(build_mini_from_tokens(&d, "bad", 1) == GS_ERR_INVALID && d == NULL);
    /* invalid merge graph: token depends on itself */
    gs_merge badm[1] = { { 0, 256, 'a', 256 } };
    CHECK(gs_merge_tokens_to_dict("bad", badm, 1, NULL, 0, NULL, 0, &d) == GS_ERR_INVALID && d == NULL);
}

static void test_manifest_helpers(void) {
    const char *json = "{\"name\":\"tiny-\\\"q\\\"\",\"vocab_size\":260,\"flag\":-1}";
    char name[32] = { 0 };
    CHECK(gs_dict_manifest_field_str((const uint8_t *)json, strlen(json), "name", name, sizeof(name)) == GS_OK);
    CHECK(strcmp(name, "tiny-\"q\"") == 0);
    uint64_t v = 0;
    CHECK(gs_dict_manifest_field_u64((const uint8_t *)json, strlen(json), "vocab_size", &v) == GS_OK && v == 260);
    CHECK(gs_dict_manifest_field_u64((const uint8_t *)json, strlen(json), "flag", &v) == GS_ERR_INVALID);
    CHECK(gs_dict_manifest_field_u64((const uint8_t *)json, strlen(json), "missing", &v) == GS_ERR_INVALID);
    CHECK(gs_dict_manifest_field_str((const uint8_t *)json, strlen(json), "missing", name, sizeof(name)) == GS_ERR_INVALID);
}

/* ---------------------------------------------------------------- */

static void check_merges(const gs_merge *m, uint32_t n, const gs_merge *want, uint32_t wn) {
    CHECK(n >= wn);
    for (uint32_t i = 0; i < wn && i < n; i++) {
        CHECK(m[i].priority == want[i].priority && m[i].token_a == want[i].token_a &&
              m[i].token_b == want[i].token_b && m[i].new_token == want[i].new_token);
    }
}

static void test_train_reference_vectors(void) {
    static const gs_merge want_gpt2[10] = {
        { 0, 97, 110, 256 }, { 1, 32, 98, 257 }, { 2, 256, 97, 258 }, { 3, 116, 104, 259 },
        { 4, 259, 101, 260 }, { 5, 257, 256, 261 }, { 6, 257, 114, 262 }, { 7, 262, 111, 263 },
        { 8, 263, 119, 264 }, { 9, 264, 110, 265 },
    };
    static const uint16_t want_tok_gpt2[] = {
        260, 273, 265, 272, 32, 106, 117, 109, 112, 115, 32, 111, 118, 101, 114, 274, 32, 108,
        97, 122, 121, 32, 100, 111, 103, 46, 274, 273, 265, 272, 46, 261, 258, 261, 100, 258,
        32, 258, 110, 97, 115
    };
    gs_train_options o;
    memset(&o, 0, sizeof(o));
    o.vocab_size = 300;
    gs_train_result tr;
    gs_train_stats st;
    CHECK(gs_train_bpe((const uint8_t *)kText, strlen(kText), &o, &tr, &st) == GS_OK);
    CHECK(tr.vocab_size == 275 && tr.merge_count == 19);
    CHECK(st.bytes_in == strlen(kText) && st.merges == 19 && st.words > 0);
    check_merges(tr.merges, tr.merge_count, want_gpt2, 10);
    gs_dict *d = NULL;
    CHECK(gs_merge_tokens_to_dict("trained", tr.merges, tr.merge_count, NULL, 0, NULL, 0, &d) == GS_OK);
    if (d) {
        CHECK(gs_dict_validate(d) == GS_OK);
        size_t tl = 0;
        const uint8_t *tb = gs_token_bytes(d, 256, &tl);
        CHECK(tb && tl == 2 && memcmp(tb, "an", 2) == 0);
        tb = gs_token_bytes(d, 265, &tl);
        CHECK(tb && tl == 6 && memcmp(tb, " brown", 6) == 0);
        uint16_t *tok = NULL; size_t nt = 0;
        CHECK(gs_encode_u16_alloc(d, (const uint8_t *)kText, strlen(kText), NULL, &tok, &nt) == GS_OK);
        CHECK(nt == sizeof(want_tok_gpt2) / sizeof(want_tok_gpt2[0]));
        if (nt == sizeof(want_tok_gpt2) / sizeof(want_tok_gpt2[0]))
            CHECK(memcmp(tok, want_tok_gpt2, sizeof(want_tok_gpt2)) == 0);
        uint8_t *dec = NULL; size_t dn = 0;
        CHECK(gs_decode_tokens(d, tok, nt, (int64_t)strlen(kText), &dec, &dn) == GS_OK);
        CHECK(dn == strlen(kText) && memcmp(dec, kText, dn) == 0);
        free(dec); free(tok);
        roundtrip_and_pack(d, (const uint8_t *)kText, strlen(kText), NULL);
        gs_tokenize_options strategies[] = {
            { GS_STRATEGY_GREEDY, 0, 1 }, { GS_STRATEGY_BACKTRACK, 4, 1 },
            { GS_STRATEGY_MINIMAL, 0, 1 }, { GS_STRATEGY_WEIGHTED, 0, 1 },
            { GS_STRATEGY_CONTEXT, 0, 2 }, { GS_STRATEGY_BEAM, 0, 4 },
        };
        for (size_t i = 0; i < sizeof(strategies) / sizeof(strategies[0]); i++)
            roundtrip_and_pack(d, (const uint8_t *)kText, strlen(kText), &strategies[i]);
        gs_dict_free(d);
    }
    /* deterministic: training twice gives identical merge tables */
    gs_train_result tr2;
    CHECK(gs_train_bpe((const uint8_t *)kText, strlen(kText), &o, &tr2, NULL) == GS_OK);
    CHECK(tr2.merge_count == tr.merge_count &&
          memcmp(tr2.merges, tr.merges, tr.merge_count * sizeof(gs_merge)) == 0);
    gs_train_result_free(&tr);
    gs_train_result_free(&tr2);

    /* Whitespace pretokenizer: different merge table, no space-prefixed tokens */
    static const gs_merge want_ws[10] = {
        { 0, 97, 110, 256 }, { 1, 256, 97, 257 }, { 2, 116, 104, 258 }, { 3, 258, 101, 259 },
        { 4, 256, 257, 260 }, { 5, 119, 110, 261 }, { 6, 117, 105, 262 }, { 7, 262, 99, 263 },
        { 8, 263, 107, 264 }, { 9, 114, 111, 265 },
    };
    static const uint16_t want_tok_ws[] = {
        259, 32, 267, 32, 270, 32, 269, 32, 106, 117, 109, 112, 115, 32, 111, 118, 101, 114,
        32, 259, 32, 108, 97, 122, 121, 32, 100, 111, 103, 46, 32, 259, 32, 267, 32, 270,
        32, 269, 46, 32, 98, 260, 32, 98, 256, 100, 257, 32, 260, 115
    };
    memset(&o, 0, sizeof(o));
    o.vocab_size = 300;
    o.pretokenizer = GS_PRETOK_WHITESPACE;
    CHECK(gs_train_bpe((const uint8_t *)kText, strlen(kText), &o, &tr, &st) == GS_OK);
    CHECK(tr.vocab_size == 271 && tr.merge_count == 15);
    check_merges(tr.merges, tr.merge_count, want_ws, 10);
    d = NULL;
    CHECK(gs_merge_tokens_to_dict("trained", tr.merges, tr.merge_count, NULL, 0, NULL, 0, &d) == GS_OK);
    if (d) {
        uint16_t *tok = NULL; size_t nt = 0;
        CHECK(gs_encode_u16_alloc(d, (const uint8_t *)kText, strlen(kText), NULL, &tok, &nt) == GS_OK);
        CHECK(nt == sizeof(want_tok_ws) / sizeof(want_tok_ws[0]));
        if (nt == sizeof(want_tok_ws) / sizeof(want_tok_ws[0]))
            CHECK(memcmp(tok, want_tok_ws, sizeof(want_tok_ws)) == 0);
        free(tok);
        for (uint32_t id = 256; id < d->vocab_size; id++) {
            size_t l = 0;
            const uint8_t *b = gs_token_bytes(d, (uint16_t)id, &l);
            CHECK(b && l > 0 && b[0] != ' ');
        }
        gs_dict_free(d);
    }
    gs_train_result_free(&tr);
}

static void test_train_options(void) {
    /* train_bpe_to_dict mirrors explicit dict construction */
    gs_train_options o;
    memset(&o, 0, sizeof(o));
    o.vocab_size = 300;
    gs_dict *dt = NULL;
    gs_train_stats st;
    CHECK(gs_train_bpe_to_dict("trained", (const uint8_t *)kText, strlen(kText), &o, &dt, &st) == GS_OK);
    gs_train_result tr;
    CHECK(gs_train_bpe((const uint8_t *)kText, strlen(kText), &o, &tr, NULL) == GS_OK);
    gs_dict *dm = NULL;
    CHECK(gs_merge_tokens_to_dict("trained", tr.merges, tr.merge_count, NULL, 0, NULL, 0, &dm) == GS_OK);
    if (dt && dm) {
        uint8_t ha[32], hb[32];
        CHECK(gs_dict_hash(dt, ha) == GS_OK && gs_dict_hash(dm, hb) == GS_OK);
        CHECK(memcmp(ha, hb, 32) == 0);
    }
    gs_dict_free(dt); gs_dict_free(dm);
    gs_train_result_free(&tr);

    /* empty / tiny / base-vocab requests */
    CHECK(gs_train_bpe((const uint8_t *)"", 0, &o, &tr, &st) == GS_OK);
    CHECK(tr.merge_count == 0 && tr.vocab_size == GS_BASE_VOCAB);
    gs_train_result_free(&tr);
    CHECK(gs_train_bpe((const uint8_t *)"a", 1, &o, &tr, NULL) == GS_OK);
    CHECK(tr.merge_count == 0 && tr.vocab_size == GS_BASE_VOCAB);
    gs_train_result_free(&tr);
    memset(&o, 0, sizeof(o));
    o.vocab_size = 256;
    CHECK(gs_train_bpe((const uint8_t *)kText, strlen(kText), &o, &tr, &st) == GS_OK);
    CHECK(tr.merge_count == 0 && tr.vocab_size == 256 && st.merges == 0);
    gs_train_result_free(&tr);
    /* out-of-range vocab sizes are rejected, not clamped */
    memset(&o, 0, sizeof(o));
    o.vocab_size = GS_BASE_VOCAB - 1u;
    CHECK(gs_train_bpe((const uint8_t *)kText, strlen(kText), &o, &tr, NULL) == GS_ERR_INVALID);
    o.vocab_size = GS_MAX_VOCAB + 1u;
    CHECK(gs_train_bpe((const uint8_t *)kText, strlen(kText), &o, &tr, NULL) == GS_ERR_INVALID);

    /* no repeated pair -> no merges */
    memset(&o, 0, sizeof(o));
    o.vocab_size = 300;
    o.pretokenizer = GS_PRETOK_WHITESPACE;
    const char *uniq = "abcdefghijklmnopqrstuvwxyz";
    CHECK(gs_train_bpe((const uint8_t *)uniq, strlen(uniq), &o, &tr, NULL) == GS_OK);
    CHECK(tr.merge_count == 0 && tr.vocab_size == GS_BASE_VOCAB);
    gs_train_result_free(&tr);
}

static void test_train_limits_and_eval(void) {
    gs_train_options o;
    gs_train_result tr;
    gs_train_stats st;

    /* max_token_len=4 on 40 'a's: only aa and aaaa can form */
    const char *as = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    memset(&o, 0, sizeof(o));
    o.vocab_size = 300;
    o.pretokenizer = GS_PRETOK_WHITESPACE;
    o.max_token_len = 4;
    CHECK(gs_train_bpe((const uint8_t *)as, strlen(as), &o, &tr, &st) == GS_OK);
    CHECK(tr.vocab_size == 258 && tr.merge_count == 2);
    if (tr.merge_count == 2) {
        CHECK(tr.merges[0].token_a == 'a' && tr.merges[0].token_b == 'a' && tr.merges[0].new_token == 256);
        CHECK(tr.merges[1].token_a == 256 && tr.merges[1].token_b == 256 && tr.merges[1].new_token == 257);
    }
    gs_dict *d = NULL;
    CHECK(gs_merge_tokens_to_dict("trained", tr.merges, tr.merge_count, NULL, 0, NULL, 0, &d) == GS_OK);
    if (d) {
        uint16_t *tok = NULL; size_t nt = 0;
        CHECK(gs_encode_u16_alloc(d, (const uint8_t *)as, strlen(as), NULL, &tok, &nt) == GS_OK);
        CHECK(nt == 10);
        if (nt == 10) for (size_t i = 0; i < nt; i++) CHECK(tok[i] == 257);
        free(tok);
        gs_dict_free(d);
    }
    gs_train_result_free(&tr);

    /* default 4096 cap allows 16-byte token on the same input */
    memset(&o, 0, sizeof(o));
    o.vocab_size = 300;
    o.pretokenizer = GS_PRETOK_WHITESPACE;
    CHECK(gs_train_bpe((const uint8_t *)as, strlen(as), &o, &tr, NULL) == GS_OK);
    CHECK(tr.vocab_size == 260 && tr.merge_count == 4);
    gs_train_result_free(&tr);

    /* max_words caps the word table deterministically */
    const char *cap_text = "aa bb aa bb aa bb cc dd cc dd ee ff ee ff ee ff";
    memset(&o, 0, sizeof(o));
    o.vocab_size = 300;
    o.pretokenizer = GS_PRETOK_WHITESPACE;
    o.max_words = 2;
    CHECK(gs_train_bpe((const uint8_t *)cap_text, strlen(cap_text), &o, &tr, &st) == GS_OK);
    CHECK(tr.vocab_size == 258 && tr.merge_count == 2 && st.words <= 2);
    if (tr.merge_count == 2) {
        CHECK(tr.merges[0].token_a == 'f' && tr.merges[0].token_b == 'f');
        CHECK(tr.merges[1].token_a == 'e' && tr.merges[1].token_b == 'e');
    }
    gs_train_result_free(&tr);

    /* stride sampling: tiny cap drops the single sub-cap block */
    memset(&o, 0, sizeof(o));
    o.vocab_size = 300;
    o.pretokenizer = GS_PRETOK_WHITESPACE;
    o.sample_bytes = 32;
    CHECK(gs_train_bpe((const uint8_t *)kText, strlen(kText), &o, &tr, &st) == GS_OK);
    CHECK(tr.merge_count == 0 && st.bytes_in == 0);
    gs_train_result_free(&tr);
    /* cap above input size samples nothing away */
    memset(&o, 0, sizeof(o));
    o.vocab_size = 300;
    o.pretokenizer = GS_PRETOK_WHITESPACE;
    o.sample_bytes = 4096;
    CHECK(gs_train_bpe((const uint8_t *)kText, strlen(kText), &o, &tr, &st) == GS_OK);
    CHECK(tr.vocab_size == 271 && st.bytes_in == strlen(kText));
    gs_train_result_free(&tr);

    /* held-out tail: dict equals training on the prefix; eval matches stats */
    size_t tlen = strlen(kText);
    size_t hbytes = 20;
    memset(&o, 0, sizeof(o));
    o.vocab_size = 300;
    o.eval_heldout_bytes = hbytes;
    CHECK(gs_train_bpe((const uint8_t *)kText, tlen, &o, &tr, &st) == GS_OK);
    CHECK(st.heldout_bytes == hbytes && st.heldout_tokens > 0);
    CHECK(fabs(st.heldout_fertility - (double)hbytes / (double)st.heldout_tokens) < 1e-12);
    gs_dict *dh = NULL;
    CHECK(gs_merge_tokens_to_dict("trained", tr.merges, tr.merge_count, NULL, 0, NULL, 0, &dh) == GS_OK);
    gs_eval_result ev;
    CHECK(gs_eval_dict(dh, (const uint8_t *)(kText + tlen - hbytes), hbytes, &ev) == GS_OK);
    CHECK(ev.heldout_bytes == hbytes && ev.tokens == st.heldout_tokens);
    CHECK(fabs(ev.fertility - st.heldout_fertility) < 1e-12);
    CHECK(ev.n_cutoffs >= 1 && ev.cutoff_merges[ev.n_cutoffs - 1] == tr.merge_count);
    CHECK(fabs(ev.cutoff_match_pct[ev.n_cutoffs - 1] - 100.0) < 1e-9);
    CHECK(fabs(ev.cutoff_byte_pct[ev.n_cutoffs - 1] - 100.0) < 1e-9);
    /* greedy token count of the held-out slice equals reported tokens */
    uint16_t *htok = NULL; size_t hnt = 0;
    CHECK(gs_encode_u16_alloc(dh, (const uint8_t *)(kText + tlen - hbytes), hbytes, NULL, &htok, &hnt) == GS_OK);
    CHECK(hnt == ev.tokens);
    free(htok);
    gs_dict_free(dh);
    gs_train_result prefix;
    o.eval_heldout_bytes = 0;
    CHECK(gs_train_bpe((const uint8_t *)kText, tlen - hbytes, &o, &prefix, NULL) == GS_OK);
    CHECK(prefix.merge_count == tr.merge_count &&
          memcmp(prefix.merges, tr.merges, tr.merge_count * sizeof(gs_merge)) == 0);
    gs_train_result_free(&prefix);
    gs_train_result_free(&tr);
    /* empty held-out slice is an error */
    gs_dict *dmini = NULL;
    CHECK(build_mini_from_tokens(&dmini, "mini", 0) == GS_OK);
    if (dmini) {
        CHECK(gs_eval_dict(dmini, (const uint8_t *)"", 0, &ev) == GS_ERR_INVALID);
        gs_dict_free(dmini);
    }

    /* malformed UTF-8: GPT-2 split skips invalid bytes, Whitespace keeps them */
    const uint8_t bin[] = { 0xff, 0xfe, 'a', 'b', ' ', 'a', 'b', ' ', 'a', 'b', 0xed, 0xa0, 0x80, ' ', 'x', 'y' };
    size_t blen = sizeof(bin);
    memset(&o, 0, sizeof(o));
    o.vocab_size = 300;
    CHECK(gs_train_bpe(bin, blen, &o, &tr, NULL) == GS_OK);
    CHECK(tr.vocab_size == 258 && tr.merge_count == 2);
    if (tr.merge_count >= 2) {
        CHECK(tr.merges[0].token_a == 'a' && tr.merges[0].token_b == 'b' && tr.merges[0].new_token == 256);
        CHECK(tr.merges[1].token_a == ' ' && tr.merges[1].token_b == 256 && tr.merges[1].new_token == 257);
    }
    gs_dict *dg = NULL;
    CHECK(gs_merge_tokens_to_dict("trained", tr.merges, tr.merge_count, NULL, 0, NULL, 0, &dg) == GS_OK);
    if (dg) { roundtrip_and_pack(dg, bin, blen, NULL); gs_dict_free(dg); }
    gs_train_result_free(&tr);
    memset(&o, 0, sizeof(o));
    o.vocab_size = 300;
    o.pretokenizer = GS_PRETOK_WHITESPACE;
    CHECK(gs_train_bpe(bin, blen, &o, &tr, NULL) == GS_OK);
    /* Whitespace keeps raw bytes inside words; the repeated "ab" pair spans
       three distinct words so only it merges. */
    CHECK(tr.merge_count == 1 && tr.vocab_size == 257);
    if (tr.merge_count == 1) {
        CHECK(tr.merges[0].token_a == 'a' && tr.merges[0].token_b == 'b' &&
              tr.merges[0].new_token == 256);
    }
    gs_dict *dw = NULL;
    CHECK(gs_merge_tokens_to_dict("trained", tr.merges, tr.merge_count, NULL, 0, NULL, 0, &dw) == GS_OK);
    if (dw) { roundtrip_and_pack(dw, bin, blen, NULL); gs_dict_free(dw); }
    gs_train_result_free(&tr);
}

static void test_packed_error_cases(void) {
    gs_dict *d = NULL;
    CHECK(build_mini_from_tokens(&d, "mini", 0) == GS_OK);
    if (!d) return;
    uint16_t tok[2] = { 258, 259 };
    uint8_t *dec = NULL; size_t dn = 0;
    /* truncated / malformed packed streams */
    uint8_t bad_mode[] = { 0x7f, 0x00 };
    CHECK(gs_decode_packed(d, bad_mode, sizeof(bad_mode), -1, &dec, &dn) == GS_ERR_INVALID);
    uint8_t full_odd[] = { 0x00, 1, 2, 3 };
    CHECK(gs_decode_packed(d, full_odd, sizeof(full_odd), -1, &dec, &dn) == GS_ERR_INVALID);
    uint8_t full_bad_tok[] = { 0x00, 0x00, 0x04 }; /* token 1024 out of range */
    CHECK(gs_decode_packed(d, full_bad_tok, sizeof(full_bad_tok), -1, &dec, &dn) == GS_ERR_INVALID);
    uint8_t byte_bad_len[] = { 0x01, 'a', 'b' };
    CHECK(gs_decode_packed(d, byte_bad_len, sizeof(byte_bad_len), 5, &dec, &dn) == GS_ERR_INVALID);
    CHECK(gs_decode_packed(d, NULL, 0, -1, &dec, &dn) == GS_OK && dn == 0 && dec == NULL);
    /* byte mode rejects tokens > 255 */
    uint8_t *pk = NULL; size_t pkl = 0;
    CHECK(gs_pack_u16(d, tok, 2, 0x01, &pk, &pkl) == GS_ERR_INVALID);
    CHECK(gs_pack_u16(d, tok, 2, 0x99, &pk, &pkl) == GS_ERR_INVALID);
    /* empty token list packs to empty */
    CHECK(gs_pack_u16(d, tok, 0, 0xff, &pk, &pkl) == GS_OK && pkl == 0 && pk == NULL);
    /* fused encode+pack matches separate encode then pack */
    uint8_t *fused = NULL; size_t fl = 0;
    CHECK(gs_encode_pack_u16(d, (const uint8_t *)"xabcdef", 7, NULL, 0xff, &fused, &fl) == GS_OK);
    if (fl) {
        CHECK(gs_decode_packed(d, fused, fl, 7, &dec, &dn) == GS_OK);
        CHECK(dn == 7 && memcmp(dec, "xabcdef", 7) == 0);
        free(dec);
    }
    free(fused);
    gs_dict_free(d);
}

static void test_in_memory_edge_cases(void) {
    /* manifest escaping: names with JSON-special characters round-trip */
    gs_merge merges[4] = {
        { 0, 'a', 'b', 256 }, { 1, 'c', 'd', 257 },
        { 2, 256, 257, 258 }, { 3, 'e', 'f', 259 },
    };
    const char *weird = "we\"ird\\name\n\t\x01";
    gs_dict *d = NULL;
    CHECK(gs_merge_tokens_to_dict(weird, merges, 4, NULL, 0, NULL, 0, &d) == GS_OK);
    if (d) {
        uint8_t *ser = NULL; size_t slen = 0;
        CHECK(gs_dict_write(d, NULL, 0, NULL, 0, &ser, &slen) == GS_OK);
        gs_dict *d2 = NULL;
        CHECK(ser && gs_dict_from_bytes(ser, slen, &d2) == GS_OK);
        if (d2) {
            CHECK(strcmp(d2->name, weird) == 0);
            CHECK(gs_dict_validate(d2) == GS_OK);
            gs_dict_free(d2);
        }
        free(ser);
        gs_dict_free(d);
    }
    /* long token (>255 bytes) uses the sentinel layout and decodes losslessly */
    gs_merge lm[9];
    for (uint16_t k = 0; k < 8; k++) {
        uint16_t a = (k == 0) ? (uint16_t)'a' : (uint16_t)(255u + k);
        lm[k] = (gs_merge){ k, a, a, (uint16_t)(256u + k) };
    }
    lm[8] = (gs_merge){ 8, 263, (uint16_t)'a', 264 };
    uint8_t longin[257];
    memset(longin, 'a', sizeof(longin));
    d = NULL;
    CHECK(gs_merge_tokens_to_dict("long", lm, 9, NULL, 0, NULL, 0, &d) == GS_OK);
    if (d) {
        size_t tl = 0;
        const uint8_t *tb = gs_token_bytes(d, 264, &tl);
        CHECK(tb && tl == 257 && memcmp(tb, longin, 257) == 0);
        uint16_t *tok = NULL; size_t nt = 0;
        CHECK(gs_encode_u16_alloc(d, longin, sizeof(longin), NULL, &tok, &nt) == GS_OK);
        CHECK(nt == 1 && tok && tok[0] == 264);
        uint8_t dbuf[257 + GS_DECODE_HEADROOM];
        CHECK(gs_decode_u16_into(d, tok, nt, dbuf, sizeof(dbuf), -1) == GS_OK);
        CHECK(memcmp(dbuf, longin, 257) == 0);
        CHECK(gs_decode_u16_into(d, tok, nt, dbuf, sizeof(dbuf), 0) == GS_OK);
        CHECK(memcmp(dbuf, longin, 257) == 0);
        free(tok);
        roundtrip_and_pack(d, longin, sizeof(longin), NULL);
        uint8_t *ser = NULL; size_t slen = 0;
        CHECK(gs_dict_write(d, NULL, 0, NULL, 0, &ser, &slen) == GS_OK);
        gs_dict *d2 = NULL;
        CHECK(ser && gs_dict_from_bytes(ser, slen, &d2) == GS_OK);
        if (d2) {
            uint8_t dbuf2[257 + GS_DECODE_HEADROOM];
            uint16_t t264 = 264;
            CHECK(gs_decode_u16_into(d2, &t264, 1, dbuf2, sizeof(dbuf2), -1) == GS_OK);
            CHECK(memcmp(dbuf2, longin, 257) == 0);
            gs_dict_free(d2);
        }
        free(ser);
        gs_dict_free(d);
    }
    /* invalid score arguments report NAN */
    CHECK(isnan(gs_dict_score(NULL, (const uint8_t *)"a", 1)));
    gs_dict *dp = NULL;
    CHECK(gs_dict_passthrough(&dp) == GS_OK);
    if (dp) {
        CHECK(isnan(gs_dict_score(dp, NULL, 1)));
        gs_dict_free(dp);
    }
}

typedef struct {
    const gs_dict *d;
    const uint16_t *toks;
    size_t nt;
    const uint8_t *input;
    size_t ilen;
    const uint16_t *enc;
    size_t enc_nt;
    const uint8_t *pk;
    size_t pkl;
    const uint8_t *dec;
    size_t dlen;
    const uint8_t *bpk;
    size_t bpkl;
    uint8_t hash[32];
    int rc;
} conc_ctx;

static void conc_work(conc_ctx *c) {
    for (int it = 0; it < 50; it++) {
        uint16_t *tok = NULL;
        size_t n = 0;
        if (gs_encode_u16_alloc(c->d, c->input, c->ilen, NULL, &tok, &n) != GS_OK ||
            n != c->enc_nt || (n && memcmp(tok, c->enc, n * sizeof(uint16_t)) != 0)) {
            free(tok); c->rc = 1; return;
        }
        free(tok);
        uint8_t h[32];
        if (gs_dict_hash(c->d, h) != GS_OK || memcmp(h, c->hash, 32) != 0) { c->rc = 2; return; }
        uint8_t *buf = (uint8_t *)malloc(c->dlen + GS_DECODE_HEADROOM);
        if (!buf) { c->rc = 3; return; }
        int ok = gs_decode_packed_into(c->d, c->pk, c->pkl, buf, c->dlen + GS_DECODE_HEADROOM, c->dlen) == GS_OK &&
                 memcmp(buf, c->dec, c->dlen) == 0;
        free(buf);
        if (!ok) { c->rc = 4; return; }
        uint8_t *bpk = NULL;
        size_t bpl = 0;
        if (gs_pack_u16(c->d, c->toks, c->nt, 0x03, &bpk, &bpl) != GS_OK ||
            bpl != c->bpkl || memcmp(bpk, c->bpk, c->bpkl) != 0) {
            free(bpk); c->rc = 5; return;
        }
        free(bpk);
        uint16_t *un = NULL;
        size_t unn = 0;
        if (gs_unpack_u16(c->d, c->bpk, c->bpkl, &un, &unn) != GS_OK ||
            unn != c->nt || memcmp(un, c->toks, c->nt * sizeof(uint16_t)) != 0) {
            free(un); c->rc = 6; return;
        }
        free(un);
    }
    c->rc = 0;
}

#if defined(_WIN32)
static DWORD WINAPI conc_thread(LPVOID p) { conc_work((conc_ctx *)p); return 0; }
static int run_conc(conc_ctx *ctx, int n) {
    HANDLE th[8];
    if (n > 8) n = 8;
    for (int i = 0; i < n; i++) th[i] = CreateThread(NULL, 0, conc_thread, &ctx[i], 0, NULL);
    for (int i = 0; i < n; i++) {
        if (!th[i] || WaitForSingleObject(th[i], INFINITE) != WAIT_OBJECT_0) return 0;
        CloseHandle(th[i]);
    }
    return 1;
}
#else
static void *conc_thread(void *p) { conc_work((conc_ctx *)p); return NULL; }
static int run_conc(conc_ctx *ctx, int n) {
    pthread_t th[8];
    if (n > 8) n = 8;
    for (int i = 0; i < n; i++) if (pthread_create(&th[i], NULL, conc_thread, &ctx[i]) != 0) return 0;
    for (int i = 0; i < n; i++) pthread_join(th[i], NULL);
    return 1;
}
#endif

static void test_concurrent_reads(void) {
    gs_merge m[4] = {
        { 0, 'a', 'a', 256 },
        { 1, 256, 256, 257 },
        { 2, 257, 257, 258 },
        { 3, 258, 'a', 259 },
    };
    gs_dict *d = NULL;
    CHECK(gs_merge_tokens_to_dict("bpe-code-16k", m, 4, NULL, 0, NULL, 0, &d) == GS_OK);
    if (!d) return;
    uint8_t input[10];
    memset(input, 'a', sizeof(input));
    uint16_t *enc = NULL;
    size_t enc_nt = 0;
    CHECK(gs_encode_u16_alloc(d, input, sizeof(input), NULL, &enc, &enc_nt) == GS_OK);
    size_t nt = 1024;
    uint16_t *toks = (uint16_t *)malloc(nt * sizeof(uint16_t));
    for (size_t i = 0; i < nt; i++) toks[i] = (i & 1u) ? 259u : 0u;
    uint8_t *pk = NULL, *bpk = NULL, *dec = NULL;
    size_t pkl = 0, bpkl = 0, dlen = 0;
    CHECK(gs_pack_u16(d, toks, nt, 0x10, &pk, &pkl) == GS_OK);
    CHECK(pk && pkl > 0 && pk[0] == 0x10);
    CHECK(gs_decode_packed(d, pk, pkl, -1, &dec, &dlen) == GS_OK);
    CHECK(gs_pack_u16(d, toks, nt, 0x03, &bpk, &bpkl) == GS_OK);
    CHECK(bpk && bpkl > 0 && bpk[0] == 0x03);
    uint8_t h[32];
    CHECK(gs_dict_hash(d, h) == GS_OK);
    if (enc && pk && dec && bpk && pkl && dlen && bpkl) {
        conc_ctx ctx[4];
        memset(ctx, 0, sizeof(ctx));
        for (int i = 0; i < 4; i++) {
            ctx[i].d = d;
            ctx[i].toks = toks; ctx[i].nt = nt;
            ctx[i].input = input; ctx[i].ilen = sizeof(input);
            ctx[i].enc = enc; ctx[i].enc_nt = enc_nt;
            ctx[i].pk = pk; ctx[i].pkl = pkl;
            ctx[i].dec = dec; ctx[i].dlen = dlen;
            ctx[i].bpk = bpk; ctx[i].bpkl = bpkl;
            memcpy(ctx[i].hash, h, 32);
        }
        CHECK(run_conc(ctx, 4));
        for (int i = 0; i < 4; i++) CHECK(ctx[i].rc == 0);
    }
    free(enc); free(toks); free(pk); free(dec); free(bpk);
    gs_dict_free(d);
}

static void set_train_threads(const char *v) {
#if defined(_WIN32)
    _putenv_s("GS_TRAIN_THREADS", v ? v : "");
#else
    if (v) setenv("GS_TRAIN_THREADS", v, 1);
    else unsetenv("GS_TRAIN_THREADS");
#endif
}

/* Deterministic pseudo-random lowercase words separated by spaces. */
static uint8_t *make_parallel_text(size_t words, size_t repeat, size_t *out_len) {
    uint64_t s = 0x1234567ull;
    size_t cap = words * 10u * repeat + 16u;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) return NULL;
    size_t n = 0;
    for (size_t r = 0; r < repeat; r++) {
        for (size_t i = 0; i < words; i++) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            size_t wl = 3u + (size_t)(s % 6u);
            for (size_t k = 0; k < wl; k++) {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                buf[n++] = (uint8_t)('a' + (s % 26u));
            }
            buf[n++] = ' ';
        }
    }
    *out_len = n;
    return buf;
}

/* Fixed block of `words` pseudo-random words, repeated `repeat` times. */
static uint8_t *make_repeated_text(size_t words, size_t repeat, size_t *out_len) {
    size_t blen = 0;
    uint8_t *block = make_parallel_text(words, 1, &blen);
    if (!block) return NULL;
    if (repeat && blen > SIZE_MAX / repeat) { free(block); return NULL; }
    size_t total = blen * repeat;
    uint8_t *buf = (uint8_t *)malloc(total ? total : 1);
    if (!buf) { free(block); return NULL; }
    for (size_t r = 0; r < repeat; r++) memcpy(buf + r * blen, block, blen);
    free(block);
    *out_len = total;
    return buf;
}

static void test_train_parallel(void) {
    /* About 1.7 MiB of distinct pseudo-random words: more than 1M word
       symbols, enough to trigger the parallel initial pair count
       (>= 256 words, >= 1M symbols). */
    size_t tlen = 0;
    uint8_t *text = make_parallel_text(400, 650, &tlen);
    CHECK(text != NULL && tlen > (1u << 20));
    if (!text) return;
    gs_train_options o;
    memset(&o, 0, sizeof(o));
    o.vocab_size = 340;
    gs_train_result r1, r4;
    gs_train_stats s1, s4;
    memset(&r1, 0, sizeof(r1)); memset(&r4, 0, sizeof(r4));
    set_train_threads("1");
    int a = gs_train_bpe(text, tlen, &o, &r1, &s1);
    set_train_threads("4");
    int b = gs_train_bpe(text, tlen, &o, &r4, &s4);
    set_train_threads(NULL);
    CHECK(a == GS_OK && b == GS_OK);
    if (a == GS_OK && b == GS_OK) {
        CHECK(r1.merge_count == r4.merge_count && r1.vocab_size == r4.vocab_size);
        CHECK(r1.merge_count > 10);
        CHECK(r1.merge_count == 0 ||
              memcmp(r1.merges, r4.merges, r1.merge_count * sizeof(gs_merge)) == 0);
        CHECK(s1.words == s4.words && s1.merges == s4.merges && s1.bytes_in == s4.bytes_in);
        gs_dict *d1 = NULL, *d4 = NULL;
        CHECK(gs_merge_tokens_to_dict("trained", r1.merges, r1.merge_count, NULL, 0, NULL, 0, &d1) == GS_OK);
        CHECK(gs_merge_tokens_to_dict("trained", r4.merges, r4.merge_count, NULL, 0, NULL, 0, &d4) == GS_OK);
        if (d1 && d4) {
            uint8_t h1[32], h4[32];
            CHECK(gs_dict_hash(d1, h1) == GS_OK && gs_dict_hash(d4, h4) == GS_OK);
            CHECK(memcmp(h1, h4, 32) == 0);
        }
        gs_dict_free(d1); gs_dict_free(d4);
    }
    gs_train_result_free(&r1);
    gs_train_result_free(&r4);
    free(text);

    /* More than 8 MiB of input: chunked word counting runs in parallel and
       the max_words cap triggers the serial recount. Results must still
       match the serial path. */
    size_t blen = 0;
    uint8_t *big = make_repeated_text(150, 9000, &blen);
    CHECK(big != NULL && blen > (8u << 20));
    if (big) {
        memset(&o, 0, sizeof(o));
        o.vocab_size = 300;
        o.pretokenizer = GS_PRETOK_WHITESPACE;
        o.max_words = 50;
        memset(&r1, 0, sizeof(r1)); memset(&r4, 0, sizeof(r4));
        set_train_threads("1");
        a = gs_train_bpe(big, blen, &o, &r1, &s1);
        set_train_threads("4");
        b = gs_train_bpe(big, blen, &o, &r4, &s4);
        set_train_threads(NULL);
        CHECK(a == GS_OK && b == GS_OK);
        if (a == GS_OK && b == GS_OK) {
            CHECK(s1.words <= 50 && s1.words == s4.words);
            CHECK(r1.merge_count == r4.merge_count);
            CHECK(r1.merge_count == 0 ||
                  memcmp(r1.merges, r4.merges, r1.merge_count * sizeof(gs_merge)) == 0);
        }
        gs_train_result_free(&r1);
        gs_train_result_free(&r4);
        free(big);
    }

    /* Parallel evaluation over several 1 MiB chunks matches serial eval. */
    size_t elen = 0;
    uint8_t *evalbuf = make_repeated_text(600, 1000, &elen);
    CHECK(evalbuf != NULL && elen > (3u << 20));
    if (evalbuf) {
        gs_dict *dp = NULL;
        CHECK(build_mini_from_tokens(&dp, "mini", 0) == GS_OK);
        if (dp) {
            gs_eval_result e1, e4;
            memset(&e1, 0, sizeof(e1)); memset(&e4, 0, sizeof(e4));
            set_train_threads("1");
            int ra = gs_eval_dict(dp, evalbuf, elen, &e1);
            set_train_threads("4");
            int rb = gs_eval_dict(dp, evalbuf, elen, &e4);
            set_train_threads(NULL);
            CHECK(ra == GS_OK && rb == GS_OK);
            if (ra == GS_OK && rb == GS_OK) {
                CHECK(e1.heldout_bytes == e4.heldout_bytes && e1.tokens == e4.tokens);
                CHECK(fabs(e1.fertility - e4.fertility) < 1e-12);
                CHECK(e1.n_cutoffs == e4.n_cutoffs);
                for (uint32_t i = 0; i < e1.n_cutoffs && i < 4; i++) {
                    CHECK(e1.cutoff_merges[i] == e4.cutoff_merges[i]);
                    CHECK(fabs(e1.cutoff_match_pct[i] - e4.cutoff_match_pct[i]) < 1e-12);
                    CHECK(fabs(e1.cutoff_byte_pct[i] - e4.cutoff_byte_pct[i]) < 1e-12);
                }
            }
            gs_dict_free(dp);
        }
        free(evalbuf);
    }
}

static void test_zdict_metadata(void) {
    gs_merge merges[4] = {
        { 0, 'a', 'b', 256 }, { 1, 'c', 'd', 257 },
        { 2, 256, 257, 258 }, { 3, 'e', 'f', 259 },
    };
    static const uint8_t zd[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    gs_dict *d = NULL;
    CHECK(gs_merge_tokens_to_dict("meta", merges, 4, NULL, 0, zd, sizeof(zd), &d) == GS_OK);
    if (!d) return;
    CHECK(d->zdict != NULL && d->zdict_len == sizeof(zd) &&
          memcmp(d->zdict, zd, sizeof(zd)) == 0);
    uint8_t *ser = NULL; size_t slen = 0;
    CHECK(gs_dict_write(d, NULL, 0, zd, sizeof(zd), &ser, &slen) == GS_OK);
    gs_dict *d2 = NULL;
    CHECK(ser && gs_dict_from_bytes(ser, slen, &d2) == GS_OK);
    if (d2) {
        CHECK(d2->zdict_len == sizeof(zd) && d2->zdict &&
              memcmp(d2->zdict, zd, sizeof(zd)) == 0);
        uint8_t h1[32], h2[32];
        CHECK(gs_dict_hash(d, h1) == GS_OK && gs_dict_hash(d2, h2) == GS_OK);
        CHECK(memcmp(h1, h2, 32) == 0);
        /* Packing ignores zdict, so the packed bytes match a plain dict. */
        gs_dict *plain = NULL;
        CHECK(gs_merge_tokens_to_dict("meta", merges, 4, NULL, 0, NULL, 0, &plain) == GS_OK);
        if (plain) {
            uint16_t tk[2] = { 258, 259 };
            uint8_t *pk1 = NULL, *pk2 = NULL; size_t l1 = 0, l2 = 0;
            CHECK(gs_pack_u16(d, tk, 2, 0xff, &pk1, &l1) == GS_OK);
            CHECK(gs_pack_u16(plain, tk, 2, 0xff, &pk2, &l2) == GS_OK);
            CHECK(l1 == l2 && (l1 == 0 || memcmp(pk1, pk2, l1) == 0));
            free(pk1); free(pk2);
            gs_dict_free(plain);
        }
        gs_dict_free(d2);
    }
    free(ser);
    gs_dict_free(d);
    /* Oversized zdict is rejected at construction. */
    size_t big_len = (1u << 20) + 1u;
    uint8_t *big = (uint8_t *)calloc(big_len, 1);
    CHECK(big != NULL);
    if (big) {
        gs_dict *bad = NULL;
        CHECK(gs_merge_tokens_to_dict("meta", merges, 4, NULL, 0, big, big_len, &bad) == GS_ERR_INVALID &&
              bad == NULL);
        free(big);
    }
    CHECK(GS_VERSION_MAJOR >= 1 && GS_VERSION_STRING[0] != '\0');
}

int main(void) {
    test_concurrent_reads();
    test_sha256();
    test_passthrough_dict();
    test_in_memory_tokens_dict();
    test_manifest_helpers();
    test_train_reference_vectors();
    test_train_options();
    test_train_limits_and_eval();
    test_packed_error_cases();
    test_in_memory_edge_cases();
    test_train_parallel();
    test_zdict_metadata();
    if (failures) { fprintf(stderr, "%d of %d check(s) failed\n", failures, checks); return 1; }
    printf("all tests passed (%d checks)\n", checks);
    return 0;
}
