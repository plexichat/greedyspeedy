#include "greedyspeedy.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#endif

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

static int parse_uint(const char *s, uint64_t lo, uint64_t hi, uint64_t *out) {
    if (!s || !*s || *s == '-') return 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (end == s || *end != '\0' || v < lo || v > hi) return 0;
    *out = (uint64_t)v;
    return 1;
}

static int cmd_train(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s train <input> <vocab> [--pretok gpt2|ws] [--max-words N] [--sample-bytes N] [--eval-heldout N] [--out dict.gsdc]\n", argv[0]);
        return 2;
    }
    gs_train_options o;
    memset(&o, 0, sizeof(o));
    uint64_t v = 0;
    if (!parse_uint(argv[3], GS_BASE_VOCAB, GS_MAX_VOCAB, &v)) {
        fprintf(stderr, "invalid vocab size %s (expected %u..%u)\n", argv[3],
                GS_BASE_VOCAB, GS_MAX_VOCAB);
        return 2;
    }
    o.vocab_size = (uint32_t)v;
    o.min_pair_freq = 2;
    o.max_token_len = 4096;
    o.pretokenizer = GS_PRETOK_GPT2;
    const char *out_path = NULL;
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "--pretok")) {
            if (i + 1 >= argc) { fprintf(stderr, "--pretok needs a value\n"); return 2; }
            const char *p = argv[++i];
            if (!strcmp(p, "ws") || !strcmp(p, "whitespace")) o.pretokenizer = GS_PRETOK_WHITESPACE;
            else if (!strcmp(p, "gpt2")) o.pretokenizer = GS_PRETOK_GPT2;
            else { fprintf(stderr, "invalid pretokenizer %s (expected gpt2|ws)\n", p); return 2; }
        } else if (!strcmp(argv[i], "--max-words")) {
            if (i + 1 >= argc || !parse_uint(argv[i + 1], 0, (uint64_t)(size_t)-1, &v)) {
                fprintf(stderr, "invalid --max-words value\n");
                return 2;
            }
            i++; o.max_words = (size_t)v;
        } else if (!strcmp(argv[i], "--sample-bytes")) {
            if (i + 1 >= argc || !parse_uint(argv[i + 1], 0, UINT64_MAX, &v)) {
                fprintf(stderr, "invalid --sample-bytes value\n");
                return 2;
            }
            i++; o.sample_bytes = v;
        } else if (!strcmp(argv[i], "--eval-heldout")) {
            if (i + 1 >= argc || !parse_uint(argv[i + 1], 0, UINT64_MAX, &v)) {
                fprintf(stderr, "invalid --eval-heldout value\n");
                return 2;
            }
            i++; o.eval_heldout_bytes = v;
        } else if (!strcmp(argv[i], "--out")) {
            if (i + 1 >= argc) { fprintf(stderr, "--out needs a value\n"); return 2; }
            out_path = argv[++i];
        } else {
            fprintf(stderr, "unknown option %s\n", argv[i]);
            return 2;
        }
    }
    size_t ilen = 0;
    uint8_t *ibuf = read_file(argv[2], &ilen);
    if (!ibuf) { fprintf(stderr, "cannot read input %s\n", argv[2]); return 1; }
    gs_dict *nd = NULL;
    gs_train_stats st;
    int r = gs_train_bpe_to_dict("trained", ibuf, ilen, &o, &nd, &st);
    free(ibuf);
    if (r != GS_OK) { fprintf(stderr, "train error: %s\n", gs_last_error()); return 1; }
    printf("vocab=%u merges=%llu words=%llu bytes_in=%llu", nd->vocab_size,
           (unsigned long long)st.merges, (unsigned long long)st.words,
           (unsigned long long)st.bytes_in);
    if (st.heldout_bytes)
        printf(" heldout_bytes=%llu heldout_tokens=%llu fertility=%.6f",
               (unsigned long long)st.heldout_bytes,
               (unsigned long long)st.heldout_tokens, st.heldout_fertility);
    printf("\n");
    int rc = 0;
    if (out_path) {
        uint8_t *ser = NULL; size_t slen = 0;
        r = gs_dict_write(nd, NULL, 0, NULL, 0, &ser, &slen);
        if (r != GS_OK) { fprintf(stderr, "write error: %s\n", gs_last_error()); rc = 1; }
        else {
            FILE *of = fopen(out_path, "wb");
            if (!of || (slen && fwrite(ser, 1, slen, of) != slen)) {
                fprintf(stderr, "cannot write %s\n", out_path); rc = 1;
            }
            if (of) fclose(of);
            free(ser);
        }
    }
    gs_dict_free(nd);
    return rc;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "train") == 0) return cmd_train(argc, argv);
    if (argc < 3) {
        fprintf(stderr, "usage: %s <dict.gsdc> <encode|decode|pack|hash|info> ...\n", argv[0]);
        fprintf(stderr, "       %s train <input> <vocab> [--pretok gpt2|ws] [--max-words N] [--sample-bytes N] [--eval-heldout N] [--out dict.gsdc]\n", argv[0]);
        return 2;
    }
    size_t dlen = 0;
    uint8_t *dbuf = read_file(argv[1], &dlen);
    if (!dbuf) { fprintf(stderr, "cannot read dict %s\n", argv[1]); return 1; }
    gs_dict *d = NULL;
    int r = gs_dict_from_bytes(dbuf, dlen, &d);
    free(dbuf);
    if (r != GS_OK) { fprintf(stderr, "load error: %s\n", gs_last_error()); return 1; }
    const char *cmd = argv[2];
    int rc = 0;
    if (strcmp(cmd, "info") == 0) {
        printf("name=%s vocab=%u merges=%u base_identity=%d\n", d->name, d->vocab_size, d->merge_count, d->base_identity);
    } else if (strcmp(cmd, "hash") == 0) {
        uint8_t h[32]; r = gs_dict_hash(d, h);
        if (r != GS_OK) { fprintf(stderr, "%s\n", gs_last_error()); rc = 1; }
        else { for (int i = 0; i < 32; i++) printf("%02x", h[i]); printf("\n"); }
    } else if (strcmp(cmd, "encode") == 0) {
        if (argc < 4) { fprintf(stderr, "encode needs input file\n"); rc = 2; }
        else {
            size_t ilen = 0; uint8_t *ibuf = read_file(argv[3], &ilen);
            if (!ibuf) { fprintf(stderr, "cannot read input\n"); rc = 1; }
            else {
                uint16_t *tok = NULL; size_t nt = 0;
                r = gs_encode_u16_alloc(d, ibuf, ilen, NULL, &tok, &nt);
                free(ibuf);
                if (r != GS_OK) { fprintf(stderr, "%s\n", gs_last_error()); rc = 1; }
                else {
                    for (size_t i = 0; i < nt; i++) printf("%u%c", tok[i], i + 1 == nt ? '\n' : ' ');
                    free(tok);
                }
            }
        }
    } else if (strcmp(cmd, "decode") == 0) {
        if (argc < 4) { fprintf(stderr, "decode needs token file (decimal ids)\n"); rc = 2; }
        else {
            FILE *f = fopen(argv[3], "r");
            if (!f) { fprintf(stderr, "cannot read tokens\n"); rc = 1; }
            else {
                size_t cap = 1024, nt = 0;
                uint16_t *tok = (uint16_t *)malloc(cap * 2);
                int bad = (tok == NULL);
                unsigned long long x = 0;
                while (!bad && fscanf(f, "%llu", &x) == 1) {
                    if (x > 65535ull) {
                        fprintf(stderr, "token id %llu out of u16 range\n", x);
                        bad = 1;
                        break;
                    }
                    if (nt == cap) {
                        size_t ncap = cap * 2;
                        uint16_t *ntok = (uint16_t *)realloc(tok, ncap * 2);
                        if (!ntok) { fprintf(stderr, "out of memory\n"); bad = 1; break; }
                        tok = ntok; cap = ncap;
                    }
                    tok[nt++] = (uint16_t)x;
                }
                fclose(f);
                if (bad) { free(tok); rc = 1; }
                else {
                    uint8_t *out = NULL; size_t olen = 0;
                    r = gs_decode_tokens(d, tok, nt, -1, &out, &olen);
                    free(tok);
                    if (r != GS_OK) { fprintf(stderr, "%s\n", gs_last_error()); rc = 1; }
                    else {
#if defined(_WIN32)
                        _setmode(_fileno(stdout), _O_BINARY);
#endif
                        fwrite(out, 1, olen, stdout);
                        free(out);
                    }
                }
            }
        }
    } else if (strcmp(cmd, "pack") == 0) {
        if (argc < 5) { fprintf(stderr, "pack needs input file and output file\n"); rc = 2; }
        else {
            size_t ilen = 0; uint8_t *ibuf = read_file(argv[3], &ilen);
            if (!ibuf) { fprintf(stderr, "cannot read input\n"); rc = 1; }
            else {
                uint8_t *pk = NULL; size_t pkl = 0;
                r = gs_encode_pack_u16(d, ibuf, ilen, NULL, 0xff, &pk, &pkl);
                free(ibuf);
                if (r != GS_OK) { fprintf(stderr, "%s\n", gs_last_error()); rc = 1; }
                else {
                    FILE *of = fopen(argv[4], "wb");
                    if (!of || (pkl && fwrite(pk, 1, pkl, of) != pkl)) {
                        fprintf(stderr, "cannot write %s\n", argv[4]); rc = 1;
                    }
                    if (of) fclose(of);
                    free(pk);
                }
            }
        }
    } else {
        fprintf(stderr, "unknown command %s\n", cmd);
        rc = 2;
    }
    gs_dict_free(d);
    return rc;
}
