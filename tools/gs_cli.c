#include "greedyspeedy.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#endif

static void print_usage(FILE *f, const char *prog) {
    fprintf(f,
        "greedyspeedy %s - BPE tokenizer command-line tool\n"
        "\n"
        "usage:\n"
        "  %s --help | --version\n"
        "  %s train <input|-> <vocab> [options]\n"
        "  %s <dict.gsdc> <command> [args]\n"
        "\n"
        "commands:\n"
        "  info                                    print dictionary metadata\n"
        "  hash                                    print canonical SHA-256\n"
        "  encode <input|-> [strategy options]     print decimal token ids\n"
        "  decode <tokens.txt|->                   write decoded bytes to stdout\n"
        "  pack <input|-> <out.bin|-> [--mode M]   encode and pack to a stream\n"
        "  unpack <packed.bin|->                   print decimal token ids\n"
        "  decode-packed <packed.bin|->            write decoded bytes to stdout\n"
        "  eval <input|->                          score the dictionary on held-out bytes\n"
        "\n"
        "train options:\n"
        "  --pretok gpt2|ws   pretokenizer (default gpt2)\n"
        "  --max-words N      cap the word table\n"
        "  --sample-bytes N   stride-sample the input\n"
        "  --eval-heldout N   hold out the tail N bytes for scoring\n"
        "  --out dict.gsdc    write the trained dictionary ('-' = stdout)\n"
        "\n"
        "encode strategy options:\n"
        "  --strategy greedy|backtrack|minimal|weighted|context|beam (default greedy)\n"
        "  --lookahead N      lookahead depth for backtrack (default 0)\n"
        "  --beam N           beam width for context/beam (default 1)\n"
        "\n"
        "pack modes: auto (default), full, byte, delta, bitpack, ranked\n"
        "A path of '-' reads stdin or writes stdout.\n",
        GS_VERSION_STRING, prog, prog, prog);
}

static void set_binary_stdin(void) {
#if defined(_WIN32)
    _setmode(_fileno(stdin), _O_BINARY);
#endif
}

static void set_binary_stdout(void) {
#if defined(_WIN32)
    _setmode(_fileno(stdout), _O_BINARY);
#endif
}

static uint8_t *read_stream(FILE *f, size_t *len) {
    size_t cap = 65536, n = 0;
    uint8_t *b = (uint8_t *)malloc(cap);
    if (!b) return NULL;
    for (;;) {
        if (n == cap) {
            if (cap > SIZE_MAX / 2) { free(b); return NULL; }
            size_t ncap = cap * 2;
            uint8_t *q = (uint8_t *)realloc(b, ncap);
            if (!q) { free(b); return NULL; }
            b = q; cap = ncap;
        }
        size_t got = fread(b + n, 1, cap - n, f);
        n += got;
        if (got == 0) {
            if (ferror(f)) { free(b); return NULL; }
            break;
        }
    }
    *len = n;
    return b;
}

static uint8_t *read_file(const char *path, size_t *len) {
    if (strcmp(path, "-") == 0) {
        set_binary_stdin();
        return read_stream(stdin, len);
    }
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    uint8_t *b = read_stream(f, len);
    fclose(f);
    return b;
}

static int write_bytes(const char *path, const uint8_t *buf, size_t len) {
    if (strcmp(path, "-") == 0) {
        set_binary_stdout();
        if (len && fwrite(buf, 1, len, stdout) != len) return 0;
        return fflush(stdout) == 0;
    }
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    int ok = (len == 0) || fwrite(buf, 1, len, f) == len;
    if (fclose(f) != 0) ok = 0;
    return ok;
}

static int parse_uint(const char *s, uint64_t lo, uint64_t hi, uint64_t *out) {
    if (!s || !*s || *s == '-') return 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (end == s || *end != '\0' || v < lo || v > hi) return 0;
    *out = (uint64_t)v;
    return 1;
}

static int parse_strategy(const char *s, gs_strategy *out) {
    if (!strcmp(s, "greedy")) *out = GS_STRATEGY_GREEDY;
    else if (!strcmp(s, "backtrack")) *out = GS_STRATEGY_BACKTRACK;
    else if (!strcmp(s, "minimal")) *out = GS_STRATEGY_MINIMAL;
    else if (!strcmp(s, "weighted")) *out = GS_STRATEGY_WEIGHTED;
    else if (!strcmp(s, "context")) *out = GS_STRATEGY_CONTEXT;
    else if (!strcmp(s, "beam")) *out = GS_STRATEGY_BEAM;
    else return 0;
    return 1;
}

static int parse_pack_mode(const char *s, uint8_t *out) {
    if (!strcmp(s, "auto")) *out = 0xff;
    else if (!strcmp(s, "full")) *out = 0x00;
    else if (!strcmp(s, "byte")) *out = 0x01;
    else if (!strcmp(s, "delta")) *out = 0x02;
    else if (!strcmp(s, "bitpack")) *out = 0x03;
    else if (!strcmp(s, "ranked")) *out = 0x10;
    else return 0;
    return 1;
}

static void print_tokens(const uint16_t *tok, size_t nt) {
    for (size_t i = 0; i < nt; i++) printf("%u%c", tok[i], i + 1 == nt ? '\n' : ' ');
}

static int cmd_train(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s train <input|-> <vocab> [--pretok gpt2|ws] [--max-words N] [--sample-bytes N] [--eval-heldout N] [--out dict.gsdc]\n", argv[0]);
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
    FILE *stats = (out_path && !strcmp(out_path, "-")) ? stderr : stdout;
    fprintf(stats, "vocab=%u merges=%llu words=%llu bytes_in=%llu", nd->vocab_size,
            (unsigned long long)st.merges, (unsigned long long)st.words,
            (unsigned long long)st.bytes_in);
    if (st.heldout_bytes)
        fprintf(stats, " heldout_bytes=%llu heldout_tokens=%llu fertility=%.6f",
                (unsigned long long)st.heldout_bytes,
                (unsigned long long)st.heldout_tokens, st.heldout_fertility);
    fprintf(stats, "\n");
    int rc = 0;
    if (out_path) {
        uint8_t *ser = NULL; size_t slen = 0;
        r = gs_dict_write(nd, NULL, 0, NULL, 0, &ser, &slen);
        if (r != GS_OK) { fprintf(stderr, "write error: %s\n", gs_last_error()); rc = 1; }
        else {
            if (!write_bytes(out_path, ser, slen)) {
                fprintf(stderr, "cannot write %s\n", out_path); rc = 1;
            }
            free(ser);
        }
    }
    gs_dict_free(nd);
    return rc;
}

static int is_token_space(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

/* Parse decimal token ids separated by whitespace. Any other text is an
   error, apart from trailing whitespace. */
static int load_tokens(const char *path, uint16_t **out, size_t *n_out) {
    size_t len = 0;
    uint8_t *buf = NULL;
    if (strcmp(path, "-") == 0) {
        buf = read_stream(stdin, &len);
    } else {
        FILE *f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "cannot read tokens %s\n", path); return 0; }
        buf = read_stream(f, &len);
        fclose(f);
    }
    if (!buf) { fprintf(stderr, "cannot read tokens\n"); return 0; }
    size_t cap = 1024, nt = 0, i = 0;
    uint16_t *tok = (uint16_t *)malloc(cap * sizeof(uint16_t));
    int ok = (tok != NULL);
    if (!ok) fprintf(stderr, "out of memory\n");
    while (ok) {
        while (i < len && is_token_space(buf[i])) i++;
        if (i >= len) break;
        if (buf[i] < '0' || buf[i] > '9') {
            fprintf(stderr, "invalid token text at byte %zu\n", i);
            ok = 0;
            break;
        }
        unsigned long long x = 0;
        int big = 0;
        while (i < len && buf[i] >= '0' && buf[i] <= '9') {
            unsigned d = (unsigned)(buf[i] - '0');
            if (x > (65535u - d) / 10u) big = 1;
            if (!big) x = x * 10u + d;
            i++;
        }
        if (i < len && !is_token_space(buf[i])) {
            fprintf(stderr, "invalid token text at byte %zu\n", i);
            ok = 0;
            break;
        }
        if (big) {
            fprintf(stderr, "token id out of u16 range\n");
            ok = 0;
            break;
        }
        if (nt == cap) {
            size_t ncap = cap * 2;
            uint16_t *ntok = (uint16_t *)realloc(tok, ncap * sizeof(uint16_t));
            if (!ntok) { fprintf(stderr, "out of memory\n"); ok = 0; break; }
            tok = ntok; cap = ncap;
        }
        tok[nt++] = (uint16_t)x;
    }
    free(buf);
    if (!ok) { free(tok); return 0; }
    *out = tok;
    *n_out = nt;
    return 1;
}

static int write_stdout_binary(const uint8_t *buf, size_t len) {
    set_binary_stdout();
    if (len && fwrite(buf, 1, len, stdout) != len) return 0;
    return fflush(stdout) == 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h") ||
                      !strcmp(argv[1], "help"))) {
        print_usage(stdout, argv[0]);
        return 0;
    }
    if (argc >= 2 && (!strcmp(argv[1], "--version") || !strcmp(argv[1], "-V"))) {
        printf("greedyspeedy %s\n", GS_VERSION_STRING);
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "train") == 0) return cmd_train(argc, argv);
    if (argc < 3) {
        print_usage(stderr, argv[0]);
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
            gs_tokenize_options opts = { GS_STRATEGY_GREEDY, 0, 1 };
            int bad = 0;
            for (int i = 4; i < argc && !bad; i++) {
                uint64_t v = 0;
                if (!strcmp(argv[i], "--strategy")) {
                    if (i + 1 >= argc || !parse_strategy(argv[i + 1], &opts.strategy)) {
                        fprintf(stderr, "invalid --strategy value (expected greedy|backtrack|minimal|weighted|context|beam)\n");
                        bad = 1;
                    } else i++;
                } else if (!strcmp(argv[i], "--lookahead")) {
                    if (i + 1 >= argc || !parse_uint(argv[i + 1], 0, (uint64_t)(size_t)-1, &v)) {
                        fprintf(stderr, "invalid --lookahead value\n");
                        bad = 1;
                    } else { i++; opts.lookahead = (size_t)v; }
                } else if (!strcmp(argv[i], "--beam")) {
                    if (i + 1 >= argc || !parse_uint(argv[i + 1], 0, (uint64_t)(size_t)-1, &v)) {
                        fprintf(stderr, "invalid --beam value\n");
                        bad = 1;
                    } else { i++; opts.beam_width = (size_t)v; }
                } else {
                    fprintf(stderr, "unknown encode option %s\n", argv[i]);
                    bad = 1;
                }
            }
            if (bad) rc = 2;
            else {
                size_t ilen = 0;
                uint8_t *ibuf = read_file(argv[3], &ilen);
                if (!ibuf) { fprintf(stderr, "cannot read input %s\n", argv[3]); rc = 1; }
                else {
                    uint16_t *tok = NULL; size_t nt = 0;
                    r = gs_encode_u16_alloc(d, ibuf, ilen, &opts, &tok, &nt);
                    free(ibuf);
                    if (r != GS_OK) { fprintf(stderr, "%s\n", gs_last_error()); rc = 1; }
                    else {
                        print_tokens(tok, nt);
                        free(tok);
                    }
                }
            }
        }
    } else if (strcmp(cmd, "decode") == 0) {
        if (argc < 4) { fprintf(stderr, "decode needs token file (decimal ids)\n"); rc = 2; }
        else {
            uint16_t *tok = NULL; size_t nt = 0;
            if (!load_tokens(argv[3], &tok, &nt)) { rc = 1; }
            else {
                uint8_t *out = NULL; size_t olen = 0;
                r = gs_decode_tokens(d, tok, nt, -1, &out, &olen);
                free(tok);
                if (r != GS_OK) { fprintf(stderr, "%s\n", gs_last_error()); rc = 1; }
                else {
                    if (!write_stdout_binary(out, olen)) { fprintf(stderr, "write error\n"); rc = 1; }
                    free(out);
                }
            }
        }
    } else if (strcmp(cmd, "pack") == 0) {
        if (argc < 5) { fprintf(stderr, "pack needs input file and output file\n"); rc = 2; }
        else {
            uint8_t mode = 0xff;
            int bad = 0;
            for (int i = 5; i < argc; i++) {
                if (!strcmp(argv[i], "--mode")) {
                    if (i + 1 >= argc || !parse_pack_mode(argv[i + 1], &mode)) {
                        fprintf(stderr, "invalid --mode value (expected auto|full|byte|delta|bitpack|ranked)\n");
                        bad = 1;
                        break;
                    }
                    i++;
                } else {
                    fprintf(stderr, "unknown pack option %s\n", argv[i]);
                    bad = 1;
                    break;
                }
            }
            if (bad) rc = 2;
            else {
                size_t ilen = 0;
                uint8_t *ibuf = read_file(argv[3], &ilen);
                if (!ibuf) { fprintf(stderr, "cannot read input %s\n", argv[3]); rc = 1; }
                else {
                    uint8_t *pk = NULL; size_t pkl = 0;
                    r = gs_encode_pack_u16(d, ibuf, ilen, NULL, mode, &pk, &pkl);
                    free(ibuf);
                    if (r != GS_OK) { fprintf(stderr, "%s\n", gs_last_error()); rc = 1; }
                    else {
                        if (!write_bytes(argv[4], pk, pkl)) {
                            fprintf(stderr, "cannot write %s\n", argv[4]); rc = 1;
                        }
                        free(pk);
                    }
                }
            }
        }
    } else if (strcmp(cmd, "unpack") == 0) {
        if (argc < 4) { fprintf(stderr, "unpack needs packed file\n"); rc = 2; }
        else {
            size_t plen = 0;
            uint8_t *pk = read_file(argv[3], &plen);
            if (!pk) { fprintf(stderr, "cannot read packed input %s\n", argv[3]); rc = 1; }
            else {
                uint16_t *tok = NULL; size_t nt = 0;
                r = gs_unpack_u16(d, pk, plen, &tok, &nt);
                free(pk);
                if (r != GS_OK) { fprintf(stderr, "%s\n", gs_last_error()); rc = 1; }
                else {
                    print_tokens(tok, nt);
                    free(tok);
                }
            }
        }
    } else if (strcmp(cmd, "decode-packed") == 0) {
        if (argc < 4) { fprintf(stderr, "decode-packed needs packed file\n"); rc = 2; }
        else {
            size_t plen = 0;
            uint8_t *pk = read_file(argv[3], &plen);
            if (!pk) { fprintf(stderr, "cannot read packed input %s\n", argv[3]); rc = 1; }
            else {
                uint8_t *out = NULL; size_t olen = 0;
                r = gs_decode_packed(d, pk, plen, -1, &out, &olen);
                free(pk);
                if (r != GS_OK) { fprintf(stderr, "%s\n", gs_last_error()); rc = 1; }
                else {
                    if (!write_stdout_binary(out, olen)) { fprintf(stderr, "write error\n"); rc = 1; }
                    free(out);
                }
            }
        }
    } else if (strcmp(cmd, "eval") == 0) {
        if (argc < 4) { fprintf(stderr, "eval needs input file\n"); rc = 2; }
        else {
            size_t ilen = 0;
            uint8_t *ibuf = read_file(argv[3], &ilen);
            if (!ibuf) { fprintf(stderr, "cannot read input %s\n", argv[3]); rc = 1; }
            else {
                gs_eval_result ev;
                r = gs_eval_dict(d, ibuf, ilen, &ev);
                free(ibuf);
                if (r != GS_OK) { fprintf(stderr, "eval error: %s\n", gs_last_error()); rc = 1; }
                else {
                    printf("heldout_bytes=%llu tokens=%llu fertility=%.6f\n",
                           (unsigned long long)ev.heldout_bytes,
                           (unsigned long long)ev.tokens, ev.fertility);
                    for (uint32_t i = 0; i < ev.n_cutoffs; i++)
                        printf("cutoff=%zu match_pct=%.2f byte_pct=%.2f\n",
                               ev.cutoff_merges[i], ev.cutoff_match_pct[i], ev.cutoff_byte_pct[i]);
                }
            }
        }
    } else {
        fprintf(stderr, "unknown command %s (try --help)\n", cmd);
        rc = 2;
    }
    gs_dict_free(d);
    return rc;
}
