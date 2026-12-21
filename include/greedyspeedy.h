#ifndef GREEDYSPEEDY_H
#define GREEDYSPEEDY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GS_VERSION_MAJOR 1
#define GS_VERSION_MINOR 1
#define GS_VERSION_PATCH 0
#define GS_VERSION_STRING "1.1.0"

#define GS_OK 0
#define GS_ERR_INVALID -1
#define GS_ERR_NOMEM -2
#define GS_ERR_UNSUPPORTED -3

#define GS_BASE_VOCAB 256u
#define GS_MAX_VOCAB 65535u
#define GS_MAX_TOKEN_LEN 65535u
#define GS_MAX_DECODE_BYTES (1u << 30)
#define GS_MAX_ENCODE_BYTES (1u << 30)
#define GS_MAX_MERGE_TOKEN_LEN 4096u
#define GS_DECODE_HEADROOM 16u

typedef struct {
    const uint8_t *data;
    size_t len;
} gs_bytes;

typedef struct {
    uint16_t priority;
    uint16_t token_a;
    uint16_t token_b;
    uint16_t new_token;
} gs_merge;

typedef struct {
    uint8_t inline4[4];
    uint32_t len_offset;
} gs_token_desc;

typedef struct gs_ac gs_ac;
typedef struct gs_rank_slots gs_rank_slots;

/* A gs_dict is immutable after construction: concurrent encode/decode/hash
 * calls on the same dictionary are safe (lazy caches are synchronized).
 * gs_dict_free must not race with any other call on that dictionary. */
typedef struct {
    char *name;
    uint16_t vocab_size;
    uint32_t merge_count;
    gs_merge *merges;

    /* append-only descriptor backing for long token bytes */
    uint8_t *data;
    size_t data_len, data_cap;
    gs_token_desc *descs;

    /* direct token string arena */
    uint8_t *token_arena;
    uint32_t *token_off;
    uint32_t *token_len;
    size_t arena_len;

    uint8_t *token_lens;   /* min(len,255) per token id */
    uint8_t *slot_table;   /* 65536 padded decode slots: low8 and high8 tables */
    uint32_t *inline4;     /* first 4 bytes LE */
    int base_identity;

    uint8_t *manifest;     /* raw manifest JSON (optional) */
    size_t manifest_len;
    uint8_t *zdict;        /* optional opaque metadata blob (preserved and hashed) */
    size_t zdict_len;

    gs_ac *ac;
    gs_rank_slots *rank_slots; /* lazily built rank-indexed decode slots */
} gs_dict;

typedef enum {
    GS_STRATEGY_GREEDY = 0,
    GS_STRATEGY_BACKTRACK,
    GS_STRATEGY_MINIMAL,
    GS_STRATEGY_WEIGHTED,
    GS_STRATEGY_CONTEXT,
    GS_STRATEGY_BEAM
} gs_strategy;

typedef struct {
    gs_strategy strategy;
    size_t lookahead;
    size_t beam_width;
} gs_tokenize_options;

typedef enum {
    GS_PRETOK_GPT2 = 0,
    GS_PRETOK_WHITESPACE = 1
} gs_pretokenizer;

typedef struct {
    gs_merge *merges;
    uint32_t merge_count;
    uint16_t vocab_size;
} gs_train_result;

typedef struct {
    uint32_t vocab_size;         /* desired total vocabulary including 256 bytes */
    uint32_t min_pair_freq;      /* stop when best pair frequency < this (default 2) */
    uint64_t sample_bytes;       /* 0 = all input; >0 stride-samples across input */
    uint32_t max_token_len;      /* default 4096 */
    gs_pretokenizer pretokenizer;/* default GS_PRETOK_GPT2 */
    size_t max_words;            /* 0 = uncapped exact maps */
    uint64_t eval_heldout_bytes; /* 0 = off; tail bytes held out for scoring */
} gs_train_options;

typedef struct {
    uint64_t bytes_in;
    uint64_t words;
    uint64_t merges;
    uint64_t heldout_bytes;
    uint64_t heldout_tokens;
    double heldout_fertility;    /* bytes per token on held-out slice */
} gs_train_stats;

typedef struct {
    uint64_t heldout_bytes;
    uint64_t tokens;
    double fertility;            /* bytes per token */
    uint32_t n_cutoffs;
    size_t cutoff_merges[4];
    double cutoff_match_pct[4];
    double cutoff_byte_pct[4];
} gs_eval_result;

/* Error message is stored thread-locally; returns GS_OK or negative. */
const char *gs_last_error(void);
int gs_set_error(int code, const char *fmt, ...);

/*
 * In-memory dictionary construction & lifetime.
 * Callers pass token arrays, merge tables, or canonical in-memory bytes.
 */
int gs_dict_passthrough(gs_dict **out);
int gs_dict_from_tokens(const char *name,
                        const gs_bytes *tokens, uint32_t vocab_size,
                        const gs_merge *merges, uint32_t merge_count,
                        const uint8_t *zdict, size_t zdict_len,
                        gs_dict **out);
int gs_dict_from_tokens_no_ac(const char *name,
                              const gs_bytes *tokens, uint32_t vocab_size,
                              const gs_merge *merges, uint32_t merge_count,
                              const uint8_t *zdict, size_t zdict_len,
                              gs_dict **out);
int gs_merge_tokens_to_dict(const char *name,
                            const gs_merge *merges, uint32_t merge_count,
                            const uint8_t *manifest, size_t manifest_len,
                            const uint8_t *zdict, size_t zdict_len,
                            gs_dict **out);
int gs_merge_tokens_to_dict_no_ac(const char *name,
                                  const gs_merge *merges, uint32_t merge_count,
                                  const uint8_t *manifest, size_t manifest_len,
                                  const uint8_t *zdict, size_t zdict_len,
                                  gs_dict **out);
int gs_dict_from_bytes(const uint8_t *data, size_t len, gs_dict **out);
int gs_dict_from_bytes_no_ac(const uint8_t *data, size_t len, gs_dict **out);
int gs_dict_validate(const gs_dict *d);
void gs_dict_free(gs_dict *d);
int gs_dict_compile_ac(gs_dict *d);

/* Serialization: emits canonical greedyspeedy binary bytes with trailing SHA-256.
 * *out is allocated and owned by the caller (release with free()). Passing
 * manifest == NULL generates a default JSON manifest with the name escaped. */
int gs_dict_write(const gs_dict *d, const uint8_t *manifest, size_t manifest_len,
                  const uint8_t *zdict, size_t zdict_len,
                  uint8_t **out, size_t *out_len);
/* Dictionary identity: SHA-256 over canonical serialized bytes. */
int gs_dict_hash(const gs_dict *d, uint8_t out[32]);

/* Metadata helpers (lightweight, no external JSON library). */
int gs_dict_manifest_field_str(const uint8_t *json, size_t len,
                               const char *key, char *out, size_t out_cap);
int gs_dict_manifest_field_u64(const uint8_t *json, size_t len,
                               const char *key, uint64_t *out);

/* Token lookup (returned pointer valid for dictionary lifetime). */
const uint8_t *gs_token_bytes(const gs_dict *d, uint16_t token, size_t *len_out);
int gs_is_passthrough(const gs_dict *d);
/* Tokens per byte on sample. Returns NAN for NULL dictionary/sample or on error, 0 for empty. */
double gs_dict_score(const gs_dict *d, const uint8_t *sample, size_t len);

/* Tokenisation. Append APIs write to caller's buffer; alloc APIs allocate and
 * return buffers owned by the caller (release with free()). */
int gs_encode_u32(const gs_dict *d, const uint8_t *in, size_t len,
                  uint32_t *out, size_t out_cap, size_t *out_len);
int gs_encode_u16(const gs_dict *d, const uint8_t *in, size_t len,
                  const gs_tokenize_options *opts,
                  uint16_t *out, size_t out_cap, size_t *out_len);
int gs_encode_u16_alloc(const gs_dict *d, const uint8_t *in, size_t len,
                        const gs_tokenize_options *opts,
                        uint16_t **out, size_t *out_len);
int gs_encode_u32_alloc(const gs_dict *d, const uint8_t *in, size_t len,
                        uint32_t **out, size_t *out_len);

/* Fused encode + pack directly into an allocated packed stream (mode_byte = 0xff auto).
 * The returned buffer is owned by the caller and released with free(). */
int gs_encode_pack_u16(const gs_dict *d, const uint8_t *in, size_t len,
                       const gs_tokenize_options *opts, uint8_t mode_byte,
                       uint8_t **out, size_t *out_len);

typedef gs_bytes gs_chunk;

/* Independent per-chunk tokenisation (no token crosses chunk boundaries).
 * The multi-lane path needs out_cap >= sum(len + 1) + 2; with a smaller
 * buffer it falls back to per-chunk encoding. */
int gs_encode_u16_batched(const gs_dict *d, const gs_chunk *chunks, size_t n_chunks,
                          const gs_tokenize_options *opts,
                          uint16_t *out, size_t out_cap, size_t *out_len,
                          size_t *counts, size_t counts_cap);

/* Detokenisation. Expected length <= 0 means unknown/derive from tokens.
 * Alloc APIs return buffers owned by the caller (release with free()). */
int gs_decode_tokens(const gs_dict *d, const uint16_t *tokens, size_t n_tokens,
                     int64_t expected_len, uint8_t **out, size_t *out_len);
int gs_decode_tokens_u32(const gs_dict *d, const uint32_t *tokens, size_t n_tokens,
                         int64_t expected_len, uint8_t **out, size_t *out_len);
/* Decode into a caller buffer. expected_len <= 0 derives the decoded size from
 * the tokens; > 0 requires an exact match. Non-passthrough output needs
 * dst_cap >= decoded length + GS_DECODE_HEADROOM. */
int gs_decode_u16_into(const gs_dict *d, const uint16_t *tokens, size_t n_tokens,
                       uint8_t *dst, size_t dst_cap, int64_t expected_len);
int gs_decode_packed(const gs_dict *d, const uint8_t *packed, size_t packed_len,
                     int64_t expected_len, uint8_t **out, size_t *out_len);
/* Zero-alloc slice decode: dst_cap must be >= expected_len + GS_DECODE_HEADROOM. */
int gs_decode_packed_into(const gs_dict *d, const uint8_t *packed, size_t packed_len,
                          uint8_t *dst, size_t dst_cap, size_t expected_len);

/* Packed token stream format. mode_byte = 0xff selects automatically.
 * gs_pack_u16 / gs_unpack_u16 allocate their output buffer (free with free()). */
int gs_pack_u16(const gs_dict *d, const uint16_t *tokens, size_t n_tokens,
                uint8_t mode_byte, uint8_t **out, size_t *out_len);
int gs_unpack_u16(const gs_dict *d, const uint8_t *packed, size_t packed_len,
                  uint16_t **out, size_t *out_len);

/* BPE training & evaluation. Training and evaluation use worker threads by
 * default. Set GS_TRAIN_THREADS=N to cap the thread count (1 = serial).
 * Results do not depend on the thread count. */
int gs_train_bpe(const uint8_t *input, size_t input_len,
                 const gs_train_options *opts,
                 gs_train_result *result, gs_train_stats *stats);
int gs_train_bpe_to_dict(const char *name,
                         const uint8_t *input, size_t input_len,
                         const gs_train_options *opts,
                         gs_dict **out, gs_train_stats *stats);
int gs_eval_dict(const gs_dict *d, const uint8_t *heldout, size_t len,
                 gs_eval_result *out);
void gs_train_result_free(gs_train_result *r);

/* SHA-256 utility exposed for tests/comparison. */
void gs_sha256(const uint8_t *data, size_t len, uint8_t out[32]);

int gs_build_ac(gs_dict *d, uint32_t hot_states_override);

#ifdef __cplusplus
}
#endif

#endif
