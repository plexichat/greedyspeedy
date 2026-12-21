/* libFuzzer harness for gs_dict_from_bytes and the dictionary round trip. */
#include "fuzz_common.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 50 || size > 32768u) return 0;
    uint8_t *buf = (uint8_t *)malloc(size);
    if (!buf) return 0;
    memcpy(buf, data, size);
    /* GSDC ends with SHA-256 over all preceding bytes. Recompute the tail so
       mutations reach the parser and validator instead of failing the
       integrity check. */
    gs_sha256(buf, size - 32u, buf + size - 32u);
    gs_dict *d = NULL;
    if (gs_dict_from_bytes(buf, size, &d) != GS_OK || !d) {
        free(buf);
        return 0;
    }
    free(buf);
    if (gs_dict_validate(d) == GS_OK) {
        /* Canonical write and reload must preserve the dictionary hash. */
        uint8_t *ser = NULL;
        size_t slen = 0;
        if (gs_dict_write(d, d->manifest, d->manifest_len, d->zdict, d->zdict_len,
                          &ser, &slen) == GS_OK && ser) {
            gs_dict *d2 = NULL;
            if (gs_dict_from_bytes(ser, slen, &d2) == GS_OK && d2) {
                uint8_t h1[32], h2[32];
                if (gs_dict_hash(d, h1) == GS_OK && gs_dict_hash(d2, h2) == GS_OK &&
                    memcmp(h1, h2, 32) != 0)
                    abort();
                gs_dict_free(d2);
            }
            free(ser);
        }
        /* Exercise encode, pack, unpack, and both decoders on fixed input. */
        static const uint8_t sample[] = "the quick brown fox abcdef 0123456789 \xff\xfe";
        gs_tokenize_options opts = { GS_STRATEGY_GREEDY, 0, 1 };
        uint16_t *tok = NULL;
        size_t nt = 0;
        if (gs_encode_u16_alloc(d, sample, sizeof(sample) - 1u, &opts, &tok, &nt) == GS_OK) {
            uint8_t *pk = NULL;
            size_t pkl = 0;
            if (gs_pack_u16(d, tok, nt, 0xff, &pk, &pkl) == GS_OK && pkl) {
                uint16_t *un = NULL;
                size_t unn = 0;
                if (gs_unpack_u16(d, pk, pkl, &un, &unn) == GS_OK) free(un);
                uint8_t *pd = NULL;
                size_t pdn = 0;
                if (gs_decode_packed(d, pk, pkl, -1, &pd, &pdn) == GS_OK) free(pd);
                free(pk);
            }
            free(tok);
        }
    }
    gs_dict_free(d);
    return 0;
}
