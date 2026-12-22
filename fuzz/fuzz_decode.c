/* libFuzzer harness for gs_decode_packed_into and gs_decode_u16_into. */
#include "fuzz_common.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    gs_dict *d = fuzz_mini_dict();
    if (!d) return 0;

    /* Packed stream path: compare the zero-allocation decoder with the
       allocating wrapper and check the tail-headroom rule. */
    if (size > 0 && size <= (1u << 16)) {
        uint8_t *dec = NULL;
        size_t dlen = 0;
        if (gs_decode_packed(d, data, size, -1, &dec, &dlen) == GS_OK) {
            uint8_t *into = (uint8_t *)malloc(dlen + GS_DECODE_HEADROOM);
            if (into) {
                if (gs_decode_packed_into(d, data, size, into,
                                          dlen + GS_DECODE_HEADROOM, dlen) != GS_OK ||
                    (dlen && memcmp(into, dec, dlen) != 0))
                    abort();
                /* Non-byte modes need tail headroom; a tight buffer must fail. */
                if (dlen > 0 && data[0] != 0x01) {
                    if (gs_decode_packed_into(d, data, size, into, dlen, dlen) == GS_OK)
                        abort();
                }
                free(into);
            }
            free(dec);
        }
    }

    /* Token array path: gs_decode_u16_into against the allocating wrapper. */
    size_t nt = size / 2;
    if (nt > 0) {
        uint16_t *toks = (uint16_t *)malloc(nt * sizeof(uint16_t));
        if (!toks) return 0;
        size_t decoded = 0;
        for (size_t i = 0; i < nt; i++) {
            uint16_t t = (uint16_t)(data[2 * i] | ((uint16_t)data[2 * i + 1] << 8));
            t = (uint16_t)(t % 260u);
            toks[i] = t;
            decoded += t < 256u ? 1u : (t == 258u ? 4u : 2u);
        }
        if (decoded <= GS_MAX_DECODE_BYTES) {
            uint8_t *into = (uint8_t *)malloc(decoded + GS_DECODE_HEADROOM);
            if (into) {
                if (gs_decode_u16_into(d, toks, nt, into,
                                       decoded + GS_DECODE_HEADROOM,
                                       (int64_t)decoded) != GS_OK)
                    abort();
                uint8_t *ref = NULL;
                size_t rlen = 0;
                if (gs_decode_tokens(d, toks, nt, (int64_t)decoded, &ref, &rlen) == GS_OK) {
                    if (rlen != decoded || (rlen && memcmp(ref, into, rlen) != 0))
                        abort();
                    free(ref);
                }
                if (gs_decode_u16_into(d, toks, nt, into, decoded,
                                       (int64_t)decoded) == GS_OK)
                    abort();
                uint8_t *lazy = (uint8_t *)malloc(decoded + GS_DECODE_HEADROOM);
                if (lazy) {
                    if (gs_decode_u16_into(d, toks, nt, lazy,
                                           decoded + GS_DECODE_HEADROOM, -1) != GS_OK ||
                        (decoded && memcmp(lazy, into, decoded) != 0))
                        abort();
                    free(lazy);
                }
                free(into);
            }
        }
        free(toks);
    }
    return 0;
}
