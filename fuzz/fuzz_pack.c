/* libFuzzer harness for gs_unpack_u16 and gs_decode_packed. */
#include "fuzz_common.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size == 0 || size > (1u << 16)) return 0;
    gs_dict *d = fuzz_mini_dict();
    if (!d) return 0;

    uint16_t *un = NULL;
    size_t unn = 0;
    if (gs_unpack_u16(d, data, size, &un, &unn) == GS_OK) {
        if (unn > 0 && un) {
            /* Repacking the unpacked tokens and unpacking again must return
               the same token list. */
            uint8_t *pk = NULL;
            size_t pkl = 0;
            if (gs_pack_u16(d, un, unn, 0xff, &pk, &pkl) == GS_OK && pkl) {
                uint16_t *un2 = NULL;
                size_t unn2 = 0;
                if (gs_unpack_u16(d, pk, pkl, &un2, &unn2) != GS_OK ||
                    unn2 != unn || memcmp(un, un2, unn * sizeof(uint16_t)) != 0)
                    abort();
                free(un2);
                free(pk);
            }
        }
        free(un);
    }

    uint8_t *dec = NULL;
    size_t dlen = 0;
    if (gs_decode_packed(d, data, size, -1, &dec, &dlen) == GS_OK) {
        if (dlen > 0) {
            uint8_t *into = (uint8_t *)malloc(dlen + GS_DECODE_HEADROOM);
            if (into) {
                if (gs_decode_packed_into(d, data, size, into,
                                          dlen + GS_DECODE_HEADROOM, dlen) != GS_OK ||
                    memcmp(into, dec, dlen) != 0)
                    abort();
                free(into);
            }
        }
        free(dec);
    }
    return 0;
}
