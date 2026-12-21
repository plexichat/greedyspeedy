#ifndef GS_FUZZ_COMMON_H
#define GS_FUZZ_COMMON_H

#include "greedyspeedy.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Small fixed BPE dictionary: 256 byte tokens plus "ab", "cd", "abcd", "ef". */
static gs_dict *fuzz_mini_dict(void) {
    static gs_dict *cached = NULL;
    if (cached) return cached;
    uint8_t bytes[256];
    gs_bytes toks[260];
    for (int i = 0; i < 256; i++) {
        bytes[i] = (uint8_t)i;
        toks[i].data = &bytes[i];
        toks[i].len = 1;
    }
    static const char t256[] = "ab", t257[] = "cd", t258[] = "abcd", t259[] = "ef";
    toks[256] = (gs_bytes){ (const uint8_t *)t256, 2 };
    toks[257] = (gs_bytes){ (const uint8_t *)t257, 2 };
    toks[258] = (gs_bytes){ (const uint8_t *)t258, 4 };
    toks[259] = (gs_bytes){ (const uint8_t *)t259, 2 };
    static const gs_merge merges[4] = {
        { 0, 'a', 'b', 256 },
        { 1, 'c', 'd', 257 },
        { 2, 256, 257, 258 },
        { 3, 'e', 'f', 259 },
    };
    if (gs_dict_from_tokens("fuzz", toks, 260, merges, 4, NULL, 0, &cached) != GS_OK)
        cached = NULL;
    return cached;
}

#endif
