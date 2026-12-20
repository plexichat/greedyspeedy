#ifndef GS_RANK_INTERNAL_H
#define GS_RANK_INTERNAL_H
#include <stdint.h>
const uint16_t *gs_rank_fwd_for(const char *dict_name);
const uint16_t *gs_rank_inv_for(const char *dict_name);
int gs_has_rank_table(const char *dict_name);
#endif
