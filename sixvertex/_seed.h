/* numpy's SeedSequence: from a list of 32-bit words to seeds for a generator.
 * See _sweep2.c for how and why; shared with _bits.c. */
#ifndef VERTSIX_SEED_H
#define VERTSIX_SEED_H
#include <stdint.h>

#define SS_XSHIFT 16
static const uint32_t SS_INIT_A = 0x43b0d7e5u, SS_MULT_A = 0x931e8875u;
static const uint32_t SS_INIT_B = 0x8b51f9ddu, SS_MULT_B = 0x58f38dedu;
static const uint32_t SS_MIX_L  = 0xca01f9ddu, SS_MIX_R  = 0x4973f715u;

static inline uint32_t ss_hashmix(uint32_t value, uint32_t *hc) {
    value ^= *hc;
    *hc *= SS_MULT_A;
    value *= *hc;
    value ^= value >> SS_XSHIFT;
    return value;
}

static inline uint32_t ss_mix(uint32_t x, uint32_t y) {
    uint32_t r = SS_MIX_L * x - SS_MIX_R * y;
    r ^= r >> SS_XSHIFT;
    return r;
}

/* The four-word pool, from the assembled entropy. */
static void ss_mix_entropy(uint32_t *pool, const uint32_t *ent, int nent) {
    uint32_t hc = SS_INIT_A;
    for (int i = 0; i < 4; ++i)
        pool[i] = ss_hashmix(i < nent ? ent[i] : 0u, &hc);
    for (int src = 0; src < 4; ++src)
        for (int dst = 0; dst < 4; ++dst)
            if (src != dst)
                pool[dst] = ss_mix(pool[dst], ss_hashmix(pool[src], &hc));
    for (int src = 4; src < nent; ++src)
        for (int dst = 0; dst < 4; ++dst)
            pool[dst] = ss_mix(pool[dst], ss_hashmix(ent[src], &hc));
}

/* generate_state(4, uint64) == eight uint32 words, paired little-endian. */
static void ss_state4(const uint32_t *pool, uint64_t *w4) {
    uint32_t hc = SS_INIT_B, o[8];
    for (int i = 0; i < 8; ++i) {
        uint32_t v = pool[i & 3];
        v ^= hc;
        hc *= SS_MULT_B;
        v *= hc;
        v ^= v >> SS_XSHIFT;
        o[i] = v;
    }
    for (int i = 0; i < 4; ++i)
        w4[i] = (((uint64_t)o[2 * i + 1]) << 32) | o[2 * i];
}

#endif
