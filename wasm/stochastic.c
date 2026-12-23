/* The stochastic six-vertex model in one pass: sixvertex/stochastic.py, with
 * the same random numbers in the same order. h[i][j] enters vertex (i, j) from
 * the left and v[i][j] from below; row 0 is the bottom, and H has it last.
 * Included by kernel.c. */
EXPORT(vt_stochastic) void vt_stochastic(int n, double b1, double b2,
                                         const uint32_t *seed, int seed_words,
                                         uint8_t *h, uint8_t *v, int16_t *H) {
    uint32_t pool[4];
    uint64_t w4[4];
    u128 st, inc;
    ss_mix_entropy(pool, seed, seed_words);
    ss_state4(pool, w4);
    ss_pcg_seed(w4, &st, &inc);
    const size_t size = (size_t)n + 1;
    const double keep[2] = {b2, b1};       /* by whether it came from the left */
    for (int j = 0; j < n; ++j) v[j] = 0;
    for (size_t j = 0; j < size; ++j) H[(size_t)n * size + j] = 0;
    for (int i = 0; i < n; ++i) {
        const uint8_t *in = v + (size_t)i * n;
        uint8_t *up = v + (size_t)(i + 1) * n, *row = h + (size_t)i * size;
        const int16_t *below = H + (size_t)(n - i) * size;
        int16_t *here = H + (size_t)(n - 1 - i) * size;
        unsigned a = 1;
        row[0] = 1;
        here[0] = (int16_t)(below[0] + 1);
        for (int j = 0; j < n; ++j) {
            const unsigned b = in[j];
            unsigned out = a;
            if (a != b) {                  /* only then is a number used up */
                st = st * PCG_MULT + inc;
                const double u = (double)(pcg_out(st) >> 11)
                                 * (1.0 / 9007199254740992.0);
                if (!(u < keep[a])) out = b;
            }
            up[j] = (uint8_t)(a + b - out);
            a = out;
            row[j + 1] = (uint8_t)a;
            here[j + 1] = (int16_t)(below[j + 1] + (int)a);
        }
    }
}
