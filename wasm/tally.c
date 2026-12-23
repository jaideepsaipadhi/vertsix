/* Adding a sample to an average: sums of the heights and of their squares,
 * the vertices of each type, and where the c vertices are. Integers all, and
 * held exactly, so the result does not depend on the order of the samples or
 * on how they are shared out. Included by kernel.c.
 *
 * An edge of a face is occupied where the height goes up along it, rightwards
 * or down the picture; in the stochastic model, where it goes down. With left,
 * top, bottom, right as the bits 8, 4, 2, 1, the types are the codes below.
 */
EXPORT(vt_tally) void vt_tally(const int16_t *H, int n, int stochastic,
                               const uint8_t *cells, double *sum, double *sq,
                               int32_t *c, int32_t *types) {
    static const int16_t code[6] = {0, 15, 9, 6, 12, 3};  /* a1 a2 b1 b2 c1 c2 */
    const size_t size = (size_t)n + 1;
    for (size_t k = 0; k < size * size; ++k) {
        const int32_t h = H[k];
        sum[k] += h;
        sq[k] += h * h;
    }
    const int16_t way = stochastic ? -1 : 1;
    for (int k = 0; k < 6; ++k) types[k] = 0;
    for (int i = 0; i < n; ++i) {
        const int16_t *t = H + (size_t)i * size, *b = t + size;
        const uint8_t *in = cells ? cells + (size_t)i * n : NULL;
        int32_t *at = c + (size_t)i * n;
        int16_t f[64];
        for (int j = 0; j < n; j += 64) {
            const int m = n - j < 64 ? n - j : 64;
            int16_t found[6] = {0};
            for (int q = 0; q < m; ++q) {
                const int16_t tl = t[j + q], tr = t[j + q + 1];
                const int16_t bl = b[j + q], br = b[j + q + 1];
                f[q] = (int16_t)(((int16_t)(bl - tl) == way) << 3 |
                                 ((int16_t)(tr - tl) == way) << 2 |
                                 ((int16_t)(br - bl) == way) << 1 |
                                 ((int16_t)(br - tr) == way));
            }
            if (in) for (int q = 0; q < m; ++q) if (!in[j + q]) f[q] = -1;
            for (int k = 0; k < 6; ++k) {
                int16_t z = 0;
                for (int q = 0; q < m; ++q) z = (int16_t)(z + (f[q] == code[k]));
                found[k] = z;
            }
            for (int q = 0; q < m; ++q) at[j + q] += (f[q] == 3) | (f[q] == 12);
            for (int k = 0; k < 6; ++k) types[k] += found[k];
        }
    }
}
