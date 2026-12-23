/* The heavy part of the sequential sampler in static/exact-worker.js: for
 * every possible row of n steps, up or down, the weight of everything below
 * it. See drawSequential there for the method. Included by kernel.c.
 */

/* One vertex further along the row, for every pair of m and m | bit. g0, g1:
 * weights with the current edge down or up; s0, s1: whether possible. */
static void seq_vertex(double *restrict g0, double *restrict g1,
                       uint8_t *restrict s0, uint8_t *restrict s1,
                       size_t full, size_t bit, const double *w) {
    const double a1 = w[0], a2 = w[1], b1 = w[2], b2 = w[3], c1 = w[4], c2 = w[5];
    for (size_t at = 0; at < full; at += 2 * bit) {
        double *restrict g0m = g0 + at, *restrict g0M = g0m + bit;
        double *restrict g1m = g1 + at, *restrict g1M = g1m + bit;
        for (size_t k = 0; k < bit; ++k) {
            const double p = g0m[k], q = g0M[k], r = g1m[k], s = g1M[k];
            g0m[k] = a1 * p;
            g1M[k] = a2 * s;
            g0M[k] = c1 * r + b2 * q;
            g1m[k] = b1 * r + c2 * q;
        }
        uint8_t *restrict s0M = s0 + at + bit, *restrict s1m = s1 + at;
        for (size_t k = 0; k < bit; ++k) s0M[k] = s1m[k] = s1m[k] | s0M[k];
    }
}

/* From the weights B below row i + 1, those below row i, in place, scaled to
 * at most 1; `can` marks the rows that can occur. The ones that can go to
 * rows and below, in order. Returns their number, or -1 if a weight was lost
 * to underflow, -2 if out of memory. left, right: whether the sides step up.
 * vertices = 0 only collects. */
EXPORT(vt_seq_row) int vt_seq_row(int n, int vertices, double *B, uint8_t *can,
                                  int left, int right, const double *w,
                                  int32_t *rows, double *below) {
    const size_t full = (size_t)1 << n, mark = heap_at;
    if (vertices) {
        double *g = malloc(full * 8);
        uint8_t *s = malloc(full);
        if (!g || !s) { heap_at = mark; return -2; }
        memset(g, 0, full * 8);
        memset(s, 0, full);
        for (size_t bit = full >> 1; bit; bit >>= 1)
            if (left) seq_vertex(g, B, s, can, full, bit, w);
            else      seq_vertex(B, g, can, s, full, bit, w);
        if (left != right) {
            memcpy(B, g, full * 8);
            memcpy(can, s, full);
        }
        heap_at = mark;
    }
    double top = 0.0;
    for (size_t m = 0; m < full; ++m) if (B[m] > top) top = B[m];
    int count = 0;
    for (size_t m = 0; m < full; ++m) {
        if (!can[m]) continue;
        B[m] /= top;
        if (!(B[m] > 1e-280)) return -1;
        rows[count] = (int32_t)m;
        below[count++] = B[m];
    }
    return count;
}
