/* How many sweeps the chains from the two extremes take to meet, over n^2, at
 * a = b = 1: the numbers sixvertex/bits.py:first_window is fitted to.
 *      gcc -O3 -march=native meeting_time.c -o meeting_time -lm
 *      ./meeting_time -3 64 96 128          (Delta, then sizes)
 * Forward in time, which has the same law. At Delta = -3 the mean is 1.6, 2.8,
 * 4.0 and 7.1 at n = 64, 96, 128, 160, and at -5 it is 57 at n = 64.
 */
#include <stdio.h>
#include <math.h>
#include "../sixvertex/_bits.c"

static int order(const void *a, const void *b) {
    const double x = *(const double *)a - *(const double *)b;
    return (x > 0) - (x < 0);
}

int main(int argc, char **argv) {
    enum { RUNS = 31 };
    const double delta = argc > 1 ? atof(argv[1]) : -3;
    for (int k = 2; k < argc; ++k) {
        const int n = atoi(argv[k]), m = n + 1;
        double *lo = malloc(8 * m * m), *hi = malloc(8 * m * m), v[RUNS], sum = 0;
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j) {
                lo[i * m + j] = abs(i - j);
                hi[i * m + j] = i + j < n ? i + j : 2 * n - i - j;
            }
        for (int r = 0; r < RUNS; ++r) {
            bits_t *z = bits_open(n, 1, 1, 2 - 2 * delta, NULL);
            const uint32_t seed = (uint32_t)r + 1;
            i64 blocks = 0;
            bits_start(z, lo, hi);
            while (z->chains == 2) {
                bits_seed(z, &seed, 1, blocks++, FOR_CFTP);
                bits_block(z);
            }
            sum += v[r] = blocks * (double)BLOCK / n / n;
            bits_close(z);
        }
        qsort(v, RUNS, sizeof *v, order);
        printf("Delta %g, n %d: median %.2f, mean %.2f, 90%% below %.2f\n",
               delta, n, v[RUNS / 2], sum / RUNS, v[RUNS * 9 / 10]);
        free(lo); free(hi);
    }
    return 0;
}
