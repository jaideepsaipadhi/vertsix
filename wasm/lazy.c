/* ------------------------------------------- the driver, drawing on demand
 *
 * The same sweeps as sixvertex_run, consuming the same values at the same
 * positions, but computing only the values that are used.
 *
 * A sweep's random field has one double per site and a site reads its own
 * only if it can flip, which is a minority of them. PCG64 is an LCG, so the
 * state j places on is M^j s + G_j inc with G_j = 1 + M + ... + M^(j-1):
 * with M^j tabulated once and G_j inc once per sweep, any value in a row
 * costs ONE 128-bit multiply from the state at the row's start, with no
 * dependence on its neighbours. Generating the field in order costs the same
 * multiply for every site, wanted or not.
 *
 * Both chains are done together, so a value they share is computed once.
 *
 * 2.4x here: n = 128, a = b = c went from 8.1 s to 3.4 s. The server does not
 * use it, because with AVX2 it only ties and AVX-512 beats it (33 us a sweep
 * against 45): there, filling the field blindly is cheap.
 *
 * Included by kernel.c after _sweep2.c, whose helpers it uses.
 */
#include <wasm_simd128.h>

#define LAZY_LANES 4

/* Which of the four sites from u on can flip: N == S == W == E, and not
 * pinned. On the square nothing inside the rim is pinned; on a domain with
 * pieces removed, everything outside it and on its boundary is. */
static inline unsigned lazy_mask(const int32_t *N, const int32_t *S,
                                 const int32_t *W, const int32_t *E,
                                 const int32_t *pinned) {
    const v128_t n = wasm_v128_load(N);
    const v128_t ns = wasm_v128_xor(n, wasm_v128_load(S));
    const v128_t nw = wasm_v128_xor(n, wasm_v128_load(W));
    const v128_t ne = wasm_v128_xor(n, wasm_v128_load(E));
    const v128_t d = wasm_v128_or(wasm_v128_or(ns, nw),
                                  wasm_v128_or(ne, wasm_v128_load(pinned)));
    return wasm_i32x4_bitmask(wasm_i32x4_eq(d, wasm_i32x4_const_splat(0)));
}

typedef struct { const u128 *mj; const u128 *cj; const uint64_t *thr; } lazy_t;

static inline void lazy_flip(int32_t *C, const int32_t *CN, const int32_t *ON,
                             const int32_t *OS, i64 u, int off, uint64_t r,
                             const uint64_t *thr) {
    const i64 a = u - 1 + off, b = u + off;
    const int32_t v = CN[u];
    const int m = ((ON[a] > v) << 3) | ((ON[b] > v) << 2)
                | ((OS[a] > v) << 1) |  (OS[b] > v);
    C[u] = v - 1 + 2 * (r < thr[m]);
}

/* One row of one class, for one chain or both. `row` is the state whose
 * output is the value at column 0; parity is that of the class's columns. */
static inline unsigned lazy_row(int32_t *const *P, int32_t *const *pinned,
                            int chains, int parity,
                            const lazy_t *z, u128 row, i64 Wp, i64 i,
                            i64 u0, i64 u1) {
    const int off = parity;
    const int32_t *fix = pinned[parity] + i * Wp;
    int32_t *C[2];
    const int32_t *CN[2], *CS[2], *ON[2], *OC[2], *OS[2];
    for (int c = 0; c < chains; ++c) {
        int32_t *ctr = P[2 * c + parity], *oth = P[2 * c + 1 - parity];
        C[c]  = ctr + i * Wp;
        CN[c] = ctr + (i - 1) * Wp;  CS[c] = ctr + (i + 1) * Wp;
        ON[c] = oth + (i - 1) * Wp;  OS[c] = oth + (i + 1) * Wp;
        OC[c] = oth + i * Wp;
    }
    unsigned flips = 0;
    for (i64 u = u0; u <= u1; u += LAZY_LANES) {
        const unsigned keep = (u1 - u + 1 >= LAZY_LANES)
            ? (1u << LAZY_LANES) - 1 : (1u << (u1 - u + 1)) - 1;
        const unsigned ma = keep & lazy_mask(CN[0] + u, CS[0] + u,
                                      OC[0] + u - 1 + off, OC[0] + u + off,
                                      fix + u);
        const unsigned mb = chains < 2 ? 0
            : keep & lazy_mask(CN[1] + u, CS[1] + u,
                               OC[1] + u - 1 + off, OC[1] + u + off,
                               fix + u);
        for (unsigned m = ma | mb; m; m &= m - 1, ++flips) {
            const int k = __builtin_ctz(m);
            const i64 w = u + k, j = 2 * w + parity;
            const uint64_t r = pcg_out(z->mj[j] * row + z->cj[j]) >> 11;
            if ((ma >> k) & 1) lazy_flip(C[0], CN[0], ON[0], OS[0], w, off, r, z->thr);
            if ((mb >> k) & 1) lazy_flip(C[1], CN[1], ON[1], OS[1], w, off, r, z->thr);
        }
    }
    return flips;
}

/* M^j and 1 + M + ... + M^(j-1) for j up to n + 1, and the thresholds. */
static void lazy_tables(i64 n, const double *pu, u128 *mj, u128 *gj,
                        uint64_t *thr) {
    mj[0] = 1; gj[0] = 0;
    for (i64 j = 0; j < n + 1; ++j) {
        mj[j + 1] = mj[j] * PCG_MULT;
        gj[j + 1] = gj[j] + mj[j];
    }
    /* The reference tests (x >> 11) * 2^-53 < pu. Scaling by 2^53 is exact,
     * so for the integer x >> 11 that is x >> 11 < ceil(pu * 2^53). */
    for (int m = 0; m < 16; ++m) {
        const double y = pu[m] * 9007199254740992.0;
        thr[m] = (uint64_t)y;
        if ((double)thr[m] < y) ++thr[m];
    }
}

static i64 sixvertex_run_lazy(double *Hlo, double *Hhi, const double *pu, i64 n, i64 T,
                       const uint64_t *seeds, i64 check_every,
                       const double *fixed) {
    const i64 size = n + 1, Wp = sixvertex_row_stride(n);
    const size_t pb = (size_t)size * Wp * sizeof(int32_t);
    const size_t tb = (size_t)(size + 1) * sizeof(u128);
    i64 detected = -1;
    if (check_every < 1) check_every = 1;

    int32_t *P[6];                       /* two chains, and what is pinned */
    for (int k = 0; k < 6; ++k) P[k] = calloc(1, pb);
    u128 *mj = malloc(tb), *gj = malloc(tb), *cj = malloc(tb);
    u128 *rows = malloc(tb);
    if (!P[0] || !P[1] || !P[2] || !P[3] || !P[4] || !P[5] || !mj || !gj || !cj || !rows) {
        for (int k = 0; k < 6; ++k) free(P[k]);
        free(mj); free(gj); free(cj); free(rows);
        return -2;
    }
    sixvertex_split(Hlo, n, P[0], P[1]);
    sixvertex_split(Hhi, n, P[2], P[3]);
    if (fixed) sixvertex_split(fixed, n, P[4], P[5]);

    uint64_t thr[16];
    lazy_tables(n, pu, mj, gj, thr);
    const lazy_t z = {mj, cj, thr};
    const i64 eu0 = 1, eu1 = (n - 1) / 2, ou0 = 0, ou1 = (n - 2) / 2;
    int chains = 2;

    for (i64 t = 0; t < T; ++t) {
        const uint64_t *sd = seeds + 4 * t;
        const u128 s0  = (((u128)sd[0]) << 64) | sd[1];
        const u128 inc = (((u128)sd[2]) << 64) | sd[3];
        for (i64 j = 0; j <= size; ++j) cj[j] = gj[j] * inc;
        rows[0] = s0 * PCG_MULT + inc;
        for (i64 i = 1; i < size; ++i) rows[i] = rows[i - 1] * mj[size] + cj[size];

        /* the windowed traversal of scan_split_wave */
        i64 r = 1;
        for (i64 i = 2; i <= n + 1; i += 2) {
            if (i <= n - 1) {
                lazy_row(P, P + 4, chains, 0, &z, rows[i], Wp, i, eu0, eu1);
                lazy_row(P, P + 4, chains, 1, &z, rows[i], Wp, i, ou0, ou1);
            }
            for (; r <= i - 1 && r <= n - 1; r += 2) {
                lazy_row(P, P + 4, chains, 0, &z, rows[r], Wp, r, eu0, eu1);
                lazy_row(P, P + 4, chains, 1, &z, rows[r], Wp, r, ou0, ou1);
            }
        }
        if (chains == 2 && (t + 1) % check_every == 0
                && memcmp(P[0], P[2], pb) == 0 && memcmp(P[1], P[3], pb) == 0) {
            chains = 1;
            detected = t + 1;
        }
    }
    sixvertex_merge(Hlo, n, P[0], P[1]);
    if (chains == 1) memcpy(Hhi, Hlo, (size_t)size * size * sizeof(double));
    else             sixvertex_merge(Hhi, n, P[2], P[3]);
    for (int k = 0; k < 6; ++k) free(P[k]);
    free(mj); free(gj); free(cj); free(rows);
    return detected;
}

