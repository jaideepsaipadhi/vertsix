/* An approximate sample (sixvertex/_loops.c) shared between the threads of
 * team.c, a band of rows each. The sample is the one a single thread draws.
 *
 * FLIPS go by the bands of bands.c, each in memory of its own.
 *
 * LOOPS. In the sweep that hands out labels, a band does not know those that
 * come in from the band above. It takes a place for each, and one for the
 * boundary; its own labels come after them, all in a stretch of the array that
 * is its own. Then the leader joins every place to the label that belongs there.
 * A root is always the first of its labels, and a place always hangs on
 * something before it, so the roots are the labels that would have been roots,
 * and with their places taken off they have the numbers they would have had: so
 * they toss the same coins. The random numbers of a sweep come from one
 * generator, row after row. The leader runs through it to find where each band
 * begins. If a chance had to be settled with more of them on the way, once in
 * 2^32, the next band began in the wrong place, and the step is done again by
 * one thread.
 *
 * THE SMALLEST SIZE is not cut up: its chains are apart from one another, and
 * each is one thread's.
 *
 * Included by team.c.
 */
static struct {
    loops_t *s;
    int bands, asked, level, first, last;
    bands_t b;
    int row[MOST_BANDS + 1];            /* rows of vertices, a band's first */
    int32_t base[MOST_BANDS], end[MOST_BANDS], shift[MOST_BANDS];
    int32_t *up, *pair, *out;
    uint8_t *turn;
    uint32_t *coins;
    loops_many from[MOST_BANDS], to[MOST_BANDS];
    int t0;
    i64 block;
    const uint8_t *only;
} crew;

enum { FOR_SAMPLE, CREW_SWEEP, CREW_TURN, CREW_FLIP, CREW_TALLY, CREW_CHAIN };

/* Before the first step of a sample; 0 if out of memory. */
static int crew_open(loops_t *s) {
    const size_t n = (size_t)s->n, room = n * n + (MOST_BANDS + 1) * (n + 3);
    crew.s = s;
    crew.level = -1;
    crew.up = malloc(room * 4);
    crew.turn = malloc(room);
    crew.pair = malloc(MOST_BANDS * (2 * n + 32) * 4);
    crew.out = malloc(MOST_BANDS * (n + 16) * 4);
    crew.coins = malloc((n * n / 32 + 2 * LANES) * 4);
    return crew.up && crew.turn && crew.pair && crew.out && crew.coins;
}

static void crew_sweep(int k) {
    loops_t *s = crew.s;
    const int n = s->size[s->level], a = crew.row[k];
    const int32_t base = crew.base[k];
    int32_t *in = s->room.over + (size_t)a * n;
    crew.up[base] = base;
    for (int j = 0; j < n; ++j)
        if (k) crew.up[base + 1 + j] = in[j] = base + 1 + j;
        else in[j] = 0;
    crew.to[k] = crew.from[k];
    crew.end[k] = loops_sweep(s->X, n, &s->law, &crew.to[k], crew.up, s->room.over,
                              crew.pair + (size_t)k * (2 * n + 32), a, crew.row[k + 1],
                              base, base + 1 + (k ? n : 0),
                              crew.out + (size_t)k * (n + 16));
}

static inline int crew_coin(int32_t e) { return crew.coins[e >> 5] >> (e & 31) & 1; }

static void crew_turn(int k) {
    loops_t *s = crew.s;
    const int n = s->size[s->level];
    const int32_t base = crew.base[k], *up = crew.up;
    uint8_t *turn = crew.turn;
    for (int32_t e = base; e < crew.end[k]; ++e) {
        int32_t r = up[e];
        if (r == e) turn[e] = e ? crew_coin(e - crew.shift[k]) : 0;
        else if (r >= base) turn[e] = turn[r];
        else {                                  /* hangs on an earlier band */
            while (up[r] != r) r = up[r];
            int q = k;
            while (crew.base[q] > r) --q;
            turn[e] = r ? crew_coin(r - crew.shift[q]) : 0;
        }
    }
    loops_turn(s->X, n, s->room.over, turn, crew.row[k] ? crew.row[k] : 1,
               crew.row[k + 1]);
}

/* Rows [from, to) of band p, from or to those of the sample. */
static void crew_rows(band_t *p, i64 from, i64 to, int load) {
    const loops_t *s = crew.s;
    const int n = s->size[s->level], W = loops_words(n);
    const bits_t *z = &p->z;
    for (i64 r = from; r < to; ++r)
        for (int rp = 0; rp < 2; ++rp) {
            const i64 i = 2 * r + rp;
            if (i < 0 || i > n || (!load && (i < 1 || i >= n))) continue;
            u64 *x = s->X + i * W;
            for (int w = 0; w < W; ++w) {
                uint32_t *even = z->chain[0] + bits_at(z, rp, 0, w) + (r - z->first);
                uint32_t *odd = z->chain[0] + bits_at(z, rp, 1, w) + (r - z->first);
                if (load) {
                    *even = (uint32_t)loops_even(x[w]);
                    *odd = (uint32_t)loops_even(x[w] >> 1);
                } else x[w] = loops_spread(*even) | loops_spread(*odd) << 1;
            }
        }
}

/* Rows for bands with as much to do each: most sweeps are of the marked tiles
 * only, and those crowd where the curve runs along the rows, at the top and the
 * bottom. No band has fewer than `least` rows. Returns how many there are. */
static int crew_cut(int bands, int least, i64 *cut) {
    const loops_t *s = crew.s;
    const bits_t *z = s->z;
    const i64 rows = z->busy_rows;
    double all = 0, done = 0;
#define COST(r) ({                                                            \
        int on = 0;                                                           \
        for (i64 w = 0; w < z->busy_words; ++w)                               \
            on += s->only[(r) / TILE * z->words + w];                         \
        (double)LOOPS_INSIDE * z->busy_words + (double)BLOCK * s->edge * on; })
    for (i64 r = 0; r < rows; ++r) all += COST(r);
    int k = 0;
    cut[0] = 0;
    for (i64 r = 0; r < rows && k < bands - 1; ++r) {
        done += COST(r);
        if (done * bands >= all * (k + 1) && r + 1 - cut[k] >= least
                && rows - (r + 1) >= least)
            cut[++k] = r + 1;
    }
#undef COST
    cut[++k] = rows;
    return k;
}

static void crew_flip(int k, int step) {
    band_t *p = &crew.b.band[k];
    if (crew.first) crew_rows(p, p->lo ? p->lo : -1, p->hi + 1, 1);
    p->z.only = crew.only;
    bands_go(&crew.b, k, step, crew.first, crew.block, crew.t0, crew.s->seed,
             crew.s->seed_words, FOR_GROWING);
    if (crew.last) crew_rows(p, p->a, p->b, 0);
}

static void crew_tally(int k) {
    const int m = crew.s->size[crew.s->level] + 1;
    loops_tally(crew.s, m * k / crew.bands, m * (k + 1) / crew.bands);
}
