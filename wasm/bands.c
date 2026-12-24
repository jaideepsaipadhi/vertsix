/* A sample cut in bands of rows, for threads to take one each.
 *
 * A row's next state depends on itself and the rows on either side, and its
 * random numbers are its own. So if a band has its neighbours' nearest `deep`
 * rows as well, states and generators, it can go `deep` sweeps on by itself,
 * giving up one of those rows on each side in every sweep. Then it hands its
 * own outer rows to its neighbours and takes theirs. What neighbours both
 * compute, deep rows in all per band and sweep, is the price of meeting only
 * once in `deep` sweeps.
 *
 * EVERY BAND IS IN MEMORY OF ITS OWN, and rows change hands through copies.
 * With all of them in one array two threads were slower than one: cores took
 * the lines around the edges from one another in every sweep, and, as they
 * fetch ahead, lines well beyond the edges too.
 *
 * Row r of parity 0 lies between rows r - 1 and r of parity 1, and parity 0
 * goes first. So with rows [lo, hi) at hand, sweep t of the `deep` can do
 *      parity 0:  [lo + t + 1, hi - t)     parity 1:  [lo + t + 1, hi - t - 1)
 * and after the last, t = deep - 1, both are right in [lo + deep, hi - deep).
 * At the ends of the lattice nothing is given up.
 *
 * Plain C, included by team.c.
 */
#define MOST_BANDS 16
#define MOST_DEEP 32

typedef struct {
    bits_t z;                   /* rows [lo, hi) of the sample, first = lo */
    i64 a, b, lo, hi;           /* its own are [a, b) */
    uint32_t *out[2][2];        /* handed over: step parity; up or down */
} band_t;

typedef struct {
    bits_t *z;                  /* the whole sample */
    int bands, deep;
    uint32_t *room;
    size_t size;                /* of it, in words */
    band_t band[MOST_BANDS];
} bands_t;

/* Words handed over for `rows` rows: two chains, and the generators. */
static size_t bands_message(const bits_t *z, i64 rows) {
    return (size_t)((8 * z->busy_words + 6) * rows + 15) & ~(size_t)15;
}

static size_t bands_page(size_t words) { return (words + 1023) & ~(size_t)1023; }

/* Room for any cut into at most `most` bands. Returns 0 if out of memory. */
static int bands_open(bands_t *s, bits_t *z, int most) {
    const size_t line = (size_t)(3 * 4 * (z->words + 2) + 6);
    s->z = z;
    s->bands = 1;
    s->size = line * (size_t)(z->busy_rows
                              + most * (2 * MOST_DEEP + 2 * PAD + 32))
              + (size_t)most * (4 * bands_message(z, MOST_DEEP) + 8 * 1024);
    s->room = malloc(s->size * 4 + 4096);
    if (!s->room) return 0;
    s->room = (uint32_t *)(((uintptr_t)s->room + 4095) & ~(uintptr_t)4095);
    return 1;
}

static size_t band_at(const bits_t *z, int part, i64 w) {   /* part: rp, cp */
    return bits_at(z, part >> 1, part & 1, w);
}

/* Rows [from, to) of the sample, from one set of rows to another. */
static void bands_copy(bits_t *to_, const bits_t *from_, uint32_t *X,
                       const uint32_t *Y, i64 from, i64 to) {
    for (int part = 0; part < 4; ++part)
        for (i64 w = 0; w < from_->words; ++w)
            memcpy(X + band_at(to_, part, w) + (from - to_->first),
                   Y + band_at(from_, part, w) + (from - from_->first),
                   (size_t)(to - from) * 4);
}

/* How many bands to use if asked for `bands`, none of them too thin, and how
 * deep: meeting costs the same however thin they are, and what they compute
 * twice is more of a thin one. */
static int bands_plan(const bits_t *z, int bands, int *deep) {
    if (bands > MOST_BANDS) bands = MOST_BANDS;
    while (bands > 1 && z->busy_rows / bands < 12) --bands;
    const i64 rows = z->busy_rows / bands;
    *deep = rows < 24 ? 4 : rows < 160 ? 8 : 16;
    return bands;
}

/* Cut the sample, in two or more: before rows cut[1], cut[2], ..., or evenly if
 * cut is NULL. deep must divide BLOCK, and bands must have that many rows. */
static void bands_cut(bands_t *s, int bands, int deep, const i64 *cut) {
    const bits_t *z = s->z;
    s->bands = bands;
    s->deep = deep;
    size_t at = 0;
    for (int k = 0; k < bands; ++k) {
        band_t *p = &s->band[k];
        p->a = cut ? cut[k] : z->busy_rows * k / bands;
        p->b = cut ? cut[k + 1] : z->busy_rows * (k + 1) / bands;
        p->lo = k ? p->a - deep : 0;
        p->hi = k < bands - 1 ? p->b + deep : z->busy_rows;
        p->z = *z;
        p->z.first = p->lo;
        p->z.busy_rows = p->z.rows = p->hi - p->lo;
        p->z.stride = ((p->z.rows + 1 + 15) & ~(i64)15) + 2 * PAD;
        p->z.cells = (size_t)(4 * (z->words + 2) * p->z.stride);
        uint32_t **parts[4] = {&p->z.chain[0], &p->z.chain[1], &p->z.free_,
                               &p->z.rng};
        for (int q = 0; q < 4; ++q) {
            *parts[q] = s->room + at;
            at += q < 3 ? p->z.cells : (size_t)(6 * p->z.stride);
        }
        for (int q = 0; q < 4; ++q) {
            p->out[q >> 1][q & 1] = s->room + at;
            at += bands_message(z, deep);
        }
        at = bands_page(at);
        memset(p->z.chain[0], 0, 3 * p->z.cells * 4);
        /* and a row beyond, which at the ends of the lattice is its rim */
        const i64 from = p->lo ? p->lo : -1, to = p->hi + 1;
        for (int c = 0; c < z->chains; ++c)
            bands_copy(&p->z, z, p->z.chain[c], z->chain[c], from, to);
        bands_copy(&p->z, z, p->z.free_, z->free_, from, to);
    }
}

/* Put it together again. */
static void bands_join(bands_t *s) {
    bits_t *z = s->z;
    z->chains = s->band[0].z.chains;
    for (int k = 0; k < s->bands; ++k)
        for (int c = 0; c < z->chains; ++c)
            bands_copy(z, &s->band[k].z, z->chain[c], s->band[k].z.chain[c],
                       s->band[k].a, s->band[k].b);
}

/* `deep` rows from `row` on, out to a message or in from one. */
static void band_message(band_t *p, uint32_t *m, i64 row, i64 deep, int in) {
    bits_t *z = &p->z;
    const i64 r = row - p->lo;
    const size_t bytes = (size_t)deep * 4;
#define MOVE(here) do {                                                       \
        if (in) memcpy(here, m, bytes); else memcpy(m, here, bytes);          \
        m += deep;                                                            \
    } while (0)
    for (int c = 0; c < z->chains; ++c)
        for (int part = 0; part < 4; ++part)
            for (i64 w = 0; w < z->busy_words; ++w)
                MOVE(z->chain[c] + band_at(z, part, w) + r);
    for (int q = 0; q < 6; ++q) MOVE(z->rng + q * z->stride + r);
#undef MOVE
}

/* Sweeps [t0, t0 + deep) of a block for band k. `step` counts these; first:
 * the first since the sample was cut. Returns 1 if this ends the block and
 * the chains still differ here. */
static int bands_go(bands_t *s, int k, int step, int first, i64 block, int t0,
                    const uint32_t *seed, int seed_words, uint32_t purpose) {
    band_t *p = &s->band[k];
    bits_t *z = &p->z;
    const int deep = s->deep;
    if (!first) {
        const int was = !(step & 1);
        if (k) band_message(p, s->band[k - 1].out[was][1], p->lo, deep, 1);
        if (k < s->bands - 1)
            band_message(p, s->band[k + 1].out[was][0], p->b, deep, 1);
    }
    if (!t0) bits_seed(z, seed, seed_words, block, purpose);
    const uint32_t words = bits_words(z);
    for (int t = 0; t < deep; ++t) {
        const i64 from = k ? t + 1 : 0;
        const i64 cut = k < s->bands - 1 ? t : 0;
        const uint32_t count = z->count + (uint32_t)(t0 + t) * words;
        bits_some(z, t0 + t, count, 0, from, z->busy_rows - cut);
        bits_some(z, t0 + t, count, 1, from,
                  z->busy_rows - (k < s->bands - 1 ? t + 1 : 0));
    }
    band_message(p, p->out[step & 1][0], p->a, deep, 0);
    band_message(p, p->out[step & 1][1], p->b - deep, deep, 0);
    if (t0 + deep < BLOCK || z->chains < 2) return 0;
    for (int part = 0; part < 4; ++part)
        for (i64 w = 0; w < z->busy_words; ++w) {
            const size_t at = band_at(z, part, w) + (size_t)(p->a - p->lo);
            if (memcmp(z->chain[0] + at, z->chain[1] + at,
                       (size_t)(p->b - p->a) * 4))
                return 1;
        }
    return 0;
}
