/* One sample shared between threads: a band of rows each (see bands.c).
 *
 * Only in exact-mt.wasm, whose memory is shared. One worker leads. The others
 * are in vt_help() all their lives, mostly asleep, and touch nothing but a
 * band they have claimed, so none has to be waited for before a sample begins,
 * or after it. In a step every band goes a few sweeps on. Each thread has one
 * of its own, so that its rows stay in the cache of its core, and only if
 * another thread is late with one does it do that one too. So helpers that are
 * slow to start, or have no core to run on, hold nobody up, except for a band
 * they are in the middle of.
 *
 * `ticket` is the number of the step, then in 8 bits how many bands it has.
 * claim[band] is the last step in which the band was taken. It goes from
 * step - 1 to step for whoever is first; a thread that comes too late for its
 * step finds another number there, and takes nothing.
 *
 * Included by kernel.c.
 */
#include "bands.c"
#include "crew.c"

#define SPIN 20000                      /* looks before sleeping */
#define PATIENCE 1000                   /* looks before doing another's band */

static struct {
    _Atomic int32_t ticket;
    char apart1[60];
    _Atomic int32_t left;               /* bands not finished */
    char apart2[60];
    _Atomic int32_t claim[MOST_BANDS];
    _Atomic int32_t here;               /* helpers that have come */
    _Atomic int32_t differ;             /* where the chains do, after a block */
    bands_t s;
    int bands, deep, what;              /* what: of the enum in crew.c */
    /* what the step is */
    int first, t0, block, seed_words;
    const uint32_t *seed;
} team __attribute__((aligned(64)));

#define LOOK(p)   __c11_atomic_load(p, __ATOMIC_ACQUIRE)
#define PUT(p, v) __c11_atomic_store(p, v, __ATOMIC_RELEASE)
#define WAKE(p)   __builtin_wasm_memory_atomic_notify((int32_t *)(p), 0xffffffffu)

static void team_sleep(_Atomic int32_t *at, int32_t seen) {
    for (int k = 0; k < SPIN; ++k)
        if (LOOK(at) != seen) return;
    __builtin_wasm_memory_atomic_wait32((int32_t *)at, seen, -1);
}

static void team_take(int32_t step, int k) {
    int32_t was = step - 1;
    if (!__c11_atomic_compare_exchange_strong(&team.claim[k], &was, step,
                                              __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
        return;
    /* the step cannot end before this band does, so the rest of team is its */
    switch (team.what) {
    case CREW_SWEEP: crew_sweep(k); break;
    case CREW_TURN: crew_turn(k); break;
    case CREW_FLIP: crew_flip(k, step); break;
    case CREW_TALLY: crew_tally(k); break;
    case CREW_CHAIN: loops_chain_go(crew.s, crew.s->step + k); break;
    default:
        if (bands_go(&team.s, k, step, team.first, team.block, team.t0, team.seed,
                     team.seed_words, FOR_CFTP))
            PUT(&team.differ, 1);
    }
    if (__c11_atomic_fetch_sub(&team.left, 1, __ATOMIC_ACQ_REL) == 1)
        WAKE(&team.left);
}

/* What there is to do in the step of ticket t, for thread `me`. */
static void team_work(int32_t t, int me) {
    const int32_t step = t >> 8;
    const int bands = t & 255;
    if (me < bands) team_take(step, me);
    for (int k = 0; k < PATIENCE; ++k)
        if (!LOOK(&team.left) || LOOK(&team.ticket) != t) return;
    for (int k = 0; k < bands; ++k)
        if (LOOK(&team.claim[k]) == step - 1) team_take(step, k);
}

static void team_step(int32_t step) {
    const int32_t t = step << 8 | team.bands;
    PUT(&team.left, team.bands);
    PUT(&team.ticket, t);
    WAKE(&team.ticket);
    team_work(t, 0);
    for (int32_t n; (n = LOOK(&team.left)) != 0;) team_sleep(&team.left, n);
}

/* The number of the next step, with every band free to be taken in it. Steps are
 * numbered on from the last, and begin again before 2^23. A number then comes
 * back only after far longer than any thread is late. */
static int32_t team_ready(void) {
    int32_t step = (LOOK(&team.ticket) >> 8) + 2;
    if (step > 1 << 22) step = 2;
    for (int k = 0; k < MOST_BANDS; ++k) PUT(&team.claim[k], step - 1);
    return step;
}

static void team_run(bits_t *z, const uint32_t *seed, int seed_words, int from,
                     int count) {
    if (team.bands < 2) {
        bits_run(z, seed, seed_words, from, count);
        return;
    }
    bands_cut(&team.s, team.bands, team.deep, NULL);
    team.first = 1;
    team.seed = seed;
    team.seed_words = seed_words;
    int32_t step = team_ready();
    team.what = FOR_SAMPLE;
    for (int b = from; b > from - count; --b) {
        if (step > (1 << 22) + (1 << 21)) {
            step = 2 | (step & 1);
            for (int k = 0; k < MOST_BANDS; ++k) PUT(&team.claim[k], step - 1);
        }
        team.block = b;
        PUT(&team.differ, 0);
        for (team.t0 = 0; team.t0 < BLOCK; team.t0 += team.deep) {
            team_step(step++);
            team.first = 0;
        }
        if (team.s.band[0].z.chains == 2 && !LOOK(&team.differ))
            for (int k = 0; k < team.bands; ++k) team.s.band[k].z.chains = 1;
    }
    bands_join(&team.s);
}

/* The leader, after opening z and before running it. Returns 0 if there is no
 * memory. */
EXPORT(vt_team_open) int vt_team_open(bits_t *z) {
    return bands_open(&team.s, z, MOST_BANDS);
}

/* Between runs: how many bands to cut the rows into. Has no effect on the
 * sample. Returns the number it settled for. */
EXPORT(vt_team_bands) int vt_team_bands(bits_t *z, int bands) {
    return team.bands = bands_plan(z, bands, &team.deep);
}

/* Helper `me` = 1, 2, ...; does not return. */
EXPORT(vt_help) void vt_help(int me) {
    __c11_atomic_fetch_add(&team.here, 1, __ATOMIC_ACQ_REL);
    for (int32_t seen = 0;;) {
        team_sleep(&team.ticket, seen);
        seen = LOOK(&team.ticket);
        team_work(seen, me);
    }
}

/* Its stack: an instance starts on the leader's. */
EXPORT(vt_help_stack) void *vt_help_stack(int me) {
    static char stacks[32 + 1][16384] __attribute__((aligned(64)));
    return stacks[me + 1];              /* they grow down, from the end of me */
}

/* loops_go in _loops.c, with the rows cut in `bands`: one step at the present
 * size, and on to the next after its last. */
static int crew_go(loops_t *s, int bands) {
    const int n = s->size[s->level];
    if (loops_apart(s) && bands > CHAINS - s->step) bands = CHAINS - s->step;
    if (bands < 2) return loops_go(s);
    if (loops_apart(s)) {
        int rc = 0;
        team.bands = bands;
        team.what = CREW_CHAIN;
        team_step(team_ready());
        while (bands--) rc = loops_next(s);
        return rc;
    }
    if (!s->edge) return loops_go(s);
    if (crew.level != s->level) {
        if (!bands_open(&crew.b, s->z, MOST_BANDS)) return -2;
        crew.level = s->level;
        crew.asked = 0;
    }
    if (bands > MOST_BANDS) bands = MOST_BANDS;
    if (crew.asked != bands) {
        i64 cut[MOST_BANDS + 1];
        const int deep = 8;
        crew.asked = bands;
        crew.bands = crew_cut(bands, 2 * deep, cut);
        if (crew.bands > 1) bands_cut(&crew.b, crew.bands, deep, cut);
    }
    if (crew.bands < 2) return loops_go(s);
    bands = team.bands = crew.bands;
    int32_t step = team_ready();

    /* loops */
    loops_many g = s->g;
    uint32_t none[LANES];
    for (int k = 0; k <= bands; ++k) crew.row[k] = (int)((i64)n * k / bands);
    for (int k = 0; k < bands; ++k) {
        crew.base[k] = crew.row[k] * n + k * (n + 3);
        crew.from[k] = g;
        for (i64 q = (i64)(crew.row[k + 1] - crew.row[k]) * ((n + LANES - 1) / LANES);
             k < bands - 1 && q > 0; --q)
            loops_draws(&g, none);
    }
    team.what = CREW_SWEEP;
    team_step(step++);
    int good = 1;
    for (int k = 0; k < bands - 1; ++k)
        good &= !memcmp(&crew.to[k], &crew.from[k + 1], sizeof g);
    if (!good) loops_step(s->X, n, &s->law, &s->g, &s->room);
    else {
        for (int k = 0; k < bands; ++k) {
            const int32_t *out = crew.out + (size_t)k * (n + 16);
            const int32_t next = k < bands - 1 ? crew.base[k + 1] : 0;
            if (next) loops_join(crew.up, next, 0);
            for (int j = 0; j < n; ++j)
                loops_join(crew.up, out[j], next ? next + 1 + j : 0);
            crew.shift[k] = k ? crew.shift[k - 1] + (crew.base[k] + 1 + n)
                                - crew.end[k - 1] : 0;
        }
        s->g = crew.to[bands - 1];
        const int32_t labels = crew.end[bands - 1] - crew.shift[bands - 1];
        for (int32_t e = 0; e < labels; e += 32 * LANES)
            loops_draws(&s->g, crew.coins + (e >> 5));
        team.what = CREW_TURN;
        team_step(step++);
    }

    /* flips, as loops_flips has them */
    team.what = CREW_FLIP;
    const i64 block = ((i64)s->level << 25) + ((i64)s->step << 10);
    crew.first = 1;
    for (int b = 0; b <= s->edge; ++b) {
        const int sweeps = b ? BLOCK : LOOPS_INSIDE;
        const int by = crew.b.deep;
        crew.only = b ? s->only : NULL;
        crew.block = block + b;
        for (crew.t0 = 0; crew.t0 < sweeps; crew.t0 += by) {
            crew.last = b == s->edge && crew.t0 + by >= sweeps;
            team_step(step++);
            crew.first = 0;
        }
    }
    if (loops_wanted(s)) {
        team.what = CREW_TALLY;
        team_step(step++);
    }
    return loops_next(s);
}
EXPORT(vt_crew_open) int vt_crew_open(loops_t *s) { return crew_open(s); }
EXPORT(vt_crew_go) int vt_crew_go(loops_t *s, int bands) { return crew_go(s, bands); }
/* Threads there are by now: helpers take a while to start. */
EXPORT(vt_crew_here) int vt_crew_here(void) { return 1 + LOOK(&team.here); }
/* 0 where the rows are not cut in bands: the sizes to begin with. */
EXPORT(vt_crew_size) int vt_crew_size(const loops_t *s) {
    return s->edge ? s->size[s->level] : 0;
}
