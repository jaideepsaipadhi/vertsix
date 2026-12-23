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

#define SPIN 20000                      /* looks before sleeping */
#define PATIENCE 1000                   /* looks before doing another's band */

static struct {
    _Atomic int32_t ticket;
    char apart1[60];
    _Atomic int32_t left;               /* bands not finished */
    char apart2[60];
    _Atomic int32_t claim[MOST_BANDS];
    _Atomic int32_t differ;             /* where the chains do, after a block */
    bands_t s;
    int bands, deep;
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
    if (bands_go(&team.s, k, step, team.first, team.block, team.t0, team.seed,
                 team.seed_words))
        PUT(&team.differ, 1);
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

static void team_run(bits_t *z, const uint32_t *seed, int seed_words, int from,
                     int count) {
    if (team.bands < 2) {
        bits_run(z, seed, seed_words, from, count);
        return;
    }
    bands_cut(&team.s, team.bands, team.deep);
    team.first = 1;
    team.seed = seed;
    team.seed_words = seed_words;
    /* Steps are numbered on from the last, and begin again before 2^23. A
     * number then comes back only after far longer than any thread is late. */
    int32_t step = (LOOK(&team.ticket) >> 8) + 2;
    if (step > 1 << 22) step = 2;
    for (int k = 0; k < MOST_BANDS; ++k) PUT(&team.claim[k], step - 1);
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
