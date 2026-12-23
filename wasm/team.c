/* One sample shared between threads: bands of rows (see _bits.c).
 *
 * Only in exact-mt.wasm, whose memory is shared. One worker leads. The others
 * are in vt_help() all their lives, mostly asleep, and touch nothing but the
 * piece they have claimed, so none has to be waited for before a sample
 * begins, or after it. A block of sweeps is cut in
 * steps: even ones are bands, odd ones the wedges between them. Each thread
 * has a band of its own, so that its rows stay in the cache of its core, and
 * only if another thread is late with one does it do that one too. So helpers
 * that are slow to start, or have no core to run on, hold nobody up, except
 * for a piece they are in the middle of.
 *
 * `ticket` is the number of the step, then in 8 bits how many pieces it has.
 * claim[parity of the step][piece] is the last step in which the piece was
 * taken. It goes from step - 2 to step for whoever is first; a thread that
 * comes too late for its step finds another number there, and takes nothing.
 *
 * Included by kernel.c.
 */
#define SPIN 20000                      /* looks before sleeping */
#define PATIENCE 1000                   /* looks before doing another's piece */
#define MOST_BANDS 32

static struct {
    _Atomic int32_t ticket;
    char apart1[60];
    _Atomic int32_t left;
    char apart2[60];
    _Atomic int32_t claim[2][MOST_BANDS];
    bits_t *z;
    bits_cut cut;
    int t0;
} team __attribute__((aligned(64)));

#define LOOK(p)   __c11_atomic_load(p, __ATOMIC_ACQUIRE)
#define PUT(p, v) __c11_atomic_store(p, v, __ATOMIC_RELEASE)
#define WAKE(p)   __builtin_wasm_memory_atomic_notify((int32_t *)(p), 0xffffffffu)

static void team_sleep(_Atomic int32_t *at, int32_t seen) {
    for (int k = 0; k < SPIN; ++k)
        if (LOOK(at) != seen) return;
    __builtin_wasm_memory_atomic_wait32((int32_t *)at, seen, -1);
}

static int team_take(int32_t step, int piece) {
    int32_t was = step - 2;
    if (!__c11_atomic_compare_exchange_strong(&team.claim[step & 1][piece], &was,
                                              step, __ATOMIC_ACQ_REL,
                                              __ATOMIC_ACQUIRE))
        return 0;
    /* the step cannot end before this piece does, so z, cut and t0 are its */
    if (step & 1) bits_wedge(team.z, team.cut, piece, team.t0);
    else          bits_band(team.z, team.cut, piece, team.t0);
    if (__c11_atomic_fetch_sub(&team.left, 1, __ATOMIC_ACQ_REL) == 1)
        WAKE(&team.left);
    return 1;
}

/* What there is to do in the step of ticket t, for thread `me`. */
static void team_work(int32_t t, int me) {
    const int32_t step = t >> 8;
    const int pieces = t & 255;
    if (me < pieces) team_take(step, me);
    for (int k = 0; k < PATIENCE; ++k)
        if (!LOOK(&team.left) || LOOK(&team.ticket) != t) return;
    for (int p = 0; p < pieces; ++p)
        if (LOOK(&team.claim[step & 1][p]) == step - 2) team_take(step, p);
}

static void team_step(int32_t step) {
    const int pieces = team.cut.bands - (step & 1);
    const int32_t t = step << 8 | pieces;
    PUT(&team.left, pieces);
    PUT(&team.ticket, t);
    WAKE(&team.ticket);
    team_work(t, 0);
    for (int32_t n; (n = LOOK(&team.left)) != 0;) team_sleep(&team.left, n);
}

static void team_run(bits_t *z, const uint32_t *seed, int seed_words, int from,
                     int count) {
    if (team.cut.bands < 2) {
        bits_run(z, seed, seed_words, from, count);
        return;
    }
    /* Steps are numbered on from the last, and from 2 again after 2^22. A
     * number then comes back only after far longer than any thread is late. */
    int32_t step = (LOOK(&team.ticket) >> 8) + 1;
    step += step & 1;
    for (int b = from; b > from - count; --b) {
        if (step > 1 << 22) step = 2;
        if (b == from || step == 2)
            for (int p = 0; p < MOST_BANDS; ++p) {
                PUT(&team.claim[0][p], step - 2);
                PUT(&team.claim[1][p], step - 1);
            }
        bits_seed(z, seed, seed_words, b, FOR_CFTP);
        for (team.t0 = 0; team.t0 < BLOCK; team.t0 += team.cut.deep, step += 2) {
            team_step(step);
            team_step(step + 1);
        }
        z->count += BLOCK * bits_words(z);
        bits_meet(z);
    }
}

/* Between runs: how many bands to cut the rows into. Has no effect on the
 * sample. Returns the number it settled for. */
EXPORT(vt_team_bands) int vt_team_bands(bits_t *z, int bands) {
    team.z = z;
    team.cut = bits_plan(z, bands > MOST_BANDS ? MOST_BANDS : bands);
    return team.cut.bands;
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
    static char stacks[MOST_BANDS + 1][16384] __attribute__((aligned(64)));
    return stacks[me + 1];              /* they grow down, from the end of me */
}
