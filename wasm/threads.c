/* One coupled pair swept by several threads.
 *
 * The same sweeps as sixvertex_run_lazy, bit for bit. A colour class writes
 * rows of one parity and reads only the other parity, or its own row, so rows
 * can be divided freely as long as every even row is finished before an odd
 * one starts and the reverse: two barriers a sweep.
 *
 * Rows are handed out in contiguous bands, for the sake of the caches. Equal
 * bands would be unequal work, since a frozen row has nothing to flip and a
 * central one is mostly flips, so every 64 sweeps the bands are cut again
 * according to the work counted. Which thread does a row never matters.
 *
 * Included by kernel.c in the build with shared memory only.
 */

typedef struct {
    int32_t *P[6];
    u128 *mj, *gj;
    uint64_t thr[16];
    const uint32_t *seed;
    i64 n;
    int seed_words, threads;
    /* the piece being run, written by thread 0 before it raises `epoch` */
    int k_from, count, chains;
    uint32_t epoch, stop;
    /* barrier */
    uint32_t arrived, phase;
    uint32_t differs;
    int32_t *band;                       /* threads + 1 row numbers */
    uint64_t *work;                      /* per row */
    u128 *scratch;                       /* 2 (size + 1) per thread */
} team_t;

/* Spin before sleeping. A sweep is under 100 us at n = 128, and being woken
 * costs about as much: giving up after 4000 turns made two threads no faster
 * than one, where 40000 and more gave 1.7x at n = 200. */
static void wait_past(uint32_t *word, uint32_t old) {
    for (int spin = 0; spin < 100000; ++spin)
        if (__atomic_load_n(word, __ATOMIC_ACQUIRE) != old) return;
    while (__atomic_load_n(word, __ATOMIC_ACQUIRE) == old)
        __builtin_wasm_memory_atomic_wait32((int *)word, (int)old, -1);
}

static void barrier(team_t *m) {
    const uint32_t phase = __atomic_load_n(&m->phase, __ATOMIC_ACQUIRE);
    if (__atomic_add_fetch(&m->arrived, 1, __ATOMIC_ACQ_REL)
            == (uint32_t)m->threads) {
        __atomic_store_n(&m->arrived, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&m->phase, phase + 1, __ATOMIC_RELEASE);
        __builtin_wasm_memory_atomic_notify((int *)&m->phase, 1 << 30);
    } else {
        wait_past(&m->phase, phase);
    }
}

/* Bands of about equal work. The constant stands for scanning a row. */
static void cut_bands(team_t *m) {
    const i64 last = m->n - 1, per_row = m->n / 4;
    uint64_t total = 0;
    for (i64 i = 1; i <= last; ++i) total += m->work[i] / 64 + per_row;
    uint64_t sum = 0;
    int t = 1;
    m->band[0] = 1;
    for (i64 i = 1; i <= last; ++i) {
        sum += m->work[i] / 64 + per_row;
        m->work[i] = 0;
        while (t < m->threads && sum * m->threads >= total * t)
            m->band[t++] = (int32_t)(i + 1);
    }
    while (t <= m->threads) m->band[t++] = (int32_t)(last + 1);
}

static void team_sweeps(team_t *m, int me) {
    const i64 n = m->n, size = n + 1, Wp = sixvertex_row_stride(n);
    const i64 eu0 = 1, eu1 = (n - 1) / 2, ou0 = 0, ou1 = (n - 2) / 2;
    u128 *cj = m->scratch + (size_t)me * 2 * (size + 1), *rows = cj + size + 1;
    const lazy_t z = {m->mj, cj, m->thr};
    int chains = m->chains;
    for (int t = 0; t < m->count; ++t) {
        uint64_t sd[4];
        fill_schedule_from(m->seed, m->seed_words, m->k_from - t, 1, sd);
        const u128 s0  = (((u128)sd[0]) << 64) | sd[1];
        const u128 inc = (((u128)sd[2]) << 64) | sd[3];
        for (i64 j = 0; j <= size; ++j) cj[j] = m->gj[j] * inc;
        rows[0] = s0 * PCG_MULT + inc;
        for (i64 i = 1; i < size; ++i)
            rows[i] = rows[i - 1] * m->mj[size] + cj[size];

        const i64 from = m->band[me], to = m->band[me + 1];
        for (int odd = 0; odd < 2; ++odd) {
            i64 i = from + ((from & 1) != odd);
            if (i < 2 - odd) i = 2 - odd;
            for (; i < to; i += 2)
                m->work[i] +=
                    lazy_row(m->P, m->P + 4, chains, 0, &z, rows[i], Wp, i, eu0, eu1)
                  + lazy_row(m->P, m->P + 4, chains, 1, &z, rows[i], Wp, i, ou0, ou1);
            barrier(m);
        }
        if ((t + 1) % 64 == 0) {
            if (chains == 2 && from < to) {
                const size_t at = (size_t)(from * Wp),
                             len = (size_t)((to - from) * Wp) * sizeof(int32_t);
                if (memcmp(m->P[0] + at, m->P[2] + at, len)
                        || memcmp(m->P[1] + at, m->P[3] + at, len))
                    __atomic_store_n(&m->differs, 1, __ATOMIC_RELAXED);
            }
            barrier(m);
            if (!__atomic_load_n(&m->differs, __ATOMIC_RELAXED)) chains = 1;
            barrier(m);
            if (me == 0) {
                m->differs = 0;
                cut_bands(m);
            }
            barrier(m);
        }
    }
    if (me == 0) m->chains = chains;
    barrier(m);
}

EXPORT(vt_team) team_t *vt_team(int n, const double *pu, const uint32_t *seed,
                                int seed_words, const double *fixed,
                                int threads) {
    const i64 size = n + 1, Wp = sixvertex_row_stride(n);
    const size_t tb = (size_t)(size + 1) * sizeof(u128);
    team_t *m = calloc(1, sizeof *m);
    if (!m) return NULL;
    for (int k = 0; k < 6; ++k)
        if (!(m->P[k] = calloc(1, (size_t)size * Wp * sizeof(int32_t))))
            return NULL;
    m->mj = malloc(tb); m->gj = malloc(tb);
    m->scratch = malloc(2 * tb * threads);
    m->band = malloc((threads + 1) * sizeof(int32_t));
    m->work = calloc(size, sizeof(uint64_t));
    if (!m->mj || !m->gj || !m->scratch || !m->band || !m->work) return NULL;
    if (fixed) sixvertex_split(fixed, n, m->P[4], m->P[5]);
    lazy_tables(n, pu, m->mj, m->gj, m->thr);
    m->n = n; m->threads = threads;
    m->seed = seed; m->seed_words = seed_words;
    cut_bands(m);
    return m;
}

EXPORT(vt_team_start) void vt_team_start(team_t *m, const double *lo,
                                         const double *hi) {
    sixvertex_split(lo, m->n, m->P[0], m->P[1]);
    sixvertex_split(hi, m->n, m->P[2], m->P[3]);
    m->chains = 2;
}

/* Thread 0: run a piece, with the others. */
EXPORT(vt_team_sweeps) void vt_team_sweeps(team_t *m, int k_from, int count) {
    m->k_from = k_from; m->count = count;
    __atomic_add_fetch(&m->epoch, 1, __ATOMIC_RELEASE);
    __builtin_wasm_memory_atomic_notify((int *)&m->epoch, 1 << 30);
    team_sweeps(m, 0);
}

/* Every other thread: take part until thread 0 is terminated. */
EXPORT(vt_team_join) void vt_team_join(team_t *m, int me) {
    for (uint32_t seen = 0;; ++seen) {
        wait_past(&m->epoch, seen);
        if (__atomic_load_n(&m->stop, __ATOMIC_ACQUIRE)) return;
        team_sweeps(m, me);
    }
}

/* Write the chains back; 1 if they have met. Releases the other threads if
 * `done`. */
EXPORT(vt_team_result) int vt_team_result(team_t *m, double *lo, double *hi,
                                          int done) {
    sixvertex_merge(lo, m->n, m->P[0], m->P[1]);
    if (m->chains == 1) memcpy(hi, lo, (size_t)(m->n + 1) * (m->n + 1) * 8);
    else sixvertex_merge(hi, m->n, m->P[2], m->P[3]);
    if (done) {
        __atomic_store_n(&m->stop, 1, __ATOMIC_RELEASE);
        __atomic_add_fetch(&m->epoch, 1, __ATOMIC_RELEASE);
        __builtin_wasm_memory_atomic_notify((int *)&m->epoch, 1 << 30);
    }
    return m->chains == 1;
}
