/* The samplers of the page as a program of its own, for the app: the same C, with
 * the vectors of this processor instead of the 128 bits a browser has, and its
 * threads. It reads requests from stdin and answers on stdout, one at a time; to
 * stop it in the middle, end it. app/main.js starts as many as are wanted.
 *
 *     engine THREADS        serves
 *     engine --level        says which of the builds this processor can run
 *
 * REQUEST, little-endian: struct request below; then for each of `seeds` its
 * number of 32-bit words and four words; then, if `edges`, the lowest and the
 * highest heights, int16, and, if edges is 2, a byte for each height that may not
 * move.
 * ANSWER, frames of a type and a length, uint32, and so many bytes: PROGRESS,
 * three doubles done, T, attempts; SAMPLE, uint32 sweeps and attempts, then the
 * heights, int16; FAILED, a text; and END.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#endif

/* What a request takes is given back when it is answered. The sources free some
 * of it themselves, and wasm/ none. */
typedef struct block { struct block *next, *last; void *whole; size_t pad; } block;
static block kept = {&kept, &kept, 0, 0};
static void *take(size_t n) {
    char *p = n > SIZE_MAX - 256 ? NULL : malloc(n + 128 + sizeof(block));
    if (!p) return NULL;
    char *q = (char *)(((uintptr_t)p + sizeof(block) + 63) & ~(uintptr_t)63);
    block *b = (block *)q - 1;
    b->whole = p;
    b->next = kept.next; b->last = &kept;
    kept.next->last = b; kept.next = b;
    return q;
}
static void *take0(size_t n, size_t m) {
    void *p = m && n > SIZE_MAX / m ? NULL : take(n * m);
    return p ? memset(p, 0, n * m) : NULL;
}
static void give(void *p) {
    if (!p) return;
    block *b = (block *)p - 1;
    b->last->next = b->next; b->next->last = b->last;
    free(b->whole);
}
static void give_all(void) { while (kept.next != &kept) give(kept.next + 1); }
#define malloc take
#define calloc take0
#define free give

#include "../sixvertex/_loops.c"         /* which includes _bits.c */
#include "../sixvertex/_cpu.c"
_Static_assert(PLANES == 10, "a seed names a sample of this many planes");

/* Only now: windows.h has names of its own, one of them PLANES, which the
 * samplers would take for theirs. */
#undef malloc
#undef calloc
#undef free
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOGDI
#define NOMINMAX
#include <windows.h>
#endif
#define malloc take
#define calloc take0
#define free give

/* --- wasm/team.c, on threads of the system -------------------------------- */
#define EXPORT(name) static __attribute__((unused))
#if defined(_WIN32)
/* Windows 8 and later has them; looked up, since not every linker knows where. */
typedef BOOL (WINAPI *wait_on)(volatile VOID *, PVOID, SIZE_T, DWORD);
typedef VOID (WINAPI *wake_at)(PVOID);
static wait_on wait_on_address;
static wake_at wake_by_address;
static int find_waiting(void) {
    HMODULE m = LoadLibraryA("api-ms-win-core-synch-l1-2-0.dll");
    if (!m) return 0;
    wait_on_address = (wait_on)(void (*)(void))GetProcAddress(m, "WaitOnAddress");
    wake_by_address = (wake_at)(void (*)(void))GetProcAddress(m, "WakeByAddressAll");
    return wait_on_address && wake_by_address;
}
static void sleep_on(int32_t *at, int32_t seen) {
    wait_on_address(at, &seen, sizeof seen, INFINITE);
}
static void wake_all(int32_t *at) { wake_by_address(at); }
#elif defined(__APPLE__)
extern int __ulock_wait(uint32_t op, void *at, uint64_t value, uint32_t micros);
extern int __ulock_wake(uint32_t op, void *at, uint64_t value);
static void sleep_on(int32_t *at, int32_t seen) {
    __ulock_wait(1, at, (uint32_t)seen, 0);              /* UL_COMPARE_AND_WAIT */
}
static void wake_all(int32_t *at) { __ulock_wake(1 | 0x100, at, 0); }
#else
#include <linux/futex.h>
#include <sys/syscall.h>
static void sleep_on(int32_t *at, int32_t seen) {
    syscall(SYS_futex, at, FUTEX_WAIT_PRIVATE, seen, NULL, NULL, 0);
}
static void wake_all(int32_t *at) {
    syscall(SYS_futex, at, FUTEX_WAKE_PRIVATE, INT32_MAX, NULL, NULL, 0);
}
#endif
#define __builtin_wasm_memory_atomic_wait32(at, seen, ns) sleep_on(at, seen)
#define __builtin_wasm_memory_atomic_notify(at, count) wake_all(at)
#include "../wasm/team.c"

static int threads = 1;
#ifdef _WIN32
static DWORD WINAPI helper(void *me) { vt_help((int)(intptr_t)me); return 0; }
static int start(int me) {
    HANDLE t = CreateThread(NULL, 1 << 20, helper, (void *)(intptr_t)me, 0, NULL);
    if (t) CloseHandle(t);
    return t != NULL;
}
static double now(void) {
    LARGE_INTEGER t, f;
    QueryPerformanceCounter(&t); QueryPerformanceFrequency(&f);
    return 1000.0 * (double)t.QuadPart / (double)f.QuadPart;
}
#else
static void *helper(void *me) { vt_help((int)(intptr_t)me); return NULL; }
static int start(int me) {
    pthread_t t;
    if (pthread_create(&t, NULL, helper, (void *)(intptr_t)me)) return 0;
    pthread_detach(t);
    return 1;
}
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1e3 * (double)t.tv_sec + 1e-6 * (double)t.tv_nsec;
}
#endif

/* --- answers --------------------------------------------------------------- */
enum { PROGRESS = 1, SAMPLE, FAILED, END };
static void put(const void *p, size_t n) {
    /* nobody there any more: nothing left to do */
    if (fwrite(p, 1, n, stdout) != n) exit(0);
}
static void frame(uint32_t type, uint32_t length) {
    const uint32_t head[2] = {type, length};
    put(head, sizeof head);
}
static void done_or_exit(void) { if (fflush(stdout)) exit(0); }
static int failed(const char *why) {
    frame(FAILED, (uint32_t)strlen(why));
    put(why, strlen(why));
    return 0;
}
static double told;
static void progress(double done, double T, double attempts) {
    const double t = now(), p[3] = {done, T, attempts};
    if (t - told < 100) return;
    told = t;
    frame(PROGRESS, sizeof p);
    put(p, sizeof p);
    done_or_exit();
}
static int sample_double(const double *H, int n, uint32_t sweeps, uint32_t attempts) {
    const size_t all = (size_t)(n + 1) * (n + 1);
    int16_t *out = take(all * 2);
    if (!out) return failed("not enough memory for this size");
    for (size_t k = 0; k < all; ++k) out[k] = (int16_t)H[k];
    const uint32_t head[2] = {sweeps, attempts};
    frame(SAMPLE, (uint32_t)(8 + all * 2));
    put(head, 8); put(out, all * 2);
    give(out);
    return 1;
}
static int sample_int(const int32_t *H, int n, uint32_t sweeps, uint32_t attempts) {
    const size_t all = (size_t)(n + 1) * (n + 1);
    int16_t *out = take(all * 2);
    if (!out) return failed("not enough memory for this size");
    for (size_t k = 0; k < all; ++k) out[k] = (int16_t)H[k];
    const uint32_t head[2] = {sweeps, attempts};
    frame(SAMPLE, (uint32_t)(8 + all * 2));
    put(head, 8); put(out, all * 2);
    give(out);
    return 1;
}

/* --- requests --------------------------------------------------------------- */
#define MAGIC 0x36787476u               /* "vtx6" */
enum { CFTP, SHUFFLE, GROWN };
typedef struct {
    uint32_t magic, method, n, program;
    uint32_t seeds, run, steps, edges;  /* run: samples from each seed, by moves
                                         * that keep the law, `steps` apart */
    uint32_t first, most;               /* blocks: to begin with, and at most */
    double aa, bb, cc;
} request;

/* How many bands to use, found by trying, as Bands and Crew in
 * static/exact-worker.js do. The samples do not depend on it. */
static const int SIZES[] = {1, 2, 3, 4, 6, 8, 12, 16};
#define COUNT_OF_SIZES 8

static int cftp(const request *q, const uint32_t *seed, int words, const double *lo,
                const double *hi, const double *fixed, double *out,
                uint32_t *sweeps, uint32_t *attempts) {
    const int n = (int)q->n;
    bits_t *z = bits_open(n, q->aa, q->bb, q->cc, fixed);
    if (!z || !z->ordered || !vt_team_open(z)) return -2;
    int queue[COUNT_OF_SIZES], waiting = 0, best = 1, met = 0;
    double cost[MOST_BANDS + 1] = {0}, tried = now(), wait = 100;
#define TRY() do { waiting = 0; tried = now();                                  \
        for (int s = COUNT_OF_SIZES - 1; s >= 0; --s)                           \
            if (SIZES[s] <= threads && vt_team_bands(z, SIZES[s]) == SIZES[s])  \
                queue[waiting++] = SIZES[s]; } while (0)
    TRY();
    *attempts = 0;
    for (int64_t from = q->first ? q->first : 1; from <= q->most; from *= 2) {
        ++*attempts;
        bits_start(z, lo, hi);
        met = 0;
        for (int64_t b = from; b > 0;) {
            if (!waiting && threads > 1 && now() - tried > wait) {
                wait = wait < 500 ? 2 * wait : 1000;
                TRY();
            }
            const int trial = waiting > 0, k = trial ? queue[--waiting] : best;
            vt_team_bands(z, k);
            const double guess = cost[k] > 0 ? cost[k] : cost[best];
            double want = guess > 0 ? (trial ? 2 : 50) / guess : 1;
            if (want > 65536) want = 65536;
            int64_t take_ = (int64_t)(want + .5);
            if (take_ < 1) take_ = 1;
            if (take_ > b) take_ = b;
            const double t = now();
            team_run(z, seed, words, (int)b, (int)take_);
            cost[k] = (now() - t) / (double)take_ + 1e-9;
            b -= take_;
            if (trial && !waiting) {
                best = 1;
                for (int s = 0; s < COUNT_OF_SIZES; ++s)
                    if (cost[SIZES[s]] > 0 && cost[SIZES[s]] < .95 * cost[best])
                        best = SIZES[s];
            }
            if (z->chains == 1 && !met) { met = 1; TRY(); }   /* half the work now */
            progress((double)(from - b) * BLOCK, (double)from * BLOCK, *attempts);
        }
        if (z->chains == 1) {
            memcpy(out, lo, (size_t)(n + 1) * (n + 1) * sizeof *out);
            bits_merge(z, z->chain[0], out);
            *sweeps = (uint32_t)(from * BLOCK);
            return 1;
        }
    }
    return 0;
#undef TRY
}

static int grown(const request *q, const uint32_t *seed, int words) {
    int why, rc = 0;
    loops_t *s = loops_open((int)q->n, q->aa, q->bb, q->cc, seed, words,
                            (int)q->program, &why);
    if (!s) return failed(why == 1 ? "the approximate method cannot do these weights"
                                   : "not enough memory for this size");
    if (threads > 1 && !crew_open(s)) return failed("not enough memory for this size");
    static const int all[] = {1, 2, 4, 6, 8, 12, 16};
    int size = 0, here = 0, at = 0, queue[6], waiting = 0;
    double cost[7] = {0};
    while (!rc) {
        if (threads < 2) rc = loops_go(s);
        else {
            const int now_size = vt_crew_size(s), now_here = vt_crew_here();
            if (!now_size) rc = crew_go(s, now_here);
            else {
                if (now_size != size || now_here != here) {
                    if (now_here != here)
                        for (at = 0; at < 6 && 3 * all[at + 1] <= 2 * now_here; ++at);
                    size = now_size; here = now_here;
                    waiting = 0;
                    memset(cost, 0, sizeof cost);
                    for (int d = 0; d < 6; ++d) {        /* the next, the last, it */
                        const int k = at + (d < 2 ? -1 : d < 4 ? 1 : 0);
                        if (k >= 0 && k < 7 && all[k] <= here) queue[waiting++] = k;
                    }
                }
                const int trial = waiting > 0, k = trial ? queue[--waiting] : at;
                const double t = now();
                rc = crew_go(s, all[k]);
                const double took = now() - t;
                if (trial && !rc && vt_crew_size(s) == size) {
                    if (!cost[k] || took < cost[k]) cost[k] = took;
                    if (!waiting)
                        for (int j = 0; j < 7; ++j)
                            if (cost[j] > 0 && cost[j] < .95 * cost[at]) at = j;
                }
            }
        }
        progress(loops_share(s), 1, 1);
    }
    if (rc != 1) return failed("not enough memory for this size");
    const int ok = sample_int(s->H, (int)q->n, 0, 1);
    loops_close(s);
    return ok;
}

static int answer(const request *q, const uint32_t (*seeds)[5], const double *lo,
                  const double *hi, const double *fixed) {
    const int n = (int)q->n;
    const size_t all = (size_t)(n + 1) * (n + 1);
    double *out = take(all * sizeof *out);
    if (!out) return failed("not enough memory for this size");
    for (uint32_t k = 0; k < q->seeds; ++k) {
        const uint32_t *seed = seeds[k] + 1;
        const int words = (int)seeds[k][0];
        uint32_t sweeps = 0, attempts = 1;
        if (q->method == GROWN) {
            if (!grown(q, seed, words)) return 0;
            continue;
        }
        if (q->method == SHUFFLE) {
            if (sixvertex_shuffle_sample(n, q->aa / q->cc, seed, words, out))
                return failed("not enough memory for this size");
        } else {
            const int rc = cftp(q, seed, words, lo, hi, fixed, out, &sweeps, &attempts);
            if (rc < 0) return failed("the sampler did not start");
            if (!rc) {
                char why[80];
                snprintf(why, sizeof why, "did not coalesce within %llu sweeps",
                         (unsigned long long)q->most * BLOCK);
                return failed(why);
            }
        }
        if (!sample_double(out, n, sweeps, attempts)) return 0;
        if (q->run < 2) continue;
        int32_t *H = take(all * 4);
        if (!H) return failed("not enough memory for this size");
        for (size_t j = 0; j < all; ++j) H[j] = (int32_t)out[j];
        loops_run *s = loops_run_open(H, n, q->aa, q->bb, q->cc, seed, words);
        if (!s) return failed("the moves that keep the law cannot do these weights");
        for (uint32_t j = 1; j < q->run; ++j) {
            loops_run_go(s, (int)q->steps);
            if (!sample_int(s->H, n, 0, 1)) return 0;
        }
        loops_run_close(s);
        give(H);
    }
    return 1;
}

static int get(void *p, size_t n) { return fread(p, 1, n, stdin) == n; }

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--level")) {
        printf("%d\n", vertsix_cpu_level());
        return 0;
    }
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    if (argc > 1) threads = atoi(argv[1]);
    threads = threads < 1 ? 1 : threads > MOST_BANDS ? MOST_BANDS : threads;
#ifdef _WIN32
    if (!find_waiting()) threads = 1;
#endif
    for (int k = 1; k < threads; ++k)
        if (!start(k)) { threads = k; break; }
    request q;
    while (get(&q, sizeof q)) {
        const size_t all = (size_t)(q.n + 1) * (q.n + 1);
        if (q.magic != MAGIC || q.method > GROWN || q.n < 2 || q.n > 8192
                || q.seeds < 1 || q.seeds > 100000 || q.edges > 2
                || q.most > 1u << 24 || q.run > 100000) return 2;
        uint32_t (*seeds)[5] = take(q.seeds * sizeof *seeds);
        double *lo = NULL, *hi = NULL, *fixed = NULL;
        int ok = seeds && get(seeds, q.seeds * sizeof *seeds);
        for (uint32_t k = 0; ok && k < q.seeds; ++k)
            ok = seeds[k][0] >= 1 && seeds[k][0] <= 4;
        if (!ok) return 2;
        if (q.method == CFTP) {
            lo = take(all * 8); hi = take(all * 8);
            if (!lo || !hi) return 2;
            if (q.edges) {
                int16_t *h = take(all * 2);
                for (int e = 0; e < 2; ++e) {
                    if (!h || !get(h, all * 2)) return 2;
                    for (size_t k = 0; k < all; ++k) (e ? hi : lo)[k] = h[k];
                }
            } else for (int i = 0; i <= (int)q.n; ++i)
                for (int j = 0; j <= (int)q.n; ++j) {
                    lo[(size_t)i * (q.n + 1) + j] = i > j ? i - j : j - i;
                    hi[(size_t)i * (q.n + 1) + j] =
                        i + j < (int)q.n ? i + j : 2 * (int)q.n - i - j;
                }
            if (q.edges == 2) {
                unsigned char *f = take(all);
                fixed = take(all * 8);
                if (!f || !fixed || !get(f, all)) return 2;
                for (size_t k = 0; k < all; ++k) fixed[k] = f[k];
            }
        }
        told = now();
        answer(&q, (const uint32_t (*)[5])seeds, lo, hi, fixed);
        give_all();
        frame(END, 0);
        done_or_exit();
    }
    return 0;
}
