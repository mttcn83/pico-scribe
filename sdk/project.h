// An utterance owns the shared workspaces and workers until ps_close_worker.
// Every projection completes before the caller can overwrite a layer bank.
#ifdef PS_X86
#ifndef _WIN32
#include <pthread.h>
#include <sched.h>
#endif

enum { PS_MAX_HELPERS = 3 };
typedef struct {
    int rows, in, out;
    const float *src;
    float *dst;
    W *weights, *bias;
    const int8_t *q;
    const float *scale;
    unsigned csr;
    int avx;
} PsProjection;

static PsProjection ps_job;
static int ps_helpers = -1;
static atomic_int ps_next;

static void ps_run_tiles(void) {
    const PsProjection *r = &ps_job;
    if (!r->avx) {
        // Split the portable BF16 projection on complete ten-row boundaries.
        // Non-AVX decoder projections stay on the calling thread.
        for (;;) {
            int offset = atomic_fetch_add_explicit(&ps_next, 10, memory_order_relaxed);
            if (offset >= r->rows) return;
            int len = r->rows - offset < 10 ? r->rows - offset : 10;
            ps_linear_serial(len, r->in, r->out, (float *)r->src + offset * r->in,
                             r->dst + offset * r->out, r->weights, r->bias);
        }
    }
    // Split by output channels for the short decoder beam. Both worker
    // counts and scheduling order leave each dot product deterministic.
    for (;;) {
        int first = atomic_fetch_add_explicit(&ps_next, 64, memory_order_relaxed);
        if (first >= r->out) return;
        int end = first + 64 < r->out ? first + 64 : r->out;
        if (r->q)
            ps_q_avx(r->rows, r->in, r->out, r->src, r->dst, r->q, r->scale, first, end);
        else
            ps_project_avx(r->rows, r->in, r->out, r->src, r->dst, r->weights, r->bias, first, end);
    }
}

static int ps_worker_count(int cpus) {
    return cpus >= 6 ? PS_MAX_HELPERS : cpus >= 2 ? 1 : 0;
}

#ifdef _WIN32
static PTP_WORK ps_work;

static VOID CALLBACK ps_callback(PTP_CALLBACK_INSTANCE instance, PVOID context, PTP_WORK work) {
    (void)instance;
    (void)context;
    (void)work;
    unsigned old = _mm_getcsr();
    _mm_setcsr(ps_job.csr);
    ps_run_tiles();
    _mm_setcsr(old);
}

static void ps_dispatch(void) {
    if (ps_helpers < 0) {
        DWORD_PTR process, system;
        int cpus = GetProcessAffinityMask(GetCurrentProcess(), &process, &system)
                 ? __builtin_popcountll(process) : 1;
        ps_helpers = ps_worker_count(cpus);
        if (ps_helpers && !(ps_work = CreateThreadpoolWork(ps_callback, NULL, NULL)))
            ps_helpers = 0;
    }
    atomic_store_explicit(&ps_next, 0, memory_order_relaxed);
    for (int i = 0; i < ps_helpers; i++) SubmitThreadpoolWork(ps_work);
    ps_run_tiles();
    if (ps_helpers) WaitForThreadpoolWorkCallbacks(ps_work, FALSE);
}

static void ps_close_worker(void) {
    if (ps_work) {
        CloseThreadpoolWork(ps_work);
        ps_work = NULL;
    }
    ps_helpers = -1;
}
#else
static pthread_t ps_workers[PS_MAX_HELPERS];
static pthread_mutex_t ps_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ps_ready = PTHREAD_COND_INITIALIZER;
static pthread_cond_t ps_done = PTHREAD_COND_INITIALIZER;
static unsigned ps_epoch;
static int ps_pending, ps_stop;

static void *ps_callback(void *context) {
    (void)context;
    unsigned seen = 0;
    pthread_mutex_lock(&ps_lock);
    for (;;) {
        while (!ps_stop && seen == ps_epoch) pthread_cond_wait(&ps_ready, &ps_lock);
        if (ps_stop) break;
        seen = ps_epoch;
        pthread_mutex_unlock(&ps_lock);
        _mm_setcsr(ps_job.csr);
        ps_run_tiles();
        pthread_mutex_lock(&ps_lock);
        if (--ps_pending == 0) pthread_cond_signal(&ps_done);
    }
    pthread_mutex_unlock(&ps_lock);
    return NULL;
}

static void ps_dispatch(void) {
    if (ps_helpers < 0) {
        cpu_set_t set;
        int cpus = sched_getaffinity(0, sizeof(set), &set) == 0 ? CPU_COUNT(&set) : 1;
        int limit = ps_worker_count(cpus);
        ps_helpers = 0;
        while (ps_helpers < limit &&
               !pthread_create(&ps_workers[ps_helpers], NULL, ps_callback, NULL))
            ps_helpers++;
    }
    atomic_store_explicit(&ps_next, 0, memory_order_relaxed);
    if (!ps_helpers) {
        ps_run_tiles();
        return;
    }
    pthread_mutex_lock(&ps_lock);
    ps_pending = ps_helpers;
    ps_epoch++;
    pthread_cond_broadcast(&ps_ready);
    pthread_mutex_unlock(&ps_lock);
    ps_run_tiles();
    pthread_mutex_lock(&ps_lock);
    while (ps_pending) pthread_cond_wait(&ps_done, &ps_lock);
    pthread_mutex_unlock(&ps_lock);
}

static void ps_close_worker(void) {
    if (ps_helpers > 0) {
        pthread_mutex_lock(&ps_lock);
        ps_stop = 1;
        pthread_cond_broadcast(&ps_ready);
        pthread_mutex_unlock(&ps_lock);
        for (int i = 0; i < ps_helpers; i++) pthread_join(ps_workers[i], NULL);
        ps_stop = 0;
        ps_epoch = 0;
    }
    ps_helpers = -1;
}
#endif

static void linear(int rows, int in, int out, float *src, float *dst, W *weights, W *bias) {
    ps_job = (PsProjection){rows, in, out, src, dst, weights, bias, NULL, NULL,
                            _mm_getcsr(), ps_has_avx()};
    ps_dispatch();
}

static void linearq(int rows, int in, int out, const float *src, float *dst,
                    const int8_t *weights, const float *scale) {
    if (!ps_has_avx()) {
        ps_linearq_serial(rows, in, out, src, dst, weights, scale);
        return;
    }
    ps_job = (PsProjection){rows, in, out, src, dst, NULL, NULL, weights, scale, _mm_getcsr(), 1};
    ps_dispatch();
}
#else
static void ps_close_worker(void) {}
#endif
