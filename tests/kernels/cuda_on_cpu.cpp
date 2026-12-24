// The CUDA build of the kernels, run on a CPU.
//
// This file includes the real nd_cuda.cu with CUDA's few names defined for a CPU: __shared__ is a static array,
// threadIdx and blockIdx belong to a host thread, and __syncthreads() is a barrier at which all threads of a block
// wait. The barrier is a mutex and a condition variable, which ThreadSanitizer follows (it does not follow
// std::barrier). Three ways to run a kernel come out of it, for the tests:
//
//   nd_threads_*   the kernel entry of nd_cuda.cu itself; a block is nt host threads that really run at once
//   nd_play_*      the phases of a block run one thread after another, in forward, reverse or shuffled order,
//                  on shared slots that start as NaN, as a block's shared memory starts as garbage
//   main           with -DND_MAIN: both kernels through nd_threads_*, for ThreadSanitizer.
//                  -DND_NO_BARRIER takes the barrier away, which ThreadSanitizer must then notice.
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

struct nd_index {
    unsigned x, y, z;
};
static thread_local nd_index threadIdx, blockIdx;
static nd_index blockDim;
struct nd_barrier {
    std::mutex mutex;
    std::condition_variable all_here;
    int threads, waiting = 0;
    unsigned long round = 0;
    explicit nd_barrier(int nt) : threads(nt) {}
    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        const unsigned long mine = round;
        if (++waiting == threads) {
            waiting = 0;
            ++round;
            all_here.notify_all();
        } else {
            all_here.wait(lock, [&] { return round != mine; });
        }
    }
};
static nd_barrier *nd_block_barrier;
static inline void __syncthreads() {
#ifndef ND_NO_BARRIER
    nd_block_barrier->wait();
#endif
}
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#include "nd_cuda.cu"

template <class Kernel> static void nd_blocks(long long n, int nt, Kernel kernel) {
    blockDim.x = (unsigned)nt;
    for (long long row = 0; row < n; ++row) {
        nd_barrier barrier(nt);
        nd_block_barrier = &barrier;
        std::vector<std::thread> threads;
        for (int tid = 0; tid < nt; ++tid)
            threads.emplace_back([=] {
                threadIdx.x = (unsigned)tid;
                blockIdx.x = (unsigned)row;
                kernel();
            });
        for (auto &thread : threads) thread.join();
    }
}

// order 0: threads 0, 1, 2, ...; 1: the reverse; 2: a new shuffle for every phase
static void nd_order(std::vector<int> &threads, int order, unsigned *seed) {
    const int nt = (int)threads.size();
    for (int i = 0; i < nt; ++i) threads[i] = order == 1 ? nt - 1 - i : i;
    for (int i = nt - 1; order == 2 && i > 0; --i) {
        *seed = *seed * 1664525u + 1013904223u;
        std::swap(threads[i], threads[(*seed >> 8) % (unsigned)(i + 1)]);
    }
}

#define ND_PLAY(phase) \
    nd_order(threads, order, &seed); \
    for (int tid : threads) phase(&c, tid, nt, sh.data());

#define ND_CPU_ENTRIES \
    extern "C" void ND_(nd_threads_dense_divergence)(const ND_REAL *s, const ND_REAL *t, const ND_REAL *g, ND_REAL *loss, ND_REAL *grad, long long n, long long v, double alpha, double cap, int has_cap, double inv_temp, int nt) { \
        nd_blocks(n, nt, [=] { ND_(nd_dense_divergence)(s, t, g, loss, grad, v, alpha, cap, has_cap, inv_temp); }); \
    } \
    extern "C" void ND_(nd_threads_selected_logprob)(const ND_REAL *s, const long long *ids, const ND_REAL *g, ND_REAL *out, ND_REAL *grad, long long n, long long v, long long k, double inv_temp, int nt) { \
        nd_blocks(n, nt, [=] { ND_(nd_selected_logprob)(s, ids, g, out, grad, v, k, inv_temp); }); \
    } \
    extern "C" void ND_(nd_play_dense_divergence)(const ND_REAL *s, const ND_REAL *t, const ND_REAL *g, ND_REAL *loss, ND_REAL *grad, long long n, long long v, double alpha, double cap, int has_cap, double inv_temp, int nt, int order, unsigned seed) { \
        std::vector<int> threads(nt); \
        for (long long row = 0; row < n; ++row) { \
            std::vector<double> sh(ND_SLOTS(nt), std::nan("")); \
            const ND_(nd_dd) c = ND_(nd_dd_row)(s, t, g, loss, grad, row, v, alpha, cap, has_cap, inv_temp); \
            ND_DD_PHASES(ND_PLAY) \
        } \
    } \
    extern "C" void ND_(nd_play_selected_logprob)(const ND_REAL *s, const long long *ids, const ND_REAL *g, ND_REAL *out, ND_REAL *grad, long long n, long long v, long long k, double inv_temp, int nt, int order, unsigned seed) { \
        std::vector<int> threads(nt); \
        for (long long row = 0; row < n; ++row) { \
            std::vector<double> sh(ND_SLOTS(nt), std::nan("")); \
            const ND_(nd_sl) c = ND_(nd_sl_row)(s, ids, g, out, grad, row, v, k, inv_temp); \
            ND_SL_PHASES(ND_PLAY) \
        } \
    }

ND_CPU_ENTRIES /* for double: nd_cuda.cu ends with its names set for double */
#undef ND_REAL
#undef ND_
#define ND_REAL float
#define ND_(name) name##_f32
ND_CPU_ENTRIES

#ifdef ND_MAIN
int main(int argc, char **argv) {
    const int nt = argc > 1 ? atoi(argv[1]) : 8;
    const long long n = 3, v = 37, k = 5;
    std::vector<float> s(n * v), t(n * v), g(n, 1.0f), gk(n * k, 0.5f), loss(n), grad(n * v), out(n * k);
    std::vector<long long> ids(n * k);
    unsigned seed = 1;
    auto next = [&] { return (float)((seed = seed * 1664525u + 1013904223u) >> 8) / 16777216.0f; };
    for (auto &x : s) x = 6.0f * next() - 3.0f;
    for (auto &x : t) x = 6.0f * next() - 3.0f;
    for (auto &x : ids) x = (long long)(next() * (float)v) % v;
    ids[1] = ids[0]; /* a token chosen twice */
    double sum = 0;
    for (double alpha : {0.0, 0.5, 1.0}) {
        nd_threads_dense_divergence_f32(s.data(), t.data(), nullptr, loss.data(), nullptr, n, v, alpha, 0.02, alpha == 0.0, 1.0, nt);
        nd_threads_dense_divergence_f32(s.data(), t.data(), g.data(), nullptr, grad.data(), n, v, alpha, 0.02, alpha == 0.0, 1.0, nt);
        for (float x : loss) sum += x;
        for (float x : grad) sum += std::fabs(x);
    }
    nd_threads_selected_logprob_f32(s.data(), ids.data(), nullptr, out.data(), nullptr, n, v, k, 1.0, nt);
    nd_threads_selected_logprob_f32(s.data(), ids.data(), gk.data(), nullptr, grad.data(), n, v, k, 1.0, nt);
    for (float x : out) sum += x;
    for (float x : grad) sum += std::fabs(x);
    std::printf("%d threads in a block, checksum %.6f\n", nt, sum);
    return 0;
}
#endif
