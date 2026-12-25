/* nanodistillation kernels, the CUDA build: the phases of nd_kernels.h with one block per row.
 *
 * Compiled at first use with NVRTC by nanodistillation.kernels, which puts the text of nd_kernels.h in place of the
 * two include lines. Launch with a grid of n blocks and at most ND_BLOCK threads in a block. Everything specific to
 * CUDA is in this file: the kernel qualifiers, the block's shared slots, the thread and block indices, and the
 * barrier between phases.
 */
#define ND_BLOCK 256
#define ND_FN static __device__ __forceinline__
#define ND_LOGD log
#define ND_STEP(phase) \
    phase(&c, (int)threadIdx.x, (int)blockDim.x, sh); \
    __syncthreads();

#define ND_CUDA_ENTRIES \
    extern "C" __global__ void ND_(nd_dense_divergence)(const ND_REAL *s, const ND_REAL *t, const ND_REAL *g, ND_REAL *loss, ND_REAL *grad, long long v, double alpha, double cap, int has_cap, double inv_temp) { \
        __shared__ double sh[ND_SLOTS(ND_BLOCK)]; \
        const ND_(nd_dd) c = ND_(nd_dd_row)(s, t, g, loss, grad, (long long)blockIdx.x, v, alpha, cap, has_cap, inv_temp); \
        if (blockDim.x > ND_BLOCK) return; \
        ND_DD_PHASES(ND_STEP) \
    } \
    extern "C" __global__ void ND_(nd_selected_logprob)(const ND_REAL *s, const long long *ids, const ND_REAL *g, ND_REAL *out, ND_REAL *grad, long long v, long long k, double inv_temp) { \
        __shared__ double sh[ND_SLOTS(ND_BLOCK)]; \
        const ND_(nd_sl) c = ND_(nd_sl_row)(s, ids, g, out, grad, (long long)blockIdx.x, v, k, inv_temp); \
        if (blockDim.x > ND_BLOCK) return; \
        ND_SL_PHASES(ND_STEP) \
    }

#define ND_REAL float
#define ND_(name) name##_f32
#define ND_EXP expf
#define ND_LOG1P log1pf
#define ND_BIG 3.402823466e+38f
#include "nd_kernels.h"
ND_CUDA_ENTRIES
#undef ND_REAL
#undef ND_
#undef ND_EXP
#undef ND_LOG1P
#undef ND_BIG

#define ND_REAL double
#define ND_(name) name##_f64
#define ND_EXP exp
#define ND_LOG1P log1p
#define ND_BIG 1.7976931348623157e+308
#include "nd_kernels.h"
ND_CUDA_ENTRIES
