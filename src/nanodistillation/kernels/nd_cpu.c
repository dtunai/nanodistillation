/* nanodistillation kernels, the C build: the phases of nd_kernels.h with one thread per row.
 *
 * Compiled at first use by nanodistillation.kernels and loaded with ctypes. No -ffast-math: the kernels rely on NaN
 * and infinity behaving as IEEE 754 says. A caller may split the rows over threads; the rows are independent.
 */
#include <math.h>

#define ND_FN static inline
#define ND_LOGD log
#define ND_STEP(phase) phase(&c, 0, 1, sh);

#define ND_C_ENTRIES \
    void ND_(nd_dense_divergence)(const ND_REAL *s, const ND_REAL *t, const ND_REAL *g, ND_REAL *loss, ND_REAL *grad, long long n, long long v, double alpha, double cap, int has_cap, double inv_temp) { \
        double sh[ND_SLOTS(1)]; \
        long long row; \
        for (row = 0; row < n; ++row) { \
            const ND_(nd_dd) c = ND_(nd_dd_row)(s, t, g, loss, grad, row, v, alpha, cap, has_cap, inv_temp); \
            ND_DD_PHASES(ND_STEP) \
        } \
    } \
    void ND_(nd_selected_logprob)(const ND_REAL *s, const long long *ids, const ND_REAL *g, ND_REAL *out, ND_REAL *grad, long long n, long long v, long long k, double inv_temp) { \
        double sh[ND_SLOTS(1)]; \
        long long row; \
        for (row = 0; row < n; ++row) { \
            const ND_(nd_sl) c = ND_(nd_sl_row)(s, ids, g, out, grad, row, v, k, inv_temp); \
            ND_SL_PHASES(ND_STEP) \
        } \
    }

#define ND_REAL float
#define ND_(name) name##_f32
#define ND_EXP expf
#define ND_LOG1P log1pf
#define ND_BIG 3.402823466e+38f
#include "nd_kernels.h"
ND_C_ENTRIES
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
ND_C_ENTRIES
