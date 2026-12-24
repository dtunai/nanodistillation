/* nanodistillation kernels: the numerics, written once.
 *
 * The C build (nd_cpu.c) and the CUDA build (nd_cuda.cu) include this file once per real type. The includer defines
 *   ND_REAL            float or double
 *   ND_(name)          the name with the type's suffix, for example name##_f32
 *   ND_EXP, ND_LOG1P   exp and log1p for ND_REAL;  ND_LOGD: log for double
 *   ND_BIG             the largest finite ND_REAL
 *   ND_FN              the qualifiers of a function: static inline, with __device__ on CUDA
 *
 * A kernel is a list of phases over one row of logits, run by nt threads. Thread tid owns the vocabulary entries
 * tid, tid + nt, tid + 2 nt, ... and the two slots sh[2 tid] and sh[2 tid + 1]. What a whole row needs later lives
 * in the result slots sh[2 nt + k], which thread 0 writes in a phase of its own. Within a phase a thread writes only
 * what it owns and reads only what earlier phases wrote. So the threads of a phase may run in any order or at once:
 * CUDA runs one block per row with __syncthreads() between phases, C runs the same phases with nt = 1.
 *
 * Elementwise arithmetic is in ND_REAL, sums are in double. Sums over the vocabulary are taken per thread and then
 * over the threads in the order 0, 1, 2, ..., so a result depends on nt but not on how the threads were scheduled.
 * A log-probability is ((s_v - max s) / T) - log Z: the maximum is taken off before the division by the temperature,
 * so that large logits lose nothing to it.
 */

#ifndef ND_SLOTS
#define ND_SLOTS(nt) (2 * (nt) + 6)
/* result slots, relative to sh + 2 nt */
#define ND_R_MAX_S 0 /* max of the student's logits over the row */
#define ND_R_MAX_T 1 /* the same for the teacher */
#define ND_R_LOGZ_S 2 /* log sum_v exp((s_v - max s) / T) */
#define ND_R_LOGZ_T 3
#define ND_R_SUM 4 /* dense_divergence: sum of the adjoints a_v; selected_logprob: sum of the upstream gradients */
#define ND_R_LIVE 5 /* selected_logprob: how many upstream gradients are not zero */
/* selected_logprob: a row whose upstream gradients are all zero, as on a masked row, needs no maxima and no sums */
#define ND_SL_SKIP(c, sh, nt) ((c)->grad && !(c)->out && (sh)[2 * (nt) + ND_R_LIVE] == 0)
#define ND_DD_PHASES(X) X(ND_(nd_dd_max)) X(ND_(nd_dd_rmax)) X(ND_(nd_dd_sum)) X(ND_(nd_dd_rsum)) X(ND_(nd_dd_loss)) X(ND_(nd_dd_rloss)) X(ND_(nd_dd_grad))
#define ND_SL_PHASES(X) X(ND_(nd_sl_g)) X(ND_(nd_sl_rg)) X(ND_(nd_sl_max)) X(ND_(nd_sl_rmax)) X(ND_(nd_sl_sum)) X(ND_(nd_sl_rsum)) X(ND_(nd_sl_out)) X(ND_(nd_sl_grad))
#endif

/* ---------------------------------------------------------------------------------------------------------------
 * dense_divergence: per row, the divergence between p = softmax(s / T) and q = softmax(t / T), and its gradient
 * with respect to s.
 *
 *   alpha = 0       forward KL   f_v = q_v (log q_v - log p_v)                        a_v = -q_v
 *   alpha = 1       reverse KL   f_v = p_v (log p_v - log q_v)                        a_v = f_v + p_v
 *   in between      mixture      f_v = (1 - alpha) p_v (log p_v - log m_v)            a_v = (1 - alpha) p_v (log p_v - log m_v)
 *                                      + alpha q_v (log q_v - log m_v),  m = (1 - alpha) p + alpha q
 *
 * with a_v = d f_v / d log p_v. Because d log p_v / d s_j = (1 / T) ([v = j] - p_j),
 *
 *   d loss / d s_j = (1 / T) (a_j - p_j sum_v a_v).
 *
 * Without a cap this is p - q for the forward KL, p_j (log p_j - log q_j - loss) for the reverse KL and
 * (1 - alpha) p_j (log(p_j / m_j) - KL(p || m)) for the mixture. A term that is capped, or a part of it that was not a
 * finite number, has no derivative, and the sum of the adjoints is taken as it is, so the formula holds with the
 * cap as well.
 * ------------------------------------------------------------------------------------------------------------- */

typedef struct {
    const ND_REAL *s, *t; /* this row's student and teacher logits */
    ND_REAL *loss, *grad; /* where this row's loss and gradient go; either may be null */
    long long v;
    ND_REAL it, alpha, cap, scale; /* 1 / T; alpha; the cap; the row's upstream gradient times 1 / T */
    ND_REAL log_alpha, log_rest; /* log alpha and log(1 - alpha), for the mixture */
    int has_cap, skip; /* skip: only a gradient is asked for and the upstream gradient is zero, as on a masked row */
} ND_(nd_dd);

ND_FN ND_(nd_dd) ND_(nd_dd_row)(const ND_REAL *s, const ND_REAL *t, const ND_REAL *g, ND_REAL *loss, ND_REAL *grad, long long row, long long v, double alpha, double cap, int has_cap, double inv_temp) {
    ND_(nd_dd) c;
    c.s = s + row * v;
    c.t = t + row * v;
    c.loss = loss ? loss + row : 0;
    c.grad = grad ? grad + row * v : 0;
    c.v = v;
    c.it = (ND_REAL)inv_temp;
    c.alpha = (ND_REAL)alpha;
    c.log_alpha = (ND_REAL)(alpha > 0 ? ND_LOGD(alpha) : 0);
    c.log_rest = (ND_REAL)(alpha < 1 ? ND_LOGD(1 - alpha) : 0);
    c.cap = (ND_REAL)cap;
    c.has_cap = has_cap;
    c.scale = g ? g[row] * c.it : c.it;
    c.skip = grad && !loss && c.scale == 0;
    return c;
}

/* One weighted log-ratio, w (log num - log den), as torch.nan_to_num leaves it: 0 where it is not a number, which is
 * where the weight is 0 and the ratio is not finite (0 log 0 = 0), and the largest finite number where it is
 * infinite. *plain is 0 in both cases: such a term is held constant, so it has no derivative. */
ND_FN ND_REAL ND_(nd_dd_part)(ND_REAL w, ND_REAL diff, int *plain) {
    const ND_REAL x = w * diff;
    *plain = 0;
    if (x != x) return 0;
    if (x - x != 0) return x > 0 ? ND_BIG : -ND_BIG;
    *plain = 1;
    return x;
}

/* One vocabulary entry: its term f, the adjoint a = d f / d log p, and p. The mixture is the sum of two parts, the
 * student's and the teacher's, and each is cleaned on its own: where one distribution gives a token no probability
 * the other's part still counts. Then the cap, with a zero derivative at and above it (torch.clamp). */
ND_FN void ND_(nd_dd_term)(const ND_(nd_dd) *c, long long j, const double *r, ND_REAL *f_out, ND_REAL *a_out, ND_REAL *p_out) {
    const ND_REAL lp = (c->s[j] - (ND_REAL)r[ND_R_MAX_S]) * c->it - (ND_REAL)r[ND_R_LOGZ_S];
    const ND_REAL lq = (c->t[j] - (ND_REAL)r[ND_R_MAX_T]) * c->it - (ND_REAL)r[ND_R_LOGZ_T];
    const ND_REAL p = ND_EXP(lp), q = ND_EXP(lq);
    ND_REAL f, a;
    int plain;
    if (c->alpha == 0) {
        f = ND_(nd_dd_part)(q, lq - lp, &plain);
        a = plain ? -q : 0;
    } else if (c->alpha == 1) {
        f = ND_(nd_dd_part)(p, lp - lq, &plain);
        a = plain ? f + p : 0;
    } else {
        /* log m = log((1 - alpha) p + alpha q), taken in log space: the sum of the two probabilities can round to
         * 0 while one of them is still a number, and its logarithm would then be minus infinity */
        const ND_REAL us = c->log_rest + lp, ut = c->log_alpha + lq;
        const ND_REAL hi = us > ut ? us : ut, lo = us > ut ? ut : us;
        const ND_REAL lm = hi + ND_LOG1P(ND_EXP(lo - hi));
        int plain_t;
        const ND_REAL ks = ND_(nd_dd_part)(p, lp - lm, &plain), kt = ND_(nd_dd_part)(q, lq - lm, &plain_t);
        f = ks + c->alpha * (kt - ks);
        a = plain ? (1 - c->alpha) * ks : 0;
    }
    if (c->has_cap && !(f < c->cap)) {
        f = c->cap;
        a = 0;
    }
    *f_out = f;
    *a_out = a;
    *p_out = p;
}

/* phase 1: each thread, the maxima over its entries (every thread also looks at entry 0, so none starts empty) */
ND_FN void ND_(nd_dd_max)(const ND_(nd_dd) *c, int tid, int nt, double *sh) {
    ND_REAL ms = c->s[0], mt = c->t[0];
    long long j;
    if (c->skip) return;
    for (j = tid; j < c->v; j += nt) {
        if (c->s[j] > ms) ms = c->s[j];
        if (c->t[j] > mt) mt = c->t[j];
    }
    sh[2 * tid] = ms;
    sh[2 * tid + 1] = mt;
}

/* phase 2: thread 0, the maxima over the row */
ND_FN void ND_(nd_dd_rmax)(const ND_(nd_dd) *c, int tid, int nt, double *sh) {
    double ms, mt;
    int i;
    if (tid != 0 || c->skip) return;
    ms = sh[0];
    mt = sh[1];
    for (i = 1; i < nt; ++i) {
        if (sh[2 * i] > ms) ms = sh[2 * i];
        if (sh[2 * i + 1] > mt) mt = sh[2 * i + 1];
    }
    sh[2 * nt + ND_R_MAX_S] = ms;
    sh[2 * nt + ND_R_MAX_T] = mt;
}

/* phase 3: each thread, the sums of exponentials over its entries */
ND_FN void ND_(nd_dd_sum)(const ND_(nd_dd) *c, int tid, int nt, double *sh) {
    const ND_REAL ms = (ND_REAL)sh[2 * nt + ND_R_MAX_S], mt = (ND_REAL)sh[2 * nt + ND_R_MAX_T];
    double zs = 0, zt = 0;
    long long j;
    if (c->skip) return;
    for (j = tid; j < c->v; j += nt) {
        zs += ND_EXP((c->s[j] - ms) * c->it);
        zt += ND_EXP((c->t[j] - mt) * c->it);
    }
    sh[2 * tid] = zs;
    sh[2 * tid + 1] = zt;
}

/* phase 4: thread 0, the log normalizers */
ND_FN void ND_(nd_dd_rsum)(const ND_(nd_dd) *c, int tid, int nt, double *sh) {
    double zs = 0, zt = 0;
    int i;
    if (tid != 0 || c->skip) return;
    for (i = 0; i < nt; ++i) {
        zs += sh[2 * i];
        zt += sh[2 * i + 1];
    }
    sh[2 * nt + ND_R_LOGZ_S] = ND_LOGD(zs);
    sh[2 * nt + ND_R_LOGZ_T] = ND_LOGD(zt);
}

/* phase 5: each thread, the sum of its terms and the sum of its adjoints */
ND_FN void ND_(nd_dd_loss)(const ND_(nd_dd) *c, int tid, int nt, double *sh) {
    double loss = 0, adjoints = 0;
    ND_REAL f, a, p;
    long long j;
    if (c->skip) return;
    for (j = tid; j < c->v; j += nt) {
        ND_(nd_dd_term)(c, j, sh + 2 * nt, &f, &a, &p);
        loss += f;
        adjoints += a;
    }
    sh[2 * tid] = loss;
    sh[2 * tid + 1] = adjoints;
}

/* phase 6: thread 0, the row's loss and the sum of the adjoints */
ND_FN void ND_(nd_dd_rloss)(const ND_(nd_dd) *c, int tid, int nt, double *sh) {
    double loss = 0, adjoints = 0;
    int i;
    if (tid != 0 || c->skip) return;
    for (i = 0; i < nt; ++i) {
        loss += sh[2 * i];
        adjoints += sh[2 * i + 1];
    }
    if (c->loss) *c->loss = (ND_REAL)loss;
    sh[2 * nt + ND_R_SUM] = adjoints;
}

/* phase 7: each thread, the gradient at its entries */
ND_FN void ND_(nd_dd_grad)(const ND_(nd_dd) *c, int tid, int nt, double *sh) {
    ND_REAL f, a, p;
    long long j;
    if (!c->grad) return;
    for (j = tid; j < c->v; j += nt) {
        if (c->skip) {
            c->grad[j] = 0;
        } else {
            ND_(nd_dd_term)(c, j, sh + 2 * nt, &f, &a, &p);
            c->grad[j] = c->scale * (a - p * (ND_REAL)sh[2 * nt + ND_R_SUM]);
        }
    }
}

/* ---------------------------------------------------------------------------------------------------------------
 * selected_logprob: per row, log softmax(s / T) at k chosen tokens, and for upstream gradients g_1 .. g_k
 *
 *   d L / d s_j = (1 / T) (sum_i g_i [ids_i = j] - p_j sum_i g_i).
 *
 * A token may be chosen more than once. An id outside the vocabulary reads as -ND_BIG and gets no gradient; the
 * Python side refuses such ids before they reach the C kernel.
 * ------------------------------------------------------------------------------------------------------------- */

typedef struct {
    const ND_REAL *s; /* this row's logits */
    const long long *ids; /* this row's k token ids */
    const ND_REAL *g; /* this row's k upstream gradients; null means all ones */
    ND_REAL *out, *grad; /* where this row's k log-probabilities and its gradient go; either may be null */
    long long v, k;
    ND_REAL it;
} ND_(nd_sl);

ND_FN ND_(nd_sl) ND_(nd_sl_row)(const ND_REAL *s, const long long *ids, const ND_REAL *g, ND_REAL *out, ND_REAL *grad, long long row, long long v, long long k, double inv_temp) {
    ND_(nd_sl) c;
    c.s = s + row * v;
    c.ids = ids + row * k;
    c.g = g ? g + row * k : 0;
    c.out = out ? out + row * k : 0;
    c.grad = grad ? grad + row * v : 0;
    c.v = v;
    c.k = k;
    c.it = (ND_REAL)inv_temp;
    return c;
}

/* phase 1: each thread, the sum of its upstream gradients and how many of them are not zero */
ND_FN void ND_(nd_sl_g)(const ND_(nd_sl) *c, int tid, int nt, double *sh) {
    double sum = 0, live = 0;
    long long i;
    for (i = tid; i < c->k; i += nt) {
        const ND_REAL gi = c->g ? c->g[i] : 1;
        sum += gi;
        live += gi != 0;
    }
    sh[2 * tid] = sum;
    sh[2 * tid + 1] = live;
}

/* phase 2: thread 0, those two over the row */
ND_FN void ND_(nd_sl_rg)(const ND_(nd_sl) *c, int tid, int nt, double *sh) {
    double sum = 0, live = 0;
    int i;
    if (tid != 0) return;
    for (i = 0; i < nt; ++i) {
        sum += sh[2 * i];
        live += sh[2 * i + 1];
    }
    sh[2 * nt + ND_R_SUM] = sum;
    sh[2 * nt + ND_R_LIVE] = live;
    (void)c;
}

/* phases 3 to 6: the maximum and the log normalizer, as in dense_divergence */
ND_FN void ND_(nd_sl_max)(const ND_(nd_sl) *c, int tid, int nt, double *sh) {
    ND_REAL ms = c->s[0];
    long long j;
    if (ND_SL_SKIP(c, sh, nt)) return;
    for (j = tid; j < c->v; j += nt)
        if (c->s[j] > ms) ms = c->s[j];
    sh[2 * tid] = ms;
}

ND_FN void ND_(nd_sl_rmax)(const ND_(nd_sl) *c, int tid, int nt, double *sh) {
    double ms;
    int i;
    if (tid != 0 || ND_SL_SKIP(c, sh, nt)) return;
    ms = sh[0];
    for (i = 1; i < nt; ++i)
        if (sh[2 * i] > ms) ms = sh[2 * i];
    sh[2 * nt + ND_R_MAX_S] = ms;
}

ND_FN void ND_(nd_sl_sum)(const ND_(nd_sl) *c, int tid, int nt, double *sh) {
    const ND_REAL ms = (ND_REAL)sh[2 * nt + ND_R_MAX_S];
    double zs = 0;
    long long j;
    if (ND_SL_SKIP(c, sh, nt)) return;
    for (j = tid; j < c->v; j += nt) zs += ND_EXP((c->s[j] - ms) * c->it);
    sh[2 * tid] = zs;
}

ND_FN void ND_(nd_sl_rsum)(const ND_(nd_sl) *c, int tid, int nt, double *sh) {
    double zs = 0;
    int i;
    if (tid != 0 || ND_SL_SKIP(c, sh, nt)) return;
    for (i = 0; i < nt; ++i) zs += sh[2 * i];
    sh[2 * nt + ND_R_LOGZ_S] = ND_LOGD(zs);
}

/* phase 7: each thread, the log-probabilities at its share of the k tokens */
ND_FN void ND_(nd_sl_out)(const ND_(nd_sl) *c, int tid, int nt, double *sh) {
    const double *r = sh + 2 * nt;
    long long i;
    if (!c->out) return;
    for (i = tid; i < c->k; i += nt) {
        const long long id = c->ids[i];
        c->out[i] = id >= 0 && id < c->v ? (c->s[id] - (ND_REAL)r[ND_R_MAX_S]) * c->it - (ND_REAL)r[ND_R_LOGZ_S] : -ND_BIG;
    }
}

/* phase 8: each thread, the gradient at its entries: first -p_j sum_i g_i, then g_i at the chosen tokens it owns,
 * in the order of i, so that a token chosen twice gets both of its gradients from one thread */
ND_FN void ND_(nd_sl_grad)(const ND_(nd_sl) *c, int tid, int nt, double *sh) {
    const double *r = sh + 2 * nt;
    const int skip = ND_SL_SKIP(c, sh, nt);
    long long i, j;
    if (!c->grad) return;
    for (j = tid; j < c->v; j += nt)
        c->grad[j] = skip ? 0 : -c->it * ND_EXP((c->s[j] - (ND_REAL)r[ND_R_MAX_S]) * c->it - (ND_REAL)r[ND_R_LOGZ_S]) * (ND_REAL)r[ND_R_SUM];
    for (i = 0; i < c->k && !skip; ++i) {
        const long long id = c->ids[i];
        if (id >= 0 && id < c->v && id % nt == tid) c->grad[id] += c->it * (c->g ? c->g[i] : 1);
    }
}
