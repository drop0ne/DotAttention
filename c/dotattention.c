#include "dotattention.h"
#include <math.h>
#include <stdlib.h>

/* Neumaier compensation keeps small terms when large products cancel. */
typedef struct { double sum, error; } accum;
static void add(accum *a, double x) {
    double t = a->sum + x;
    a->error += fabs(a->sum) >= fabs(x) ? (a->sum-t)+x : (x-t)+a->sum;
    a->sum = t;
}
static double value(accum a) { return a.sum + a.error; }

static int valid(da_matrix x, size_t rows, size_t cols) {
    return x.data && rows && cols && rows <= 65536 / cols &&
           x.rows == rows && x.cols == cols && x.count == rows * cols;
}

static int bounded(da_matrix x) {
    for (size_t i = 0; i < x.count; ++i)
        if (!(fabs(x.data[i]) <= 1e60)) return 0;
    return 1;
}

static void clear(da_matrix x) {
    for (size_t i = 0; i < x.count; ++i) x.data[i] = 0;
}

static da_status apply(da_matrix q, da_matrix k, da_matrix v, da_options o,
                       da_matrix y, int grad, da_matrix dq, da_matrix dk, da_matrix dv) {
    const size_t n = q.rows, m = k.rows;
    if (!valid(q,n,q.cols) || !valid(k,m,q.cols) || !valid(v,m,v.cols) ||
        !valid(y,n,v.cols) || !o.heads || q.cols % o.heads || v.cols % o.heads ||
        n > 4194304 / (q.cols + v.cols) / m ||
        (o.causal != 0 && o.causal != 1) || o.past > m || (!o.causal && o.past) ||
        (o.mask ? o.mask_count != n*m : o.mask_count != 0)) return DA_INVALID;
    if (grad && (!valid(dq,n,q.cols) || !valid(dk,m,k.cols) ||
                 !valid(dv,m,v.cols) || !bounded(y))) return DA_INVALID;
    if (!bounded(q) || !bounded(k) || !bounded(v)) return DA_INVALID;
    for (size_t j = 0; j < o.mask_count; ++j)
        if (o.mask[j] > 1) return DA_INVALID;

    double *p = malloc(2*m*sizeof(*p));
    if (!p) return DA_ALLOC;
    double *dp = p + m;
    if (grad) { clear(dq); clear(dk); clear(dv); }
    else clear(y);
    const size_t d = q.cols / o.heads, w = v.cols / o.heads;
    const double scale = 1.0 / sqrt((double)d);
    for (size_t i = 0; i < n; ++i) {
        for (size_t h = 0; h < o.heads; ++h) {
            const size_t a = i*q.cols + h*d, b = i*v.cols + h*w;
            double peak = -INFINITY;
            size_t pivot = 0;
            for (size_t j = 0; j < m; ++j) {
                p[j] = -INFINITY;
                if ((o.causal && j > i + o.past) || (o.mask && !o.mask[i*m+j])) continue;
                accum dot = {0};
                for (size_t t = 0; t < d; ++t)
                    add(&dot, q.data[a+t] * k.data[j*k.cols+h*d+t]);
                p[j] = value(dot)*scale;
                if (p[j] > peak) { peak = p[j]; pivot = j; }
            }
            if (peak == -INFINITY) continue; /* empty support */
            accum sum = {0}, mean = {0};
            for (size_t j = 0; j < m; ++j) {
                p[j] = exp(p[j]-peak);
                add(&sum, p[j]);
            }
            for (size_t j = 0; j < m; ++j) p[j] /= value(sum);
            if (!grad) {
                for (size_t t = 0; t < w; ++t) {
                    accum result = {0};
                    for (size_t j = 0; j < m; ++j)
                        add(&result, p[j]*v.data[j*v.cols+h*w+t]);
                    y.data[b+t] = value(result);
                }
                continue;
            }
            /* A common offset cancels from the softmax derivative. */
            for (size_t j = 0; j < m; ++j) {
                accum delta = {0};
                for (size_t t = 0; t < w; ++t) {
                    size_t c = j*v.cols+h*w+t;
                    dv.data[c] += p[j]*y.data[b+t];
                    add(&delta,(v.data[c]-v.data[pivot*v.cols+h*w+t])*y.data[b+t]);
                }
                dp[j] = value(delta);
                add(&mean, p[j]*dp[j]);
            }
            for (size_t j = 0; j < m; ++j) {
                const double ds = scale*p[j]*(dp[j]-value(mean));
                for (size_t t = 0; t < d; ++t) {
                    const size_t c = j*k.cols+h*d+t;
                    dq.data[a+t] += ds*(k.data[c]-k.data[pivot*k.cols+h*d+t]);
                    dk.data[c] += ds*q.data[a+t];
                }
            }
        }
    }
    free(p);
    return DA_OK;
}

da_status da_forward(da_matrix q, da_matrix k, da_matrix v, da_options o, da_matrix y) {
    da_matrix empty = {0};
    return apply(q,k,v,o,y,0,empty,empty,empty);
}
da_status da_backward(da_matrix q, da_matrix k, da_matrix v, da_options o,
                      da_matrix dy, da_matrix dq, da_matrix dk, da_matrix dv) {
    return apply(q,k,v,o,dy,1,dq,dk,dv);
}
