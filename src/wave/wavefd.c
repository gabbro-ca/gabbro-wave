/* the numerics every finite-difference engine here shares.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, December 2026.
 *
 * Copyright 2026 The gabbro authors
 *
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: 2026 The gabbro authors
 * Provenance: original work.
 * Algorithm:  staggered differences after Virieux (1986), Geophysics
 *             51:889-901, and Levander (1988), Geophysics
 *             53:1425-1436, with the weights of Fornberg (1988),
 *             Math. Comp. 51:699-706; the layer of Roden and Gedney
 *             (2000), Microw. Opt. Technol. Lett. 27:334-339, and
 *             Komatitsch and Martin (2007), Geophysics
 *             72:SM155-SM167; docs/specs/acoustic2d-v1.md.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) || defined(__SSE2__)
#include <xmmintrin.h>
#define WAVE_X86_CSR 1
#endif

#include "pocketfft/pocketfft.h"
#include "wavefd.h"

#define WAVE_PI 3.14159265358979323846

int wavefd_coef(int order, double *c)
{
    int hw = order / 2, m, l;

    if (order < 2 || order > WAVEFD_ORDER_MAX || order % 2 != 0) return -1;
    for (m = 1; m <= hw; m++) {
        double a = (double)(2 * m - 1), v = ((m % 2) ? 1.0 : -1.0) / a;

        for (l = 1; l <= hw; l++) {
            double b = (double)(2 * l - 1);

            if (l != m) v *= b * b / fabs(b * b - a * a);
        }
        c[m - 1] = v;
    }
    return hw;
}

double wavefd_coef_abs(const double *c, int hw)
{
    double s = 0.0;
    int    m;

    for (m = 0; m < hw; m++) s += fabs(c[m]);
    return s;
}

double wavefd_disp(const double *c, int hw, double kh)
{
    double s = 0.0;
    int    m;

    if (!(kh > 0.0)) return 0.0;
    for (m = 0; m < hw; m++) s += c[m] * sin((double)(2 * m + 1) * 0.5 * kh);
    return 1.0 - 2.0 * s / kh;
}

void wavefd_lagrange(double xi, int n, int npts, int *k0, double *w)
{
    int first = (int)floor(xi) - npts / 2 + 1, k, l;

    if (first > n - npts) first = n - npts;
    if (first < 0)        first = 0;
    for (k = 0; k < npts; k++) {
        double v = 1.0;

        for (l = 0; l < npts; l++) {
            if (l != k) v *= (xi - (double)(first + l)) / (double)(k - l);
        }
        w[k] = v;
    }
    *k0 = first;
}

double wavefd_cpml_d0(double cmax, double len, double r)
{
    return -3.0 * cmax * log(r) / (2.0 * len);
}

void wavefd_cpml(double zeta, double d0, double amax, double dt,
                 double *beta, double *a)
{
    double d, al;

    if (!(zeta > 0.0)) { *beta = 1.0; *a = 0.0; return; }
    if (zeta > 1.0) zeta = 1.0;
    d     = d0 * zeta * zeta;
    al    = amax * (1.0 - zeta);
    *beta = exp(-(d + al) * dt);
    *a    = (d + al > 0.0) ? d / (d + al) * (*beta - 1.0) : 0.0;
}

int wavefd_spectrum(const float *w, int nt, int ntr, double dt, double frac,
                    double *fpeak, double *fmax)
{
    int       nf = nt / 2 + 1, k, it, itr, kpk = 0, kmx = 0;
    double   *buf = malloc((size_t)nt * sizeof *buf);
    double   *amp = calloc((size_t)nf, sizeof *amp);
    rfft_plan plan = make_rfft_plan((size_t)nt);
    double    df = 1.0 / ((double)nt * dt);
    int       rc = 0;

    if (buf == NULL || amp == NULL || plan == NULL) { rc = -1; goto out; }
    for (itr = 0; itr < ntr; itr++) {
        for (it = 0; it < nt; it++) buf[it] = w[(size_t)itr * (size_t)nt + (size_t)it];
        if (rfft_forward(plan, buf, 1.0) != 0) { rc = -1; goto out; }
        /* the half-complex layout: r0, then (re, im) per bin, then
         * the nyquist's real part when nt is even */
        amp[0] += fabs(buf[0]);
        for (k = 1; k < nf; k++) {
            double re = buf[2 * k - 1];
            double im = (2 * k < nt) ? buf[2 * k] : 0.0;

            amp[k] += sqrt(re * re + im * im);
        }
    }
    for (k = 1; k < nf; k++) if (amp[k] > amp[kpk]) kpk = k;
    if (!(amp[kpk] > 0.0)) { rc = -2; goto out; }
    for (k = 0; k < nf; k++) if (amp[k] >= frac * amp[kpk]) kmx = k;
    *fpeak = (double)kpk * df;
    *fmax  = (double)kmx * df;
out:
    if (plan != NULL) destroy_rfft_plan(plan);
    free(buf);
    free(amp);
    return rc;
}

/* the weights along axis 1 under a free surface on node row 0: xi is
 * the position in the field's own points, off the mirror's shift
 * (2 sh1: 0 on the nodes, 1 on the half points) and par the image's
 * sign. a stencil that stays under the surface is wavefd_lagrange's;
 * one that reaches above it is the same polynomial's weights on the
 * unmoved points, folded onto points 0 .. npts - 1 */
static void lagrange_fold(double xi, int m, int npts, int off, int par,
                          int *k0, double *w)
{
    double wr[WAVEFD_ORDER_MAX];
    int    first = (int)floor(xi) - npts / 2 + 1, j, k, l;

    if (par == 0 || first >= 0) {
        wavefd_lagrange(xi, m, npts, k0, w);
        return;
    }
    for (k = 0; k < npts; k++) {
        double v = 1.0;

        for (l = 0; l < npts; l++) {
            if (l != k) v *= (xi - (double)(first + l)) / (double)(k - l);
        }
        wr[k] = v;
    }
    /* point j >= 0 takes its own weight and, with the sign par, that
     * of its mirror -j - off; node 0 under an odd image takes none */
    for (j = 0; j < npts; j++) {
        const int mk = -j - off;
        double    v  = (j - first < npts) ? wr[j - first] : 0.0;

        if (mk != j) {
            if (mk - first >= 0 && mk - first < npts) v += (double)par * wr[mk - first];
        } else if (par < 0) {
            v = 0.0;
        }
        w[j] = v;
    }
    *k0 = 0;
}

int wave_stencil_make(wave_stencil *s, int npt, const double *xi1,
                      const double *xi2, double sh1, double sh2,
                      int n1, int m1, int m2, int hw, int npts)
{
    return wave_stencil_make_fold(s, npt, xi1, xi2, sh1, sh2, n1, m1, m2, hw,
                                  npts, 0);
}

int wave_stencil_make_fold(wave_stencil *s, int npt, const double *xi1,
                           const double *xi2, double sh1, double sh2,
                           int n1, int m1, int m2, int hw, int npts, int par)
{
    double  w1[WAVEFD_ORDER_MAX], w2[WAVEFD_ORDER_MAX];
    int64_t stride = (int64_t)n1 + 2 * hw;
    int     off    = sh1 > 0.0 ? 1 : 0;
    int     i, a, b, k1, k2;

    s->npt = npt;
    s->per = npts * npts;
    s->idx = malloc((size_t)npt * (size_t)s->per * sizeof *s->idx);
    s->w   = malloc((size_t)npt * (size_t)s->per * sizeof *s->w);
    if (s->idx == NULL || s->w == NULL) { wave_stencil_free(s); return -1; }
    for (i = 0; i < npt; i++) {
        int64_t *idx = s->idx + (size_t)i * (size_t)s->per;
        float   *w   = s->w   + (size_t)i * (size_t)s->per;

        lagrange_fold(xi1[i] - sh1, m1, npts, off, par, &k1, w1);
        wavefd_lagrange(xi2[i] - sh2, m2, npts, &k2, w2);
        for (b = 0; b < npts; b++) {
            for (a = 0; a < npts; a++) {
                idx[b * npts + a] = ((int64_t)k2 + b + hw) * stride + k1 + a + hw;
                w  [b * npts + a] = (float)(w1[a] * w2[b]);
            }
        }
    }
    return 0;
}

void wave_stencil_free(wave_stencil *s)
{
    free(s->idx);
    free(s->w);
    s->idx = NULL;
    s->w   = NULL;
    s->npt = 0;
}

typedef struct { int64_t node; int pt; float w; } node_entry;

static int by_node(const void *a, const void *b)
{
    const node_entry *x = a, *y = b;

    if (x->node != y->node) return x->node < y->node ? -1 : 1;
    return x->pt < y->pt ? -1 : (x->pt > y->pt ? 1 : 0);
}

int wave_stencil_by_node(const wave_stencil *s, int64_t **node, int **ptr,
                         int **pt, float **w)
{
    const int   ne = s->npt * s->per;
    node_entry *e  = malloc((size_t)ne * sizeof *e);
    int         i, k, nn = 0;

    *node = malloc((size_t)ne * sizeof **node);
    *ptr  = malloc(((size_t)ne + 1) * sizeof **ptr);
    *pt   = malloc((size_t)ne * sizeof **pt);
    *w    = malloc((size_t)ne * sizeof **w);
    if (e == NULL || *node == NULL || *ptr == NULL || *pt == NULL || *w == NULL) {
        free(e);
        free(*node); free(*ptr); free(*pt); free(*w);
        *node = NULL; *ptr = NULL; *pt = NULL; *w = NULL;
        return -1;
    }
    for (i = 0; i < s->npt; i++) {
        for (k = 0; k < s->per; k++) {
            e[i * s->per + k].node = s->idx[(size_t)i * (size_t)s->per + (size_t)k];
            e[i * s->per + k].pt   = i;
            e[i * s->per + k].w    = s->w[(size_t)i * (size_t)s->per + (size_t)k];
        }
    }
    qsort(e, (size_t)ne, sizeof *e, by_node);
    for (i = 0; i < ne; i++) {
        if (i == 0 || e[i].node != e[i - 1].node) {
            (*node)[nn] = e[i].node;
            (*ptr)[nn]  = i;
            nn++;
        }
        (*pt)[i] = e[i].pt;
        (*w)[i]  = e[i].w;
    }
    (*ptr)[nn] = ne;
    free(e);
    return nn;
}

int wave_snap_take(wave_snap *s, const wave_real *f, const wave_real *f2, int n1p,
                   int hw, int pass)
{
    const int64_t stride = (int64_t)n1p + 2 * hw;
    int           i1, i2;

    for (i2 = 0; i2 < s->n2; i2++) {
        const int64_t at = ((int64_t)s->k2 + i2 + hw) * stride + s->k1 + hw;

        for (i1 = 0; i1 < s->n1; i1++) {
            const size_t t = (size_t)i2 * (size_t)s->n1 + (size_t)i1;
            /* 0.0 + v is what a receiver's sum makes of a field's
             * value on its point: the same double, a negative zero
             * made positive */
            double       v = 0.0 + (double)f[at + i1];

            if (s->two) v = -0.5 * (v + (0.0 + (double)f2[at + i1]));
            if (pass == 1) s->prev[t] = v;
            else s->buf[t] = (wave_real)(pass == 2 ? 0.5 * (s->prev[t] + v) : v);
        }
    }
    return pass == 1 ? 0 : s->put(s->ctx, s->buf, (size_t)s->n1 * (size_t)s->n2);
}

#ifdef WAVE_X86_CSR
/* the control register's flush-to-zero and denormals-are-zero bits */
#define WAVE_CSR_FTZ_DAZ 0x8040u

unsigned wavefd_denormals_off(void)
{
    unsigned mode = _mm_getcsr();

    _mm_setcsr(mode | WAVE_CSR_FTZ_DAZ);
    return mode;
}

void wavefd_denormals_restore(unsigned mode)
{
    _mm_setcsr(mode);
}
#else
unsigned wavefd_denormals_off(void)
{
    return 0;
}

void wavefd_denormals_restore(unsigned mode)
{
    (void)mode;
}
#endif

void wavefd_progress(const char *prog, int mode, int64_t done, int64_t total)
{
    static double   t0 = -1.0, last = -1.0;
    struct timespec ts;
    double          now, left, gap = (mode == 2) ? 0.25 : 5.0;

    if (mode == 0) return;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    now = (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
    if (t0 < 0.0 || done == 0) { t0 = now; last = -1.0; }
    if (done < total && last >= 0.0 && now - last < gap) return;
    last = now;
    left = done > 0 ? (now - t0) * (double)(total - done) / (double)done : 0.0;
    /* the updating line is padded, so a shorter estimate does not
     * leave the tail of a longer one behind the carriage return */
    fprintf(stderr, "%s%s: %lld of %lld steps, %.0f s elapsed, about %.0f s left%s",
            mode == 2 ? "\r" : "", prog, (long long)done, (long long)total,
            now - t0, left, mode == 2 ? "      " : "\n");
    if (done >= total) {
        fprintf(stderr, "%s%s: %lld steps in %.2f s\n", mode == 2 ? "\n" : "",
                prog, (long long)total, now - t0);
    }
    fflush(stderr);
}
