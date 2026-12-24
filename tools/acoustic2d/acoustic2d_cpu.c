/* the acoustic2d tool's cpu backend: the reference time loop.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, December 2026.
 *
 * Copyright 2026 The gabbro authors
 *
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: 2026 The gabbro authors
 * Provenance: original work.
 * Algorithm:  staggered velocity-pressure differences after Virieux
 *             (1984), Geophysics 49:1933-1942, and Levander (1988),
 *             Geophysics 53:1425-1436; the layer of Roden and Gedney
 *             (2000), Microw. Opt. Technol. Lett. 27:334-339, and
 *             Komatitsch and Martin (2007), Geophysics
 *             72:SM155-SM167; docs/specs/acoustic2d-v1.md.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "acoustic2d.h"

/* the state of a run (spec sect. 9): three fields on the padded grid
 * with its halo, and the layer's memory variables on the layers
 * alone. a driver that saves and restores these five arrays saves
 * and restores the run */
typedef struct {
    wave_real *p, *vx, *vz;
    wave_real *psi_px;      /* d/dx p  at the vx points, [layer cols][nz] */
    wave_real *psi_vx;      /* d/dx vx at the nodes,     [layer cols][nz] */
    wave_real *psi_pz;      /* d/dz p  at the vz points, [nx][layer rows] */
    wave_real *psi_vz;      /* d/dz vz at the nodes,     [nx][layer rows] */
    wave_real *acc;         /* [nz] one column of a derivative */
} state;

static void state_free(state *s)
{
    free(s->p);      free(s->vx);     free(s->vz);
    free(s->psi_px); free(s->psi_vx); free(s->psi_pz); free(s->psi_vz);
    free(s->acc);
}

static int state_alloc(const acoustic2d_plan *p, state *s)
{
    const size_t nfld = acoustic2d_field_size(p);
    const size_t nxl  = (size_t)acoustic2d_layer_nx(p) * (size_t)p->nz + 1;
    const size_t nzl  = (size_t)acoustic2d_layer_nz(p) * (size_t)p->nx + 1;

    memset(s, 0, sizeof *s);
    s->p      = calloc(nfld, sizeof *s->p);
    s->vx     = calloc(nfld, sizeof *s->vx);
    s->vz     = calloc(nfld, sizeof *s->vz);
    s->psi_px = calloc(nxl, sizeof *s->psi_px);
    s->psi_vx = calloc(nxl, sizeof *s->psi_vx);
    s->psi_pz = calloc(nzl, sizeof *s->psi_pz);
    s->psi_vz = calloc(nzl, sizeof *s->psi_vz);
    s->acc    = calloc((size_t)p->nz, sizeof *s->acc);
    if (s->p == NULL || s->vx == NULL || s->vz == NULL || s->psi_px == NULL ||
        s->psi_vx == NULL || s->psi_pz == NULL || s->psi_vz == NULL ||
        s->acc == NULL) {
        state_free(s);
        return -1;
    }
    return 0;
}

/* ---- the four derivatives, each one linear operator on a field ----
 * col points at element (ix, 0) of a field; sz is the stride between
 * columns. fwd takes nodes to the half points after them, bwd half
 * points to nodes (spec sect. 3). */

/* (D+x f)(ix + 1/2, iz) for every iz, into acc */
static void col_dx_fwd(const acoustic2d_plan *p, const wave_real *col,
                       ptrdiff_t sz, wave_real *acc)
{
    const int nz = p->nz;
    int       m, iz;

    for (iz = 0; iz < nz; iz++) acc[iz] = 0.0f;
    for (m = 0; m < p->hw; m++) {
        const wave_real *hi = col + (m + 1) * sz, *lo = col - m * sz;
        const wave_real  c  = p->cx[m];

        for (iz = 0; iz < nz; iz++) acc[iz] += c * (hi[iz] - lo[iz]);
    }
}

/* (D-x f)(ix, iz) for every iz, into acc */
static void col_dx_bwd(const acoustic2d_plan *p, const wave_real *col,
                       ptrdiff_t sz, wave_real *acc)
{
    const int nz = p->nz;
    int       m, iz;

    for (iz = 0; iz < nz; iz++) acc[iz] = 0.0f;
    for (m = 0; m < p->hw; m++) {
        const wave_real *hi = col + m * sz, *lo = col - (m + 1) * sz;
        const wave_real  c  = p->cx[m];

        for (iz = 0; iz < nz; iz++) acc[iz] += c * (hi[iz] - lo[iz]);
    }
}

/* (D+z f)(ix, iz + 1/2) and (D-z f)(ix, iz) at one point */
static inline wave_real pt_dz_fwd(const acoustic2d_plan *p, const wave_real *col,
                                  int iz)
{
    wave_real s = 0.0f;
    int       m;

    for (m = 0; m < p->hw; m++) s += p->cz[m] * (col[iz + m + 1] - col[iz - m]);
    return s;
}

static inline wave_real pt_dz_bwd(const acoustic2d_plan *p, const wave_real *col,
                                  int iz)
{
    wave_real s = 0.0f;
    int       m;

    for (m = 0; m < p->hw; m++) s += p->cz[m] * (col[iz + m] - col[iz - m - 1]);
    return s;
}

/* ---- the two half steps ------------------------------------------ */

/* v <- v - dt b D+ p */
static void step_v(const acoustic2d_plan *p, state *s)
{
    const int       nx = p->nx, nz = p->nz, hw = p->hw;
    const ptrdiff_t sz = (ptrdiff_t)nz + 2 * hw;
    wave_real      *acc = s->acc;
    int             ix, iz, m;

    for (ix = 0; ix < nx - 1; ix++) {
        const ptrdiff_t  at = (ix + hw) * sz + hw;
        const wave_real *b  = p->bxdt + at;
        wave_real       *v  = s->vx + at;

        col_dx_fwd(p, s->p + at, sz, acc);
        for (iz = 0; iz < nz; iz++) v[iz] -= b[iz] * acc[iz];
    }
    for (ix = 0; ix < nx; ix++) {
        const ptrdiff_t  at  = (ix + hw) * sz + hw;
        const wave_real *col = s->p + at;
        const wave_real *b   = p->bzdt + at;
        wave_real       *v   = s->vz + at;

        for (iz = 0; iz < nz - 1; iz++) acc[iz] = 0.0f;
        for (m = 0; m < hw; m++) {
            const wave_real c = p->cz[m];

            for (iz = 0; iz < nz - 1; iz++) acc[iz] += c * (col[iz + m + 1] - col[iz - m]);
        }
        for (iz = 0; iz < nz - 1; iz++) v[iz] -= b[iz] * acc[iz];
    }
}

/* p <- p - dt kappa D- v */
static void step_p(const acoustic2d_plan *p, state *s)
{
    const int       nx = p->nx, nz = p->nz, hw = p->hw;
    const ptrdiff_t sz = (ptrdiff_t)nz + 2 * hw;
    wave_real      *acc = s->acc;
    int             ix, iz, m;

    for (ix = 0; ix < nx; ix++) {
        const ptrdiff_t  at  = (ix + hw) * sz + hw;
        const wave_real *col = s->vz + at;
        const wave_real *k   = p->kdt + at;
        wave_real       *f   = s->p + at;

        col_dx_bwd(p, s->vx + at, sz, acc);
        for (m = 0; m < hw; m++) {
            const wave_real c = p->cz[m];

            for (iz = 0; iz < nz; iz++) acc[iz] += c * (col[iz + m] - col[iz - m - 1]);
        }
        for (iz = 0; iz < nz; iz++) f[iz] -= k[iz] * acc[iz];
    }
}

/* ---- the layer's correction to each half step (spec sect. 5) ------
 * psi <- beta psi + a (derivative), then the field takes psi as it
 * took the derivative. the derivative is the one the half step just
 * used: neither half step changes the field it differentiates. */

static void layer_v(const acoustic2d_plan *p, state *s)
{
    const int       nx = p->nx, nz = p->nz, hw = p->hw;
    const int       nlx = acoustic2d_layer_nx(p), nlz = acoustic2d_layer_nz(p);
    const ptrdiff_t sz = (ptrdiff_t)nz + 2 * hw;
    wave_real      *acc = s->acc;
    int             c, ix, iz;

    for (c = 0; c < nlx; c++) {
        ix = acoustic2d_layer_ix(p, c);
        if (ix < nx - 1 && p->xah[ix] != 0.0f) {
            const ptrdiff_t  at   = (ix + hw) * sz + hw;
            const wave_real *b    = p->bxdt + at;
            const wave_real  beta = p->xbh[ix], a = p->xah[ix];
            wave_real       *psi  = s->psi_px + (size_t)c * (size_t)nz;
            wave_real       *v    = s->vx + at;

            col_dx_fwd(p, s->p + at, sz, acc);
            for (iz = 0; iz < nz; iz++) {
                psi[iz] = beta * psi[iz] + a * acc[iz];
                v[iz]  -= b[iz] * psi[iz];
            }
        }
    }
    for (ix = 0; ix < nx; ix++) {
        const ptrdiff_t  at  = (ix + hw) * sz + hw;
        const wave_real *col = s->p + at;
        const wave_real *b   = p->bzdt + at;
        wave_real       *psi = s->psi_pz + (size_t)ix * (size_t)nlz;
        wave_real       *v   = s->vz + at;

        for (c = 0; c < nlz; c++) {
            iz = acoustic2d_layer_iz(p, c);
            if (iz < nz - 1 && p->zah[iz] != 0.0f) {
                psi[c] = p->zbh[iz] * psi[c] + p->zah[iz] * pt_dz_fwd(p, col, iz);
                v[iz] -= b[iz] * psi[c];
            }
        }
    }
}

static void layer_p(const acoustic2d_plan *p, state *s)
{
    const int       nx = p->nx, nz = p->nz, hw = p->hw;
    const int       nlx = acoustic2d_layer_nx(p), nlz = acoustic2d_layer_nz(p);
    const ptrdiff_t sz = (ptrdiff_t)nz + 2 * hw;
    wave_real      *acc = s->acc;
    int             c, ix, iz;

    for (c = 0; c < nlx; c++) {
        ix = acoustic2d_layer_ix(p, c);
        if (p->xan[ix] != 0.0f) {
            const ptrdiff_t  at   = (ix + hw) * sz + hw;
            const wave_real *k    = p->kdt + at;
            const wave_real  beta = p->xbn[ix], a = p->xan[ix];
            wave_real       *psi  = s->psi_vx + (size_t)c * (size_t)nz;
            wave_real       *f    = s->p + at;

            col_dx_bwd(p, s->vx + at, sz, acc);
            for (iz = 0; iz < nz; iz++) {
                psi[iz] = beta * psi[iz] + a * acc[iz];
                f[iz]  -= k[iz] * psi[iz];
            }
        }
    }
    for (ix = 0; ix < nx; ix++) {
        const ptrdiff_t  at  = (ix + hw) * sz + hw;
        const wave_real *col = s->vz + at;
        const wave_real *k   = p->kdt + at;
        wave_real       *psi = s->psi_vz + (size_t)ix * (size_t)nlz;
        wave_real       *f   = s->p + at;

        for (c = 0; c < nlz; c++) {
            iz = acoustic2d_layer_iz(p, c);
            if (p->zan[iz] != 0.0f) {
                psi[c] = p->zbn[iz] * psi[c] + p->zan[iz] * pt_dz_bwd(p, col, iz);
                f[iz] -= k[iz] * psi[c];
            }
        }
    }
}

/* ---- the free surface's images (spec sect. 5) ---------------------
 * row 0 is the surface. before the velocity half step the pressure
 * there is zero and above it is its odd image; before the pressure
 * half step vz above it is its even image. the half steps then run
 * at full order on every row */

static void images_p(const acoustic2d_plan *p, state *s)
{
    const int       nx = p->nx, hw = p->hw;
    const ptrdiff_t sz = (ptrdiff_t)p->nz + 2 * hw;
    int             ix, k;

    for (ix = 0; ix < nx; ix++) {
        wave_real *col = s->p + (ix + hw) * sz + hw;

        col[0] = 0.0f;
        for (k = 1; k <= hw; k++) col[-k] = -col[k];
    }
}

static void images_v(const acoustic2d_plan *p, state *s)
{
    const int       nx = p->nx, hw = p->hw;
    const ptrdiff_t sz = (ptrdiff_t)p->nz + 2 * hw;
    int             ix, k;

    for (ix = 0; ix < nx; ix++) {
        wave_real *col = s->vz + (ix + hw) * sz + hw;

        for (k = 1; k <= hw; k++) col[-k] = col[k - 1];
    }
}

/* ---- injection and sampling: one table, two directions (sect. 4) -- */

/* p <- p + dt kappa J qbar, qbar the mean of wavelet samples n, n+1 */
static void inject(const acoustic2d_plan *p, state *s, int n)
{
    const wave_stencil *st = &p->src;
    int                 i, k;

    for (i = 0; i < st->npt; i++) {
        const float   *w   = p->wav + (p->nwtr == 1 ? 0 : (size_t)i * (size_t)p->nt);
        const wave_real amp = 0.5f * (w[n] + w[n + 1]) * p->area_inv;
        const int64_t *idx = st->idx + (size_t)i * (size_t)st->per;
        const float   *wgt = st->w   + (size_t)i * (size_t)st->per;

        for (k = 0; k < st->per; k++) s->p[idx[k]] += p->kdt[idx[k]] * (wgt[k] * amp);
    }
}

/* v <- v + dt b J F^n: a force along x or z, the wavelet's own
 * sample n, on the grid of its component (spec sect. 3) */
static void inject_force(const acoustic2d_plan *p, state *s, int n)
{
    const wave_stencil *st  = &p->src;
    const wave_real    *bdt = p->source == ACOUSTIC2D_FX ? p->bxdt : p->bzdt;
    wave_real          *v   = p->source == ACOUSTIC2D_FX ? s->vx : s->vz;
    int                 i, k;

    for (i = 0; i < st->npt; i++) {
        const float   *w   = p->wav + (p->nwtr == 1 ? 0 : (size_t)i * (size_t)p->nt);
        const wave_real amp = w[n] * p->area_inv;
        const int64_t *idx = st->idx + (size_t)i * (size_t)st->per;
        const float   *wgt = st->w   + (size_t)i * (size_t)st->per;

        for (k = 0; k < st->per; k++) v[idx[k]] += bdt[idx[k]] * (wgt[k] * amp);
    }
}

/* every receiver's sum over its stencil of the field f, in double */
static double stencil_sum(const wave_stencil *st, int i, const wave_real *f)
{
    const int64_t *idx = st->idx + (size_t)i * (size_t)st->per;
    const float   *wgt = st->w   + (size_t)i * (size_t)st->per;
    double         sum = 0.0;
    int            k;

    for (k = 0; k < st->per; k++) sum += (double)wgt[k] * (double)f[idx[k]];
    return sum;
}

/* sample io of every receiver: R p */
static void sample(const acoustic2d_plan *p, const state *s, int io, wave_real *out)
{
    const wave_stencil *st = &p->rec;
    int                 i;

    for (i = 0; i < st->npt; i++)
        out[(size_t)i * (size_t)p->nto + (size_t)io] = (wave_real)stencil_sum(st, i, s->p);
}

/* a velocity component's two half levels around sample io (spec sect.
 * 3): the first pass keeps R v^(n-1/2), the second writes the mean of
 * that and R v^(n+1/2) */
static void sample_v(const acoustic2d_plan *p, const state *s, int comp, int pass,
                     double *prev, int io, wave_real *out)
{
    const wave_stencil *st = comp == ACOUSTIC2D_VX ? &p->rvx : &p->rvz;
    const wave_real    *f  = comp == ACOUSTIC2D_VX ? s->vx : s->vz;
    int                 i;

    for (i = 0; i < st->npt; i++) {
        const double sum = stencil_sum(st, i, f);

        if (pass == 0) prev[i] = sum;
        else out[(size_t)i * (size_t)p->nto + (size_t)io] = (wave_real)(0.5 * (prev[i] + sum));
    }
}

/* ---- the driver (spec sect. 3, time) ------------------------------ */

int acoustic2d_cpu_run(const acoustic2d_plan *p, wave_real *out, char *msg,
                       size_t msgn)
{
    const size_t per_comp = (size_t)p->nto * (size_t)p->nrec;
    wave_snap   *sn = p->snap;
    state        s;
    double      *prev = NULL;
    unsigned     mode = 0;
    int          n, c, rc = 0;

    if (state_alloc(p, &s) != 0) {
        snprintf(msg, msgn, "out of memory");
        return -1;
    }
    if (p->anyv) {
        prev = malloc((size_t)p->ncomp * (size_t)p->nrec * sizeof *prev);
        if (prev == NULL) {
            state_free(&s);
            snprintf(msg, msgn, "out of memory");
            return -1;
        }
    }
    if (p->flush) mode = wavefd_denormals_off();
    wavefd_progress("acoustic2d", p->progress, 0, p->nt - 1);
    for (n = 0; n < p->nt; n++) {
        const int keep = n % p->jt == 0, io = n / p->jt;
        const int snap = sn != NULL && n % sn->jsnap == 0;

        /* a snapshot of p at t_n, or of a velocity's level before t_n
         * (spec sect. 7) */
        if (snap && wave_snap_take(sn, sn->comp == ACOUSTIC2D_P ? s.p :
                                   sn->comp == ACOUSTIC2D_VX ? s.vx : s.vz, NULL,
                                   p->nz, p->hw, sn->mean ? 1 : 0) != 0) {
            snprintf(msg, msgn, "writing the snapshots failed");
            rc = -1;
            break;
        }

        /* p at t_n; a velocity's level before t_n */
        for (c = 0; keep && c < p->ncomp; c++) {
            wave_real *oc = out + (size_t)c * per_comp;

            if (p->comp[c] == ACOUSTIC2D_P) sample(p, &s, io, oc);
            else sample_v(p, &s, p->comp[c], 0, prev + (size_t)c * (size_t)p->nrec, io, oc);
        }
        if (n == p->nt - 1 && !p->anyv && !(sn != NULL && sn->mean)) break;
        if (p->free) images_p(p, &s);
        step_v(p, &s);
        layer_v(p, &s);
        if (p->source != ACOUSTIC2D_VOLUME) inject_force(p, &s, n);
        /* a velocity's level after t_n, and the mean of the two */
        for (c = 0; keep && p->anyv && c < p->ncomp; c++) {
            if (p->comp[c] != ACOUSTIC2D_P)
                sample_v(p, &s, p->comp[c], 1, prev + (size_t)c * (size_t)p->nrec, io,
                         out + (size_t)c * per_comp);
        }
        if (snap && sn->mean &&
            wave_snap_take(sn, sn->comp == ACOUSTIC2D_VX ? s.vx : s.vz, NULL, p->nz,
                           p->hw, 2) != 0) {
            snprintf(msg, msgn, "writing the snapshots failed");
            rc = -1;
            break;
        }
        if (n == p->nt - 1) break;
        if (p->free) images_v(p, &s);
        step_p(p, &s);
        layer_p(p, &s);
        if (p->source == ACOUSTIC2D_VOLUME) inject(p, &s, n);
        wavefd_progress("acoustic2d", p->progress, n + 1, p->nt - 1);
    }
    if (p->flush) wavefd_denormals_restore(mode);
    free(prev);
    state_free(&s);
    return rc;
}
