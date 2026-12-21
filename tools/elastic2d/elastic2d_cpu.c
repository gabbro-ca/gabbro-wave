/* the elastic2d tool's cpu backend: the reference time loop, with the free surface.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, December 2026.
 *
 * Copyright 2026 The gabbro authors
 *
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: 2026 The gabbro authors
 * Provenance: original work.
 * Algorithm:  staggered velocity-stress differences after Virieux
 *             (1986), Geophysics 51:889-901, and Levander (1988),
 *             Geophysics 53:1425-1436; the free surface by stress
 *             imaging after Levander (1988), Graves (1996), BSSA
 *             86:1091-1106, and Robertsson (1996), Geophysics
 *             61:1921-1934; the layer of Roden and Gedney (2000),
 *             Microw. Opt. Technol. Lett. 27:334-339, and Komatitsch
 *             and Martin (2007), Geophysics 72:SM155-SM167;
 *             docs/specs/elastic2d-v1.md.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elastic2d.h"

/* the state of a run: five fields on the padded grid with its halo,
 * and the layer's eight memory variables on the layers alone, one per
 * spatial derivative of the system. psx_* live on the layer's columns
 * [layer cols][nz], psz_* on its rows [nx][layer rows] */
typedef struct {
    wave_real *vx, *vz, *sxx, *szz, *sxz;
    wave_real *psx_sxx;     /* d/dx sxx at the vx points */
    wave_real *psx_sxz;     /* d/dx sxz at the vz points */
    wave_real *psx_vx;      /* d/dx vx  at the nodes */
    wave_real *psx_vz;      /* d/dx vz  at the shear points */
    wave_real *psz_sxz;     /* d/dz sxz at the vx points */
    wave_real *psz_szz;     /* d/dz szz at the vz points */
    wave_real *psz_vz;      /* d/dz vz  at the nodes */
    wave_real *psz_vx;      /* d/dz vx  at the shear points */
    wave_real *da, *db;     /* [nz] two columns of derivatives */
} state;

static void state_free(state *s)
{
    free(s->vx);  free(s->vz);  free(s->sxx); free(s->szz); free(s->sxz);
    free(s->psx_sxx); free(s->psx_sxz); free(s->psx_vx); free(s->psx_vz);
    free(s->psz_sxz); free(s->psz_szz); free(s->psz_vz); free(s->psz_vx);
    free(s->da);  free(s->db);
}

static int state_alloc(const elastic2d_plan *p, state *s)
{
    const size_t nfld = elastic2d_field_size(p);
    const size_t nxl  = (size_t)elastic2d_layer_nx(p) * (size_t)p->nz + 1;
    const size_t nzl  = (size_t)elastic2d_layer_nz(p) * (size_t)p->nx + 1;

    memset(s, 0, sizeof *s);
    s->vx      = calloc(nfld, sizeof *s->vx);
    s->vz      = calloc(nfld, sizeof *s->vz);
    s->sxx     = calloc(nfld, sizeof *s->sxx);
    s->szz     = calloc(nfld, sizeof *s->szz);
    s->sxz     = calloc(nfld, sizeof *s->sxz);
    s->psx_sxx = calloc(nxl, sizeof *s->psx_sxx);
    s->psx_sxz = calloc(nxl, sizeof *s->psx_sxz);
    s->psx_vx  = calloc(nxl, sizeof *s->psx_vx);
    s->psx_vz  = calloc(nxl, sizeof *s->psx_vz);
    s->psz_sxz = calloc(nzl, sizeof *s->psz_sxz);
    s->psz_szz = calloc(nzl, sizeof *s->psz_szz);
    s->psz_vz  = calloc(nzl, sizeof *s->psz_vz);
    s->psz_vx  = calloc(nzl, sizeof *s->psz_vx);
    s->da      = calloc((size_t)p->nz, sizeof *s->da);
    s->db      = calloc((size_t)p->nz, sizeof *s->db);
    if (s->vx == NULL || s->vz == NULL || s->sxx == NULL || s->szz == NULL ||
        s->sxz == NULL || s->psx_sxx == NULL || s->psx_sxz == NULL ||
        s->psx_vx == NULL || s->psx_vz == NULL || s->psz_sxz == NULL ||
        s->psz_szz == NULL || s->psz_vz == NULL || s->psz_vx == NULL ||
        s->da == NULL || s->db == NULL) {
        state_free(s);
        return -1;
    }
    return 0;
}

/* ---- the derivatives, each one linear operator on a field ----------
 * col points at element (ix, 0) of a field; sz is the stride between
 * columns. fwd takes a field to the half points after its own, bwd to
 * the half points before (acoustic spec sect. 3). */

/* an x-difference of a whole column, rows 0 .. n - 1, into acc */
static void col_dx(const elastic2d_plan *p, const wave_real *col, ptrdiff_t sz,
                   int fwd, int n, wave_real *acc)
{
    int m, iz;

    for (iz = 0; iz < n; iz++) acc[iz] = 0.0f;
    for (m = 0; m < p->hw; m++) {
        const wave_real *hi = fwd ? col + (m + 1) * sz : col + m * sz;
        const wave_real *lo = fwd ? col - m * sz       : col - (m + 1) * sz;
        const wave_real  c  = p->cx[m];

        for (iz = 0; iz < n; iz++) acc[iz] += c * (hi[iz] - lo[iz]);
    }
}

/* a z-difference at one point with the first r weights of w */
static inline wave_real pt_dz(const wave_real *col, int iz, int fwd,
                              const wave_real *w, int r)
{
    wave_real s = 0.0f;
    int       m;

    if (fwd) for (m = 0; m < r; m++) s += w[m] * (col[iz + m + 1] - col[iz - m]);
    else     for (m = 0; m < r; m++) s += w[m] * (col[iz + m] - col[iz - m - 1]);
    return s;
}

/* a z-difference of a column, rows lo .. n - 1 at full order, into acc */
static void col_dz(const elastic2d_plan *p, const wave_real *col, int fwd,
                   int lo, int n, wave_real *acc)
{
    int m, iz;

    for (iz = lo; iz < n; iz++) acc[iz] = 0.0f;
    for (m = 0; m < p->hw; m++) {
        const wave_real c = p->cz[m];

        if (fwd) for (iz = lo; iz < n; iz++) acc[iz] += c * (col[iz + m + 1] - col[iz - m]);
        else     for (iz = lo; iz < n; iz++) acc[iz] += c * (col[iz + m] - col[iz - m - 1]);
    }
}

/* the z-difference of vz at the node rows, and of vx at the shear
 * rows, under a free surface: the order lowered so that no row above
 * the surface is read (spec sect. 4, rule 4). node row iz takes
 * min(M, iz) terms and shear row iz + 1/2 takes min(M, iz + 1); with
 * no free surface both are full order from row 0 */
static void col_dz_vz(const elastic2d_plan *p, const wave_real *col, int n,
                      wave_real *acc)
{
    const int lo = p->free ? (p->hw < n ? p->hw : n) : 0;
    int       iz;

    acc[0] = 0.0f;
    for (iz = 1; iz < lo; iz++) acc[iz] = pt_dz(col, iz, 0, p->czr[iz - 1], iz);
    col_dz(p, col, 0, lo, n, acc);
}

static void col_dz_vx(const elastic2d_plan *p, const wave_real *col, int n,
                      wave_real *acc)
{
    const int lo = p->free ? (p->hw - 1 < n ? p->hw - 1 : n) : 0;
    int       iz;

    for (iz = 0; iz < lo; iz++) acc[iz] = pt_dz(col, iz, 1, p->czr[iz], iz + 1);
    col_dz(p, col, 1, lo, n, acc);
}

/* ---- the stress half step: sigma <- sigma + dt C D v ---------------- */

static void step_s(const elastic2d_plan *p, state *s)
{
    const int       nx = p->nx, nz = p->nz, hw = p->hw;
    const ptrdiff_t sz = (ptrdiff_t)nz + 2 * hw;
    const int       top = p->free ? 1 : 0;
    wave_real      *da = s->da, *db = s->db;
    int             ix, iz;

    for (ix = 0; ix < nx; ix++) {
        const ptrdiff_t  at  = (ix + hw) * sz + hw;
        const wave_real *pd  = p->pdt + at, *ld = p->ldt + at;
        wave_real       *sxx = s->sxx + at, *szz = s->szz + at;

        col_dx(p, s->vx + at, sz, 0, nz, da);       /* d/dx vx at the nodes */
        col_dz_vz(p, s->vz + at, nz, db);           /* d/dz vz at the nodes */
        for (iz = top; iz < nz; iz++) {
            sxx[iz] += pd[iz] * da[iz] + ld[iz] * db[iz];
            szz[iz] += ld[iz] * da[iz] + pd[iz] * db[iz];
        }
        /* the surface row: szz stays zero and takes d/dz vz with it */
        if (p->free) sxx[0] += p->fsdt[ix] * da[0];
    }
    for (ix = 0; ix < nx - 1; ix++) {
        const ptrdiff_t  at  = (ix + hw) * sz + hw;
        const wave_real *md  = p->mdt + at;
        wave_real       *sxz = s->sxz + at;

        col_dz_vx(p, s->vx + at, nz - 1, da);       /* d/dz vx at the shear points */
        col_dx(p, s->vz + at, sz, 1, nz - 1, db);   /* d/dx vz at the shear points */
        for (iz = 0; iz < nz - 1; iz++) sxz[iz] += md[iz] * (da[iz] + db[iz]);
    }
}

/* the layer's correction to the stress half step */
static void layer_s(const elastic2d_plan *p, state *s)
{
    const int       nx = p->nx, nz = p->nz, hw = p->hw;
    const int       nlx = elastic2d_layer_nx(p), nlz = elastic2d_layer_nz(p);
    const ptrdiff_t sz = (ptrdiff_t)nz + 2 * hw;
    const int       top = p->free ? 1 : 0;
    wave_real      *da = s->da;
    int             c, ix, iz;

    for (c = 0; c < nlx; c++) {
        ix = elastic2d_layer_ix(p, c);
        if (p->xan[ix] != 0.0f) {                   /* d/dx vx at the nodes */
            const ptrdiff_t  at   = (ix + hw) * sz + hw;
            const wave_real *pd   = p->pdt + at, *ld = p->ldt + at;
            const wave_real  beta = p->xbn[ix], a = p->xan[ix];
            wave_real       *psi  = s->psx_vx + (size_t)c * (size_t)nz;
            wave_real       *sxx  = s->sxx + at, *szz = s->szz + at;

            col_dx(p, s->vx + at, sz, 0, nz, da);
            for (iz = 0; iz < nz; iz++) psi[iz] = beta * psi[iz] + a * da[iz];
            for (iz = top; iz < nz; iz++) {
                sxx[iz] += pd[iz] * psi[iz];
                szz[iz] += ld[iz] * psi[iz];
            }
            if (p->free) sxx[0] += p->fsdt[ix] * psi[0];
        }
        if (ix < nx - 1 && p->xah[ix] != 0.0f) {    /* d/dx vz at the shear points */
            const ptrdiff_t  at   = (ix + hw) * sz + hw;
            const wave_real *md   = p->mdt + at;
            const wave_real  beta = p->xbh[ix], a = p->xah[ix];
            wave_real       *psi  = s->psx_vz + (size_t)c * (size_t)nz;
            wave_real       *sxz  = s->sxz + at;

            col_dx(p, s->vz + at, sz, 1, nz - 1, da);
            for (iz = 0; iz < nz - 1; iz++) {
                psi[iz]  = beta * psi[iz] + a * da[iz];
                sxz[iz] += md[iz] * psi[iz];
            }
        }
    }
    for (ix = 0; ix < nx; ix++) {
        const ptrdiff_t  at  = (ix + hw) * sz + hw;
        const wave_real *pd  = p->pdt + at, *ld = p->ldt + at, *md = p->mdt + at;
        const wave_real *vx  = s->vx + at, *vz = s->vz + at;
        wave_real       *sxx = s->sxx + at, *szz = s->szz + at, *sxz = s->sxz + at;
        wave_real       *pvz = s->psz_vz + (size_t)ix * (size_t)nlz;
        wave_real       *pvx = s->psz_vx + (size_t)ix * (size_t)nlz;

        for (c = 0; c < nlz; c++) {
            iz = elastic2d_layer_iz(p, c);
            if (p->zan[iz] != 0.0f) {               /* d/dz vz at the nodes */
                pvz[c]   = p->zbn[iz] * pvz[c] + p->zan[iz] * pt_dz(vz, iz, 0, p->cz, hw);
                sxx[iz] += ld[iz] * pvz[c];
                szz[iz] += pd[iz] * pvz[c];
            }
            if (ix < nx - 1 && iz < nz - 1 && p->zah[iz] != 0.0f) {   /* d/dz vx at the shear points */
                pvx[c]   = p->zbh[iz] * pvx[c] + p->zah[iz] * pt_dz(vx, iz, 1, p->cz, hw);
                sxz[iz] += md[iz] * pvx[c];
            }
        }
    }
}

/* the free surface (spec sect. 4, rules 1 and 2): szz zero on row 0,
 * and above it the odd images of szz and of sxz, which the velocity
 * half step then reads as it reads any row */
static void surface(const elastic2d_plan *p, state *s)
{
    const int       nx = p->nx, hw = p->hw;
    const ptrdiff_t sz = (ptrdiff_t)p->nz + 2 * hw;
    int             ix, m;

    if (!p->free) return;
    for (ix = 0; ix < nx; ix++) {
        wave_real *szz = s->szz + (ix + hw) * sz + hw;
        wave_real *sxz = s->sxz + (ix + hw) * sz + hw;

        szz[0] = 0.0f;
        for (m = 1; m <= hw; m++) {
            szz[-m] = -szz[m];          /* node row -m */
            sxz[-m] = -sxz[m - 1];      /* shear row -m + 1/2 */
        }
    }
}

/* ---- the velocity half step: v <- v + dt b D sigma ------------------ */

static void step_v(const elastic2d_plan *p, state *s)
{
    const int       nx = p->nx, nz = p->nz, hw = p->hw;
    const ptrdiff_t sz = (ptrdiff_t)nz + 2 * hw;
    wave_real      *da = s->da, *db = s->db;
    int             ix, iz;

    for (ix = 0; ix < nx - 1; ix++) {
        const ptrdiff_t  at = (ix + hw) * sz + hw;
        const wave_real *b  = p->bxdt + at;
        wave_real       *v  = s->vx + at;

        col_dx(p, s->sxx + at, sz, 1, nz, da);      /* d/dx sxx at the vx points */
        col_dz(p, s->sxz + at, 0, 0, nz, db);       /* d/dz sxz at the vx points */
        for (iz = 0; iz < nz; iz++) v[iz] += b[iz] * (da[iz] + db[iz]);
    }
    for (ix = 0; ix < nx; ix++) {
        const ptrdiff_t  at = (ix + hw) * sz + hw;
        const wave_real *b  = p->bzdt + at;
        wave_real       *v  = s->vz + at;

        col_dx(p, s->sxz + at, sz, 0, nz - 1, da);  /* d/dx sxz at the vz points */
        col_dz(p, s->szz + at, 1, 0, nz - 1, db);   /* d/dz szz at the vz points */
        for (iz = 0; iz < nz - 1; iz++) v[iz] += b[iz] * (da[iz] + db[iz]);
    }
}

/* the layer's correction to the velocity half step */
static void layer_v(const elastic2d_plan *p, state *s)
{
    const int       nx = p->nx, nz = p->nz, hw = p->hw;
    const int       nlx = elastic2d_layer_nx(p), nlz = elastic2d_layer_nz(p);
    const ptrdiff_t sz = (ptrdiff_t)nz + 2 * hw;
    wave_real      *da = s->da;
    int             c, ix, iz;

    for (c = 0; c < nlx; c++) {
        ix = elastic2d_layer_ix(p, c);
        if (ix < nx - 1 && p->xah[ix] != 0.0f) {    /* d/dx sxx at the vx points */
            const ptrdiff_t  at   = (ix + hw) * sz + hw;
            const wave_real *b    = p->bxdt + at;
            const wave_real  beta = p->xbh[ix], a = p->xah[ix];
            wave_real       *psi  = s->psx_sxx + (size_t)c * (size_t)nz;
            wave_real       *v    = s->vx + at;

            col_dx(p, s->sxx + at, sz, 1, nz, da);
            for (iz = 0; iz < nz; iz++) {
                psi[iz] = beta * psi[iz] + a * da[iz];
                v[iz]  += b[iz] * psi[iz];
            }
        }
        if (p->xan[ix] != 0.0f) {                   /* d/dx sxz at the vz points */
            const ptrdiff_t  at   = (ix + hw) * sz + hw;
            const wave_real *b    = p->bzdt + at;
            const wave_real  beta = p->xbn[ix], a = p->xan[ix];
            wave_real       *psi  = s->psx_sxz + (size_t)c * (size_t)nz;
            wave_real       *v    = s->vz + at;

            col_dx(p, s->sxz + at, sz, 0, nz - 1, da);
            for (iz = 0; iz < nz - 1; iz++) {
                psi[iz] = beta * psi[iz] + a * da[iz];
                v[iz]  += b[iz] * psi[iz];
            }
        }
    }
    for (ix = 0; ix < nx; ix++) {
        const ptrdiff_t  at  = (ix + hw) * sz + hw;
        const wave_real *bx  = p->bxdt + at, *bz = p->bzdt + at;
        const wave_real *sxz = s->sxz + at, *szz = s->szz + at;
        wave_real       *vx  = s->vx + at, *vz = s->vz + at;
        wave_real       *pxz = s->psz_sxz + (size_t)ix * (size_t)nlz;
        wave_real       *pzz = s->psz_szz + (size_t)ix * (size_t)nlz;

        for (c = 0; c < nlz; c++) {
            iz = elastic2d_layer_iz(p, c);
            if (ix < nx - 1 && p->zan[iz] != 0.0f) {    /* d/dz sxz at the vx points */
                pxz[c]  = p->zbn[iz] * pxz[c] + p->zan[iz] * pt_dz(sxz, iz, 0, p->cz, hw);
                vx[iz] += bx[iz] * pxz[c];
            }
            if (iz < nz - 1 && p->zah[iz] != 0.0f) {    /* d/dz szz at the vz points */
                pzz[c]  = p->zbh[iz] * pzz[c] + p->zah[iz] * pt_dz(szz, iz, 1, p->cz, hw);
                vz[iz] += bz[iz] * pzz[c];
            }
        }
    }
}

/* ---- injection and sampling: one table, two directions (sect. 5) --- */

/* an explosion: sxx and szz <- them - dt J Mdot, Mdot the wavelet's
 * sample n, on the nodes. the stresses step from n - 1/2 to n + 1/2,
 * so sample n is at the middle of their step */
static void inject_s(const elastic2d_plan *p, state *s, int n)
{
    const wave_stencil *st  = &p->src;
    const wave_real     dtf = (wave_real)p->dt;
    int                 i, k;

    if (p->source != ELASTIC2D_EXPLOSION) return;
    for (i = 0; i < st->npt; i++) {
        const float   *w   = p->wav + (p->nwtr == 1 ? 0 : (size_t)i * (size_t)p->nt);
        const wave_real amp = w[n] * p->area_inv;
        const int64_t *idx = st->idx + (size_t)i * (size_t)st->per;
        const float   *wgt = st->w   + (size_t)i * (size_t)st->per;

        for (k = 0; k < st->per; k++) {
            const wave_real add = dtf * (wgt[k] * amp);

            s->sxx[idx[k]] -= add;
            s->szz[idx[k]] -= add;
        }
    }
}

/* a force: v <- v + dt b J Fbar, Fbar the mean of wavelet samples n,
 * n + 1, on the grid of the force's component */
static void inject(const elastic2d_plan *p, state *s, int n)
{
    const wave_stencil *st  = &p->src;
    wave_real          *v   = p->source == ELASTIC2D_FX ? s->vx : s->vz;
    const wave_real    *bdt = p->source == ELASTIC2D_FX ? p->bxdt : p->bzdt;
    int                 i, k;

    if (p->source == ELASTIC2D_EXPLOSION) return;
    for (i = 0; i < st->npt; i++) {
        const float   *w   = p->wav + (p->nwtr == 1 ? 0 : (size_t)i * (size_t)p->nt);
        const wave_real amp = 0.5f * (w[n] + w[n + 1]) * p->area_inv;
        const int64_t *idx = st->idx + (size_t)i * (size_t)st->per;
        const float   *wgt = st->w   + (size_t)i * (size_t)st->per;

        for (k = 0; k < st->per; k++) v[idx[k]] += bdt[idx[k]] * (wgt[k] * amp);
    }
}

/* a receiver's sum over its stencil of the field f, in double */
static double stencil_sum(const wave_stencil *st, int i, const wave_real *f)
{
    const int64_t *idx = st->idx + (size_t)i * (size_t)st->per;
    const float   *wgt = st->w   + (size_t)i * (size_t)st->per;
    double         sum = 0.0;
    int            k;

    for (k = 0; k < st->per; k++) sum += (double)wgt[k] * (double)f[idx[k]];
    return sum;
}

/* sample io of every receiver of one component: R v */
static void sample(const wave_stencil *st, const wave_real *v, int nto, int io,
                   wave_real *out)
{
    int i;

    for (i = 0; i < st->npt; i++)
        out[(size_t)i * (size_t)nto + (size_t)io] = (wave_real)stencil_sum(st, i, v);
}

/* a stress or p at one half level (spec sect. 3): pass 0 keeps the
 * level before t_n in prev, pass 1 writes the mean of that and the
 * level after it. p is -1/2 of the two normal stresses' sums */
static void sample_s(const elastic2d_plan *p, const state *s, int comp, int pass,
                     double *prev, int io, wave_real *out)
{
    const wave_stencil *st = comp == ELASTIC2D_SXZ ? &p->rsh : &p->rnd;
    int                 i;

    for (i = 0; i < st->npt; i++) {
        double v;

        if (comp == ELASTIC2D_SXX)      v = stencil_sum(st, i, s->sxx);
        else if (comp == ELASTIC2D_SZZ) v = stencil_sum(st, i, s->szz);
        else if (comp == ELASTIC2D_SXZ) v = stencil_sum(st, i, s->sxz);
        else v = -0.5 * (stencil_sum(st, i, s->sxx) + stencil_sum(st, i, s->szz));
        if (pass == 0) prev[i] = v;
        else out[(size_t)i * (size_t)p->nto + (size_t)io] = (wave_real)(0.5 * (prev[i] + v));
    }
}

/* the field a snapshot of comp reads; p reads sxx and, as its second,
 * szz */
static const wave_real *snap_field(const state *s, int comp)
{
    return comp == ELASTIC2D_VX ? s->vx : comp == ELASTIC2D_VZ ? s->vz :
           comp == ELASTIC2D_SZZ ? s->szz : comp == ELASTIC2D_SXZ ? s->sxz : s->sxx;
}

/* ---- the driver (spec sect. 3) -------------------------------------- */

int elastic2d_cpu_run(const elastic2d_plan *p, wave_real *out, char *msg,
                      size_t msgn)
{
    const size_t one = (size_t)p->nrec * (size_t)p->nto;
    wave_snap   *sn  = p->snap;
    state        s;
    double      *prev = NULL;
    unsigned     mode = 0;
    int          n, c, rc = 0;

    if (state_alloc(p, &s) != 0) {
        snprintf(msg, msgn, "out of memory");
        return -1;
    }
    if (p->anys) {
        prev = malloc((size_t)p->ncomp * (size_t)p->nrec * sizeof *prev);
        if (prev == NULL) {
            state_free(&s);
            snprintf(msg, msgn, "out of memory");
            return -1;
        }
    }
    if (p->flush) mode = wavefd_denormals_off();
    wavefd_progress("elastic2d", p->progress, 0, p->nt - 1);
    for (n = 0; n < p->nt; n++) {
        const int keep = n % p->jt == 0, io = n / p->jt;
        const int snap = sn != NULL && n % sn->jsnap == 0;

        /* a snapshot of a velocity at t_n, or of a stress's level
         * before t_n (spec sect. 7) */
        if (snap && wave_snap_take(sn, snap_field(&s, sn->comp),
                                   sn->two ? s.szz : NULL, p->nz, p->hw,
                                   sn->mean ? 1 : 0) != 0) {
            snprintf(msg, msgn, "writing the snapshots failed");
            rc = -1;
            break;
        }

        /* the velocities at t_n; a stress's level before t_n */
        for (c = 0; keep && c < p->ncomp; c++) {
            const int k = p->comp[c];

            if (k == ELASTIC2D_VX)      sample(&p->rvx, s.vx, p->nto, io, out + (size_t)c * one);
            else if (k == ELASTIC2D_VZ) sample(&p->rvz, s.vz, p->nto, io, out + (size_t)c * one);
            else sample_s(p, &s, k, 0, prev + (size_t)c * (size_t)p->nrec, io, NULL);
        }
        if (n == p->nt - 1 && !p->anys && !(sn != NULL && sn->mean)) break;
        step_s(p, &s);
        layer_s(p, &s);
        inject_s(p, &s, n);
        surface(p, &s);
        /* a stress's level after t_n, and the mean of the two */
        for (c = 0; keep && p->anys && c < p->ncomp; c++) {
            const int k = p->comp[c];

            if (k != ELASTIC2D_VX && k != ELASTIC2D_VZ)
                sample_s(p, &s, k, 1, prev + (size_t)c * (size_t)p->nrec, io,
                         out + (size_t)c * one);
        }
        if (snap && sn->mean &&
            wave_snap_take(sn, snap_field(&s, sn->comp), sn->two ? s.szz : NULL, p->nz,
                           p->hw, 2) != 0) {
            snprintf(msg, msgn, "writing the snapshots failed");
            rc = -1;
            break;
        }
        if (n == p->nt - 1) break;
        step_v(p, &s);
        layer_v(p, &s);
        inject(p, &s, n);
        wavefd_progress("elastic2d", p->progress, n + 1, p->nt - 1);
    }
    if (p->flush) wavefd_denormals_restore(mode);
    free(prev);
    state_free(&s);
    return rc;
}
