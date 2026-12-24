/* the elastic2d tool's shared core: building the plan every backend runs.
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
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elastic2d.h"

#define WAVE_PI 3.14159265358979323846

size_t elastic2d_field_size(const elastic2d_plan *p)
{
    return ((size_t)p->nx + 2 * (size_t)p->hw) * ((size_t)p->nz + 2 * (size_t)p->hw);
}

int elastic2d_layer_nx(const elastic2d_plan *p)
{
    return p->npml > 0 ? 2 * p->npml + 1 : 0;
}

int elastic2d_layer_nz(const elastic2d_plan *p)
{
    return p->npml > 0 ? p->ptop + p->npml + 1 : 0;
}

int elastic2d_layer_ix(const elastic2d_plan *p, int c)
{
    return c < p->npml ? c : p->nx - 1 - p->npml + (c - p->npml);
}

int elastic2d_layer_iz(const elastic2d_plan *p, int c)
{
    return c < p->ptop ? c : p->nz - 1 - p->npml + (c - p->ptop);
}

void elastic2d_snap_shape(const elastic2d_job *j, int comp, wave_snap *s,
                          double *o1, double *o2)
{
    /* p, sxx and szz start under a free surface's first row, where
     * their receivers start (spec sect. 5) */
    const int node = comp == ELASTIC2D_P || comp == ELASTIC2D_SXX || comp == ELASTIC2D_SZZ;
    const int top  = node && j->free ? 1 : 0;
    const int hz   = comp == ELASTIC2D_VZ || comp == ELASTIC2D_SXZ;
    const int hx   = comp == ELASTIC2D_VX || comp == ELASTIC2D_SXZ;

    s->comp = comp;
    s->n1   = j->grid.n1 - top - (hz ? 1 : 0);
    s->n2   = j->grid.n2 - (hx ? 1 : 0);
    s->k1   = (j->free ? 0 : j->npml) + top;
    s->k2   = j->npml;
    s->mean = comp != ELASTIC2D_VX && comp != ELASTIC2D_VZ;
    s->two  = comp == ELASTIC2D_P;
    *o1     = top + (hz ? 0.5 : 0.0);
    *o2     = hx ? 0.5 : 0.0;
}

int64_t elastic2d_need(const elastic2d_job *j, int nmod, int nto, int cuda)
{
    const int64_t hw   = j->order / 2;
    const int64_t ptop = j->free ? 0 : j->npml;
    const int64_t nx   = (int64_t)j->grid.n2 + 2 * j->npml;
    const int64_t nz   = (int64_t)j->grid.n1 + ptop + j->npml;
    const int64_t fld  = (nx + 2 * hw) * (nz + 2 * hw);
    const int64_t lx   = j->npml > 0 ? 2 * (int64_t)j->npml + 1 : 0;
    const int64_t lz   = j->npml > 0 ? ptop + j->npml + 1 : 0;
    const int64_t per  = (int64_t)j->order * j->order;
    const int64_t nc   = j->ncomp;
    int64_t       need;

    need  = (int64_t)j->grid.n1 * j->grid.n2 * 4 * nmod;       /* vp, vs, den */
    need += (int64_t)j->nwtr * j->nt * 4;                       /* wav */
    need += nc * j->nrec * nto * 4;                             /* out */
    need += ((int64_t)j->nsrc + j->nrec) * 16;                  /* sxz, rxz */
    need += fld * 4 * 5;                                        /* five coefficients */
    need += (nx + nz) * 4 * 4 + nx * 4;                         /* the layer's profiles, fsdt */
    need += ((int64_t)j->nsrc + nc * j->nrec) * per * 12;       /* the stencils */
    need += nc * j->nrec * 8;                                   /* a stress's half level */
    if (j->snap) {
        wave_snap s;
        double    o1, o2;

        elastic2d_snap_shape(j, j->snapcomp, &s, &o1, &o2);
        need += (int64_t)s.n1 * s.n2 * (s.mean ? 12 : 4);       /* one snapshot */
    }
    if (cuda) {
        need += (int64_t)j->nsrc * per * 24;                    /* the injection by node */
    } else {
        need += fld * 4 * 5;                                    /* five fields */
        need += (lx * nz + lz * nx) * 4 * 4;                    /* the memory variables */
        need += nz * 4 * 2;                                     /* two columns of scratch */
    }
    return need;
}

/* the padded model's sample at (ix, iz): the edge values carried
 * outward through the layer */
static double padded(const float *m, const wave_grid *g, int npml, int ptop,
                     int ix, int iz)
{
    int jx = ix - npml, jz = iz - ptop;

    if (jx < 0) jx = 0;
    if (jz < 0) jz = 0;
    if (jx > g->n2 - 1) jx = g->n2 - 1;
    if (jz > g->n1 - 1) jz = g->n1 - 1;
    return (double)m[(size_t)jx * (size_t)g->n1 + (size_t)jz];
}

/* the layer's recursion along one axis of n nodes at spacing h, nlo
 * cells of layer at its start and npml at its end */
static void profiles(const elastic2d_plan *p, int n, int nlo, double h, double pmlr,
                     double fpeak, wave_real *bn, wave_real *an, wave_real *bh,
                     wave_real *ah)
{
    const double len  = (double)p->npml * h;
    const double d0   = p->npml > 0 ? wavefd_cpml_d0(p->pmax, len, pmlr) : 0.0;
    const double amax = WAVE_PI * fpeak;
    const double inv  = p->npml > 0 ? 1.0 / (double)p->npml : 0.0;
    int          i;

    for (i = 0; i < n; i++) {
        double xn = (double)i, xh = (double)i + 0.5, zn, zh, b, a;
        double lo = (double)nlo, hi = (double)(n - 1 - p->npml);

        zn = xn < lo ? lo - xn : (xn > hi ? xn - hi : 0.0);
        zh = xh < lo ? lo - xh : (xh > hi ? xh - hi : 0.0);
        wavefd_cpml(zn * inv, d0, amax, p->dt, &b, &a);
        bn[i] = (wave_real)b;
        an[i] = (wave_real)a;
        wavefd_cpml(zh * inv, d0, amax, p->dt, &b, &a);
        bh[i] = (wave_real)b;
        ah[i] = (wave_real)a;
    }
}

/* the stability limit of spec sect. 7, from the P modulus and the
 * buoyancies before they are scaled by dt: every buoyancy with the
 * stiffest modulus its stencil reaches */
static double stability(const elastic2d_plan *p, double dx, double dz)
{
    const int       hw = p->hw;
    const ptrdiff_t sz = (ptrdiff_t)p->nz + 2 * hw;
    const double    cabs = wavefd_coef_abs(p->coef, hw);
    double          worst = 0.0;
    int             ix, iz, m;

    for (ix = 0; ix < p->nx; ix++) {
        const wave_real *k  = p->pdt  + (ix + hw) * sz + hw;
        const wave_real *bx = p->bxdt + (ix + hw) * sz + hw;
        const wave_real *bz = p->bzdt + (ix + hw) * sz + hw;

        for (iz = 0; iz < p->nz; iz++) {
            double px = 0.0, pz = 0.0;

            for (m = 0; m < hw; m++) {
                if ((double)k[iz + (m + 1) * sz] > px) px = (double)k[iz + (m + 1) * sz];
                if ((double)k[iz - m * sz]       > px) px = (double)k[iz - m * sz];
                if ((double)k[iz + m + 1]        > pz) pz = (double)k[iz + m + 1];
                if ((double)k[iz - m]            > pz) pz = (double)k[iz - m];
            }
            if ((double)bx[iz] * px > worst) worst = (double)bx[iz] * px;
            if ((double)bz[iz] * pz > worst) worst = (double)bz[iz] * pz;
        }
    }
    return 1.0 / (cabs * sqrt(1.0 / (dx * dx) + 1.0 / (dz * dz)) * sqrt(worst));
}

/* the positions of npt points in grid units of the padded grid */
static void to_grid(const elastic2d_plan *p, const wave_grid *g, const double *xz,
                    int npt, double *xi1, double *xi2)
{
    int i;

    for (i = 0; i < npt; i++) {
        xi2[i] = (xz[2 * i]     - g->o2) / g->d2 + (double)p->npml;
        xi1[i] = (xz[2 * i + 1] - g->o1) / g->d1 + (double)p->ptop;
    }
}

/* the receivers' tables, one per kind comp= names (spec sect. 5): vx
 * and vz on their grids; p, sxx and szz on the nodes, under a free
 * surface from the first row down as the explosion's, a point above
 * that row refused; sxz on the shear points */
static int receivers(elastic2d_plan *p, const elastic2d_job *j, const double *xi1,
                     const double *xi2, char *msg, size_t msgn)
{
    const int hw = p->hw, top = j->free ? 1 : 0;
    int       c, i, rc = 0;

    for (c = 0; c < j->ncomp && rc == 0; c++) {
        const int k = j->comp[c];

        if (k == ELASTIC2D_VX && p->rvx.idx == NULL)
            rc = wave_stencil_make(&p->rvx, j->nrec, xi1, xi2, 0.0, 0.5, p->nz, p->nz,
                                   p->nx - 1, hw, 2 * hw);
        else if (k == ELASTIC2D_VZ && p->rvz.idx == NULL)
            rc = wave_stencil_make(&p->rvz, j->nrec, xi1, xi2, 0.5, 0.0, p->nz,
                                   p->nz - 1, p->nx, hw, 2 * hw);
        else if (k == ELASTIC2D_SXZ && p->rsh.idx == NULL)
            rc = wave_stencil_make(&p->rsh, j->nrec, xi1, xi2, 0.5, 0.5, p->nz,
                                   p->nz - 1, p->nx - 1, hw, 2 * hw);
        else if ((k == ELASTIC2D_P || k == ELASTIC2D_SXX || k == ELASTIC2D_SZZ) &&
                 p->rnd.idx == NULL) {
            for (i = 0; top && i < j->nrec; i++) {
                if (xi1[i] < 1.0 - 1e-6) {
                    snprintf(msg, msgn, "receiver %d at z=%g reads p, sxx or szz "
                             "and is above the first row of the grid under the "
                             "free surface, z=%g; put it there or deeper, or "
                             "read vx or vz", i + 1, j->rxz[2 * i + 1],
                             j->grid.o1 + j->grid.d1);
                    return -1;
                }
            }
            rc = wave_stencil_make(&p->rnd, j->nrec, xi1, xi2, (double)top, 0.0,
                                   p->nz, p->nz - top, p->nx, hw, 2 * hw);
            for (i = 0; rc == 0 && i < p->rnd.npt * p->rnd.per; i++) p->rnd.idx[i] += top;
        }
    }
    if (rc != 0) snprintf(msg, msgn, "out of memory");
    return rc;
}

int elastic2d_plan_make(elastic2d_plan *p, const elastic2d_job *j,
                        char *msg, size_t msgn)
{
    const wave_grid *g  = &j->grid;
    const double     dx = g->d2, dz = g->d1;
    double          *xi1 = NULL, *xi2 = NULL, c[WAVEFD_HW_MAX];
    ptrdiff_t        sz;
    size_t           nfld, i;
    int              hw, ix, iz, m, r, npt, rc = -1;

    memset(p, 0, sizeof *p);
    hw = wavefd_coef(j->order, p->coef);
    if (hw < 0) {
        snprintf(msg, msgn, "order=%d must be even, from 2 to %d", j->order,
                 WAVEFD_ORDER_MAX);
        return -1;
    }
    p->hw       = hw;
    p->npml     = j->npml;
    p->free     = j->free;
    p->ptop     = j->free ? 0 : j->npml;
    p->nx       = g->n2 + 2 * j->npml;
    p->nz       = g->n1 + p->ptop + j->npml;
    p->source   = j->source;
    p->ncomp    = j->ncomp;
    p->nrec     = j->nrec;
    for (m = 0; m < j->ncomp; m++) {
        p->comp[m] = j->comp[m];
        if (j->comp[m] != ELASTIC2D_VX && j->comp[m] != ELASTIC2D_VZ) p->anys = 1;
    }
    p->nt       = j->nt;
    p->jt       = j->jt;
    p->nto      = (j->nt - 1) / j->jt + 1;
    p->nwtr     = j->nwtr;
    p->dt       = j->dt;
    p->wav      = j->wav;
    p->progress = j->progress;
    p->flush    = j->flush;
    p->area_inv = (wave_real)(1.0 / (dx * dz));
    for (m = 0; m < hw; m++) {
        p->cx[m] = (wave_real)(p->coef[m] / dx);
        p->cz[m] = (wave_real)(p->coef[m] / dz);
    }
    for (r = 1; r <= hw; r++) {
        wavefd_coef(2 * r, c);
        for (m = 0; m < r; m++) p->czr[r - 1][m] = (wave_real)(c[m] / dz);
    }

    sz      = (ptrdiff_t)p->nz + 2 * hw;
    nfld    = elastic2d_field_size(p);
    p->bxdt = calloc(nfld, sizeof *p->bxdt);
    p->bzdt = calloc(nfld, sizeof *p->bzdt);
    p->pdt  = calloc(nfld, sizeof *p->pdt);
    p->ldt  = calloc(nfld, sizeof *p->ldt);
    p->mdt  = calloc(nfld, sizeof *p->mdt);
    p->fsdt = calloc((size_t)p->nx, sizeof *p->fsdt);
    p->xbn  = malloc((size_t)p->nx * sizeof *p->xbn);
    p->xan  = malloc((size_t)p->nx * sizeof *p->xan);
    p->xbh  = malloc((size_t)p->nx * sizeof *p->xbh);
    p->xah  = malloc((size_t)p->nx * sizeof *p->xah);
    p->zbn  = malloc((size_t)p->nz * sizeof *p->zbn);
    p->zan  = malloc((size_t)p->nz * sizeof *p->zan);
    p->zbh  = malloc((size_t)p->nz * sizeof *p->zbh);
    p->zah  = malloc((size_t)p->nz * sizeof *p->zah);
    if (p->bxdt == NULL || p->bzdt == NULL || p->pdt == NULL || p->ldt == NULL ||
        p->mdt == NULL || p->fsdt == NULL ||
        p->xbn == NULL || p->xan == NULL || p->xbh == NULL || p->xah == NULL ||
        p->zbn == NULL || p->zan == NULL || p->zbh == NULL || p->zah == NULL) {
        snprintf(msg, msgn, "out of memory");
        goto out;
    }

#define RHO(ix_, iz_) (j->den != NULL ? padded(j->den, g, j->npml, p->ptop, ix_, iz_) : 1.0)
#define MU(ix_, iz_)  (RHO(ix_, iz_) * padded(j->vs, g, j->npml, p->ptop, ix_, iz_) * \
                                       padded(j->vs, g, j->npml, p->ptop, ix_, iz_))

    /* the moduli at the nodes; the buoyancies and the shear modulus
     * at the half points that lie between nodes, zero elsewhere */
    p->smin = (double)j->vs[0];
    p->pmax = (double)j->vp[0];
    for (ix = 0; ix < p->nx; ix++) {
        for (iz = 0; iz < p->nz; iz++) {
            const size_t at = (size_t)((ix + hw) * sz + iz + hw);
            const double a  = padded(j->vp, g, j->npml, p->ptop, ix, iz);
            const double b  = padded(j->vs, g, j->npml, p->ptop, ix, iz);
            const double rh = RHO(ix, iz);
            const double mu = rh * b * b, pm = rh * a * a, la = pm - 2.0 * mu;

            if (b < p->smin) p->smin = b;
            if (a > p->pmax) p->pmax = a;
            p->pdt[at] = (wave_real)pm;
            p->ldt[at] = (wave_real)la;
            if (iz == 0) p->fsdt[ix] = (wave_real)(4.0 * mu * (la + mu) / pm);
            if (ix < p->nx - 1) p->bxdt[at] = (wave_real)(2.0 / (rh + RHO(ix + 1, iz)));
            if (iz < p->nz - 1) p->bzdt[at] = (wave_real)(2.0 / (rh + RHO(ix, iz + 1)));
            if (ix < p->nx - 1 && iz < p->nz - 1) {
                p->mdt[at] = (wave_real)(4.0 / (1.0 / mu + 1.0 / MU(ix + 1, iz) +
                                               1.0 / MU(ix, iz + 1) +
                                               1.0 / MU(ix + 1, iz + 1)));
            }
        }
    }
#undef RHO
#undef MU
    p->dtmax = stability(p, dx, dz);
    for (i = 0; i < nfld; i++) {
        p->bxdt[i] = (wave_real)((double)p->bxdt[i] * p->dt);
        p->bzdt[i] = (wave_real)((double)p->bzdt[i] * p->dt);
        p->pdt[i]  = (wave_real)((double)p->pdt[i]  * p->dt);
        p->ldt[i]  = (wave_real)((double)p->ldt[i]  * p->dt);
        p->mdt[i]  = (wave_real)((double)p->mdt[i]  * p->dt);
    }
    for (ix = 0; ix < p->nx; ix++) p->fsdt[ix] = (wave_real)((double)p->fsdt[ix] * p->dt);

    profiles(p, p->nx, p->npml, dx, j->pmlr, j->fpeak, p->xbn, p->xan, p->xbh, p->xah);
    profiles(p, p->nz, p->ptop, dz, j->pmlr, j->fpeak, p->zbn, p->zan, p->zbh, p->zah);

    /* the force on the grid of its component, an explosion on the
     * nodes, the receivers on both velocity grids. vx holds nx - 1
     * columns of half points and vz nz - 1 rows */
    npt = j->nsrc > j->nrec ? j->nsrc : j->nrec;
    xi1 = malloc((size_t)npt * sizeof *xi1);
    xi2 = malloc((size_t)npt * sizeof *xi2);
    if (xi1 == NULL || xi2 == NULL) { snprintf(msg, msgn, "out of memory"); goto out; }
    to_grid(p, g, j->sxz, j->nsrc, xi1, xi2);
    if (j->source == ELASTIC2D_EXPLOSION) {
        /* under a free surface the explosion is spread onto the
         * nodes below row 0, whose szz the surface holds at zero:
         * the table is made on the grid that starts one row down
         * and moved back by that row (spec sect. 5) */
        const int top = j->free ? 1 : 0;

        for (i = 0; top && i < (size_t)j->nsrc; i++) {
            if (xi1[i] < 1.0 - 1e-6) {
                snprintf(msg, msgn, "source %d, an explosion at z=%g, is above "
                         "the first row of the grid under the free surface, "
                         "z=%g; put it there or deeper, or use a force",
                         (int)i + 1, j->sxz[2 * i + 1], g->o1 + g->d1);
                goto out;
            }
        }
        rc = wave_stencil_make(&p->src, j->nsrc, xi1, xi2, (double)top, 0.0, p->nz,
                               p->nz - top, p->nx, hw, 2 * hw);
        for (i = 0; rc == 0 && i < (size_t)p->src.npt * (size_t)p->src.per; i++)
            p->src.idx[i] += top;
    } else if (j->source == ELASTIC2D_FX)
        rc = wave_stencil_make(&p->src, j->nsrc, xi1, xi2, 0.0, 0.5, p->nz, p->nz,
                               p->nx - 1, hw, 2 * hw);
    else
        rc = wave_stencil_make(&p->src, j->nsrc, xi1, xi2, 0.5, 0.0, p->nz, p->nz - 1,
                               p->nx, hw, 2 * hw);
    if (rc != 0) { snprintf(msg, msgn, "out of memory"); rc = -1; goto out; }
    rc = -1;
    /* a force along x on the free surface's own row acts on half a
     * cell, the half under the surface: its weight there is doubled
     * (spec sect. 5) */
    if (j->free && j->source == ELASTIC2D_FX) {
        for (i = 0; i < (size_t)p->src.npt * (size_t)p->src.per; i++) {
            if (p->src.idx[i] % sz == hw) p->src.w[i] *= 2.0f;
        }
    }
    to_grid(p, g, j->rxz, j->nrec, xi1, xi2);
    if (receivers(p, j, xi1, xi2, msg, msgn) != 0) goto out;
    rc = 0;
out:
    free(xi1);
    free(xi2);
    if (rc != 0) elastic2d_plan_free(p);
    return rc;
}

void elastic2d_plan_free(elastic2d_plan *p)
{
    free(p->bxdt); free(p->bzdt); free(p->pdt); free(p->ldt); free(p->mdt);
    free(p->fsdt);
    free(p->xbn);  free(p->xan);  free(p->xbh);  free(p->xah);
    free(p->zbn);  free(p->zan);  free(p->zbh);  free(p->zah);
    wave_stencil_free(&p->src);
    wave_stencil_free(&p->rvx);
    wave_stencil_free(&p->rvz);
    wave_stencil_free(&p->rnd);
    wave_stencil_free(&p->rsh);
    memset(p, 0, sizeof *p);
}
