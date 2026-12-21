/* the acoustic2d tool's shared core: building the plan every backend runs.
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
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "acoustic2d.h"

#define WAVE_PI 3.14159265358979323846

size_t acoustic2d_field_size(const acoustic2d_plan *p)
{
    return ((size_t)p->nx + 2 * (size_t)p->hw) * ((size_t)p->nz + 2 * (size_t)p->hw);
}

int acoustic2d_layer_nx(const acoustic2d_plan *p)
{
    return p->npml > 0 ? 2 * p->npml + 1 : 0;
}

int acoustic2d_layer_nz(const acoustic2d_plan *p)
{
    return p->npml > 0 ? p->ptop + p->npml + 1 : 0;
}

int acoustic2d_layer_ix(const acoustic2d_plan *p, int c)
{
    return c < p->npml ? c : p->nx - 1 - p->npml + (c - p->npml);
}

int acoustic2d_layer_iz(const acoustic2d_plan *p, int c)
{
    return c < p->ptop ? c : p->nz - 1 - p->npml + (c - p->ptop);
}

void acoustic2d_snap_shape(const acoustic2d_job *j, int comp, wave_snap *s)
{
    s->comp = comp;
    s->n1   = j->grid.n1 - (comp == ACOUSTIC2D_VZ ? 1 : 0);
    s->n2   = j->grid.n2 - (comp == ACOUSTIC2D_VX ? 1 : 0);
    s->k1   = j->free ? 0 : j->npml;
    s->k2   = j->npml;
    s->mean = comp != ACOUSTIC2D_P;
    s->two  = 0;
}

int64_t acoustic2d_need(const acoustic2d_job *j, int has_den, int nto, int cuda)
{
    const int64_t hw   = j->order / 2;
    const int64_t ptop = j->free ? 0 : j->npml;
    const int64_t nx   = (int64_t)j->grid.n2 + 2 * j->npml;
    const int64_t nz   = (int64_t)j->grid.n1 + ptop + j->npml;
    const int64_t fld  = (nx + 2 * hw) * (nz + 2 * hw);
    const int64_t lx   = j->npml > 0 ? 2 * (int64_t)j->npml + 1 : 0;
    const int64_t lz   = j->npml > 0 ? ptop + j->npml + 1 : 0;
    const int64_t per = (int64_t)j->order * j->order;
    int64_t       need;

    need  = (int64_t)j->grid.n1 * j->grid.n2 * 4 * (has_den ? 2 : 1);     /* vel, den */
    need += (int64_t)j->nwtr * j->nt * 4;                       /* wav */
    need += (int64_t)j->nrec * nto * 4 * j->ncomp;              /* out */
    need += ((int64_t)j->nsrc + j->nrec) * 16;                  /* sxz, rxz */
    need += fld * 4 * 3;                                        /* kdt, bxdt, bzdt */
    need += (nx + nz) * 4 * 4;                                  /* the layer's profiles */
    need += ((int64_t)j->nsrc + j->nrec * j->ncomp) * per * 12; /* the stencils */
    need += (int64_t)j->nrec * j->ncomp * 8;                    /* a velocity's half level */
    if (j->snap) {
        wave_snap s;

        acoustic2d_snap_shape(j, j->snapcomp, &s);
        need += (int64_t)s.n1 * s.n2 * (s.mean ? 12 : 4);       /* one snapshot */
    }
    if (cuda) {
        need += (int64_t)j->nsrc * per * 24;                    /* the injection by node */
    } else {
        need += fld * 4 * 3;                                    /* p, vx, vz */
        need += (lx * nz + lz * nx) * 4 * 2;                    /* the memory variables */
        need += nz * 4;                                         /* acc */
    }
    return need;
}

/* the padded model's sample at (ix, iz): the edge values carried
 * outward through the layer, ptop the layer's cells above the model */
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

/* the layer's recursion along one axis of n nodes at spacing h, with
 * lo cells of layer before the model (npml, or 0 under a free
 * surface) and npml after it */
static void profiles(const acoustic2d_plan *p, int n, int lo_cells, double h,
                     double pmlr, double fpeak, wave_real *bn, wave_real *an, wave_real *bh,
                     wave_real *ah)
{
    const double len  = (double)p->npml * h;
    const double d0   = p->npml > 0 ? wavefd_cpml_d0(p->cmax, len, pmlr) : 0.0;
    const double amax = WAVE_PI * fpeak;
    const double inv  = p->npml > 0 ? 1.0 / (double)p->npml : 0.0;
    int          i;

    for (i = 0; i < n; i++) {
        /* the depth into the layer, in cells: the first one ends at
         * node lo_cells, the last one starts at node n - 1 - npml */
        double xn = (double)i, xh = (double)i + 0.5, zn, zh, b, a;
        double lo = (double)lo_cells, hi = (double)(n - 1 - p->npml);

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

/* the halo above row 0 of the three coefficient arrays: with on = 1
 * the images of the rows under it, the nodes' and the vx points'
 * mirrored about row 0 and the vz points' about the half point above
 * it; with on = 0 zeros */
static void mirror_top(acoustic2d_plan *p, wave_real on)
{
    const int       hw = p->hw;
    const ptrdiff_t sz = (ptrdiff_t)p->nz + 2 * hw;
    int             ix, k;

    for (ix = -hw; ix < p->nx + hw; ix++) {
        wave_real *kc = p->kdt  + (ix + hw) * sz + hw;
        wave_real *xc = p->bxdt + (ix + hw) * sz + hw;
        wave_real *zc = p->bzdt + (ix + hw) * sz + hw;

        for (k = 1; k <= hw; k++) {
            kc[-k]     = on * kc[k];
            xc[-k]     = on * xc[k];
            zc[-k]     = on * zc[k - 1];
        }
    }
}

/* the stability limit of spec sect. 6 from kappa and the buoyancies,
 * before they are scaled by dt: two bounds on the largest eigenvalue,
 * one taken over the nodes and one over the half points, and the
 * smaller of the two */
static double stability(const acoustic2d_plan *p, double dx, double dz)
{
    const int       hw = p->hw;
    const ptrdiff_t sz = (ptrdiff_t)p->nz + 2 * hw;
    const double    cabs = wavefd_coef_abs(p->coef, hw);
    const double    idx2 = 1.0 / (dx * dx), idz2 = 1.0 / (dz * dz);
    double          ln = 0.0, lh = 0.0;
    int             ix, iz, m;

    for (ix = 0; ix < p->nx; ix++) {
        const wave_real *k  = p->kdt  + (ix + hw) * sz + hw;
        const wave_real *bx = p->bxdt + (ix + hw) * sz + hw;
        const wave_real *bz = p->bzdt + (ix + hw) * sz + hw;

        for (iz = 0; iz < p->nz; iz++) {
            double sn = 0.0, sx = 0.0, sv = 0.0;

            for (m = 0; m < hw; m++) {
                const double c = fabs(p->coef[m]);

                /* the buoyancies a node's stencil reaches */
                sn += c * (((double)bx[iz - (m + 1) * sz] + (double)bx[iz + m * sz]) * idx2 +
                           ((double)bz[iz - (m + 1)]      + (double)bz[iz + m])      * idz2);
                /* the moduli a half point's stencil reaches */
                sx += c * ((double)k[iz + (m + 1) * sz] + (double)k[iz - m * sz]);
                sv += c * ((double)k[iz + m + 1]        + (double)k[iz - m]);
            }
            sn *= (double)k[iz];
            sx *= (double)bx[iz];
            sv *= (double)bz[iz];
            if (sn > ln) ln = sn;
            if (sx > lh) lh = sx;
            if (sv > lh) lh = sv;
        }
    }
    ln *= 2.0 * cabs;
    lh *= 2.0 * cabs * (idx2 + idz2);
    return 2.0 / sqrt(ln < lh ? ln : lh);
}

/* the table of npt points on the grid of one field (spec sect. 4):
 * p at the nodes, vx half a cell along x, vz half a cell along z;
 * under a free surface folded with the field's parity about it */
static int stencil_on(wave_stencil *s, const acoustic2d_plan *p, int field,
                      int npt, const double *xi1, const double *xi2)
{
    const double sh1 = field == ACOUSTIC2D_VZ ? 0.5 : 0.0;
    const double sh2 = field == ACOUSTIC2D_VX ? 0.5 : 0.0;
    const int    m1  = field == ACOUSTIC2D_VZ ? p->nz - 1 : p->nz;
    const int    m2  = field == ACOUSTIC2D_VX ? p->nx - 1 : p->nx;
    const int    par = !p->free ? 0 : (field == ACOUSTIC2D_VZ ? 1 : -1);

    return wave_stencil_make_fold(s, npt, xi1, xi2, sh1, sh2, p->nz, m1, m2,
                                  p->hw, 2 * p->hw, par);
}

int acoustic2d_plan_make(acoustic2d_plan *p, const acoustic2d_job *j,
                         char *msg, size_t msgn)
{
    const wave_grid *g  = &j->grid;
    const double     dx = g->d2, dz = g->d1;
    double          *xi1 = NULL, *xi2 = NULL;
    ptrdiff_t        sz;
    size_t           nfld, i;
    int              hw, ix, iz, m, npt, rc = -1;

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
    p->source   = j->source;
    p->ncomp    = j->ncomp;
    p->nrec     = j->nrec;
    for (m = 0; m < j->ncomp; m++) {
        p->comp[m] = j->comp[m];
        if (j->comp[m] != ACOUSTIC2D_P) p->anyv = 1;
    }
    p->ptop     = j->free ? 0 : j->npml;
    p->nx       = g->n2 + 2 * j->npml;
    p->nz       = g->n1 + p->ptop + j->npml;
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

    sz      = (ptrdiff_t)p->nz + 2 * hw;
    nfld    = acoustic2d_field_size(p);
    p->kdt  = calloc(nfld, sizeof *p->kdt);
    p->bxdt = calloc(nfld, sizeof *p->bxdt);
    p->bzdt = calloc(nfld, sizeof *p->bzdt);
    p->xbn  = malloc((size_t)p->nx * sizeof *p->xbn);
    p->xan  = malloc((size_t)p->nx * sizeof *p->xan);
    p->xbh  = malloc((size_t)p->nx * sizeof *p->xbh);
    p->xah  = malloc((size_t)p->nx * sizeof *p->xah);
    p->zbn  = malloc((size_t)p->nz * sizeof *p->zbn);
    p->zan  = malloc((size_t)p->nz * sizeof *p->zan);
    p->zbh  = malloc((size_t)p->nz * sizeof *p->zbh);
    p->zah  = malloc((size_t)p->nz * sizeof *p->zah);
    if (p->kdt == NULL || p->bxdt == NULL || p->bzdt == NULL ||
        p->xbn == NULL || p->xan == NULL || p->xbh == NULL || p->xah == NULL ||
        p->zbn == NULL || p->zan == NULL || p->zbh == NULL || p->zah == NULL) {
        snprintf(msg, msgn, "out of memory");
        goto out;
    }

    /* kappa at the nodes and the buoyancy at the half points between
     * two nodes; every other half point stays zero (spec sect. 3) */
    p->cmin = p->cmax = (double)j->vel[0];
    for (ix = 0; ix < p->nx; ix++) {
        for (iz = 0; iz < p->nz; iz++) {
            const size_t at = (size_t)((ix + hw) * sz + iz + hw);
            const double c  = padded(j->vel, g, j->npml, p->ptop, ix, iz);
            const double r  = j->den != NULL ? padded(j->den, g, j->npml, p->ptop, ix, iz) : 1.0;

            if (c < p->cmin) p->cmin = c;
            if (c > p->cmax) p->cmax = c;
            p->kdt[at] = (wave_real)(r * c * c);
            if (ix < p->nx - 1) {
                const double r2 = j->den != NULL ? padded(j->den, g, j->npml, p->ptop, ix + 1, iz) : 1.0;

                p->bxdt[at] = (wave_real)(2.0 / (r + r2));
            }
            if (iz < p->nz - 1) {
                const double r2 = j->den != NULL ? padded(j->den, g, j->npml, p->ptop, ix, iz + 1) : 1.0;

                p->bzdt[at] = (wave_real)(2.0 / (r + r2));
            }
        }
    }
    /* under a free surface the bound is taken on the model mirrored
     * about it (spec sect. 6): the halo above row 0 holds the images
     * of the coefficients while the bound is computed, and zeros
     * again after, as every halo of the time loop's arrays does */
    if (p->free) mirror_top(p, 1.0f);
    p->dtmax = stability(p, dx, dz);
    if (p->free) mirror_top(p, 0.0f);
    for (i = 0; i < nfld; i++) {
        p->kdt[i]  = (wave_real)((double)p->kdt[i]  * p->dt);
        p->bxdt[i] = (wave_real)((double)p->bxdt[i] * p->dt);
        p->bzdt[i] = (wave_real)((double)p->bzdt[i] * p->dt);
    }

    profiles(p, p->nx, p->npml, dx, j->pmlr, j->fpeak, p->xbn, p->xan, p->xbh, p->xah);
    profiles(p, p->nz, p->ptop, dz, j->pmlr, j->fpeak, p->zbn, p->zan, p->zbh, p->zah);

    /* the sources and the receivers in grid units of the padded grid;
     * under a free surface their stencils fold at row 0, the pressure
     * being odd about it (spec sect. 4) */
    npt = j->nsrc > j->nrec ? j->nsrc : j->nrec;
    xi1 = malloc((size_t)npt * sizeof *xi1);
    xi2 = malloc((size_t)npt * sizeof *xi2);
    if (xi1 == NULL || xi2 == NULL) { snprintf(msg, msgn, "out of memory"); goto out; }
    for (m = 0; m < j->nsrc; m++) {
        xi2[m] = (j->sxz[2 * m]     - g->o2) / dx + (double)j->npml;
        xi1[m] = (j->sxz[2 * m + 1] - g->o1) / dz + (double)p->ptop;
    }
    /* each on its field's grid (spec sect. 4): p and vx odd about a
     * free surface, vz even */
    if (stencil_on(&p->src, p, j->source == ACOUSTIC2D_FX ? ACOUSTIC2D_VX :
                   j->source == ACOUSTIC2D_FZ ? ACOUSTIC2D_VZ : ACOUSTIC2D_P,
                   j->nsrc, xi1, xi2) != 0) {
        snprintf(msg, msgn, "out of memory");
        goto out;
    }
    for (m = 0; m < j->nrec; m++) {
        xi2[m] = (j->rxz[2 * m]     - g->o2) / dx + (double)j->npml;
        xi1[m] = (j->rxz[2 * m + 1] - g->o1) / dz + (double)p->ptop;
    }
    for (m = 0; m < j->ncomp; m++) {
        wave_stencil *st = j->comp[m] == ACOUSTIC2D_VX ? &p->rvx :
                           j->comp[m] == ACOUSTIC2D_VZ ? &p->rvz : &p->rec;

        if (stencil_on(st, p, j->comp[m], j->nrec, xi1, xi2) != 0) {
            snprintf(msg, msgn, "out of memory");
            goto out;
        }
    }
    rc = 0;
out:
    free(xi1);
    free(xi2);
    if (rc != 0) acoustic2d_plan_free(p);
    return rc;
}

void acoustic2d_plan_free(acoustic2d_plan *p)
{
    free(p->kdt);  free(p->bxdt); free(p->bzdt);
    free(p->xbn);  free(p->xan);  free(p->xbh);  free(p->xah);
    free(p->zbn);  free(p->zan);  free(p->zbh);  free(p->zah);
    wave_stencil_free(&p->src);
    wave_stencil_free(&p->rec);
    wave_stencil_free(&p->rvx);
    wave_stencil_free(&p->rvz);
    memset(p, 0, sizeof *p);
}
