/* the acoustic2d tool: 2-D acoustic finite-difference modelling of a gather from a wavelet, a velocity model and coordinates.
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
#include <unistd.h>

#include "gb/file.h"
#include "gbcli.h"
#include "gbutil.h"
#include "tools.h"
#include "acoustic2d.h"

#define PROG "acoustic2d"

/* spec sect. 6: the levels of the two stderr lines and of f_max */
#define DISP_WARN  0.02     /* phase-velocity error that is warned of */
#define FMAX_FRAC  0.01     /* f_max: the spectrum at 1 percent of its peak */
#define REST_FRAC  1e-3     /* a first sample past this is not at rest */

static int fail_msg(const char *msg)
{
    fprintf(stderr, PROG ": %s\n", msg);
    return 1;
}

/* a point of a coordinate table inside the model's extent, with a
 * rounding's width of slack at the edges */
static int inside(const wave_grid *g, double x, double z)
{
    const double ex = 1e-6 * g->d2, ez = 1e-6 * g->d1;

    return x >= g->o2 - ex && x <= g->o2 + (g->n2 - 1) * g->d2 + ex &&
           z >= g->o1 - ez && z <= g->o1 + (g->n1 - 1) * g->d1 + ez;
}

/* the points of a table on the top of the model, within a millionth
 * of a cell: under a free surface the pressure there is zero */
static int on_top(const wave_grid *g, const double *xz, int n)
{
    int i, k = 0;

    for (i = 0; i < n; i++) {
        if (fabs(xz[2 * i + 1] - g->o1) <= 1e-6 * g->d1) k++;
    }
    return k;
}

static int check_points(const wave_grid *g, const double *xz, int n,
                        const char *what)
{
    int i;

    for (i = 0; i < n; i++) {
        if (!inside(g, xz[2 * i], xz[2 * i + 1])) {
            fprintf(stderr, PROG ": %s %d at x=%g z=%g is outside the model, "
                    "x from %g to %g and z from %g to %g\n", what, i + 1,
                    xz[2 * i], xz[2 * i + 1], g->o2,
                    g->o2 + (g->n2 - 1) * g->d2, g->o1,
                    g->o1 + (g->n1 - 1) * g->d1);
            return 1;
        }
    }
    return 0;
}

int gb_tool_acoustic2d(int argc, char **argv)
{
    gb_args         a;
    gb_error        e;
    gb_device       dev;
    gb_file        *in = NULL, *out = NULL, *fv = NULL, *fd = NULL;
    acoustic2d_job  j;
    acoustic2d_plan p;
    wave_grid       gd;
    gb_axis         ax;
    float          *wav = NULL, *vel = NULL, *den = NULL, *gather = NULL;
    double         *sxz = NULL, *rxz = NULL;
    const char     *vpath, *dpath, *spath, *rpath;
    double          fpeak = 0.0, fmax = 0.0, wmax = 0.0, o1, kh, eps;
    int64_t         budget, need, total;
    int             have_plan = 0, have_xz, nto, i, cuda = 0, rc = 0;
    char            msg[256];

    gb_error_clear(&e);
    memset(&j, 0, sizeof j);
    memset(&p, 0, sizeof p);
    if (gbcli_parse(&a, gb_tool_find(PROG), argc, argv, &e) != 0) {
        gbcli_free(&a);
        return gbcli_fail(PROG, &e);
    }
    if (a.describe) {
        gbcli_describe(gb_tool_find(PROG));
        gbcli_free(&a);
        return 0;
    }
    if (a.version) {
        printf(PROG " %s\n", GB_VERSION);
        gbcli_free(&a);
        return 0;
    }
    if (gbcli_wants_usage(&a, argc)) {
        gbcli_usage(gb_tool_find(PROG), a.help);
        rc = a.help ? 0 : 1;
        gbcli_free(&a);
        return rc;
    }

#ifdef GB_WITH_CUDA
    /* a card counts only when this build runs on it */
    gbcli_device_probe = acoustic2d_cuda_probe;
#endif
    if (gbcli_device_select(&a, &dev) != 0) { rc = 1; goto done; }
    cuda = dev == GB_DEVICE_CUDA;

    vpath   = gbcli_str  (&a, "vel",   NULL);
    dpath   = gbcli_str  (&a, "den",   NULL);
    spath   = gbcli_str  (&a, "srcs",  NULL);
    rpath   = gbcli_str  (&a, "recs",  NULL);
    j.order = gbcli_int  (&a, "order", 4);
    j.npml  = gbcli_int  (&a, "npml",  20);
    j.pmlr  = gbcli_float(&a, "pmlr",  1e-6);
    j.jt    = gbcli_int  (&a, "jt",    1);
    j.flush = gbcli_bool (&a, "flush", 1);
    j.free  = gbcli_bool (&a, "free",  0);
    have_xz = gbcli_has(&a, "sx") || gbcli_has(&a, "sz");

    if (vpath == NULL) {
        rc = fail_msg("vel= must be given, the velocity model in m/s");
        goto done;
    }
    if (rpath == NULL) {
        rc = fail_msg("recs= must be given, the receiver coordinates");
        goto done;
    }
    if ((spath != NULL) == have_xz) {
        rc = fail_msg("the source is srcs= (a table of x then z) or sx= and "
                      "sz= (one point), one of the two");
        goto done;
    }
    if (have_xz && !(gbcli_has(&a, "sx") && gbcli_has(&a, "sz"))) {
        rc = fail_msg("sx= and sz= go together");
        goto done;
    }
    if (j.order < 2 || j.order > WAVEFD_ORDER_MAX || j.order % 2 != 0) {
        fprintf(stderr, PROG ": order=%d must be even, from 2 to %d\n",
                j.order, WAVEFD_ORDER_MAX);
        rc = 1;
        goto done;
    }
    if (j.npml < 0 || j.npml > 10000) {
        fprintf(stderr, PROG ": npml=%d must be from 0 to 10000\n", j.npml);
        rc = 1;
        goto done;
    }
    if (!(j.pmlr > 0.0) || !(j.pmlr < 1.0)) {
        fprintf(stderr, PROG ": pmlr=%g must lie between 0 and 1\n", j.pmlr);
        rc = 1;
        goto done;
    }
    if (j.jt < 1) {
        fprintf(stderr, PROG ": jt=%d must be at least 1\n", j.jt);
        rc = 1;
        goto done;
    }
    budget = gbcli_mem_budget(&a, PROG);
    if (budget < 0) { rc = 1; goto done; }

    /* the wavelet's header: its time axis is the modelling time axis */
    in = gb_open_read(gbcli_input(&a, 0), &e);
    if (in == NULL) { rc = gbcli_fail(PROG, &e); goto done; }
    if (!wave_is_float(in)) {
        rc = fail_msg("the wavelet must hold float data; run dd first");
        goto done;
    }
    ax     = gb_axis_get(in, 1);
    j.nt   = ax.n;
    j.dt   = ax.d;
    o1     = ax.o;
    j.nwtr = gb_ndim(in) >= 2 ? gb_axis_get(in, 2).n : 1;
    total  = gb_size(in);
    if (j.nt < 2 || j.nwtr < 1 || total != (int64_t)j.nt * j.nwtr) {
        rc = fail_msg("the wavelet needs time on axis 1, at least two "
                      "samples, and one trace or one per source on axis 2");
        goto done;
    }
    if (!(j.dt > 0.0) || !isfinite(j.dt) || !isfinite(o1)) {
        rc = fail_msg("the wavelet's d1 must be positive and its o1 finite, "
                      "in seconds");
        goto done;
    }

    /* the model's grid, then the coordinates */
    fv = wave_model_open(PROG, "vel", vpath, &j.grid);
    if (fv == NULL) { rc = 1; goto done; }
    if (dpath != NULL) {
        fd = wave_model_open(PROG, "den", dpath, &gd);
        if (fd == NULL) { rc = 1; goto done; }
        if (!wave_grid_same(&j.grid, &gd)) {
            rc = fail_msg("den= must have the shape and the sampling of vel=");
            goto done;
        }
    }
    if (j.grid.n1 < j.order || j.grid.n2 < j.order) {
        fprintf(stderr, PROG ": the model is %d by %d nodes, fewer than "
                "order=%d on an axis\n", j.grid.n1, j.grid.n2, j.order);
        rc = 1;
        goto done;
    }
    if (spath != NULL) {
        sxz = wave_xy_read(PROG, "srcs", spath, &j.nsrc);
        if (sxz == NULL) { rc = 1; goto done; }
    } else {
        sxz = malloc(2 * sizeof *sxz);
        if (sxz == NULL) { rc = fail_msg("out of memory"); goto done; }
        sxz[0] = gbcli_float(&a, "sx", 0.0);
        sxz[1] = gbcli_float(&a, "sz", 0.0);
        j.nsrc = 1;
        if (!isfinite(sxz[0]) || !isfinite(sxz[1])) {
            rc = fail_msg("sx= and sz= must be finite");
            goto done;
        }
    }
    rxz = wave_xy_read(PROG, "recs", rpath, &j.nrec);
    if (rxz == NULL) { rc = 1; goto done; }
    if (check_points(&j.grid, sxz, j.nsrc, "source") ||
        check_points(&j.grid, rxz, j.nrec, "receiver")) {
        rc = 1;
        goto done;
    }
    if (j.nwtr != 1 && j.nwtr != j.nsrc) {
        fprintf(stderr, PROG ": the wavelet holds %d traces for %d sources; "
                "it must hold one, or one per source\n", j.nwtr, j.nsrc);
        rc = 1;
        goto done;
    }

    /* the need against mem=, before anything large is held */
    nto  = (j.nt - 1) / j.jt + 1;
    need = acoustic2d_need(&j, dpath != NULL, nto, cuda);
    if (need > budget) {
        fprintf(stderr, PROG ": the run holds %.3g GB (the model, %s arrays "
                "on the padded grid, the wavelet and the gather), more than "
                "the %.3g GB of mem=; raise mem= or run on a smaller model\n",
                (double)need / 1073741824.0, cuda ? "three" : "six",
                (double)budget / 1073741824.0);
        rc = 1;
        goto done;
    }

    wav = malloc((size_t)total * sizeof *wav);
    if (wav == NULL) { rc = fail_msg("out of memory"); goto done; }
    if (gb_read_floats(in, wav, (size_t)total, &e) < (ssize_t)total) {
        rc = fail_msg("the wavelet ended early");
        goto done;
    }
    for (i = 0; i < total; i++) {
        if (!isfinite(wav[i])) {
            rc = fail_msg("the wavelet holds a value that is not finite");
            goto done;
        }
        if (fabs((double)wav[i]) > wmax) wmax = fabs((double)wav[i]);
    }
    if (!(wmax > 0.0)) {
        rc = fail_msg("the wavelet is all zeros: nothing would be modelled");
        goto done;
    }
    if (wavefd_spectrum(wav, j.nt, j.nwtr, j.dt, FMAX_FRAC, &fpeak, &fmax) != 0) {
        rc = fail_msg("out of memory");
        goto done;
    }
    vel = wave_model_read(PROG, "vel", fv, &j.grid);
    if (vel == NULL) { rc = 1; goto done; }
    if (fd != NULL) {
        den = wave_model_read(PROG, "den", fd, &j.grid);
        if (den == NULL) { rc = 1; goto done; }
    }

    j.vel      = vel;
    j.den      = den;
    j.wav      = wav;
    j.sxz      = sxz;
    j.rxz      = rxz;
    j.fpeak    = fpeak;
    /* progress: lines under verbose=, one updating line when stderr
     * is a terminal, nothing when it is redirected */
    j.progress = a.verbose ? 1 : (isatty(2) ? 2 : 0);
    if (acoustic2d_plan_make(&p, &j, msg, sizeof msg) != 0) {
        rc = fail_msg(msg);
        goto done;
    }
    have_plan = 1;

    if (a.verbose) {
        fprintf(stderr, PROG ": %d by %d nodes with the layer, order=%d, "
                "d1=%.6g s of a limit %.6g s; the wavelet peaks at %.6g Hz "
                "and reaches %.6g Hz; velocities %.6g to %.6g m/s\n",
                p.nz, p.nx, j.order, j.dt, p.dtmax, fpeak, fmax, p.cmin, p.cmax);
    }
    /* stability: refused, with the limit (spec sect. 6) */
    if (j.dt > p.dtmax) {
        fprintf(stderr, PROG ": the wavelet's d1=%.6g s is past the stability "
                "limit %.6g s of order=%d on this model; make the wavelet "
                "with d1 at or under the limit\n", j.dt, p.dtmax, j.order);
        rc = 1;
        goto done;
    }
    /* dispersion: one line, and the run goes on */
    kh  = 2.0 * 3.14159265358979323846 * fmax *
          (j.grid.d1 > j.grid.d2 ? j.grid.d1 : j.grid.d2) / p.cmin;
    eps = wavefd_disp(p.coef, p.hw, kh);
    if (kh >= 3.14159265358979323846) {
        fprintf(stderr, PROG ": the grid has %.3g points per shortest "
                "wavelength (%.6g m/s at %.6g Hz), fewer than two: the "
                "wavelet's top frequencies are aliased; refine the grid or "
                "lower the wavelet's frequency\n",
                2.0 * 3.14159265358979323846 / kh, p.cmin, fmax);
    } else if (eps > DISP_WARN) {
        fprintf(stderr, PROG ": the grid has %.3g points per shortest "
                "wavelength (%.6g m/s at %.6g Hz), where order=%d runs %.2g "
                "percent slow: expect dispersion; refine the grid, raise "
                "order= or lower the wavelet's frequency\n",
                2.0 * 3.14159265358979323846 / kh, p.cmin, fmax, j.order,
                100.0 * eps);
    }
    /* points on a free surface fire and read nothing (spec sect. 6) */
    if (j.free) {
        const int ks = on_top(&j.grid, sxz, j.nsrc), kr = on_top(&j.grid, rxz, j.nrec);

        if (ks > 0 || kr > 0) {
            fprintf(stderr, PROG ": %d of %d sources and %d of %d receivers "
                    "lie on the free surface z=%g, where the pressure is "
                    "zero: they fire and read nothing; a point under it, "
                    "however shallow, does\n", ks, j.nsrc, kr, j.nrec,
                    j.grid.o1);
        }
    }
    /* a wavelet that is switched on with a step */
    for (i = 0; i < j.nwtr; i++) {
        if (fabs((double)wav[(size_t)i * (size_t)j.nt]) > REST_FRAC * wmax) {
            fprintf(stderr, PROG ": the wavelet's first sample is %.2g of its "
                    "largest: the fields start at rest, so it is switched on "
                    "with a step; start the wavelet earlier\n",
                    fabs((double)wav[(size_t)i * (size_t)j.nt]) / wmax);
            break;
        }
    }

    gather = malloc((size_t)j.nrec * (size_t)nto * sizeof *gather);
    if (gather == NULL) { rc = fail_msg("out of memory"); goto done; }

    out = gbcli_open_output(&a, 1, &e);
    if (out == NULL) { rc = gbcli_fail(PROG, &e); goto done; }
    if (gbcli_stamp(out, gb_tool_find(PROG), &a, 1, &e) != 0 ||
        gb_copy_meta(in, out, &e) != 0) {
        rc = gbcli_fail(PROG, &e);
        goto done;
    }
    ax.n = nto;
    ax.d = j.dt * (double)j.jt;
    if (gb_axis_set(out, 1, ax, &e) != 0) { rc = gbcli_fail(PROG, &e); goto done; }
    ax.n = j.nrec; ax.d = 1.0; ax.o = 0.0; ax.label = "Receiver"; ax.unit = "";
    if (gb_axis_set(out, 2, ax, &e) != 0 ||
        gb_format_set(out, GB_NATIVE_FLOAT, &e) != 0) {
        rc = gbcli_fail(PROG, &e);
        goto done;
    }

#ifdef GB_WITH_CUDA
    i = cuda ? acoustic2d_cuda_run(&p, gather, msg, sizeof msg)
             : acoustic2d_cpu_run (&p, gather, msg, sizeof msg);
#else
    i = acoustic2d_cpu_run(&p, gather, msg, sizeof msg);
#endif
    if (i != 0) {
        rc = fail_msg(msg);
        goto done;
    }
    if (gb_write_floats(out, gather, (size_t)j.nrec * (size_t)nto, &e) < 0) {
        rc = gbcli_fail(PROG, &e);
        goto done;
    }

done:
    if (have_plan) acoustic2d_plan_free(&p);
    free(wav);
    free(vel);
    free(den);
    free(gather);
    free(sxz);
    free(rxz);
    if (in != NULL) gb_close(in, &e);
    if (fv != NULL) gb_close(fv, &e);
    if (fd != NULL) gb_close(fd, &e);
    if (out != NULL) {
        if (rc != 0) gb_discard(out);
        if (gb_close(out, &e) != 0 && rc == 0) rc = gbcli_fail(PROG, &e);
    }
    gbcli_free(&a);
    return rc;
}
