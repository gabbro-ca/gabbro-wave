/* the elastic2d tool's shared core: the plan every backend runs.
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
#ifndef GB_ELASTIC2D_H
#define GB_ELASTIC2D_H

#include <stddef.h>
#include <stdint.h>

#include "wavefd.h"
#include "waveio.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { ELASTIC2D_FZ = 0, ELASTIC2D_FX = 1, ELASTIC2D_EXPLOSION = 2 }; /* source= */
/* comp=: what the receivers read, in the order comp= names them */
enum { ELASTIC2D_VX = 0, ELASTIC2D_VZ = 1, ELASTIC2D_P = 2, ELASTIC2D_SXX = 3,
       ELASTIC2D_SZZ = 4, ELASTIC2D_SXZ = 5, ELASTIC2D_NCOMP_MAX = 6 };

/* what a run is asked for, as the command line gives it */
typedef struct {
    wave_grid     grid;     /* the model's grid */
    const float  *vp;       /* [n2][n1] m/s */
    const float  *vs;       /* [n2][n1] m/s */
    const float  *den;      /* [n2][n1] kg/m^3, or NULL for 1 */
    int           order;    /* 2M */
    int           npml;     /* cells of layer per side */
    double        pmlr;     /* the layer's reflection coefficient */
    double        fpeak;    /* [Hz] the wavelet's peak frequency */
    int           free;     /* the top is a free surface */
    int           source;   /* ELASTIC2D_FZ, _FX or _EXPLOSION */
    int           ncomp;    /* the components written, in comp='s order */
    int           comp[ELASTIC2D_NCOMP_MAX];
    int           snap;     /* snapout= was given */
    int           snapcomp; /* its component */
    int           nt;       /* steps: the wavelet's samples */
    double        dt;       /* [s] the wavelet's step */
    int           jt;       /* every jt-th sample is written */
    int           nwtr;     /* wavelet traces: 1 or nsrc */
    const float  *wav;      /* [nwtr][nt] */
    int           nsrc;
    const double *sxz;      /* [nsrc][2] x, z in metres */
    int           nrec;
    const double *rxz;      /* [nrec][2] x, z in metres */
    int           progress; /* 0 never, 1 lines, 2 one updating line */
    int           flush;    /* the cpu loop takes denormal numbers as zero */
} elastic2d_job;

/* the plan: everything of the spec that is not the time loop. a
 * field's element (ix, iz) is at (ix + hw) * (nz + 2 hw) + (iz + hw):
 * the padded grid with a halo of hw cells, depth fastest. row 0 is
 * the free surface when the plan has one */
typedef struct {
    int          nx, nz;        /* padded grid nodes along x and z */
    int          hw;            /* M, the stencil's half width and the halo */
    int          npml;
    int          ptop;          /* cells of layer above the model: 0 with a free surface */
    int          free;
    int          source, ncomp;
    int          comp[ELASTIC2D_NCOMP_MAX];
    int          anys;          /* a component is p or a stress */
    int          nrec;          /* receivers, the same for every component */
    wave_snap   *snap;          /* the snapshots, borrowed, or NULL (spec sect. 7) */
    int          nt, jt, nto;
    int          nwtr;
    double       dt;
    wave_real    cx[WAVEFD_HW_MAX];     /* c_m / dx */
    wave_real    cz[WAVEFD_HW_MAX];     /* c_m / dz */
    /* the z weights of every lower order, for the rows under a free
     * surface (spec sect. 4): czr[r - 1][m] is c_m / dz of order 2r */
    wave_real    czr[WAVEFD_HW_MAX][WAVEFD_HW_MAX];
    wave_real   *bxdt;          /* buoyancy dt at (ix + 1/2, iz) */
    wave_real   *bzdt;          /* buoyancy dt at (ix, iz + 1/2) */
    wave_real   *pdt;           /* (lambda + 2 mu) dt at the nodes */
    wave_real   *ldt;           /* lambda dt at the nodes */
    wave_real   *mdt;           /* mu dt at (ix + 1/2, iz + 1/2) */
    wave_real   *fsdt;          /* [nx] 4 mu (lambda + mu) / (lambda + 2 mu) dt on row 0 */
    /* the layer's recursion per column and per row, at the nodes (n)
     * and at the half points after them (h): beta then a */
    wave_real   *xbn, *xan, *xbh, *xah;     /* [nx] */
    wave_real   *zbn, *zan, *zbh, *zah;     /* [nz] */
    wave_stencil src;           /* injection, on the grid of the force's component,
                                 * or on the nodes for an explosion */
    wave_stencil rvx, rvz;      /* sampling, on the grids of vx and of vz */
    wave_stencil rnd, rsh;      /* sampling of p, sxx and szz on the nodes (the
                                 * explosion's table under a free surface), and
                                 * of sxz on the shear points; each built only
                                 * when comp= names it */
    wave_real    area_inv;      /* 1 / (dx dz) */
    const float *wav;           /* [nwtr][nt], borrowed */
    int          progress;
    int          flush;
    /* what the setup measured */
    double       dtmax;         /* [s] the stability limit */
    double       smin, pmax;    /* [m/s] the slowest S and the fastest P */
    double       coef[WAVEFD_HW_MAX];   /* c_m */
} elastic2d_plan;

size_t elastic2d_field_size(const elastic2d_plan *p);

/* the layer's columns along x and rows along z, and the node index of
 * layer column or row c */
int elastic2d_layer_nx(const elastic2d_plan *p);
int elastic2d_layer_nz(const elastic2d_plan *p);
int elastic2d_layer_ix(const elastic2d_plan *p, int c);
int elastic2d_layer_iz(const elastic2d_plan *p, int c);

/* the host bytes a run of this job holds: nmod the model files read,
 * nto the output's samples, and cuda that the fields and the layer's
 * memory variables are the card's, not the host's */
int64_t elastic2d_need(const elastic2d_job *j, int nmod, int nto, int cuda);

/* the snapshot of component comp of job j (spec sect. 7): its points,
 * its first point in the padded field, whether it is a mean of two
 * half levels and whether it is p; the buffers and put are the
 * caller's. o1 and o2 receive the offsets of its first point from the
 * model's origin, in cells */
void elastic2d_snap_shape(const elastic2d_job *j, int comp, wave_snap *s,
                          double *o1, double *o2);

/* build the plan. 0 on success, else msg says why */
int  elastic2d_plan_make(elastic2d_plan *p, const elastic2d_job *j,
                         char *msg, size_t msgn);
void elastic2d_plan_free(elastic2d_plan *p);

/* the whole run on the cpu: out is [ncomp][nrec][nto], in comp='s order.
 * 0 on success, else msg says why */
int elastic2d_cpu_run(const elastic2d_plan *p, wave_real *out, char *msg,
                      size_t msgn);

#ifdef GB_WITH_CUDA
/* the device probe main.c installs: the visible cards, or 0 with the
 * reason when this build holds no image of the kernels that device 0
 * runs */
int elastic2d_cuda_probe(const char **reason);

/* the same run on the card: the plan is the host's, the time loop
 * the card's, one kernel per operator of the cpu backend */
int elastic2d_cuda_run(const elastic2d_plan *p, float *out, char *msg,
                       size_t msgn);
#endif

#ifdef __cplusplus
}
#endif

#endif /* GB_ELASTIC2D_H */
