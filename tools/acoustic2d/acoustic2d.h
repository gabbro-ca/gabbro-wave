/* the acoustic2d tool's shared core: the plan every backend runs.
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
#ifndef GB_ACOUSTIC2D_H
#define GB_ACOUSTIC2D_H

#include <stddef.h>
#include <stdint.h>

#include "wavefd.h"
#include "waveio.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { ACOUSTIC2D_VOLUME = 0, ACOUSTIC2D_FX = 1, ACOUSTIC2D_FZ = 2 };  /* source= */
enum { ACOUSTIC2D_P = 0, ACOUSTIC2D_VX = 1, ACOUSTIC2D_VZ = 2 };      /* comp= */
enum { ACOUSTIC2D_NCOMP_MAX = 3 };

/* what a run is asked for, as the command line gives it */
typedef struct {
    wave_grid     grid;     /* the model's grid */
    const float  *vel;      /* [n2][n1] m/s */
    const float  *den;      /* [n2][n1] kg/m^3, or NULL for 1 */
    int           order;    /* 2M */
    int           npml;     /* cells of layer per side */
    double        pmlr;     /* the layer's reflection coefficient */
    double        fpeak;    /* [Hz] the wavelet's peak frequency */
    int           free;     /* the top is a free surface */
    int           source;   /* ACOUSTIC2D_VOLUME, _FX or _FZ */
    int           ncomp;    /* the components written, in comp='s order */
    int           comp[ACOUSTIC2D_NCOMP_MAX];
    int           snap;     /* snapout= was given */
    int           snapcomp; /* its component, ACOUSTIC2D_P, _VX or _VZ */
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
} acoustic2d_job;

/* the plan: everything of the spec's sect. 3 to 6 that is not the
 * time loop, computed once and read by every backend. a field's
 * element (ix, iz) is at (ix + hw) * (nz + 2 hw) + (iz + hw): the
 * padded grid with a halo of hw zeros, depth fastest. row 0 is the
 * free surface when the plan has one, and the halo above it then
 * holds the images (spec sect. 5) */
typedef struct {
    int          nx, nz;        /* padded grid nodes along x and z */
    int          hw;            /* M, the stencil's half width and the halo */
    int          npml;
    int          ptop;          /* cells of layer above the model: 0 with a free surface */
    int          free;
    int          source;        /* ACOUSTIC2D_VOLUME, _FX or _FZ */
    int          ncomp, anyv;   /* the components; anyv: one of them is a velocity */
    int          nrec;          /* receivers, the same for every component */
    wave_snap   *snap;          /* the snapshots, borrowed, or NULL (spec sect. 7) */
    int          comp[ACOUSTIC2D_NCOMP_MAX];
    int          nt, jt, nto;   /* steps, decimation, output samples */
    int          nwtr;
    double       dt;
    wave_real    cx[WAVEFD_HW_MAX];     /* c_m / dx */
    wave_real    cz[WAVEFD_HW_MAX];     /* c_m / dz */
    wave_real   *kdt;           /* kappa dt at the nodes */
    wave_real   *bxdt;          /* buoyancy dt at (ix + 1/2, iz) */
    wave_real   *bzdt;          /* buoyancy dt at (ix, iz + 1/2) */
    /* the layer's recursion per column and per row, at the nodes
     * (n) and at the half points after them (h): beta then a */
    wave_real   *xbn, *xan, *xbh, *xah;     /* [nx] */
    wave_real   *zbn, *zan, *zbh, *zah;     /* [nz] */
    wave_stencil src;           /* injection: a volume source at the nodes, a
                                 * force on the grid of its component */
    wave_stencil rec;           /* sampling of p, at the nodes, when comp= has it */
    wave_stencil rvx, rvz;      /* sampling of vx and of vz on their grids, when
                                 * comp= has them */
    wave_real    area_inv;      /* 1 / (dx dz) */
    const float *wav;           /* [nwtr][nt], borrowed */
    int          progress;
    int          flush;         /* the cpu loop takes denormal numbers as zero */
    /* what the setup measured, for the refusals and the stderr lines */
    double       dtmax;         /* [s] the stability limit */
    double       cmin, cmax;    /* [m/s] */
    double       coef[WAVEFD_HW_MAX];   /* c_m */
} acoustic2d_plan;

/* the elements of one field array of the plan */
size_t acoustic2d_field_size(const acoustic2d_plan *p);

/* the layer's columns along x (2 npml + 1) and rows along z (ptop +
 * npml + 1), or 0 without a layer; and the node index of layer
 * column or row c */
int acoustic2d_layer_nx(const acoustic2d_plan *p);
int acoustic2d_layer_nz(const acoustic2d_plan *p);
int acoustic2d_layer_ix(const acoustic2d_plan *p, int c);
int acoustic2d_layer_iz(const acoustic2d_plan *p, int c);

/* the host bytes a run of this job holds (spec sect. 7): has_den
 * says a density model is read, nto is the output's samples, and
 * cuda that the fields and the layer's memory variables are the
 * card's, not the host's */
int64_t acoustic2d_need(const acoustic2d_job *j, int has_den, int nto, int cuda);

/* the snapshot of component comp of job j (spec sect. 7): its points
 * and its first point in the padded field, and whether it is a mean
 * of two half levels; the buffers and put are the caller's */
void acoustic2d_snap_shape(const acoustic2d_job *j, int comp, wave_snap *s);

/* build the plan. 0 on success, else msg says why */
int  acoustic2d_plan_make(acoustic2d_plan *p, const acoustic2d_job *j,
                          char *msg, size_t msgn);
void acoustic2d_plan_free(acoustic2d_plan *p);

/* the whole run on the cpu: out is [ncomp][nrec][nto], the
 * components in comp='s order. 0 on success, else msg says why */
int acoustic2d_cpu_run(const acoustic2d_plan *p, wave_real *out, char *msg,
                       size_t msgn);

#ifdef GB_WITH_CUDA
/* the device probe main.c installs: the visible cards, or 0 with the
 * reason when this build holds no image of the kernels that device 0
 * runs */
int acoustic2d_cuda_probe(const char **reason);

/* the same run on the card: the plan is the host's, the time loop
 * the card's, one kernel per operator of the cpu backend */
int acoustic2d_cuda_run(const acoustic2d_plan *p, float *out, char *msg,
                        size_t msgn);
#endif

#ifdef __cplusplus
}
#endif

#endif /* GB_ACOUSTIC2D_H */
