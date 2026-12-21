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
#ifndef GB_WAVEFD_H
#define GB_WAVEFD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { WAVEFD_ORDER_MAX = 16, WAVEFD_HW_MAX = 8 };

/* the field type of the time loops (spec sect. 3, precision): single,
 * or double in the cpu build make WAVE_DOUBLE=1 makes, whose gathers
 * and snapshots are then written in double too */
#ifdef WAVE_DOUBLE
typedef double wave_real;
#else
typedef float wave_real;
#endif

/* the taylor weights c_1..c_M of a staggered first derivative of
 * order 2M (spec sect. 3) into c[0..M-1]; returns M, or -1 when
 * order is not even or lies outside 2 to WAVEFD_ORDER_MAX */
int wavefd_coef(int order, double *c);

/* the sum of |c_m| */
double wavefd_coef_abs(const double *c, int hw);

/* the relative phase-velocity error of the scheme along a grid axis
 * at the wavenumber k, as a function of k h (spec sect. 6) */
double wavefd_disp(const double *c, int hw, double kh);

/* the lagrange stencil of a coordinate along one axis (spec sect. 4):
 * xi is the position in grid units on an axis of n nodes, npts the
 * points of the stencil; *k0 its first node, moved to stay inside
 * 0..n-1, and w[0..npts-1] the weights. needs n >= npts */
void wavefd_lagrange(double xi, int n, int npts, int *k0, double *w);

/* the layer's recursion coefficients at a point a fraction zeta of
 * the way into it (spec sect. 5): psi <- beta psi + a (derivative).
 * zeta <= 0 is outside the layer and gives beta = 1, a = 0 */
void wavefd_cpml(double zeta, double d0, double amax, double dt,
                 double *beta, double *a);

/* the layer's peak damping d0 for a thickness len, the largest
 * velocity cmax and the reflection coefficient r (spec sect. 5) */
double wavefd_cpml_d0(double cmax, double len, double r);

/* the two frequencies of a wavelet's amplitude spectrum (spec sect.
 * 6): w is [ntr][nt] at the step dt, the spectrum the sum over
 * traces. *fpeak is where it is largest and *fmax the highest
 * frequency at which it is at least frac of that. returns 0, -1 out
 * of memory, -2 when the wavelet is all zeros */
int wavefd_spectrum(const float *w, int nt, int ntr, double dt, double frac,
                    double *fpeak, double *fmax);

/* a table of nodes and weights: what injection scatters with and
 * sampling gathers with (spec sect. 4 and 9). point i owns the
 * entries i*per .. (i+1)*per - 1 */
typedef struct {
    int      npt;       /* points */
    int      per;       /* entries per point */
    int64_t *idx;       /* [npt*per] offset into a field array */
    float   *w;         /* [npt*per] weight */
} wave_stencil;

/* the 2-d table of npt points on a grid of n2 by n1 nodes stored
 * with a halo of hw cells (a field's element (i2, i1) is at
 * (i2 + hw) * (n1 + 2 hw) + (i1 + hw)): xi1[i], xi2[i] the positions
 * in grid units along axes 1 and 2, sh1, sh2 the offset of the field
 * from the nodes (0 or 0.5), m1, m2 the points the field holds along
 * each axis (the nodes, or one fewer for a field at the half points
 * between them), which the stencil stays inside, npts the points per
 * axis. returns 0, or -1 out of memory */
int  wave_stencil_make(wave_stencil *s, int npt, const double *xi1,
                       const double *xi2, double sh1, double sh2,
                       int n1, int m1, int m2, int hw, int npts);

/* the same table under a free surface on node row 0 of axis 1
 * (acoustic2d spec sect. 4): along axis 1 the stencil is not moved
 * down at the top but reaches above row 0, as a point's in the whole
 * space would, and what it reaches there is folded onto the mirror
 * point with the sign par, -1 for a field odd about the surface and
 * +1 for one even about it. the mirror of point k of a field offset
 * sh1 is -k - 2 sh1; a point that is its own mirror (node 0) keeps
 * its weight when the field is even and takes 0 when it is odd. a
 * folded stencil covers points 0 .. npts - 1, so needs m1 >= npts.
 * par = 0 is wave_stencil_make */
int  wave_stencil_make_fold(wave_stencil *s, int npt, const double *xi1,
                            const double *xi2, double sh1, double sh2,
                            int n1, int m1, int m2, int hw, int npts, int par);
void wave_stencil_free(wave_stencil *s);

/* a table laid out by node, for a backend that gives every node one
 * thread so that two points whose stencils share a node do not race:
 * the entries sorted by node, the points kept in turn within a node,
 * which is the order a loop over the points adds them in. node is
 * [nnode], ptr [nnode + 1] (node t owns entries ptr[t] .. ptr[t+1] -
 * 1), pt and w [npt * per] (an entry's point and weight). returns the
 * node count, or -1 out of memory; the caller frees the four */
int  wave_stencil_by_node(const wave_stencil *s, int64_t **node, int **ptr,
                          int **pt, float **w);

/* a wavefield snapshot (acoustic2d spec sect. 7): one component's
 * points within the model, n1 along axis 1 from point k1 of the
 * padded field and n2 along axis 2 from point k2, written every
 * jsnap-th step through put as it is taken. a sample is what a
 * receiver on that point records: the field's value, -1/2 of the sum
 * of two fields for p (two), or the mean of two half levels (mean),
 * each in double as a receiver's sum takes it */
typedef int (*wave_snap_put)(void *ctx, const wave_real *buf, size_t n);

typedef struct {
    int           n1, n2;       /* points of one snapshot */
    int           k1, k2;       /* its first point in the padded field */
    int           jsnap;        /* every jsnap-th step */
    int           comp;         /* the tool's component */
    int           mean;         /* the mean of two half levels */
    int           two;          /* p: -1/2 of the sum of two fields */
    wave_real    *buf;          /* [n2][n1], one snapshot, as the file holds it */
    double       *prev;         /* [n2][n1], the level before, when mean */
    wave_snap_put put;
    void         *ctx;
} wave_snap;

/* one pass of a snapshot from the field f, and f2 when two, stored on
 * a padded grid of n1p points along axis 1 with a halo of hw: pass 0
 * writes the value, pass 1 keeps it in prev, pass 2 writes the mean
 * of prev and it. returns 0, or put's nonzero code */
int wave_snap_take(wave_snap *s, const wave_real *f, const wave_real *f2, int n1p,
                   int hw, int pass);

/* a time loop's arithmetic mode (spec sect. 3, precision): on x86,
 * results and operands below the smallest normal number are taken as
 * zero for the calling thread, since arithmetic on them is some
 * hundred times slower there and the numerical precursor ahead of a
 * wavefront is made of nothing else. off returns the mode it found,
 * for restore; elsewhere the two do nothing */
unsigned wavefd_denormals_off(void);
void     wavefd_denormals_restore(unsigned mode);

/* progress on stderr: mode 0 never, 1 lines, 2 one updating line.
 * a call with done at zero starts the clock; the call with done at
 * total ends the line and prints the total runtime */
void wavefd_progress(const char *prog, int mode, int64_t done, int64_t total);

#ifdef __cplusplus
}
#endif

#endif /* GB_WAVEFD_H */
