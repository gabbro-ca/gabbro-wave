/* the elastic2d tool's cuda backend: the time loop on the card.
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
 *
 * the device story (core docs/design/gpu-device-story.md): the cpu
 * backend is the reference and this one must agree with it to 1e-4
 * (gate E9). the plan is the shared one, built on the host by
 * elastic2d_plan.c; this file moves it to the card and runs the time
 * loop there, one kernel per operator of elastic2d_cpu.c and each
 * written with that operator's arithmetic in that operator's order:
 * the two half steps, the layer's correction to each across x and
 * then across z, the free surface's images, the two injections and
 * the sampling. every kernel writes each element from one thread, so
 * a run is repeatable to the bit; the injections, where the stencils
 * of two sources can share a node, are laid out by node for that.
 * everything is single precision but the sampling's sum, as on the
 * cpu.
 */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "elastic2d.h"

#define THREADS 256

#define CK(call) do {                                                  \
        cudaError_t err_ = (call);                                     \
        if (err_ != cudaSuccess) {                                     \
            snprintf(msg, msgn, "cuda: %s", cudaGetErrorString(err_)); \
            rc = -1; goto done;                                        \
        }                                                              \
    } while (0)

extern "C" int gb_cuda_probe(const char **reason);

/* what every kernel needs of the plan, passed by value. the weights
 * stay inside it: at this size the compiler reads them from the
 * kernel's arguments, and handing them over by pointer, which made
 * acoustic2d three times faster, measured no gain here and 3 percent
 * slower at order 8 (2026-12-20). acoustic2d's struct held the
 * weights at 96 bytes and every thread copied it to its stack
 * first; if this one is ever made smaller, measure again */
struct eshape {
    int       nx, nz;       /* padded grid nodes */
    int       hw;           /* the stencil's half width and the halo */
    int       npml;
    int       ptop;         /* cells of layer above the model */
    int       top;          /* 1 with a free surface: the first row of the plain update */
    int       nlx, nlz;     /* layer columns and layer rows */
    long long sz;           /* the stride between columns: nz + 2 hw */
    float     cx[WAVEFD_HW_MAX];
    float     cz[WAVEFD_HW_MAX];
    float     czr[WAVEFD_HW_MAX][WAVEFD_HW_MAX];    /* the lower orders along z */
};

static __device__ __forceinline__ long long at(const eshape &g, int ix, int iz)
{
    return ((long long)ix + g.hw) * g.sz + iz + g.hw;
}

/* the node index of layer column or row c, as elastic2d_layer_ix and
 * _iz have it */
static __device__ __forceinline__ int layer_ix(const eshape &g, int c)
{
    return c < g.npml ? c : g.nx - 1 - g.npml + (c - g.npml);
}

static __device__ __forceinline__ int layer_iz(const eshape &g, int c)
{
    return c < g.ptop ? c : g.nz - 1 - g.npml + (c - g.ptop);
}

/* the derivatives at one point, each summed as elastic2d_cpu.c sums
 * it: fwd to the half points after a field's own, bwd to those before */
static __device__ __forceinline__ float dx_fwd(const eshape &g, const float *f, long long a)
{
    float s = 0.0f;

    for (int m = 0; m < g.hw; m++) s += g.cx[m] * (f[a + (m + 1) * g.sz] - f[a - m * g.sz]);
    return s;
}

static __device__ __forceinline__ float dx_bwd(const eshape &g, const float *f, long long a)
{
    float s = 0.0f;

    for (int m = 0; m < g.hw; m++) s += g.cx[m] * (f[a + m * g.sz] - f[a - (m + 1) * g.sz]);
    return s;
}

static __device__ __forceinline__ float dz_fwd(const float *f, long long a, const float *w, int r)
{
    float s = 0.0f;

    for (int m = 0; m < r; m++) s += w[m] * (f[a + m + 1] - f[a - m]);
    return s;
}

static __device__ __forceinline__ float dz_bwd(const float *f, long long a, const float *w, int r)
{
    float s = 0.0f;

    for (int m = 0; m < r; m++) s += w[m] * (f[a + m] - f[a - m - 1]);
    return s;
}

/* d/dz vz at node row iz and d/dz vx at shear row iz + 1/2, the order
 * lowered under a free surface as col_dz_vz and col_dz_vx lower it */
static __device__ __forceinline__ float dz_vz(const eshape &g, const float *vz, long long a, int iz)
{
    if (g.top && iz < g.hw) return iz == 0 ? 0.0f : dz_bwd(vz, a, g.czr[iz - 1], iz);
    return dz_bwd(vz, a, g.cz, g.hw);
}

static __device__ __forceinline__ float dz_vx(const eshape &g, const float *vx, long long a, int iz)
{
    if (g.top && iz < g.hw - 1) return dz_fwd(vx, a, g.czr[iz], iz + 1);
    return dz_fwd(vx, a, g.cz, g.hw);
}

/* sigma <- sigma + dt C D v: the normal stresses of a node and the
 * shear stress of the point after it */
__global__ void el_step_s_kernel(const float *__restrict__ vx, const float *__restrict__ vz,
                                 float *__restrict__ sxx, float *__restrict__ szz,
                                 float *__restrict__ sxz, const float *__restrict__ pdt,
                                 const float *__restrict__ ldt, const float *__restrict__ mdt,
                                 const float *__restrict__ fsdt, eshape g)
{
    unsigned  idx = blockIdx.x * blockDim.x + threadIdx.x;
    int       ix, iz;
    long long a;
    float     da, db;

    if (idx >= (unsigned)g.nx * (unsigned)g.nz) return;
    ix = (int)(idx / (unsigned)g.nz);
    iz = (int)(idx % (unsigned)g.nz);
    a  = at(g, ix, iz);
    da = dx_bwd(g, vx, a);
    if (iz >= g.top) {
        db      = dz_vz(g, vz, a, iz);
        sxx[a] += pdt[a] * da + ldt[a] * db;
        szz[a] += ldt[a] * da + pdt[a] * db;
    } else {
        sxx[a] += fsdt[ix] * da;        /* the surface row */
    }
    if (ix < g.nx - 1 && iz < g.nz - 1) {
        da      = dz_vx(g, vx, a, iz);
        db      = dx_fwd(g, vz, a);
        sxz[a] += mdt[a] * (da + db);
    }
}

/* the layer across x on the stresses: psi [layer cols][nz] */
__global__ void el_layer_sx_kernel(const float *__restrict__ vx, const float *__restrict__ vz,
                                   float *__restrict__ sxx, float *__restrict__ szz,
                                   float *__restrict__ sxz, const float *__restrict__ pdt,
                                   const float *__restrict__ ldt, const float *__restrict__ mdt,
                                   const float *__restrict__ fsdt, float *__restrict__ psi_vx,
                                   float *__restrict__ psi_vz, const float *__restrict__ xbn,
                                   const float *__restrict__ xan, const float *__restrict__ xbh,
                                   const float *__restrict__ xah, eshape g)
{
    unsigned  idx = blockIdx.x * blockDim.x + threadIdx.x;
    int       c, ix, iz;
    long long a;
    float     v;

    if (idx >= (unsigned)g.nlx * (unsigned)g.nz) return;
    c  = (int)(idx / (unsigned)g.nz);
    iz = (int)(idx % (unsigned)g.nz);
    ix = layer_ix(g, c);
    a  = at(g, ix, iz);
    if (xan[ix] != 0.0f) {                          /* d/dx vx at the nodes */
        v = xbn[ix] * psi_vx[idx] + xan[ix] * dx_bwd(g, vx, a);
        psi_vx[idx] = v;
        if (iz >= g.top) {
            sxx[a] += pdt[a] * v;
            szz[a] += ldt[a] * v;
        } else {
            sxx[a] += fsdt[ix] * v;
        }
    }
    if (ix < g.nx - 1 && iz < g.nz - 1 && xah[ix] != 0.0f) {   /* d/dx vz at the shear points */
        v = xbh[ix] * psi_vz[idx] + xah[ix] * dx_fwd(g, vz, a);
        psi_vz[idx] = v;
        sxz[a]     += mdt[a] * v;
    }
}

/* the layer across z on the stresses: psi [nx][layer rows] */
__global__ void el_layer_sz_kernel(const float *__restrict__ vx, const float *__restrict__ vz,
                                   float *__restrict__ sxx, float *__restrict__ szz,
                                   float *__restrict__ sxz, const float *__restrict__ pdt,
                                   const float *__restrict__ ldt, const float *__restrict__ mdt,
                                   float *__restrict__ psi_vz, float *__restrict__ psi_vx,
                                   const float *__restrict__ zbn, const float *__restrict__ zan,
                                   const float *__restrict__ zbh, const float *__restrict__ zah,
                                   eshape g)
{
    unsigned  idx = blockIdx.x * blockDim.x + threadIdx.x;
    int       c, ix, iz;
    long long a;
    float     v;

    if (idx >= (unsigned)g.nx * (unsigned)g.nlz) return;
    ix = (int)(idx / (unsigned)g.nlz);
    c  = (int)(idx % (unsigned)g.nlz);
    iz = layer_iz(g, c);
    a  = at(g, ix, iz);
    if (zan[iz] != 0.0f) {                          /* d/dz vz at the nodes */
        v = zbn[iz] * psi_vz[idx] + zan[iz] * dz_bwd(vz, a, g.cz, g.hw);
        psi_vz[idx] = v;
        sxx[a]     += ldt[a] * v;
        szz[a]     += pdt[a] * v;
    }
    if (ix < g.nx - 1 && iz < g.nz - 1 && zah[iz] != 0.0f) {   /* d/dz vx at the shear points */
        v = zbh[iz] * psi_vx[idx] + zah[iz] * dz_fwd(vx, a, g.cz, g.hw);
        psi_vx[idx] = v;
        sxz[a]     += mdt[a] * v;
    }
}

/* an explosion: sxx and szz <- them - dt J Mdot, by node: node t takes
 * its entries ptr[t] .. ptr[t+1] - 1 in the order the cpu takes them,
 * the sources in turn. one thread per node, so two sources that share
 * a node do not race */
__global__ void el_inject_s_kernel(float *__restrict__ sxx, float *__restrict__ szz,
                                   const float *__restrict__ wav,
                                   const long long *__restrict__ node,
                                   const int *__restrict__ ptr, const int *__restrict__ esrc,
                                   const float *__restrict__ ew, int nnode, int nwtr,
                                   int nt, int n, float area_inv, float dtf)
{
    int       t = blockIdx.x * blockDim.x + threadIdx.x;
    long long a;
    float     x, z;

    if (t >= nnode) return;
    a = node[t];
    x = sxx[a];
    z = szz[a];
    for (int e = ptr[t]; e < ptr[t + 1]; e++) {
        const float *w   = wav + (nwtr == 1 ? 0 : (long long)esrc[e] * nt);
        const float  amp = w[n] * area_inv;
        const float  add = dtf * (ew[e] * amp);

        x -= add;
        z -= add;
    }
    sxx[a] = x;
    szz[a] = z;
}

/* the free surface: szz zero on row 0 and, above it, the odd images of
 * szz and of sxz. one thread per column */
__global__ void el_surface_kernel(float *__restrict__ szz, float *__restrict__ sxz, eshape g)
{
    int       ix = blockIdx.x * blockDim.x + threadIdx.x;
    long long a;

    if (ix >= g.nx) return;
    a = at(g, ix, 0);
    szz[a] = 0.0f;
    for (int m = 1; m <= g.hw; m++) {
        szz[a - m] = -szz[a + m];
        sxz[a - m] = -sxz[a + m - 1];
    }
}

/* v <- v + dt b D sigma */
__global__ void el_step_v_kernel(const float *__restrict__ sxx, const float *__restrict__ szz,
                                 const float *__restrict__ sxz, float *__restrict__ vx,
                                 float *__restrict__ vz, const float *__restrict__ bxdt,
                                 const float *__restrict__ bzdt, eshape g)
{
    unsigned  idx = blockIdx.x * blockDim.x + threadIdx.x;
    int       ix, iz;
    long long a;
    float     da, db;

    if (idx >= (unsigned)g.nx * (unsigned)g.nz) return;
    ix = (int)(idx / (unsigned)g.nz);
    iz = (int)(idx % (unsigned)g.nz);
    a  = at(g, ix, iz);
    if (ix < g.nx - 1) {
        da     = dx_fwd(g, sxx, a);
        db     = dz_bwd(sxz, a, g.cz, g.hw);
        vx[a] += bxdt[a] * (da + db);
    }
    if (iz < g.nz - 1) {
        da     = dx_bwd(g, sxz, a);
        db     = dz_fwd(szz, a, g.cz, g.hw);
        vz[a] += bzdt[a] * (da + db);
    }
}

/* the layer across x on the velocities */
__global__ void el_layer_vx_kernel(const float *__restrict__ sxx, const float *__restrict__ sxz,
                                   float *__restrict__ vx, float *__restrict__ vz,
                                   const float *__restrict__ bxdt, const float *__restrict__ bzdt,
                                   float *__restrict__ psi_sxx, float *__restrict__ psi_sxz,
                                   const float *__restrict__ xbn, const float *__restrict__ xan,
                                   const float *__restrict__ xbh, const float *__restrict__ xah,
                                   eshape g)
{
    unsigned  idx = blockIdx.x * blockDim.x + threadIdx.x;
    int       c, ix, iz;
    long long a;
    float     v;

    if (idx >= (unsigned)g.nlx * (unsigned)g.nz) return;
    c  = (int)(idx / (unsigned)g.nz);
    iz = (int)(idx % (unsigned)g.nz);
    ix = layer_ix(g, c);
    a  = at(g, ix, iz);
    if (ix < g.nx - 1 && xah[ix] != 0.0f) {         /* d/dx sxx at the vx points */
        v = xbh[ix] * psi_sxx[idx] + xah[ix] * dx_fwd(g, sxx, a);
        psi_sxx[idx] = v;
        vx[a]       += bxdt[a] * v;
    }
    if (iz < g.nz - 1 && xan[ix] != 0.0f) {         /* d/dx sxz at the vz points */
        v = xbn[ix] * psi_sxz[idx] + xan[ix] * dx_bwd(g, sxz, a);
        psi_sxz[idx] = v;
        vz[a]       += bzdt[a] * v;
    }
}

/* the layer across z on the velocities */
__global__ void el_layer_vz_kernel(const float *__restrict__ szz, const float *__restrict__ sxz,
                                   float *__restrict__ vx, float *__restrict__ vz,
                                   const float *__restrict__ bxdt, const float *__restrict__ bzdt,
                                   float *__restrict__ psi_sxz, float *__restrict__ psi_szz,
                                   const float *__restrict__ zbn, const float *__restrict__ zan,
                                   const float *__restrict__ zbh, const float *__restrict__ zah,
                                   eshape g)
{
    unsigned  idx = blockIdx.x * blockDim.x + threadIdx.x;
    int       c, ix, iz;
    long long a;
    float     v;

    if (idx >= (unsigned)g.nx * (unsigned)g.nlz) return;
    ix = (int)(idx / (unsigned)g.nlz);
    c  = (int)(idx % (unsigned)g.nlz);
    iz = layer_iz(g, c);
    a  = at(g, ix, iz);
    if (ix < g.nx - 1 && zan[iz] != 0.0f) {         /* d/dz sxz at the vx points */
        v = zbn[iz] * psi_sxz[idx] + zan[iz] * dz_bwd(sxz, a, g.cz, g.hw);
        psi_sxz[idx] = v;
        vx[a]       += bxdt[a] * v;
    }
    if (iz < g.nz - 1 && zah[iz] != 0.0f) {         /* d/dz szz at the vz points */
        v = zbh[iz] * psi_szz[idx] + zah[iz] * dz_fwd(szz, a, g.cz, g.hw);
        psi_szz[idx] = v;
        vz[a]       += bzdt[a] * v;
    }
}

/* a force: v <- v + dt b J Fbar, by node as the explosion's */
__global__ void el_inject_v_kernel(float *__restrict__ v, const float *__restrict__ bdt,
                                   const float *__restrict__ wav,
                                   const long long *__restrict__ node,
                                   const int *__restrict__ ptr, const int *__restrict__ esrc,
                                   const float *__restrict__ ew, int nnode, int nwtr,
                                   int nt, int n, float area_inv)
{
    int       t = blockIdx.x * blockDim.x + threadIdx.x;
    long long a;
    float     s;

    if (t >= nnode) return;
    a = node[t];
    s = v[a];
    for (int e = ptr[t]; e < ptr[t + 1]; e++) {
        const float *w   = wav + (nwtr == 1 ? 0 : (long long)esrc[e] * nt);
        const float  amp = 0.5f * (w[n] + w[n + 1]) * area_inv;

        s += bdt[a] * (ew[e] * amp);
    }
    v[a] = s;
}

/* sample io of every receiver of one component, as elastic2d_cpu.c
 * sums it in double: R f, or for p (f2 not NULL) -1/2 (R f + R f2).
 * pass 0 writes it (a velocity); for a stress or p pass 1 keeps the
 * level before t_n in prev and pass 2 writes the mean of that and the
 * level after it */
__global__ void el_sample_kernel(const float *__restrict__ f,
                                 const float *__restrict__ f2,
                                 const long long *__restrict__ idx,
                                 const float *__restrict__ w, float *__restrict__ out,
                                 double *__restrict__ prev, int nrec, int per, int nto,
                                 int io, int pass)
{
    int    i = blockIdx.x * blockDim.x + threadIdx.x;
    double sum = 0.0, v;

    if (i >= nrec) return;
    for (int k = 0; k < per; k++)
        sum += (double)w[(long long)i * per + k] * (double)f[idx[(long long)i * per + k]];
    v = sum;
    if (f2 != NULL) {
        double sum2 = 0.0;

        for (int k = 0; k < per; k++)
            sum2 += (double)w[(long long)i * per + k] * (double)f2[idx[(long long)i * per + k]];
        v = -0.5 * (sum + sum2);
    }
    if (pass == 1) prev[i] = v;
    else out[(long long)i * nto + io] = (float)(pass == 2 ? 0.5 * (prev[i] + v) : v);
}

/* one pass of a snapshot (spec sect. 7), as wave_snap_take does it on
 * the cpu: the model's points of f, or of p from f and f2, packed into
 * buf; pass 0 the value, pass 1 kept in prev, pass 2 the mean */
__global__ void el_snap_kernel(const float *__restrict__ f, const float *__restrict__ f2,
                               float *__restrict__ buf, double *__restrict__ prev,
                               int n1, int n2, int k1, int k2, int hw, long long sz,
                               int pass)
{
    int       t = blockIdx.x * blockDim.x + threadIdx.x;
    long long a;
    double    v;

    if (t >= n1 * n2) return;
    a = ((long long)k2 + t / n1 + hw) * sz + k1 + t % n1 + hw;
    v = 0.0 + (double)f[a];
    if (f2 != NULL) v = -0.5 * (v + (0.0 + (double)f2[a]));
    if (pass == 1) prev[t] = v;
    else buf[t] = (float)(pass == 2 ? 0.5 * (prev[t] + v) : v);
}

/* a card counts only when this build holds an image of every kernel
 * for it, as acoustic2d's probe has it */
extern "C" int elastic2d_cuda_probe(const char **reason)
{
    static char        why[400];
    const void        *fn[] = { (const void *)el_step_s_kernel,
                                (const void *)el_layer_sx_kernel,
                                (const void *)el_layer_sz_kernel,
                                (const void *)el_inject_s_kernel,
                                (const void *)el_surface_kernel,
                                (const void *)el_step_v_kernel,
                                (const void *)el_layer_vx_kernel,
                                (const void *)el_layer_vz_kernel,
                                (const void *)el_inject_v_kernel,
                                (const void *)el_sample_kernel,
                                (const void *)el_snap_kernel };
    cudaFuncAttributes at_;
    cudaDeviceProp     dp;
    cudaError_t        err;
    int                n = gb_cuda_probe(reason), k;

    if (n < 1) return 0;
    /* wait for the card asleep, not spinning: the run then holds a
     * fraction of a core for 3 percent more wall time (measured
     * 2026-12-20). the flag binds only before the context exists,
     * and this probe is the first to make one */
    (void)cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    err = cudaSetDevice(0);
    for (k = 0; err == cudaSuccess && k < (int)(sizeof fn / sizeof *fn); k++)
        err = cudaFuncGetAttributes(&at_, fn[k]);
    if (err == cudaSuccess) return n;
    (void)cudaGetLastError();
    if ((err == cudaErrorNoKernelImageForDevice ||
         err == cudaErrorInvalidDeviceFunction) &&
        cudaGetDeviceProperties(&dp, 0) == cudaSuccess)
        snprintf(why, sizeof why, "cuda device 0, a %s, is sm_%d%d and this "
                 "build holds no kernel image for it; rebuild with %d%d in "
                 "CUDA_ARCH", dp.name, dp.major, dp.minor, dp.major, dp.minor);
    else
        snprintf(why, sizeof why, "%s", cudaGetErrorString(err));
    *reason = why;
    return 0;
}

static unsigned blocks(long long n)
{
    return (unsigned)((n + THREADS - 1) / THREADS);
}

extern "C" int elastic2d_cuda_run(const elastic2d_plan *p, float *out,
                                  char *msg, size_t msgn)
{
    const size_t    nfld = elastic2d_field_size(p);
    const int       nlx  = elastic2d_layer_nx(p), nlz = elastic2d_layer_nz(p);
    const size_t    nxl  = (size_t)nlx * (size_t)p->nz + 1;
    const size_t    nzl  = (size_t)nlz * (size_t)p->nx + 1;
    const long long ngrd = (long long)p->nx * p->nz;
    const size_t    nwav = (size_t)p->nwtr * (size_t)p->nt;
    const size_t    one  = (size_t)p->nrec * (size_t)p->nto;
    const size_t    nout = (size_t)p->ncomp * one;
    const int       per  = 4 * p->hw * p->hw;
    const size_t    nrec = (size_t)p->nrec * (size_t)per;
    const int       expl = p->source == ELASTIC2D_EXPLOSION;
    float          *d_vx = NULL, *d_vz = NULL, *d_sxx = NULL, *d_szz = NULL, *d_sxz = NULL;
    float          *d_bx = NULL, *d_bz = NULL, *d_pdt = NULL, *d_ldt = NULL, *d_mdt = NULL;
    float          *d_fs = NULL;
    float          *d_xsxx = NULL, *d_xsxz = NULL, *d_xvx = NULL, *d_xvz = NULL;
    float          *d_zsxz = NULL, *d_zszz = NULL, *d_zvz = NULL, *d_zvx = NULL;
    float          *d_xbn = NULL, *d_xan = NULL, *d_xbh = NULL, *d_xah = NULL;
    float          *d_zbn = NULL, *d_zan = NULL, *d_zbh = NULL, *d_zah = NULL;
    float          *d_wav = NULL, *d_out = NULL, *d_ew = NULL;
    float          *d_tw[ELASTIC2D_NCOMP_MAX] = { NULL, NULL, NULL, NULL, NULL, NULL };
    long long      *d_tidx[ELASTIC2D_NCOMP_MAX] = { NULL, NULL, NULL, NULL, NULL, NULL };
    const float    *d_f1[ELASTIC2D_NCOMP_MAX], *d_f2[ELASTIC2D_NCOMP_MAX];
    double         *d_prev = NULL, *d_sprev = NULL;
    float          *d_sbuf = NULL;
    const float    *d_sf1 = NULL, *d_sf2 = NULL;
    wave_snap      *sn = p->snap;
    const size_t    nsnap = sn != NULL ? (size_t)sn->n1 * (size_t)sn->n2 : 0;
    long long      *d_node = NULL;
    int            *d_ptr = NULL, *d_esrc = NULL;
    int64_t        *node = NULL;
    int            *ptr = NULL, *esrc = NULL;
    float          *ew = NULL;
    size_t          free_b = 0, total_b = 0, need;
    eshape          g;
    int             nnode, ne = p->src.npt * p->src.per, n, m, r, c, rc = 0;

    memset(&g, 0, sizeof g);
    g.nx = p->nx; g.nz = p->nz; g.hw = p->hw; g.npml = p->npml; g.ptop = p->ptop;
    g.top = p->free ? 1 : 0; g.nlx = nlx; g.nlz = nlz;
    g.sz = (long long)p->nz + 2 * p->hw;
    for (m = 0; m < p->hw; m++) {
        g.cx[m] = p->cx[m];
        g.cz[m] = p->cz[m];
        for (r = 0; r < p->hw; r++) g.czr[r][m] = p->czr[r][m];
    }

    /* a kernel numbers its threads in 32 bits: a 64-bit divide per
     * thread is a call to a routine on the card */
    if (ngrd > 2147483647LL) {
        snprintf(msg, msgn, "the padded grid holds %lld points, more than the "
                 "cuda backend numbers; run device=cpu", ngrd);
        rc = -1;
        goto done;
    }
    /* the injection by node (src/wave) */
    nnode = wave_stencil_by_node(&p->src, &node, &ptr, &esrc, &ew);
    if (nnode < 0) { snprintf(msg, msgn, "out of memory"); rc = -1; goto done; }

    CK(cudaSetDevice(0));
    /* the card's memory against the run's, before anything is asked
     * of it: ten fields, the layer, the tables, the wavelet, the gather */
    need = nfld * 4 * 10 + (nxl + nzl) * 4 * 4 + ((size_t)p->nx + (size_t)p->nz) * 4 * 4 +
           (size_t)p->nx * 4 + nwav * 4 + nout * 4 + nrec * 12 * (size_t)p->ncomp +
           (size_t)p->ncomp * (size_t)p->nrec * 8 + (size_t)ne * 20 + 64 +
           nsnap * (sn != NULL && sn->mean ? 12 : 4);
    CK(cudaMemGetInfo(&free_b, &total_b));
    if (need > free_b) {
        snprintf(msg, msgn, "the run needs %.3g GB on the card and %.3g GB "
                 "are free; run device=cpu, or on a smaller model",
                 (double)need / 1073741824.0, (double)free_b / 1073741824.0);
        rc = -1;
        goto done;
    }

#define ALLOC(ptr_, count_, type_) \
    CK(cudaMalloc((void **)&(ptr_), (count_) * sizeof(type_)))
#define PUSH(dst_, src_, count_, type_) do {                                  \
        ALLOC(dst_, count_, type_);                                           \
        CK(cudaMemcpy(dst_, src_, (count_) * sizeof(type_),                   \
                      cudaMemcpyHostToDevice));                               \
    } while (0)
#define ZERO(dst_, count_) do {                                               \
        ALLOC(dst_, count_, float);                                           \
        CK(cudaMemset(dst_, 0, (count_) * sizeof(float)));                    \
    } while (0)

    ZERO(d_vx,  nfld);  ZERO(d_vz,  nfld);
    ZERO(d_sxx, nfld);  ZERO(d_szz, nfld);  ZERO(d_sxz, nfld);
    ZERO(d_xsxx, nxl);  ZERO(d_xsxz, nxl);  ZERO(d_xvx, nxl);  ZERO(d_xvz, nxl);
    ZERO(d_zsxz, nzl);  ZERO(d_zszz, nzl);  ZERO(d_zvz, nzl);  ZERO(d_zvx, nzl);
    ZERO(d_out, nout);
    PUSH(d_bx,  p->bxdt, nfld, float);
    PUSH(d_bz,  p->bzdt, nfld, float);
    PUSH(d_pdt, p->pdt,  nfld, float);
    PUSH(d_ldt, p->ldt,  nfld, float);
    PUSH(d_mdt, p->mdt,  nfld, float);
    PUSH(d_fs,  p->fsdt, (size_t)p->nx, float);
    PUSH(d_xbn, p->xbn, (size_t)p->nx, float);  PUSH(d_xan, p->xan, (size_t)p->nx, float);
    PUSH(d_xbh, p->xbh, (size_t)p->nx, float);  PUSH(d_xah, p->xah, (size_t)p->nx, float);
    PUSH(d_zbn, p->zbn, (size_t)p->nz, float);  PUSH(d_zan, p->zan, (size_t)p->nz, float);
    PUSH(d_zbh, p->zbh, (size_t)p->nz, float);  PUSH(d_zah, p->zah, (size_t)p->nz, float);
    PUSH(d_wav, p->wav,     nwav, float);
    /* each component's table and the fields it reads (spec sect. 5);
     * out is [ncomp][nrec][nto], in comp='s order, as the cpu writes it */
    for (c = 0; c < p->ncomp; c++) {
        const int           k  = p->comp[c];
        const wave_stencil *st = k == ELASTIC2D_VX ? &p->rvx : k == ELASTIC2D_VZ ? &p->rvz :
                                 k == ELASTIC2D_SXZ ? &p->rsh : &p->rnd;

        PUSH(d_tidx[c], st->idx, nrec, int64_t);
        PUSH(d_tw[c],   st->w,   nrec, float);
        d_f1[c] = k == ELASTIC2D_VX ? d_vx : k == ELASTIC2D_VZ ? d_vz :
                  k == ELASTIC2D_SZZ ? d_szz : k == ELASTIC2D_SXZ ? d_sxz : d_sxx;
        d_f2[c] = k == ELASTIC2D_P ? d_szz : NULL;
    }
    if (p->anys) ALLOC(d_prev, (size_t)p->ncomp * (size_t)p->nrec, double);
    if (sn != NULL) {
        const int k = sn->comp;

        ALLOC(d_sbuf, nsnap, float);
        if (sn->mean) ALLOC(d_sprev, nsnap, double);
        d_sf1 = k == ELASTIC2D_VX ? d_vx : k == ELASTIC2D_VZ ? d_vz :
                k == ELASTIC2D_SZZ ? d_szz : k == ELASTIC2D_SXZ ? d_sxz : d_sxx;
        d_sf2 = sn->two ? d_szz : NULL;
    }
    PUSH(d_node, node, (size_t)nnode,     int64_t);
    PUSH(d_ptr,  ptr,  (size_t)nnode + 1, int);
    PUSH(d_esrc, esrc, (size_t)ne,        int);
    PUSH(d_ew,   ew,   (size_t)ne,        float);

    wavefd_progress("elastic2d", p->progress, 0, p->nt - 1);
    for (n = 0; n < p->nt; n++) {
        const int keep = n % p->jt == 0, io = n / p->jt;
        const int snap = sn != NULL && n % sn->jsnap == 0;

        /* a snapshot of a velocity at t_n, or of a stress's level before t_n */
        if (snap) {
            el_snap_kernel<<<blocks((long long)nsnap), THREADS>>>(
                d_sf1, d_sf2, d_sbuf, d_sprev, sn->n1, sn->n2, sn->k1, sn->k2, p->hw,
                g.sz, sn->mean ? 1 : 0);
            if (!sn->mean) {
                CK(cudaMemcpy(sn->buf, d_sbuf, nsnap * sizeof(float), cudaMemcpyDeviceToHost));
                if (sn->put(sn->ctx, sn->buf, nsnap) != 0) {
                    snprintf(msg, msgn, "writing the snapshots failed");
                    rc = -1;
                    goto done;
                }
            }
        }
        /* the velocities at t_n; a stress's level before t_n */
        for (c = 0; keep && c < p->ncomp; c++) {
            const int vel = p->comp[c] == ELASTIC2D_VX || p->comp[c] == ELASTIC2D_VZ;

            el_sample_kernel<<<blocks(p->nrec), THREADS>>>(
                d_f1[c], d_f2[c], d_tidx[c], d_tw[c], d_out + (size_t)c * one,
                vel ? NULL : d_prev + (size_t)c * (size_t)p->nrec, p->nrec, per,
                p->nto, io, vel ? 0 : 1);
        }
        if (n == p->nt - 1 && !p->anys && !(sn != NULL && sn->mean)) break;
        el_step_s_kernel<<<blocks(ngrd), THREADS>>>(
            d_vx, d_vz, d_sxx, d_szz, d_sxz, d_pdt, d_ldt, d_mdt, d_fs, g);
        if (nlx > 0) {
            el_layer_sx_kernel<<<blocks((long long)nlx * p->nz), THREADS>>>(
                d_vx, d_vz, d_sxx, d_szz, d_sxz, d_pdt, d_ldt, d_mdt, d_fs, d_xvx,
                d_xvz, d_xbn, d_xan, d_xbh, d_xah, g);
            el_layer_sz_kernel<<<blocks((long long)p->nx * nlz), THREADS>>>(
                d_vx, d_vz, d_sxx, d_szz, d_sxz, d_pdt, d_ldt, d_mdt, d_zvz, d_zvx,
                d_zbn, d_zan, d_zbh, d_zah, g);
        }
        if (expl)
            el_inject_s_kernel<<<blocks(nnode), THREADS>>>(
                d_sxx, d_szz, d_wav, d_node, d_ptr, d_esrc, d_ew, nnode, p->nwtr,
                p->nt, n, p->area_inv, (float)p->dt);
        if (p->free)
            el_surface_kernel<<<blocks(p->nx), THREADS>>>(d_szz, d_sxz, g);
        /* a stress's level after t_n, and the mean of the two */
        for (c = 0; keep && p->anys && c < p->ncomp; c++) {
            if (p->comp[c] == ELASTIC2D_VX || p->comp[c] == ELASTIC2D_VZ) continue;
            el_sample_kernel<<<blocks(p->nrec), THREADS>>>(
                d_f1[c], d_f2[c], d_tidx[c], d_tw[c], d_out + (size_t)c * one,
                d_prev + (size_t)c * (size_t)p->nrec, p->nrec, per, p->nto, io, 2);
        }
        if (snap && sn->mean) {
            el_snap_kernel<<<blocks((long long)nsnap), THREADS>>>(
                d_sf1, d_sf2, d_sbuf, d_sprev, sn->n1, sn->n2, sn->k1, sn->k2, p->hw,
                g.sz, 2);
            CK(cudaMemcpy(sn->buf, d_sbuf, nsnap * sizeof(float), cudaMemcpyDeviceToHost));
            if (sn->put(sn->ctx, sn->buf, nsnap) != 0) {
                snprintf(msg, msgn, "writing the snapshots failed");
                rc = -1;
                goto done;
            }
        }
        if (n == p->nt - 1) break;
        el_step_v_kernel<<<blocks(ngrd), THREADS>>>(
            d_sxx, d_szz, d_sxz, d_vx, d_vz, d_bx, d_bz, g);
        if (nlx > 0) {
            el_layer_vx_kernel<<<blocks((long long)nlx * p->nz), THREADS>>>(
                d_sxx, d_sxz, d_vx, d_vz, d_bx, d_bz, d_xsxx, d_xsxz, d_xbn, d_xan,
                d_xbh, d_xah, g);
            el_layer_vz_kernel<<<blocks((long long)p->nx * nlz), THREADS>>>(
                d_szz, d_sxz, d_vx, d_vz, d_bx, d_bz, d_zsxz, d_zszz, d_zbn, d_zan,
                d_zbh, d_zah, g);
        }
        if (!expl)
            el_inject_v_kernel<<<blocks(nnode), THREADS>>>(
                p->source == ELASTIC2D_FX ? d_vx : d_vz,
                p->source == ELASTIC2D_FX ? d_bx : d_bz, d_wav, d_node, d_ptr,
                d_esrc, d_ew, nnode, p->nwtr, p->nt, n, p->area_inv);
        /* the launches return before the card is done: wait for it
         * now and then, so the progress line tells the truth and an
         * error is met near where it happened */
        if ((n + 1) % 64 == 0 || n + 2 == p->nt) {
            CK(cudaDeviceSynchronize());
            wavefd_progress("elastic2d", p->progress, n + 1, p->nt - 1);
        }
    }
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    CK(cudaMemcpy(out, d_out, nout * sizeof(float), cudaMemcpyDeviceToHost));

done:
    cudaFree(d_vx);   cudaFree(d_vz);   cudaFree(d_sxx);  cudaFree(d_szz);  cudaFree(d_sxz);
    cudaFree(d_bx);   cudaFree(d_bz);   cudaFree(d_pdt);  cudaFree(d_ldt);  cudaFree(d_mdt);
    cudaFree(d_fs);
    cudaFree(d_xsxx); cudaFree(d_xsxz); cudaFree(d_xvx);  cudaFree(d_xvz);
    cudaFree(d_zsxz); cudaFree(d_zszz); cudaFree(d_zvz);  cudaFree(d_zvx);
    cudaFree(d_xbn);  cudaFree(d_xan);  cudaFree(d_xbh);  cudaFree(d_xah);
    cudaFree(d_zbn);  cudaFree(d_zan);  cudaFree(d_zbh);  cudaFree(d_zah);
    cudaFree(d_wav);  cudaFree(d_out);  cudaFree(d_prev);
    cudaFree(d_sbuf); cudaFree(d_sprev);
    for (c = 0; c < ELASTIC2D_NCOMP_MAX; c++) { cudaFree(d_tidx[c]); cudaFree(d_tw[c]); }
    cudaFree(d_node); cudaFree(d_ptr);  cudaFree(d_esrc); cudaFree(d_ew);
    free(node);
    free(ptr);
    free(esrc);
    free(ew);
    return rc;
}
