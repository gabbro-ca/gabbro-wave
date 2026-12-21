/* the acoustic2d tool's cuda backend: the time loop on the card.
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
 *
 * the device story (core docs/design/gpu-device-story.md): the cpu
 * backend is the reference and this one must agree with it to 1e-4
 * (gate W9). the plan is the shared one, built on the host by
 * acoustic2d_plan.c; this file moves it to the card and runs the
 * time loop there, one kernel per operator of acoustic2d_cpu.c and
 * each written with that operator's arithmetic in that operator's
 * order: the two half steps, the layer's correction to each along x
 * and along z, the free surface's images, the injection and the
 * sampling. every kernel writes
 * each element from one thread, so a run is repeatable to the bit;
 * the injection, where the stencils of two sources can share a node,
 * is laid out by node for that. everything is single precision but
 * the sampling's sum, as on the cpu.
 */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "acoustic2d.h"

#define THREADS 256

#define CK(call) do {                                                  \
        cudaError_t err_ = (call);                                     \
        if (err_ != cudaSuccess) {                                     \
            snprintf(msg, msgn, "cuda: %s", cudaGetErrorString(err_)); \
            rc = -1; goto done;                                        \
        }                                                              \
    } while (0)

extern "C" int gb_cuda_probe(const char **reason);

/* what every kernel needs of the plan, passed by value */
struct shape {
    int       nx, nz;       /* padded grid nodes */
    int       hw;           /* the stencil's half width and the halo */
    int       npml;
    int       ptop;         /* layer cells above the model: 0 under a free surface */
    int       nlx, nlz;     /* layer columns, 2 npml + 1, and rows, ptop + npml + 1; or 0 */
    long long sz;           /* the stride between columns: nz + 2 hw */
    const float *cx;        /* the weights over dx, on the card */
    const float *cz;        /* the weights over dz, on the card */
};

__device__ __forceinline__ long long at(const shape &g, int ix, int iz)
{
    return ((long long)ix + g.hw) * g.sz + iz + g.hw;
}

/* the node index of layer column or row c, as acoustic2d_layer_ix
 * and acoustic2d_layer_iz have it */
__device__ __forceinline__ int layer_ix(const shape &g, int c)
{
    return c < g.npml ? c : g.nx - 1 - g.npml + (c - g.npml);
}

__device__ __forceinline__ int layer_iz(const shape &g, int c)
{
    return c < g.ptop ? c : g.nz - 1 - g.npml + (c - g.ptop);
}

/* the four derivatives at one point, as acoustic2d_cpu.c sums them */
__device__ __forceinline__ float dx_fwd(const shape &g, const float *f, long long a)
{
    float s = 0.0f;

    for (int m = 0; m < g.hw; m++) s += g.cx[m] * (f[a + (m + 1) * g.sz] - f[a - m * g.sz]);
    return s;
}

__device__ __forceinline__ float dx_bwd(const shape &g, const float *f, long long a)
{
    float s = 0.0f;

    for (int m = 0; m < g.hw; m++) s += g.cx[m] * (f[a + m * g.sz] - f[a - (m + 1) * g.sz]);
    return s;
}

__device__ __forceinline__ float dz_fwd(const shape &g, const float *f, long long a)
{
    float s = 0.0f;

    for (int m = 0; m < g.hw; m++) s += g.cz[m] * (f[a + m + 1] - f[a - m]);
    return s;
}

/* v <- v - dt b D+ p */
__global__ void step_v_kernel(const float *__restrict__ p, float *__restrict__ vx,
                              float *__restrict__ vz, const float *__restrict__ bxdt,
                              const float *__restrict__ bzdt, shape g)
{
    unsigned  idx = blockIdx.x * blockDim.x + threadIdx.x;
    int       ix, iz;
    long long a;

    if (idx >= (unsigned)g.nx * (unsigned)g.nz) return;
    ix = (int)(idx / (unsigned)g.nz);
    iz = (int)(idx % (unsigned)g.nz);
    a  = at(g, ix, iz);
    if (ix < g.nx - 1) vx[a] -= bxdt[a] * dx_fwd(g, p, a);
    if (iz < g.nz - 1) vz[a] -= bzdt[a] * dz_fwd(g, p, a);
}

/* p <- p - dt kappa D- v: the x sum, then the z terms onto it */
__global__ void step_p_kernel(float *__restrict__ p, const float *__restrict__ vx,
                              const float *__restrict__ vz, const float *__restrict__ kdt,
                              shape g)
{
    unsigned  idx = blockIdx.x * blockDim.x + threadIdx.x;
    int       ix, iz;
    long long a;
    float     s;

    if (idx >= (unsigned)g.nx * (unsigned)g.nz) return;
    ix = (int)(idx / (unsigned)g.nz);
    iz = (int)(idx % (unsigned)g.nz);
    a  = at(g, ix, iz);
    s  = dx_bwd(g, vx, a);
    for (int m = 0; m < g.hw; m++) s += g.cz[m] * (vz[a + m] - vz[a - m - 1]);
    p[a] -= kdt[a] * s;
}

/* the layer across x on the velocity: psi [layer cols][nz] */
__global__ void layer_vx_kernel(const float *__restrict__ p, float *__restrict__ vx,
                                const float *__restrict__ bxdt, float *__restrict__ psi,
                                const float *__restrict__ xbh, const float *__restrict__ xah,
                                shape g)
{
    unsigned  idx = blockIdx.x * blockDim.x + threadIdx.x;
    int       c, ix, iz;
    long long a;
    float     v;

    if (idx >= (unsigned)g.nlx * (unsigned)g.nz) return;
    c  = (int)(idx / (unsigned)g.nz);
    iz = (int)(idx % (unsigned)g.nz);
    ix = layer_ix(g, c);
    if (ix >= g.nx - 1 || xah[ix] == 0.0f) return;
    a  = at(g, ix, iz);
    v  = xbh[ix] * psi[idx] + xah[ix] * dx_fwd(g, p, a);
    psi[idx] = v;
    vx[a]   -= bxdt[a] * v;
}

/* the layer across z on the velocity: psi [nx][layer rows] */
__global__ void layer_vz_kernel(const float *__restrict__ p, float *__restrict__ vz,
                                const float *__restrict__ bzdt, float *__restrict__ psi,
                                const float *__restrict__ zbh, const float *__restrict__ zah,
                                shape g)
{
    unsigned  idx = blockIdx.x * blockDim.x + threadIdx.x;
    int       c, ix, iz;
    long long a;
    float     v;

    if (idx >= (unsigned)g.nx * (unsigned)g.nlz) return;
    ix = (int)(idx / (unsigned)g.nlz);
    c  = (int)(idx % (unsigned)g.nlz);
    iz = layer_iz(g, c);
    if (iz >= g.nz - 1 || zah[iz] == 0.0f) return;
    a  = at(g, ix, iz);
    v  = zbh[iz] * psi[idx] + zah[iz] * dz_fwd(g, p, a);
    psi[idx] = v;
    vz[a]   -= bzdt[a] * v;
}

/* the layer across x on the pressure */
__global__ void layer_px_kernel(float *__restrict__ p, const float *__restrict__ vx,
                                const float *__restrict__ kdt, float *__restrict__ psi,
                                const float *__restrict__ xbn, const float *__restrict__ xan,
                                shape g)
{
    unsigned  idx = blockIdx.x * blockDim.x + threadIdx.x;
    int       c, ix, iz;
    long long a;
    float     v;

    if (idx >= (unsigned)g.nlx * (unsigned)g.nz) return;
    c  = (int)(idx / (unsigned)g.nz);
    iz = (int)(idx % (unsigned)g.nz);
    ix = layer_ix(g, c);
    if (xan[ix] == 0.0f) return;
    a  = at(g, ix, iz);
    v  = xbn[ix] * psi[idx] + xan[ix] * dx_bwd(g, vx, a);
    psi[idx] = v;
    p[a]    -= kdt[a] * v;
}

/* the layer across z on the pressure */
__global__ void layer_pz_kernel(float *__restrict__ p, const float *__restrict__ vz,
                                const float *__restrict__ kdt, float *__restrict__ psi,
                                const float *__restrict__ zbn, const float *__restrict__ zan,
                                shape g)
{
    unsigned  idx = blockIdx.x * blockDim.x + threadIdx.x;
    int       c, ix, iz;
    long long a;
    float     s = 0.0f, v;

    if (idx >= (unsigned)g.nx * (unsigned)g.nlz) return;
    ix = (int)(idx / (unsigned)g.nlz);
    c  = (int)(idx % (unsigned)g.nlz);
    iz = layer_iz(g, c);
    if (zan[iz] == 0.0f) return;
    a  = at(g, ix, iz);
    for (int m = 0; m < g.hw; m++) s += g.cz[m] * (vz[a + m] - vz[a - m - 1]);
    v  = zbn[iz] * psi[idx] + zan[iz] * s;
    psi[idx] = v;
    p[a]    -= kdt[a] * v;
}

/* the free surface's images (spec sect. 5), one thread per column as
 * acoustic2d_cpu.c writes them: the pressure zero on row 0 and odd
 * above it, before the velocity half step */
__global__ void images_p_kernel(float *__restrict__ p, shape g)
{
    int       ix = blockIdx.x * blockDim.x + threadIdx.x;
    long long a;

    if (ix >= g.nx) return;
    a    = at(g, ix, 0);
    p[a] = 0.0f;
    for (int k = 1; k <= g.hw; k++) p[a - k] = -p[a + k];
}

/* vz even above row 0, before the pressure half step */
__global__ void images_v_kernel(float *__restrict__ vz, shape g)
{
    int       ix = blockIdx.x * blockDim.x + threadIdx.x;
    long long a;

    if (ix >= g.nx) return;
    a = at(g, ix, 0);
    for (int k = 1; k <= g.hw; k++) vz[a - k] = vz[a + k - 1];
}

/* f <- f + coef J w, by node: node t takes its entries ptr[t] ..
 * ptr[t+1] - 1 in the order the cpu adds them, the sources in turn.
 * one thread per node, so two sources that share a node do not race.
 * a volume source (mean = 1) adds dt kappa J qbar to p, qbar the mean
 * of samples n and n + 1; a force (mean = 0) adds dt b J F^n to its
 * velocity component */
__global__ void inject_kernel(float *__restrict__ f, const float *__restrict__ coef,
                              const float *__restrict__ wav,
                              const long long *__restrict__ node,
                              const int *__restrict__ ptr, const int *__restrict__ esrc,
                              const float *__restrict__ ew, int nnode, int nwtr,
                              int nt, int n, float area_inv, int mean)
{
    int       t = blockIdx.x * blockDim.x + threadIdx.x;
    long long a;
    float     v;

    if (t >= nnode) return;
    a = node[t];
    v = f[a];
    for (int e = ptr[t]; e < ptr[t + 1]; e++) {
        const float *w   = wav + (nwtr == 1 ? 0 : (long long)esrc[e] * nt);
        const float  amp = mean ? 0.5f * (w[n] + w[n + 1]) * area_inv : w[n] * area_inv;

        v += coef[a] * (ew[e] * amp);
    }
    f[a] = v;
}

/* sample io of every receiver: R f. pass 0 writes it (p); for a
 * velocity component pass 1 keeps the sum of the level before t_n in
 * prev, and pass 2 writes the mean of that and the level after it,
 * in double, as acoustic2d_cpu.c does */
__global__ void sample_kernel(const float *__restrict__ f,
                              const long long *__restrict__ idx,
                              const float *__restrict__ w, float *__restrict__ out,
                              double *__restrict__ prev, int nrec, int per, int nto,
                              int io, int pass)
{
    int    i = blockIdx.x * blockDim.x + threadIdx.x;
    double sum = 0.0;

    if (i >= nrec) return;
    for (int k = 0; k < per; k++)
        sum += (double)w[(long long)i * per + k] * (double)f[idx[(long long)i * per + k]];
    if (pass == 1) prev[i] = sum;
    else out[(long long)i * nto + io] = (float)(pass == 2 ? 0.5 * (prev[i] + sum) : sum);
}

/* one pass of a snapshot (spec sect. 7), as wave_snap_take does it on
 * the cpu: the model's points of the field packed into buf, pass 0
 * the value, pass 1 kept in prev, pass 2 the mean of prev and it */
__global__ void snap_kernel(const float *__restrict__ f, float *__restrict__ buf,
                            double *__restrict__ prev, int n1, int n2, int k1, int k2,
                            shape g, int pass)
{
    int       t = blockIdx.x * blockDim.x + threadIdx.x;
    int       i1, i2;
    double    v;

    if (t >= n1 * n2) return;
    i2 = t / n1;
    i1 = t % n1;
    v  = 0.0 + (double)f[at(g, k2 + i2, k1 + i1)];
    if (pass == 1) prev[t] = v;
    else buf[t] = (float)(pass == 2 ? 0.5 * (prev[t] + v) : v);
}

/* a card counts only when this build holds an image of every kernel
 * for it (the passive sibling's arraybeam is the pattern): a card of
 * an architecture left out of CUDA_ARCH is named as such, not run */
extern "C" int acoustic2d_cuda_probe(const char **reason)
{
    static char        why[400];
    const void        *fn[] = { (const void *)step_v_kernel,
                                (const void *)step_p_kernel,
                                (const void *)layer_vx_kernel,
                                (const void *)layer_vz_kernel,
                                (const void *)layer_px_kernel,
                                (const void *)layer_pz_kernel,
                                (const void *)images_p_kernel,
                                (const void *)images_v_kernel,
                                (const void *)inject_kernel,
                                (const void *)sample_kernel,
                                (const void *)snap_kernel };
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

extern "C" int acoustic2d_cuda_run(const acoustic2d_plan *p, float *out,
                                   char *msg, size_t msgn)
{
    const size_t    nfld = acoustic2d_field_size(p);
    const int       nlx  = acoustic2d_layer_nx(p);
    const int       nlz  = acoustic2d_layer_nz(p);
    const size_t    nxl  = (size_t)nlx * (size_t)p->nz + 1;
    const size_t    nzl  = (size_t)nlz * (size_t)p->nx + 1;
    const long long ngrd = (long long)p->nx * p->nz;
    const size_t    nwav = (size_t)p->nwtr * (size_t)p->nt;
    const size_t    ncmp = (size_t)p->nrec * (size_t)p->nto;    /* one component */
    const size_t    nout = (size_t)p->ncomp * ncmp;
    const int       per  = 4 * p->hw * p->hw;
    const size_t    ntab = (size_t)p->nrec * (size_t)per;
    const int       force = p->source != ACOUSTIC2D_VOLUME;
    float          *d_p = NULL, *d_vx = NULL, *d_vz = NULL;
    float          *d_kdt = NULL, *d_bx = NULL, *d_bz = NULL;
    float          *d_ppx = NULL, *d_pvx = NULL, *d_ppz = NULL, *d_pvz = NULL;
    float          *d_xbn = NULL, *d_xan = NULL, *d_xbh = NULL, *d_xah = NULL;
    float          *d_zbn = NULL, *d_zan = NULL, *d_zbh = NULL, *d_zah = NULL;
    float          *d_wav = NULL, *d_out = NULL, *d_ew = NULL;
    float          *d_cx = NULL, *d_cz = NULL;
    float          *d_tw[ACOUSTIC2D_NCOMP_MAX] = { NULL, NULL, NULL };
    long long      *d_tidx[ACOUSTIC2D_NCOMP_MAX] = { NULL, NULL, NULL };
    const float    *d_fld[ACOUSTIC2D_NCOMP_MAX] = { NULL, NULL, NULL };
    double         *d_prev = NULL, *d_sprev = NULL;
    float          *d_sbuf = NULL;
    const float    *d_sfld = NULL;
    wave_snap      *sn = p->snap;
    size_t          nsnap = sn != NULL ? (size_t)sn->n1 * (size_t)sn->n2 : 0;
    long long      *d_node = NULL;
    int            *d_ptr = NULL, *d_esrc = NULL;
    int64_t        *node = NULL;
    int            *ptr = NULL, *esrc = NULL;
    float          *ew = NULL;
    size_t          free_b = 0, total_b = 0, need;
    shape           g;
    int             nnode, ne = p->src.npt * p->src.per, n, c, rc = 0;

    memset(&g, 0, sizeof g);
    g.nx = p->nx; g.nz = p->nz; g.hw = p->hw; g.npml = p->npml; g.ptop = p->ptop;
    g.nlx = nlx; g.nlz = nlz;
    g.sz = (long long)p->nz + 2 * p->hw;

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
     * of it: six fields, the layer, the tables, the wavelet, the gather */
    need = nfld * 4 * 6 + (nxl + nzl) * 4 * 2 + ((size_t)p->nx + (size_t)p->nz) * 4 * 4 +
           nwav * 4 + nout * 4 + ntab * 12 * (size_t)p->ncomp + (size_t)ne * 20 + 64 +
           (size_t)p->ncomp * (size_t)p->nrec * 8 + (size_t)WAVEFD_HW_MAX * 4 * 2 +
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

    ZERO(d_p,   nfld);  ZERO(d_vx,  nfld);  ZERO(d_vz, nfld);
    ZERO(d_ppx, nxl);   ZERO(d_pvx, nxl);   ZERO(d_ppz, nzl);  ZERO(d_pvz, nzl);
    ZERO(d_out, nout);
    PUSH(d_kdt, p->kdt,  nfld, float);
    PUSH(d_bx,  p->bxdt, nfld, float);
    PUSH(d_bz,  p->bzdt, nfld, float);
    PUSH(d_xbn, p->xbn, (size_t)p->nx, float);  PUSH(d_xan, p->xan, (size_t)p->nx, float);
    PUSH(d_xbh, p->xbh, (size_t)p->nx, float);  PUSH(d_xah, p->xah, (size_t)p->nx, float);
    PUSH(d_zbn, p->zbn, (size_t)p->nz, float);  PUSH(d_zan, p->zan, (size_t)p->nz, float);
    PUSH(d_zbh, p->zbh, (size_t)p->nz, float);  PUSH(d_zah, p->zah, (size_t)p->nz, float);
    PUSH(d_wav,  p->wav,     nwav, float);
    /* each component's table and the field it reads (spec sect. 4) */
    for (c = 0; c < p->ncomp; c++) {
        const wave_stencil *st = p->comp[c] == ACOUSTIC2D_VX ? &p->rvx :
                                 p->comp[c] == ACOUSTIC2D_VZ ? &p->rvz : &p->rec;

        PUSH(d_tidx[c], st->idx, ntab, int64_t);
        PUSH(d_tw[c],   st->w,   ntab, float);
        d_fld[c] = p->comp[c] == ACOUSTIC2D_VX ? d_vx :
                   p->comp[c] == ACOUSTIC2D_VZ ? d_vz : d_p;
    }
    if (p->anyv) ALLOC(d_prev, (size_t)p->ncomp * (size_t)p->nrec, double);
    if (sn != NULL) {
        ALLOC(d_sbuf, nsnap, float);
        if (sn->mean) ALLOC(d_sprev, nsnap, double);
        d_sfld = sn->comp == ACOUSTIC2D_VX ? d_vx : sn->comp == ACOUSTIC2D_VZ ? d_vz : d_p;
    }
    PUSH(d_node, node, (size_t)nnode,     int64_t);
    PUSH(d_ptr,  ptr,  (size_t)nnode + 1, int);
    PUSH(d_esrc, esrc, (size_t)ne,        int);
    PUSH(d_ew,   ew,   (size_t)ne,        float);
    /* the weights go to the card and the kernels take them by
     * pointer: held in the shape, by value, a kernel copies them to
     * every thread's stack before it reads one */
    PUSH(d_cx, p->cx, (size_t)WAVEFD_HW_MAX, float);
    PUSH(d_cz, p->cz, (size_t)WAVEFD_HW_MAX, float);
    g.cx = d_cx;
    g.cz = d_cz;

    wavefd_progress("acoustic2d", p->progress, 0, p->nt - 1);
    for (n = 0; n < p->nt; n++) {
        const int keep = n % p->jt == 0, io = n / p->jt;
        const int snap = sn != NULL && n % sn->jsnap == 0;

        /* a snapshot of p at t_n, or of a velocity's level before t_n */
        if (snap) {
            snap_kernel<<<blocks((long long)nsnap), THREADS>>>(
                d_sfld, d_sbuf, d_sprev, sn->n1, sn->n2, sn->k1, sn->k2, g, sn->mean ? 1 : 0);
            if (!sn->mean) {
                CK(cudaMemcpy(sn->buf, d_sbuf, nsnap * sizeof(float), cudaMemcpyDeviceToHost));
                if (sn->put(sn->ctx, sn->buf, nsnap) != 0) {
                    snprintf(msg, msgn, "writing the snapshots failed");
                    rc = -1;
                    goto done;
                }
            }
        }
        /* p at t_n; a velocity's level before t_n */
        for (c = 0; keep && c < p->ncomp; c++) {
            const int vel = p->comp[c] != ACOUSTIC2D_P;

            sample_kernel<<<blocks(p->nrec), THREADS>>>(
                d_fld[c], d_tidx[c], d_tw[c], d_out + (size_t)c * ncmp,
                vel ? d_prev + (size_t)c * (size_t)p->nrec : NULL, p->nrec, per,
                p->nto, io, vel ? 1 : 0);
        }
        if (n == p->nt - 1 && !p->anyv && !(sn != NULL && sn->mean)) break;
        if (p->free) images_p_kernel<<<blocks(p->nx), THREADS>>>(d_p, g);
        step_v_kernel<<<blocks(ngrd), THREADS>>>(d_p, d_vx, d_vz, d_bx, d_bz, g);
        if (nlx > 0) {
            layer_vx_kernel<<<blocks((long long)nlx * p->nz), THREADS>>>(
                d_p, d_vx, d_bx, d_ppx, d_xbh, d_xah, g);
            layer_vz_kernel<<<blocks((long long)p->nx * nlz), THREADS>>>(
                d_p, d_vz, d_bz, d_ppz, d_zbh, d_zah, g);
        }
        if (force)
            inject_kernel<<<blocks(nnode), THREADS>>>(
                p->source == ACOUSTIC2D_FX ? d_vx : d_vz,
                p->source == ACOUSTIC2D_FX ? d_bx : d_bz, d_wav, d_node, d_ptr,
                d_esrc, d_ew, nnode, p->nwtr, p->nt, n, p->area_inv, 0);
        /* a velocity's level after t_n, and the mean of the two */
        for (c = 0; keep && p->anyv && c < p->ncomp; c++) {
            if (p->comp[c] == ACOUSTIC2D_P) continue;
            sample_kernel<<<blocks(p->nrec), THREADS>>>(
                d_fld[c], d_tidx[c], d_tw[c], d_out + (size_t)c * ncmp,
                d_prev + (size_t)c * (size_t)p->nrec, p->nrec, per, p->nto, io, 2);
        }
        if (snap && sn->mean) {
            snap_kernel<<<blocks((long long)nsnap), THREADS>>>(
                d_sfld, d_sbuf, d_sprev, sn->n1, sn->n2, sn->k1, sn->k2, g, 2);
            CK(cudaMemcpy(sn->buf, d_sbuf, nsnap * sizeof(float), cudaMemcpyDeviceToHost));
            if (sn->put(sn->ctx, sn->buf, nsnap) != 0) {
                snprintf(msg, msgn, "writing the snapshots failed");
                rc = -1;
                goto done;
            }
        }
        if (n == p->nt - 1) break;
        if (p->free) images_v_kernel<<<blocks(p->nx), THREADS>>>(d_vz, g);
        step_p_kernel<<<blocks(ngrd), THREADS>>>(d_p, d_vx, d_vz, d_kdt, g);
        if (nlx > 0) {
            layer_px_kernel<<<blocks((long long)nlx * p->nz), THREADS>>>(
                d_p, d_vx, d_kdt, d_pvx, d_xbn, d_xan, g);
            layer_pz_kernel<<<blocks((long long)p->nx * nlz), THREADS>>>(
                d_p, d_vz, d_kdt, d_pvz, d_zbn, d_zan, g);
        }
        if (!force)
            inject_kernel<<<blocks(nnode), THREADS>>>(
                d_p, d_kdt, d_wav, d_node, d_ptr, d_esrc, d_ew, nnode, p->nwtr,
                p->nt, n, p->area_inv, 1);
        /* the launches return before the card is done: wait for it
         * now and then, so the progress line tells the truth and an
         * error is met near where it happened */
        if ((n + 1) % 64 == 0 || n + 2 == p->nt) {
            CK(cudaDeviceSynchronize());
            wavefd_progress("acoustic2d", p->progress, n + 1, p->nt - 1);
        }
    }
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    CK(cudaMemcpy(out, d_out, nout * sizeof(float), cudaMemcpyDeviceToHost));

done:
    cudaFree(d_p);   cudaFree(d_vx);  cudaFree(d_vz);
    cudaFree(d_kdt); cudaFree(d_bx);  cudaFree(d_bz);
    cudaFree(d_ppx); cudaFree(d_pvx); cudaFree(d_ppz); cudaFree(d_pvz);
    cudaFree(d_xbn); cudaFree(d_xan); cudaFree(d_xbh); cudaFree(d_xah);
    cudaFree(d_zbn); cudaFree(d_zan); cudaFree(d_zbh); cudaFree(d_zah);
    cudaFree(d_wav); cudaFree(d_out); cudaFree(d_prev);
    cudaFree(d_sbuf); cudaFree(d_sprev);
    for (c = 0; c < ACOUSTIC2D_NCOMP_MAX; c++) { cudaFree(d_tidx[c]); cudaFree(d_tw[c]); }
    cudaFree(d_node); cudaFree(d_ptr); cudaFree(d_esrc); cudaFree(d_ew);
    cudaFree(d_cx);  cudaFree(d_cz);
    free(node);
    free(ptr);
    free(esrc);
    free(ew);
    return rc;
}
