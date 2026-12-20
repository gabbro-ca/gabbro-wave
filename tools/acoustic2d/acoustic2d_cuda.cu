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
 * and along z, the injection and the sampling. every kernel writes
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
    int       nl;           /* layer columns (or rows): 2 npml + 1, or 0 */
    long long sz;           /* the stride between columns: nz + 2 hw */
    float     cx[WAVEFD_HW_MAX];
    float     cz[WAVEFD_HW_MAX];
};

__device__ __forceinline__ long long at(const shape &g, int ix, int iz)
{
    return ((long long)ix + g.hw) * g.sz + iz + g.hw;
}

/* the node index of layer column c on an axis of n nodes, as
 * acoustic2d_layer_index has it */
__device__ __forceinline__ int layer_index(const shape &g, int c, int n)
{
    return c < g.npml ? c : n - 1 - g.npml + (c - g.npml);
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
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int       ix, iz;
    long long a;

    if (idx >= (long long)g.nx * g.nz) return;
    ix = (int)(idx / g.nz);
    iz = (int)(idx % g.nz);
    a  = at(g, ix, iz);
    if (ix < g.nx - 1) vx[a] -= bxdt[a] * dx_fwd(g, p, a);
    if (iz < g.nz - 1) vz[a] -= bzdt[a] * dz_fwd(g, p, a);
}

/* p <- p - dt kappa D- v: the x sum, then the z terms onto it */
__global__ void step_p_kernel(float *__restrict__ p, const float *__restrict__ vx,
                              const float *__restrict__ vz, const float *__restrict__ kdt,
                              shape g)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int       ix, iz;
    long long a;
    float     s;

    if (idx >= (long long)g.nx * g.nz) return;
    ix = (int)(idx / g.nz);
    iz = (int)(idx % g.nz);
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
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int       c, ix, iz;
    long long a;
    float     v;

    if (idx >= (long long)g.nl * g.nz) return;
    c  = (int)(idx / g.nz);
    iz = (int)(idx % g.nz);
    ix = layer_index(g, c, g.nx);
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
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int       c, ix, iz;
    long long a;
    float     v;

    if (idx >= (long long)g.nx * g.nl) return;
    ix = (int)(idx / g.nl);
    c  = (int)(idx % g.nl);
    iz = layer_index(g, c, g.nz);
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
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int       c, ix, iz;
    long long a;
    float     v;

    if (idx >= (long long)g.nl * g.nz) return;
    c  = (int)(idx / g.nz);
    iz = (int)(idx % g.nz);
    ix = layer_index(g, c, g.nx);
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
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int       c, ix, iz;
    long long a;
    float     s = 0.0f, v;

    if (idx >= (long long)g.nx * g.nl) return;
    ix = (int)(idx / g.nl);
    c  = (int)(idx % g.nl);
    iz = layer_index(g, c, g.nz);
    if (zan[iz] == 0.0f) return;
    a  = at(g, ix, iz);
    for (int m = 0; m < g.hw; m++) s += g.cz[m] * (vz[a + m] - vz[a - m - 1]);
    v  = zbn[iz] * psi[idx] + zan[iz] * s;
    psi[idx] = v;
    p[a]    -= kdt[a] * v;
}

/* p <- p + dt kappa J qbar, by node: node t takes its entries
 * ptr[t] .. ptr[t+1] - 1 in the order the cpu adds them, the sources
 * in turn. one thread per node, so two sources that share a node do
 * not race */
__global__ void inject_kernel(float *__restrict__ p, const float *__restrict__ kdt,
                              const float *__restrict__ wav,
                              const long long *__restrict__ node,
                              const int *__restrict__ ptr, const int *__restrict__ esrc,
                              const float *__restrict__ ew, int nnode, int nwtr,
                              int nt, int n, float area_inv)
{
    int       t = blockIdx.x * blockDim.x + threadIdx.x;
    long long a;
    float     v;

    if (t >= nnode) return;
    a = node[t];
    v = p[a];
    for (int e = ptr[t]; e < ptr[t + 1]; e++) {
        const float *w   = wav + (nwtr == 1 ? 0 : (long long)esrc[e] * nt);
        const float  amp = 0.5f * (w[n] + w[n + 1]) * area_inv;

        v += kdt[a] * (ew[e] * amp);
    }
    p[a] = v;
}

/* sample io of every receiver: R p */
__global__ void sample_kernel(const float *__restrict__ p,
                              const long long *__restrict__ idx,
                              const float *__restrict__ w, float *__restrict__ out,
                              int nrec, int per, int nto, int io)
{
    int    i = blockIdx.x * blockDim.x + threadIdx.x;
    double sum = 0.0;

    if (i >= nrec) return;
    for (int k = 0; k < per; k++)
        sum += (double)w[(long long)i * per + k] * (double)p[idx[(long long)i * per + k]];
    out[(long long)i * nto + io] = (float)sum;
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
                                (const void *)inject_kernel,
                                (const void *)sample_kernel };
    cudaFuncAttributes at_;
    cudaDeviceProp     dp;
    cudaError_t        err;
    int                n = gb_cuda_probe(reason), k;

    if (n < 1) return 0;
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

/* the injection table by node: the plan's entries sorted by node,
 * the sources kept in turn within a node. node is [nnode], ptr
 * [nnode + 1], esrc and ew [entries]. returns the node count, or -1
 * out of memory */
struct entry { long long node; int src; float w; };

static int by_node(const void *a, const void *b)
{
    const entry *x = (const entry *)a, *y = (const entry *)b;

    if (x->node != y->node) return x->node < y->node ? -1 : 1;
    return x->src < y->src ? -1 : (x->src > y->src ? 1 : 0);
}

static int inject_table(const wave_stencil *st, long long **node, int **ptr,
                        int **esrc, float **ew)
{
    const int ne = st->npt * st->per;
    entry    *e  = (entry *)malloc((size_t)ne * sizeof *e);
    int       i, k, nn = 0;

    *node = (long long *)malloc((size_t)ne * sizeof **node);
    *ptr  = (int *)malloc(((size_t)ne + 1) * sizeof **ptr);
    *esrc = (int *)malloc((size_t)ne * sizeof **esrc);
    *ew   = (float *)malloc((size_t)ne * sizeof **ew);
    if (e == NULL || *node == NULL || *ptr == NULL || *esrc == NULL || *ew == NULL) {
        free(e);
        return -1;
    }
    for (i = 0; i < st->npt; i++) {
        for (k = 0; k < st->per; k++) {
            e[i * st->per + k].node = st->idx[(size_t)i * st->per + k];
            e[i * st->per + k].src  = i;
            e[i * st->per + k].w    = st->w[(size_t)i * st->per + k];
        }
    }
    qsort(e, (size_t)ne, sizeof *e, by_node);
    for (i = 0; i < ne; i++) {
        if (i == 0 || e[i].node != e[i - 1].node) {
            (*node)[nn] = e[i].node;
            (*ptr)[nn]  = i;
            nn++;
        }
        (*esrc)[i] = e[i].src;
        (*ew)[i]   = e[i].w;
    }
    (*ptr)[nn] = ne;
    free(e);
    return nn;
}

static unsigned blocks(long long n)
{
    return (unsigned)((n + THREADS - 1) / THREADS);
}

extern "C" int acoustic2d_cuda_run(const acoustic2d_plan *p, float *out,
                                   char *msg, size_t msgn)
{
    const size_t    nfld = acoustic2d_field_size(p);
    const int       nl   = acoustic2d_layer_count(p);
    const size_t    nxl  = (size_t)nl * (size_t)p->nz + 1;
    const size_t    nzl  = (size_t)nl * (size_t)p->nx + 1;
    const long long ngrd = (long long)p->nx * p->nz;
    const size_t    nwav = (size_t)p->nwtr * (size_t)p->nt;
    const size_t    nout = (size_t)p->rec.npt * (size_t)p->nto;
    const size_t    nrec = (size_t)p->rec.npt * (size_t)p->rec.per;
    float          *d_p = NULL, *d_vx = NULL, *d_vz = NULL;
    float          *d_kdt = NULL, *d_bx = NULL, *d_bz = NULL;
    float          *d_ppx = NULL, *d_pvx = NULL, *d_ppz = NULL, *d_pvz = NULL;
    float          *d_xbn = NULL, *d_xan = NULL, *d_xbh = NULL, *d_xah = NULL;
    float          *d_zbn = NULL, *d_zan = NULL, *d_zbh = NULL, *d_zah = NULL;
    float          *d_wav = NULL, *d_out = NULL, *d_rw = NULL, *d_ew = NULL;
    long long      *d_ridx = NULL, *d_node = NULL;
    int            *d_ptr = NULL, *d_esrc = NULL;
    long long      *node = NULL;
    int            *ptr = NULL, *esrc = NULL;
    float          *ew = NULL;
    size_t          free_b = 0, total_b = 0, need;
    shape           g;
    int             nnode, ne = p->src.npt * p->src.per, n, m, rc = 0;

    memset(&g, 0, sizeof g);
    g.nx = p->nx; g.nz = p->nz; g.hw = p->hw; g.npml = p->npml; g.nl = nl;
    g.sz = (long long)p->nz + 2 * p->hw;
    for (m = 0; m < p->hw; m++) { g.cx[m] = p->cx[m]; g.cz[m] = p->cz[m]; }

    nnode = inject_table(&p->src, &node, &ptr, &esrc, &ew);
    if (nnode < 0) { snprintf(msg, msgn, "out of memory"); rc = -1; goto done; }

    CK(cudaSetDevice(0));
    /* the card's memory against the run's, before anything is asked
     * of it: six fields, the layer, the tables, the wavelet, the gather */
    need = nfld * 4 * 6 + (nxl + nzl) * 4 * 2 + ((size_t)p->nx + (size_t)p->nz) * 4 * 4 +
           nwav * 4 + nout * 4 + nrec * 12 + (size_t)ne * 20 + 64;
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
    PUSH(d_ridx, p->rec.idx, nrec, long long);
    PUSH(d_rw,   p->rec.w,   nrec, float);
    PUSH(d_node, node, (size_t)nnode,     long long);
    PUSH(d_ptr,  ptr,  (size_t)nnode + 1, int);
    PUSH(d_esrc, esrc, (size_t)ne,        int);
    PUSH(d_ew,   ew,   (size_t)ne,        float);

    wavefd_progress("acoustic2d", p->progress, 0, p->nt - 1);
    for (n = 0; n < p->nt; n++) {
        if (n % p->jt == 0)
            sample_kernel<<<blocks(p->rec.npt), THREADS>>>(
                d_p, d_ridx, d_rw, d_out, p->rec.npt, p->rec.per, p->nto, n / p->jt);
        if (n == p->nt - 1) break;
        step_v_kernel<<<blocks(ngrd), THREADS>>>(d_p, d_vx, d_vz, d_bx, d_bz, g);
        if (nl > 0) {
            layer_vx_kernel<<<blocks((long long)nl * p->nz), THREADS>>>(
                d_p, d_vx, d_bx, d_ppx, d_xbh, d_xah, g);
            layer_vz_kernel<<<blocks((long long)p->nx * nl), THREADS>>>(
                d_p, d_vz, d_bz, d_ppz, d_zbh, d_zah, g);
        }
        step_p_kernel<<<blocks(ngrd), THREADS>>>(d_p, d_vx, d_vz, d_kdt, g);
        if (nl > 0) {
            layer_px_kernel<<<blocks((long long)nl * p->nz), THREADS>>>(
                d_p, d_vx, d_kdt, d_pvx, d_xbn, d_xan, g);
            layer_pz_kernel<<<blocks((long long)p->nx * nl), THREADS>>>(
                d_p, d_vz, d_kdt, d_pvz, d_zbn, d_zan, g);
        }
        inject_kernel<<<blocks(nnode), THREADS>>>(
            d_p, d_kdt, d_wav, d_node, d_ptr, d_esrc, d_ew, nnode, p->nwtr,
            p->nt, n, p->area_inv);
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
    cudaFree(d_wav); cudaFree(d_out); cudaFree(d_ridx); cudaFree(d_rw);
    cudaFree(d_node); cudaFree(d_ptr); cudaFree(d_esrc); cudaFree(d_ew);
    free(node);
    free(ptr);
    free(esrc);
    free(ew);
    return rc;
}
