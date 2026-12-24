#!/usr/bin/env python3
# the elastic2d gates: docs/specs/elastic2d-v1.md sect. 8, E1 to E11.
#
# Written by Aaron Girard, Center for Wave Phenomena,
# Colorado School of Mines, December 2026.
#
# Copyright 2026 The gabbro authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.
'''
the elastic2d gates: docs/specs/elastic2d-v1.md sect. 8, E1 to E11.

E1 is Lamb's problem: a vertical line force on the free surface of a
half-space, both components at surface receivers, against the exact
solution, which this file writes by Cagniard's method as de Hoop has
it. E2 is a layer over a half-space against a reflectivity reference
this file also writes: the layered response solved exactly at each
frequency and wavenumber from the boundary conditions, summed over
discrete wavenumbers at complex frequency. E3 holds the two
references to each other on a half-space, which is what says E1 and
E2 compare with the right thing. E4 is reciprocity, with and without
the free surface; E5 the stability limit; E6 the linearity and time
invariance of the loop; E7 the refusals. E8 is the explosion: in a
whole space against the closed form, and buried under the free surface
against garvin's (1956) solution, itself held to the discrete
wavenumber sum. E10 holds the pressure and stress receivers to an
explosion's closed form in a whole space and to reciprocity with a
force. E11 holds a wavefield snapshot to the receivers on its points,
to the bit. E9 is the cpu/gpu agreement gate, run when the build
carries the cuda backend and a card is visible, and skipped out loud
otherwise with the tool's own reason (--require-cuda makes the skip a
failure). every reference is computed here in numpy; the wavelets are
the core's own tool's. every gate but E9 runs the tool with
device=cpu.

    tests/test_elastic2d.py --build build --core <core checkout>
    tests/test_elastic2d.py --build build --core <core> --only E1,E3
    tests/test_elastic2d.py --build build-cuda --core <core> --require-cuda
'''
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

fails  = []
checks = 0
notes  = []
skips  = []

## the tolerances of spec sect. 8
TOL_E1  = 2e-2              # lamb's problem at 36 points per shortest S wavelength, of the peak
TOL_E2  = 5e-2              # the layer over a half-space, of the peak
TOL_E3  = 5e-3              # one reference against the other, of the peak
TOL_E4  = 1e-4              # reciprocity away from a free surface, of the peak
TOL_E4F = 3e-2              # reciprocity with a point on the free surface
TOL_E6  = 1e-4              # linearity, of the gather's peak
TOL_E8  = 2e-2              # garvin's problem at 36 points per shortest S wavelength, of the peak
TOL_E8W = 2e-3              # an explosion in a whole space, of the peak
TOL_E9  = 1e-4              # cuda against cpu, of the gather's peak (spec sect. 12)
TOL_E10P = 1e-6             # p against -(sxx + szz) / 2 of the same run, of its peak


def check(name, ok, detail=''):
    global checks
    checks += 1
    if not ok:
        fails.append(name)
        print(f'FAIL {name}\n  {detail}', file=sys.stderr)


def note(text):
    notes.append(text)
    print(text)


class harness:
    def __init__(self, build, core, work):
        self.build = Path(build).resolve()
        self.bin   = str(self.build / 'gbelastic2d')
        self.wtool = str(self.build / 'gbwavelet')
        self.work  = Path(work)
        self.env   = dict(os.environ, GB_DATAPATH=str(self.work / 'datapath'))
        (self.work / 'datapath').mkdir(parents=True, exist_ok=True)
        sys.path.insert(0, str(Path(core) / 'python'))
        from gabbro.io import rsf
        self.rsf = rsf
        self.n   = 0
        ## what this build and this machine can do: cuda_built from
        ## --describe, the card from a device=cuda run on a speck, and
        ## when that fails, the tool's own words for why
        d = subprocess.run([self.bin, '--describe'], capture_output=True,
                           env=self.env, cwd=self.work)
        self.cuda_built = json.loads(d.stdout)['device']['cuda_built']
        self.card = False
        self.why  = 'not a cuda build'
        if self.cuda_built:
            r = self.run(self.speck() + ['device=cuda', f'out={self.name("speck")}'],
                         expect_fail=True)
            self.card = r.returncode == 0
            err       = r.stderr.decode().strip().splitlines()
            if not self.card:
                self.why = err[-1] if err else f'device=cuda exited {r.returncode}'

    def speck(self):
        '''the arguments of a run small enough to probe with.'''
        vp   = self.model(np.full((21, 21), 2000.0), 10.0, 10.0)
        vs   = self.model(np.full((21, 21), 1100.0), 10.0, 10.0)
        recs = self.table([(150.0, 0.0)])
        wav  = self.traces(np.sin(np.linspace(0.0, 3.0, 40)) ** 2, 1e-3)
        return [wav, f'vp={vp}', f'vs={vs}', f'recs={recs}', 'sx=100', 'sz=0', 'npml=5']

    def name(self, stem):
        self.n += 1
        return f'{stem}{self.n}.rsf'

    def model(self, arr, dx, dz, ox=0.0, oz=0.0):
        '''a model file from arr[ix][iz]: depth on axis 1, x on axis 2.'''
        path = self.work / self.name('model')
        axes = [(arr.shape[1], dz, oz), (arr.shape[0], dx, ox)]
        with self.rsf.create(path, axes, dtype='float32', pack=True) as g:
            g.array[:] = arr.astype('=f4')
        return str(path)

    def table(self, pts):
        '''a coordinate table from [(x, z), ...].'''
        arr  = np.asarray(pts, dtype='=f4').reshape(-1, 2)
        path = self.work / self.name('table')
        with self.rsf.create(path, [(2, 1.0, 0.0), (arr.shape[0], 1.0, 0.0)],
                             dtype='float32', pack=True) as g:
            g.array[:] = arr
        return str(path)

    def traces(self, arr, dt, o1=0.0):
        '''a wavelet file from arr[trace][sample].'''
        arr  = np.atleast_2d(np.asarray(arr, dtype='=f4'))
        path = self.work / self.name('wav')
        with self.rsf.create(path, [(arr.shape[1], dt, o1), (arr.shape[0], 1.0, 0.0)],
                             dtype='float32', pack=True) as g:
            g.array[:] = arr
        return str(path)

    def wavelet(self, nt, dt, freq, t0):
        '''the core's ricker: the force every gate fires.'''
        path = self.work / self.name('ricker')
        p = subprocess.run([self.wtool, f'n1={nt}', f'd1={float(dt)!r}',
                            f'freq={float(freq)!r}', f't0={float(t0)!r}',
                            f'out={path}', 'pack=y'],
                           capture_output=True, env=self.env, cwd=self.work)
        if p.returncode != 0:
            raise RuntimeError(f'wavelet: {p.stderr.decode()}')
        return str(path)

    def run(self, args, expect_fail=False):
        '''runs the tool; device=cpu unless the caller says which.'''
        if not any(a.startswith('device=') for a in args):
            args = args + ['device=cpu']
        p = subprocess.run([self.bin] + args, capture_output=True,
                           env=self.env, cwd=self.work)
        if expect_fail:
            return p
        if p.returncode != 0:
            raise RuntimeError(f'elastic2d {" ".join(args)}: {p.stderr.decode()}')
        return p

    def gather(self, args):
        '''run to a fresh output; the gather in the file's own shape,
        [receiver][sample] or [component][receiver][sample], and the
        run's stderr.'''
        out = self.name('out')
        p   = self.run(args + [f'out={out}', 'pack=y'])
        with self.rsf.open(self.work / out) as f:
            g = np.array(f.array, dtype='=f8').reshape(f.shape)
        return g, p.stderr.decode()


def peak(a):
    return np.abs(a).max()


## ---- the wavelet and its derivatives, in closed form ----------------------

def ricker(t, freq, t0):
    u = np.pi * freq * (t - t0)
    return (1.0 - 2.0 * u * u) * np.exp(-u * u)


def ricker_d1(t, freq, t0):
    u = np.pi * freq * (t - t0)
    return (np.pi * freq) * (-6.0 * u + 4.0 * u ** 3) * np.exp(-u * u)


def ricker_d2(t, freq, t0):
    u = np.pi * freq * (t - t0)
    return (np.pi * freq) ** 2 * (-6.0 + 24.0 * u * u - 8.0 * u ** 4) * np.exp(-u * u)


## ---- reference 1: lamb's problem by cagniard and de hoop ------------------

def rayleigh_slowness(alpha, beta):
    '''the root past 1/beta of the rayleigh function, by bisection,
    and the function itself.'''
    def r(q):
        chi = 1.0 / beta ** 2 - 2.0 * q * q
        return chi * chi - 4.0 * q * q * np.sqrt(q * q - alpha ** -2) * \
            np.sqrt(q * q - beta ** -2)
    lo, hi = (1.0 + 1e-12) / beta, 2.0 / beta
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if r(lo) * r(mid) <= 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi), r


def lamb_surface(t, x, alpha, beta, rho, freq, t0, nq=400000):
    '''the particle velocity (vx, vz) on the surface of a half-space at
    the offset x > 0 from a vertical line force F(t), a ricker, pushing
    down (+z) at the surface: lamb (1904), by the method of cagniard as
    de hoop (1960) has it.

    transform time (s) and x (slowness p), solve the two traction
    conditions at z = 0 for the potentials, and turn the p integral
    onto the path p = -i t / x: with q = t / x the impulse responses
    are functions of q alone,

        uz_delta = F / (pi mu beta^2 x) * Im[gamma_a / R],
        ux_delta = F / (pi mu x) * q * Im[(chi - 2 gamma_a gamma_b) / R],

    gamma_c = sqrt(1/c^2 - q^2) continued below its cut (-i sqrt(q^2 -
    1/c^2) past 1/c), chi = 1/beta^2 - 2 q^2, and R = chi^2 + 4 q^2
    gamma_a gamma_b, the rayleigh function. nothing arrives before
    q = 1/alpha. past q = 1/beta the vertical response is real over R,
    with a pole at the rayleigh slowness, and the horizontal one is a
    delta there. the step responses are integrated here in q, the pole
    taken out as a logarithm, and the velocity is the step response
    convolved with the wavelet's second derivative; the delta is added
    in closed form.'''
    mu = rho * beta ** 2
    qa, qb = 1.0 / alpha, 1.0 / beta
    qr, rfun = rayleigh_slowness(alpha, beta)
    h  = 1e-7 * qr
    dr = (rfun(qr + h) - rfun(qr - h)) / (2.0 * h)
    ar = np.sqrt(qr * qr - qa * qa)
    br = np.sqrt(qr * qr - qb * qb)
    nr = (qb * qb - 2.0 * qr * qr) + 2.0 * ar * br
    cq = -ar / dr                                   # the pole's residue

    qmax = t.max() / x
    dq   = (qmax - qa) / nq
    q    = qa + (np.arange(nq) + 0.5) * dq          # midpoints, never on a singular point
    chi  = qb * qb - 2.0 * q * q
    a    = np.sqrt(q * q - qa * qa)
    gz   = np.zeros(nq)
    gx   = np.zeros(nq)
    mid  = q < qb                                   # between the P and the S arrivals
    b    = np.sqrt(np.maximum(qb * qb - q * q, 0.0))
    den  = chi ** 4 + 16.0 * q ** 4 * a * a * b * b
    gz[mid] = (-a * chi * chi / den)[mid]
    gx[mid] = (q * 2.0 * a * b * chi / (beta ** 2 * den))[mid]
    bp   = np.sqrt(np.maximum(q * q - qb * qb, 0.0))
    reg  = -a / (chi * chi - 4.0 * q * q * a * bp) - cq / (q - qr)
    gz[~mid] = reg[~mid]
    ## the step responses at the right edge of each cell of the q grid
    qe  = qa + (np.arange(nq) + 1.0) * dq
    gzc = np.cumsum(gz) * dq
    gxc = np.cumsum(gx) * dq
    with np.errstate(divide='ignore'):
        gzc = gzc + np.where(qe > qb, cq * np.log(np.abs(qe - qr) / (qr - qb)), 0.0)
    ## the velocity is the step response convolved with the wavelet's
    ## second derivative, on the fine grid the q grid makes in time,
    ## then read at the times asked for
    dtau = dq * x
    tau0 = qa * x + dtau                            # the time of the first step sample
    uz   = gzc / (np.pi * mu * beta ** 2)
    ux   = gxc / (np.pi * mu)
    f2   = ricker_d2(dtau * np.arange(nq), freq, t0)
    nfft = 1 << int(np.ceil(np.log2(2 * nq)))
    spec = np.fft.rfft(f2, nfft)
    tc   = tau0 + dtau * np.arange(2 * nq - 1)
    vz   = np.interp(t, tc, np.fft.irfft(np.fft.rfft(uz, nfft) * spec, nfft)[:2 * nq - 1] * dtau,
                     left=0.0)
    vx   = np.interp(t, tc, np.fft.irfft(np.fft.rfft(ux, nfft) * spec, nfft)[:2 * nq - 1] * dtau,
                     left=0.0)
    vx  += -(1.0 / mu) * qr * nr / dr * ricker_d1(t - qr * x, freq, t0)
    return vx, vz


## ---- reference 2: a layered half-space by discrete wavenumber -------------

def surface_kernel(w, k, layers, force='z', depth=None):
    '''the surface displacements (ux, uz) of a stack of layers over a
    half-space under a unit line force on its free surface, vertical
    (force='z') or horizontal ('x'),
    at the frequency w and the wavenumbers k, for the dependence
    exp(i w t - i k x). in each layer the potentials are phi and psi
    (ux = d/dx phi - d/dz psi, uz = d/dz phi + d/dx psi), each a
    down-going term referred to the layer's top and an up-going one
    referred to its bottom; the half-space has the down-going two. the
    unknowns are fixed by szz = -1 and sxz = 0 at the surface (sxz =
    -1 and szz = 0 for the horizontal force) and by ux, uz, szz, sxz
    continuous across each interface, and that linear system is solved
    outright. with depth= the dilatation at that depth inside the
    first layer is returned too: it is -(w / alpha)^2 phi.'''
    nl  = len(layers)
    nun = 4 * (nl - 1) + 2
    nk  = len(k)
    m   = np.zeros((nk, nun, nun), dtype=complex)
    rhs = np.zeros((nk, nun), dtype=complex)
    one, zero = np.ones(nk, dtype=complex), np.zeros(nk, dtype=complex)

    def rows(alpha, beta, rho, e_dp, e_up, e_ds, e_us):
        '''ux, uz, szz, sxz as rows over the amplitudes of down P, up
        P, down S, up S, each times its exponential at this depth.'''
        mu = rho * beta ** 2
        na = np.sqrt(k * k - (w / alpha) ** 2)
        nb = np.sqrt(k * k - (w / beta) ** 2)
        g  = 2.0 * k * k - (w / beta) ** 2
        return ([-1j * k * e_dp, -1j * k * e_up, nb * e_ds, -nb * e_us],
                [-na * e_dp, na * e_up, -1j * k * e_ds, -1j * k * e_us],
                [mu * g * e_dp, mu * g * e_up, 2j * k * mu * nb * e_ds, -2j * k * mu * nb * e_us],
                [2j * k * mu * na * e_dp, -2j * k * mu * na * e_up, -mu * g * e_ds, -mu * g * e_us])

    def decay(alpha, beta, thick):
        return (np.exp(-np.sqrt(k * k - (w / alpha) ** 2) * thick),
                np.exp(-np.sqrt(k * k - (w / beta) ** 2) * thick))

    al, be, rh, th = layers[0]
    if nl == 1:
        top  = rows(al, be, rh, one, zero, one, zero)
        cols = [0, None, 1, None]
    else:
        ep, es = decay(al, be, th)
        top  = rows(al, be, rh, one, ep, one, es)
        cols = [0, 1, 2, 3]
    row = 0
    for q, load in ((top[2], -1.0 if force == 'z' else 0.0),
                    (top[3], -1.0 if force == 'x' else 0.0)):
        for j, c in enumerate(cols):
            if c is not None:
                m[:, row, c] = q[j]
        rhs[:, row] = load
        row += 1
    for il in range(nl - 1):
        al, be, rh, th = layers[il]
        ep, es = decay(al, be, th)
        upper  = rows(al, be, rh, ep, one, es, one)
        base   = 4 * il
        al2, be2, rh2, th2 = layers[il + 1]
        if il + 1 == nl - 1:
            lower = rows(al2, be2, rh2, one, zero, one, zero)
            lcols = [base + 4, None, base + 5, None]
        else:
            ep2, es2 = decay(al2, be2, th2)
            lower = rows(al2, be2, rh2, one, ep2, one, es2)
            lcols = [base + 4, base + 5, base + 6, base + 7]
        for qu, ql in zip(upper, lower):
            for j in range(4):
                m[:, row, base + j] = qu[j]
                if lcols[j] is not None:
                    m[:, row, lcols[j]] = -ql[j]
            row += 1
    sol = np.linalg.solve(m, rhs[:, :, None])[:, :, 0]
    ux = sum(top[0][j] * sol[:, c] for j, c in enumerate(cols) if c is not None)
    uz = sum(top[1][j] * sol[:, c] for j, c in enumerate(cols) if c is not None)
    if depth is None:
        return ux, uz
    al, be, rh, th = layers[0]
    na  = np.sqrt(k * k - (w / al) ** 2)
    phi = sol[:, cols[0]] * np.exp(-na * depth)
    if cols[1] is not None:
        phi = phi + sol[:, cols[1]] * np.exp(-na * (th - depth))
    return ux, uz, -(w / al) ** 2 * phi


def layered_surface(t, x, layers, freq, t0, kfac=12.0):
    '''the particle velocity (vx, vz) on the free surface of a stack of
    layers over a half-space, at the offsets x, from a vertical line
    force F(t), a ricker, pushing down at the surface. the response
    per frequency and wavenumber is surface_kernel's (the reflectivity
    of fuchs and mueller, 1971, and kennett, 1983, got here by solving
    the boundary conditions outright). the wavenumber integral is a
    sum over a line of sources `length` apart, far enough that the
    nearest arrives after the record, at a complex frequency whose
    imaginary part damps what would wrap around in time (bouchon and
    aki, 1977). layers is [(alpha, beta, rho, thickness), ...,
    (alpha, beta, rho, None)].'''
    x      = np.atleast_1d(np.asarray(x, dtype=float))
    nt, dt = len(t), t[1] - t[0]
    tw     = nt * dt
    wi     = np.pi / tw
    amax   = max(lay[0] for lay in layers)
    bmin   = min(lay[1] for lay in layers)
    length = x.max() + 1.2 * amax * tw + 200.0
    spec   = dt * np.fft.rfft(ricker(t, freq, t0) * np.exp(-wi * t))
    wr     = 2.0 * np.pi * np.fft.rfftfreq(nt, dt)
    vxs    = np.zeros((len(x), len(wr)), dtype=complex)
    vzs    = np.zeros((len(x), len(wr)), dtype=complex)
    dk     = 2.0 * np.pi / length
    for iw in np.nonzero(np.abs(spec) > 1e-7 * np.abs(spec).max())[0]:
        w   = wr[iw] - 1j * wi
        nk  = int(np.ceil(kfac * max(abs(w), 2.0 * np.pi * freq) / bmin / dk))
        k   = dk * np.arange(-nk, nk + 1)
        ux, uz = surface_kernel(w, k, layers)
        ## a cosine taper over the last third of the wavenumbers
        tap  = np.ones(len(k))
        edge = np.abs(k) > (2.0 / 3.0) * k[-1]
        tap[edge] = 0.5 * (1.0 + np.cos(3.0 * np.pi * (np.abs(k[edge]) / k[-1] - 2.0 / 3.0)))
        ph  = np.exp(-1j * np.outer(x, k))
        vxs[:, iw] = 1j * w * spec[iw] * (ph * (ux * tap)).sum(axis=1) / length
        vzs[:, iw] = 1j * w * spec[iw] * (ph * (uz * tap)).sum(axis=1) / length
    grow = np.exp(wi * t)
    return (np.fft.irfft(vxs, nt, axis=1) / dt * grow,
            np.fft.irfft(vzs, nt, axis=1) / dt * grow)


## ---- the explosion's references ---------------------------------------------
##
## a line explosion of moment M(t) per unit length is the body force
## -M grad delta. by reciprocity the displacement it makes along n at a
## point is M convolved with the dilatation, at the source, of a unit
## impulsive force along n at that point: so the velocity is the moment
## rate convolved with that dilatation, and the surface seismogram of a
## buried explosion is the dilatation at depth under a surface force.

def garvin_surface(t, x, depth, alpha, beta, rho, freq, t0, n=200000, ng=6):
    '''the particle velocity (vx, vz) on the surface of a half-space at
    the offset x > 0 from a line explosion at the depth `depth`, its
    moment rate a ricker: garvin (1956), by the method of cagniard.

    under a surface force the P potential's amplitude follows from the
    two traction conditions, and the dilatation at depth is one
    integral over the slowness p with the phase of a P ray alone, which
    turns onto the path where q x + gamma_a depth = t is real:

        q(t) = (x t + i depth sqrt(t^2 - r^2 / alpha^2)) / r^2,

    r the distance, from t = r / alpha on. the dilatation under the
    impulsive force is d/dt of Im[g(q) dq/dt] / pi, with

        g_z = -chi / (mu alpha^2 R),   g_x = -2 q gamma_b / (mu alpha^2 R)

    for the vertical and the horizontal force (chi, gamma and R as in
    lamb_surface). dq/dt is singular as an inverse root at the arrival,
    so Im[g dq/dt] is integrated once in time with t = r / alpha + y^2,
    which takes the root away (gauss and legendre, ng points per step),
    and the velocity is that integral convolved with the wavelet's
    second derivative. the horizontal dilatation is odd in the offset,
    and the receiver is at -x as the force sees the source.'''
    mu   = rho * beta ** 2
    r    = np.hypot(x, depth)
    ta   = r / alpha
    tend = max(t.max(), ta + 4.0 * t0)
    dtau = (tend - ta) / n
    ye   = np.sqrt(dtau * np.arange(n + 1))                 # the steps' edges in y
    gx, gw = np.polynomial.legendre.leggauss(ng)
    ym   = 0.5 * (ye[1:] + ye[:-1])[:, None]
    yh   = 0.5 * (ye[1:] - ye[:-1])[:, None]
    y    = ym + yh * gx[None, :]
    tt   = ta + y * y
    root = np.sqrt(y * y + 2.0 * ta)                        # sqrt(t^2 - ta^2) = y root
    q    = (x * tt + 1j * depth * y * root) / r ** 2
    dq   = (2.0 * y * x + 2j * depth * tt / root) / r ** 2  # dq/dt times dt/dy
    ga   = np.sqrt(alpha ** -2 - q * q)
    gb   = np.sqrt(beta ** -2 - q * q)
    chi  = beta ** -2 - 2.0 * q * q
    ray  = chi * chi + 4.0 * q * q * ga * gb
    jz   = np.cumsum(((-chi / ray * dq).imag * gw[None, :]).sum(axis=1) * yh[:, 0])
    jx   = np.cumsum(((-2.0 * q * gb / ray * dq).imag * gw[None, :]).sum(axis=1) * yh[:, 0])
    f2   = ricker_d2(dtau * np.arange(n), freq, t0)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(f2, nfft)
    tc   = ta + dtau + dtau * np.arange(2 * n - 1)
    amp  = dtau / (np.pi * mu * alpha ** 2)
    vz   = np.interp(t, tc, np.fft.irfft(np.fft.rfft(jz, nfft) * spec, nfft)[:2 * n - 1] * amp,
                     left=0.0)
    vx   = np.interp(t, tc, np.fft.irfft(np.fft.rfft(jx, nfft) * spec, nfft)[:2 * n - 1] * amp,
                     left=0.0)
    return -vx, vz


def layered_explosion(t, x, depth, layers, freq, t0, kfac=12.0):
    '''the particle velocity (vx, vz) on the free surface of a stack of
    layers over a half-space, at the offsets x, from a line explosion
    at `depth` inside the first layer, its moment rate a ricker: the
    dilatation at the source under a unit force at the receiver, from
    surface_kernel, summed over discrete wavenumbers at complex
    frequency as layered_surface sums. a buried source sends P along
    the surface far more strongly than a surface force does, and the
    nearest of the line of sources, arriving 1.2 windows late, would
    wrap into the record at exp(-pi) of its size under layered_surface's
    damping: the imaginary part is twice that here.'''
    x      = np.atleast_1d(np.asarray(x, dtype=float))
    nt, dt = len(t), t[1] - t[0]
    tw     = nt * dt
    wi     = 2.0 * np.pi / tw
    amax   = max(lay[0] for lay in layers)
    bmin   = min(lay[1] for lay in layers)
    length = x.max() + 1.2 * amax * tw + 200.0
    spec   = dt * np.fft.rfft(ricker(t, freq, t0) * np.exp(-wi * t))
    wr     = 2.0 * np.pi * np.fft.rfftfreq(nt, dt)
    vxs    = np.zeros((len(x), len(wr)), dtype=complex)
    vzs    = np.zeros((len(x), len(wr)), dtype=complex)
    dk     = 2.0 * np.pi / length
    for iw in np.nonzero(np.abs(spec) > 1e-7 * np.abs(spec).max())[0]:
        w   = wr[iw] - 1j * wi
        nk  = int(np.ceil(kfac * max(abs(w), 2.0 * np.pi * freq) / bmin / dk))
        k   = dk * np.arange(-nk, nk + 1)
        tap  = np.ones(len(k))
        edge = np.abs(k) > (2.0 / 3.0) * k[-1]
        tap[edge] = 0.5 * (1.0 + np.cos(3.0 * np.pi * (np.abs(k[edge]) / k[-1] - 2.0 / 3.0)))
        ## the source is at -x from the receiver, where the force is
        ph  = np.exp(1j * np.outer(x, k))
        _, _, dz = surface_kernel(w, k, layers, force='z', depth=depth)
        _, _, dx = surface_kernel(w, k, layers, force='x', depth=depth)
        vxs[:, iw] = spec[iw] * (ph * (dx * tap)).sum(axis=1) / length
        vzs[:, iw] = spec[iw] * (ph * (dz * tap)).sum(axis=1) / length
    grow = np.exp(wi * t)
    return (np.fft.irfft(vxs, nt, axis=1) / dt * grow,
            np.fft.irfft(vzs, nt, axis=1) / dt * grow)


def explosion_whole(t, dx, dz, alpha, rho, freq, t0, ny=6000):
    '''the particle velocity (vx, vz) at (dx, dz) from a line explosion
    in a whole space, its moment rate a ricker w. the displacement
    potential obeys the scalar wave equation with the source M / (rho
    alpha^2), so the radial velocity is

        vr = -1 / (2 pi rho alpha^2) d/dr (w * G)(r, t),
        G  = H(t - r / alpha) / sqrt(t^2 - r^2 / alpha^2),

    the 2-D green's function of the acoustic gates. with t = r / alpha
    + y^2 + (the wavelet's time) the root goes, and the derivative in r
    is taken under the integral in closed form.'''
    r    = np.hypot(dx, dz)
    ta   = r / alpha
    ymax = np.sqrt(max(t.max() - ta, 0.0)) + 1e-9
    y    = (np.arange(ny) + 0.5) * (ymax / ny)
    arg  = t[:, None] - ta - (y * y)[None, :]
    den  = (y * y + 2.0 * ta)[None, :]
    kern = 2.0 * ricker_d1(arg, freq, t0) / np.sqrt(den) + 2.0 * ricker(arg, freq, t0) / den ** 1.5
    vr   = kern.sum(axis=1) * (ymax / ny) / (2.0 * np.pi * rho * alpha ** 3)
    return vr * dx / r, vr * dz / r


## ---- E1: lamb's problem ----------------------------------------------------

HALF = (1732.0, 1000.0, 2000.0)             # alpha, beta, rho of the half-space


def lamb_run(h, dx, dt, recs, freq, t0, tw, order=4, source='fz'):
    '''the tool on the half-space: a force on the surface at x = 200
    m, both components at surface receivers. [comp][rec][nt].'''
    al, be, rh = HALF
    nx, nz = int(round(800.0 / dx)) + 1, int(round(400.0 / dx)) + 1
    nt = int(round(tw / dt)) + 1
    g, err = h.gather([h.wavelet(nt, dt, freq, t0),
                       f'vp={h.model(np.full((nx, nz), al), dx, dx)}',
                       f'vs={h.model(np.full((nx, nz), be), dx, dx)}',
                       f'den={h.model(np.full((nx, nz), rh), dx, dx)}',
                       f'recs={h.table(recs)}', 'sx=200', 'sz=0', 'comp=both',
                       f'order={order}', f'source={source}'])
    return g, dt * np.arange(nt), err


def test_e1(h):
    al, be, rh = HALF
    freq, t0   = 10.0, 0.15
    recs       = [(400.0, 0.0), (500.0, 0.0), (600.0, 0.0)]
    ## a 10 Hz ricker reaches 27.6 Hz: 36 m of S wavelength, 36 points at 1 m
    worst = {}
    for dx, dt in ((1.0, 2.5e-4), (2.0, 5e-4)):
        g, t, err = lamb_run(h, dx, dt, recs, freq, t0, 0.8)
        e = []
        for i, (x, _) in enumerate(recs):
            rx, rz = lamb_surface(t, x - 200.0, al, be, rh, freq, t0)
            e.append((peak(g[0, i] - rx) / peak(rx), peak(g[1, i] - rz) / peak(rz)))
            if dx == 1.0:
                for comp, v in zip(('vx', 'vz'), e[-1]):
                    check(f'E1 {comp} at {x - 200.0:.0f} m against lamb\'s solution',
                          v < TOL_E1, f'{v:.3e} of the peak, gate {TOL_E1:g}')
        worst[dx] = e
        if dx == 1.0:
            check('E1 runs without a dispersion line', 'dispersion' not in err, err)
    ## a horizontal force on the surface, read vertically: by
    ## reciprocity it is the vertical force read horizontally at the
    ## mirrored offset, which is lamb's vx with its sign turned. this
    ## holds the other source, and its weight on the surface row, to
    ## the closed form
    g, t, _ = lamb_run(h, 1.0, 2.5e-4, recs, freq, t0, 0.8, source='fx')
    for i, (x, _) in enumerate(recs):
        rx, _ = lamb_surface(t, x - 200.0, al, be, rh, freq, t0)
        v = peak(g[1, i] + rx) / peak(rx)
        check(f'E1 a horizontal force read as vz at {x - 200.0:.0f} m is lamb\'s vx, turned',
              v < TOL_E1, f'{v:.3e} of the peak, gate {TOL_E1:g}')
    fine   = max(max(v) for v in worst[1.0])
    coarse = max(max(v) for v in worst[2.0])
    rate   = np.log2(coarse / fine)
    check('E1 the error falls as the square of the grid spacing',
          1.5 < rate < 2.5, f'order {rate:.2f} from {coarse:.3e} and {fine:.3e}')
    note('E1: against lamb\'s solution, of the peak (vx, vz) at 200, 300, 400 m: ' +
         ' '.join(f'({a:.3f}, {b:.3f})' for a, b in worst[1.0]) +
         f' at 36 points per shortest S wavelength (gate {TOL_E1:g}); ' +
         ' '.join(f'({a:.3f}, {b:.3f})' for a, b in worst[2.0]) +
         f' at 18; order {rate:.2f} in the spacing')


## ---- E2: a layer over a half-space ------------------------------------------

LAYERS = [(1400.0, 800.0, 1800.0, 100.0), (2600.0, 1500.0, 2300.0, None)]


def test_e2(h):
    freq, t0 = 8.0, 0.19
    recs     = [(400.0, 0.0), (500.0, 0.0), (600.0, 0.0)]
    dx, dt   = 1.0, 2e-4
    jt       = 10
    tr       = jt * dt * np.arange(601)                     # 1.2 s at 2 ms
    rx, rz   = layered_surface(tr, [x - 200.0 for x, _ in recs], LAYERS, freq, t0)
    nx, nz   = 901, 501
    z        = dx * np.arange(nz)

    def mod(i):
        return np.where(z[None, :] < LAYERS[0][3], LAYERS[0][i], LAYERS[1][i]) * np.ones((nx, 1))

    g, _ = h.gather([h.wavelet((len(tr) - 1) * jt + 1, dt, freq, t0),
                     f'vp={h.model(mod(0), dx, dx)}', f'vs={h.model(mod(1), dx, dx)}',
                     f'den={h.model(mod(2), dx, dx)}', f'recs={h.table(recs)}',
                     'sx=200', 'sz=0', 'comp=both', f'jt={jt}'])
    out = []
    for i, (x, _) in enumerate(recs):
        ex, ez = peak(g[0, i] - rx[i]) / peak(rx[i]), peak(g[1, i] - rz[i]) / peak(rz[i])
        out.append((ex, ez))
        check(f'E2 vx at {x - 200.0:.0f} m against the reflectivity reference',
              ex < TOL_E2, f'{ex:.3e} of the peak, gate {TOL_E2:g}')
        check(f'E2 vz at {x - 200.0:.0f} m against the reflectivity reference',
              ez < TOL_E2, f'{ez:.3e} of the peak, gate {TOL_E2:g}')
    ## the layer matters: the same receivers on the half-space alone
    ## are far from these traces, so the gate would catch a model that
    ## lost its layer
    hx, hz = layered_surface(tr, [x - 200.0 for x, _ in recs], [LAYERS[0][:3] + (None,)],
                             freq, t0)
    check('E2 the layered traces are not the half-space ones',
          peak(hz[2] / peak(hz[2]) - rz[2] / peak(rz[2])) > 0.2)
    note('E2: against the reflectivity reference, of the peak (vx, vz) at 200, 300, '
         '400 m: ' + ' '.join(f'({a:.3f}, {b:.3f})' for a, b in out) +
         f' (gate {TOL_E2:g})')


## ---- E3: the references against each other ---------------------------------

def test_e3(h):
    al, be, rh = HALF
    freq, t0   = 10.0, 0.15
    t          = 1e-3 * np.arange(900)
    worst      = 0.0
    for x in (200.0, 400.0):
        cx, cz = lamb_surface(t, x, al, be, rh, freq, t0)
        dx, dz = layered_surface(t, [x], [(al, be, rh, None)], freq, t0)
        ex, ez = peak(cx - dx[0]) / peak(cx), peak(cz - dz[0]) / peak(cz)
        worst  = max(worst, ex, ez)
        check(f'E3 the two references agree on vx at {x:.0f} m', ex < TOL_E3, f'{ex:.3e}')
        check(f'E3 the two references agree on vz at {x:.0f} m', ez < TOL_E3, f'{ez:.3e}')
    note(f'E3: cagniard against discrete wavenumber on a half-space, {worst:.2e} of '
         f'the peak (gate {TOL_E3:g})')


## ---- E4: reciprocity ---------------------------------------------------------

def hetero_model(nx, nz, dx):
    '''a dipping interface and an inclusion, contrasts in vp, vs, rho.'''
    x, z = np.meshgrid(dx * np.arange(nx), dx * np.arange(nz), indexing='ij')
    vp   = np.full((nx, nz), 1800.0)
    vs   = np.full((nx, nz), 900.0)
    rho  = np.full((nx, nz), 1900.0)
    deep = z > 260.0 + 0.2 * x
    vp[deep], vs[deep], rho[deep] = 3000.0, 1700.0, 2300.0
    ball = (x - 300.0) ** 2 + (z - 180.0) ** 2 < 50.0 ** 2
    vp[ball], vs[ball], rho[ball] = 4000.0, 2300.0, 2700.0
    return vp, vs, rho


def test_e4(h):
    dx          = 5.0
    vp, vs, rho = hetero_model(141, 101, dx)
    files       = [f'vp={h.model(vp, dx, dx)}', f'vs={h.model(vs, dx, dx)}',
                   f'den={h.model(rho, dx, dx)}']
    wav         = h.wavelet(1601, 5e-4, 8.0, 0.19)
    out         = {}
    for label, free, a, b, tol in (('away from a free surface', 'n', (153.7, 121.2), (521.9, 383.4), TOL_E4),
                                   ('with a point on the free surface', 'y', (150.0, 0.0), (521.9, 383.4), TOL_E4F)):
        base = [wav] + files + [f'free={free}']
        ab, _ = h.gather(base + ['source=fx', f'sx={a[0]}', f'sz={a[1]}', 'comp=vz',
                                 f'recs={h.table([b])}'])
        ba, _ = h.gather(base + ['source=fz', f'sx={b[0]}', f'sz={b[1]}', 'comp=vx',
                                 f'recs={h.table([a])}'])
        e = peak(ab - ba) / peak(ab)
        out[label] = e
        check(f'E4 reciprocity {label}', e < tol, f'{e:.3e} of the peak, gate {tol:g}')
    note('E4: fx read as vz against fz read as vx, swapped: ' +
         ', '.join(f'{k} {v:.2e}' for k, v in out.items()) +
         f' of the peak (gates {TOL_E4:g} and {TOL_E4F:g})')


## ---- E5: the stability limit ---------------------------------------------------

def taylor_coef(order):
    '''the staggered first-derivative weights of a given even order.'''
    m   = order // 2
    odd = 2.0 * np.arange(1, m + 1) - 1.0
    a   = np.array([odd ** (2 * k + 1) for k in range(m)])
    rhs = np.zeros(m)
    rhs[0] = 1.0
    return np.linalg.solve(a, rhs)


def bounded(g):
    '''a record that has not grown: finite, and in its last quarter
    within ten times its largest before.'''
    n = g.shape[-1]
    return bool(np.isfinite(g).all()) and \
        peak(g[..., 3 * n // 4:]) <= 10.0 * peak(g[..., :3 * n // 4])


def test_e5(h):
    al, be, rh = HALF
    dx, dz     = 10.0, 8.0
    files      = [f'vp={h.model(np.full((61, 51), al), dx, dz)}',
                  f'vs={h.model(np.full((61, 51), be), dx, dz)}',
                  f'recs={h.table([(410.0, 240.0), (150.0, 0.0)])}', 'sx=300', 'sz=0',
                  'comp=both']
    for order in (2, 4, 8):
        lim = 1.0 / (al * np.abs(taylor_coef(order)).sum() * np.sqrt(dx ** -2 + dz ** -2))
        for extra in (['free=y'], ['free=y', 'npml=0'], ['free=n']):
            g, _ = h.gather([h.wavelet(5001, 0.99 * lim, 12.0, 0.125)] + files +
                            [f'order={order}'] + extra)
            check(f'E5 order={order} {" ".join(extra)} stays bounded 1 percent under the limit',
                  bounded(g), f'peak {peak(g):.3e}, last quarter {peak(g[..., 3750:]):.3e}')
        out = h.name('refused')
        p   = h.run([h.wavelet(101, 1.001 * lim, 12.0, 0.125)] + files +
                    [f'order={order}', f'out={out}'], expect_fail=True)
        msg = p.stderr.decode()
        said = float(msg.split('stability limit ')[1].split(' s')[0]) if 'stability limit ' in msg else 0.0
        check(f'E5 order={order} is refused 0.1 percent over the limit, which it names',
              p.returncode != 0 and abs(said / lim - 1.0) < 1e-5,
              f'says {said!r}, this file computes {lim!r}; {msg}')
        check(f'E5 order={order} the refusal leaves no output', not (h.work / out).exists())
    ## the heterogeneous model: just under the limit the tool states
    vp, vs, rho = hetero_model(141, 101, 5.0)
    het = [f'vp={h.model(vp, 5.0, 5.0)}', f'vs={h.model(vs, 5.0, 5.0)}',
           f'den={h.model(rho, 5.0, 5.0)}', f'recs={h.table([(521.9, 383.4), (150.0, 0.0)])}',
           'sx=300', 'sz=0', 'comp=both']
    p    = h.run([h.wavelet(101, 0.01, 8.0, 0.19)] + het + [f'out={h.name("refused")}'],
                 expect_fail=True)
    msg  = p.stderr.decode()
    said = float(msg.split('stability limit ')[1].split(' s')[0])
    homo = 1.0 / (4000.0 * np.abs(taylor_coef(4)).sum() * np.sqrt(2.0 / 25.0))
    check('E5 the heterogeneous limit is at or under the fastest velocity\'s own',
          said <= homo * (1.0 + 1e-6), f'says {said!r}, the homogeneous limit is {homo!r}')
    g, _ = h.gather([h.wavelet(6001, 0.99 * said, 8.0, 0.19)] + het)
    check('E5 the heterogeneous model stays bounded 1 percent under its limit', bounded(g),
          f'peak {peak(g):.3e}')
    note(f'E5: bounded under the limit and refused over it, order 2, 4 and 8; the '
         f'heterogeneous model\'s limit is {said / homo:.3f} of its fastest velocity\'s')


## ---- E6: the loop is linear and time-invariant ---------------------------------

def test_e6(h):
    vp, vs, rho = hetero_model(101, 81, 5.0)
    files  = [f'vp={h.model(vp, 5.0, 5.0)}', f'vs={h.model(vs, 5.0, 5.0)}',
              f'den={h.model(rho, 5.0, 5.0)}',
              f'recs={h.table([(400.0, 0.0), (233.3, 144.4), (100.0, 300.0)])}', 'order=6']
    nt, dt = 1001, 5e-4
    t      = dt * np.arange(nt)
    q1     = ricker(t, 10.0, 0.15)
    q2     = ricker(t, 16.0, 0.10)
    q1[0]  = 0.0
    s1, s2 = (153.7, 0.0), (311.0, 80.0)
    one    = [f'sx={s1[0]}', f'sz={s1[1]}', 'comp=both']
    g1, _  = h.gather([h.traces(q1, dt)] + files + one)
    g2, _  = h.gather([h.traces(q2, dt)] + files + one)
    g12, _ = h.gather([h.traces(2.0 * q1 - 3.0 * q2, dt)] + files + one)
    e = peak(g12 - (2.0 * g1 - 3.0 * g2)) / peak(g12)
    check('E6 the gather is linear in the wavelet', e < TOL_E6, f'{e:.3e}')
    gb, _   = h.gather([h.traces(q2, dt)] + files + [f'sx={s2[0]}', f'sz={s2[1]}', 'comp=both'])
    both, _ = h.gather([h.traces(np.array([q1, q2]), dt)] + files +
                       [f'srcs={h.table([s1, s2])}', 'comp=both'])
    e2 = peak(both - (g1 + gb)) / peak(both)
    check('E6 two sources give the sum of the single-source gathers', e2 < TOL_E6, f'{e2:.3e}')
    k      = 29
    gl, _  = h.gather([h.traces(np.concatenate([np.zeros(k), q1[:-k]]), dt)] + files + one)
    check('E6 a wavelet delayed by k samples delays the gather by k samples',
          np.array_equal(gl[..., k:], g1[..., :-k]) and not gl[..., :k].any())
    gj, _  = h.gather([h.traces(q1, dt)] + files + one + ['jt=5'])
    check('E6 jt= keeps every jt-th sample exactly', np.array_equal(gj, g1[..., ::5]))
    ## comp=both is comp=vx and comp=vz, side by side
    gx, _  = h.gather([h.traces(q1, dt)] + files + one[:2] + ['comp=vx'])
    gz, _  = h.gather([h.traces(q1, dt)] + files + one[:2] + ['comp=vz'])
    gd, _  = h.gather([h.traces(q1, dt)] + files + one[:2])
    check('E6 comp=both is vx then vz', g1.shape == (2, 3, nt) and
          np.array_equal(g1[0], gx) and np.array_equal(g1[1], gz))
    check('E6 comp=vz is the default', np.array_equal(gd, gz))
    check('E6 the two components differ', peak(gx - gz) > 0.1 * peak(gz))
    note(f'E6: linear to {max(e, e2):.1e} of the peak (gate {TOL_E6:g}); a delay, jt= '
         f'and the components are exact')


## ---- E7: the refusals -----------------------------------------------------------

def test_e7(h):
    al, be, _ = HALF
    dx   = 10.0
    vp   = h.model(np.full((41, 31), al), dx, dx)
    vs   = h.model(np.full((41, 31), be), dx, dx)
    recs = h.table([(100.0, 0.0)])
    wav  = h.wavelet(201, 1e-3, 12.0, 0.125)
    ok   = [wav, f'vp={vp}', f'vs={vs}', f'recs={recs}', 'sx=200', 'sz=0']
    zero = np.full((41, 31), be)
    zero[5, 5] = 0.0
    cases = [
        ('no vs=',                [wav, f'vp={vp}', f'recs={recs}', 'sx=200', 'sz=0'],          'vp= and vs= must be given'),
        ('no recs=',              [wav, f'vp={vp}', f'vs={vs}', 'sx=200', 'sz=0'],               'recs= must be given'),
        ('no source',             [wav, f'vp={vp}', f'vs={vs}', f'recs={recs}'],                 'the source is srcs='),
        ('a source it does not know', ok + ['source=fy'],                                        'source=fy is not one of fz, fx, or explosion'),
        ('an explosion on the free surface', ok + ['source=explosion'],                          'source 1, an explosion at z=0, is above the first row of the grid under the free surface, z=10'),
        ('an explosion above the first row', [wav, f'vp={vp}', f'vs={vs}', f'recs={recs}', 'sx=200', 'sz=9', 'source=explosion'], 'source 1, an explosion at z=9, is above the first row'),
        ('a component it does not know', ok + ['comp=vz,q'],                                     'comp=vz,q must be both, or a comma list of vx, vz, p, sxx, szz and sxz'),
        ('a component twice',     ok + ['comp=p,vz,p'],                                          'comp=p,vz,p names p twice'),
        ('p above the first row under the surface', ok + ['comp=p'],                             'receiver 1 at z=0 reads p, sxx or szz and is above the first row of the grid under the free surface, z=10'),
        ('vs at vp',              [wav, f'vp={vp}', f'vs={vp}', f'recs={recs}', 'sx=200', 'sz=0'], 'vs= is not below vp= at sample 1 of axis 1 and 1 of axis 2'),
        ('a fluid',               [wav, f'vp={vp}', f'vs={h.model(zero, dx, dx)}', f'recs={recs}', 'sx=200', 'sz=0'], 'vs= holds a value that is not positive and finite, at sample 6 of axis 1 and 6 of axis 2'),
        ('vs on another grid',    [wav, f'vp={vp}', f'vs={h.model(np.full((41, 31), be), dx, 5.0)}', f'recs={recs}', 'sx=200', 'sz=0'], 'vs= must have the shape and the sampling of vp='),
        ('an odd order',          ok + ['order=3'],                                              'order=3 must be even'),
        ('a source outside',      [wav, f'vp={vp}', f'vs={vs}', f'recs={recs}', 'sx=200', 'sz=-5'], 'source 1 at x=200 z=-5 is outside the model'),
        ('a receiver outside',    [wav, f'vp={vp}', f'vs={vs}', f'recs={h.table([(500.0, 0.0)])}', 'sx=200', 'sz=0'], 'receiver 1 at x=500 z=0 is outside the model'),
        ('a model too small for the order', [wav, f'vp={h.model(np.full((41, 8), al), dx, dx)}', f'vs={h.model(np.full((41, 8), be), dx, dx)}', f'recs={recs}', 'sx=200', 'sz=0', 'order=8'], 'order=8 needs at least 9 on each axis'),
        ('a wavelet of zeros',    [h.traces(np.zeros((1, 50)), 1e-3)] + ok[1:],                  'the wavelet is all zeros'),
        ('a run past mem=',       ok + ['mem=1e-6'],                                             'more than the'),
    ]
    for name, args, want in cases:
        out = h.name('refused')
        p   = h.run(args + [f'out={out}'], expect_fail=True)
        msg = p.stderr.decode()
        check(f'E7 {name} is refused', p.returncode != 0 and want in msg,
              f'exit {p.returncode}, stderr: {msg}')
        check(f'E7 {name} leaves no output', not (h.work / out).exists())
    ## the dispersion line names the S wavelength
    _, err = h.gather([h.wavelet(401, 1e-3, 30.0, 0.05)] + ok[1:])
    check('E7 a coarse grid is warned of, at the S wavelength',
          'points per shortest S wavelength' in err, err)
    ## without a free surface the top row is a row like another
    g, _ = h.gather(ok + ['source=explosion', 'free=n'])
    check('E7 an explosion on the top row runs when the top is not free', peak(g) > 0.0)
    note(f'E7: {len(cases)} refusals, each with its message and no output left')


## ---- E8: the explosion ---------------------------------------------------------

def explosion_run(h, dx, dt, src, recs, freq, t0, tw, size, free):
    '''the tool on the half-space's medium, an explosion at src, both
    components at recs. [comp][rec][nt].'''
    al, be, rh = HALF
    nx, nz = int(round(size[0] / dx)) + 1, int(round(size[1] / dx)) + 1
    nt = int(round(tw / dt)) + 1
    g, _ = h.gather([h.wavelet(nt, dt, freq, t0),
                     f'vp={h.model(np.full((nx, nz), al), dx, dx)}',
                     f'vs={h.model(np.full((nx, nz), be), dx, dx)}',
                     f'den={h.model(np.full((nx, nz), rh), dx, dx)}',
                     f'recs={h.table(recs)}', f'sx={src[0]}', f'sz={src[1]}', 'comp=both',
                     'source=explosion', f'free={free}'])
    return g, dt * np.arange(nt)


def test_e8(h):
    al, be, rh = HALF
    freq, t0   = 10.0, 0.15
    ## the two references of the buried explosion, one against the other
    t     = 1e-3 * np.arange(900)
    refs  = 0.0
    for x, depth in ((200.0, 50.0), (400.0, 2.5), (300.0, 150.0)):
        cx, cz = garvin_surface(t, x, depth, al, be, rh, freq, t0)
        dx, dz = layered_explosion(t, [x], depth, [(al, be, rh, None)], freq, t0)
        ex, ez = peak(cx - dx[0]) / peak(cx), peak(cz - dz[0]) / peak(cz)
        refs   = max(refs, ex, ez)
        check(f'E8 the two references agree at {x:.0f} m from an explosion {depth:g} m deep',
              max(ex, ez) < TOL_E3, f'vx {ex:.3e}, vz {ez:.3e}')
    ## a whole space: the source's size, sign and timing, away from any
    ## surface. the source is between nodes on both axes
    src   = (300.7, 299.1)
    recs  = [(450.3, 300.0), (300.0, 420.7), (391.1, 205.5)]
    g, t  = explosion_run(h, 2.0, 5e-4, src, recs, freq, t0, 0.6, (600.0, 600.0), 'n')
    whole = 0.0
    for i, (x, z) in enumerate(recs):
        rx, rz = explosion_whole(t, x - src[0], z - src[1], al, rh, freq, t0)
        scale  = max(peak(rx), peak(rz))
        e      = max(peak(g[0, i] - rx), peak(g[1, i] - rz)) / scale
        whole  = max(whole, e)
        check(f'E8 an explosion in a whole space at ({x - src[0]:.1f}, {z - src[1]:.1f}) m '
              f'against the closed form', e < TOL_E8W, f'{e:.3e} of the peak, gate {TOL_E8W:g}')
    ## garvin's problem: on the first row under the surface, between
    ## that row and the next (where the table is one-sided), a little
    ## deeper, and deep
    recs  = [(400.0, 0.0), (500.0, 0.0), (600.0, 0.0)]
    worst = {}
    for dx, dt, depths in ((1.0, 2.5e-4, (1.0, 1.5, 3.0, 100.0)), (2.0, 5e-4, (3.0,))):
        for depth in depths:
            g, t = explosion_run(h, dx, dt, (200.0, depth), recs, freq, t0, 0.8,
                                 (800.0, 400.0), 'y')
            e = []
            for i, (x, _) in enumerate(recs):
                rx, rz = garvin_surface(t, x - 200.0, depth, al, be, rh, freq, t0)
                e.append((peak(g[0, i] - rx) / peak(rx), peak(g[1, i] - rz) / peak(rz)))
                if dx == 1.0:
                    for comp, v in zip(('vx', 'vz'), e[-1]):
                        check(f'E8 {comp} at {x - 200.0:.0f} m from an explosion {depth:g} m '
                              f'deep against garvin\'s solution', v < TOL_E8,
                              f'{v:.3e} of the peak, gate {TOL_E8:g}')
            worst[(dx, depth)] = max(max(v) for v in e)
    rate = np.log2(worst[(2.0, 3.0)] / worst[(1.0, 3.0)])
    check('E8 the error falls as the square of the grid spacing',
          1.5 < rate < 2.5, f'order {rate:.2f} from {worst[(2.0, 3.0)]:.3e} and '
          f'{worst[(1.0, 3.0)]:.3e}')
    note(f'E8: the explosion\'s references agree to {refs:.1e} of the peak (gate {TOL_E3:g}); '
         f'a whole space {whole:.1e} (gate {TOL_E8W:g}); against garvin\'s solution at 36 '
         f'points per shortest S wavelength, the worst of vx and vz at 200 to 400 m: ' +
         ', '.join(f'{worst[(1.0, d)]:.4f} at {d:g} m deep' for d in (1.0, 1.5, 3.0, 100.0)) +
         f' (gate {TOL_E8:g}); order {rate:.2f} in the spacing')


## ---- E10: pressure and stress receivers ------------------------------------------

def moment(t, freq, t0):
    '''the moment whose rate is the ricker: (t - t0) exp(-(pi f (t - t0))^2).'''
    return (t - t0) * np.exp(-(np.pi * freq * (t - t0)) ** 2)


def gm_derivs(t, r, alpha, freq, t0, nq=1200):
    '''d/dr and d2/dr2 of [G * M](r, t), G the acoustic gates' 2-D
    green's function with its 1 / 2 pi, M the moment. with t = r /
    alpha + y^2 + (the moment's time) the root goes,

        [G * M] = (1 / 2 pi) int_0^Y 2 M(t - r/alpha - y^2) / sqrt(y^2 + 2 r/alpha) dy,

    and the derivatives in r are taken under the integral; the end
    point's terms carry the moment's start, which is nil.'''
    x, w = np.polynomial.legendre.leggauss(nq)
    tau  = np.maximum(t - r / alpha, 0.0)
    ymax = np.sqrt(tau)[:, None]
    y    = 0.5 * ymax * (x[None, :] + 1.0)
    s    = tau[:, None] - y * y
    d    = y * y + 2.0 * r / alpha
    m0, m1, m2 = moment(s, freq, t0), ricker(s, freq, t0), ricker_d1(s, freq, t0)
    f1 = 2.0 * (-m1 / np.sqrt(d) - m0 / d ** 1.5) / alpha
    f2 = 2.0 * (m2 / np.sqrt(d) + 2.0 * m1 / d ** 1.5 + 3.0 * m0 / d ** 2.5) / alpha ** 2
    scale = 0.5 * ymax[:, 0] / (2.0 * np.pi)
    return scale * (f1 * w[None, :]).sum(axis=1), scale * (f2 * w[None, :]).sum(axis=1)


def explosion_stress(t, dx, dz, alpha, beta, rho, freq, t0):
    '''p, sxx, szz and sxz at (dx, dz) from a line explosion in a
    whole space, its moment rate a ricker (spec sect. 8, E10): the
    potential phi = -[G * M] / (rho alpha^2), the strains its second
    derivatives, hooke's law, and p = -(sxx + szz) / 2.'''
    r        = np.hypot(dx, dz)
    g1, g2   = gm_derivs(t, r, alpha, freq, t0)
    pr, prr  = -g1 / (rho * alpha ** 2), -g2 / (rho * alpha ** 2)
    pxx      = prr * dx * dx / r ** 2 + pr * dz * dz / r ** 3
    pzz      = prr * dz * dz / r ** 2 + pr * dx * dx / r ** 3
    pxz      = (prr - pr / r) * dx * dz / r ** 2
    mu       = rho * beta ** 2
    lam      = rho * alpha ** 2 - 2.0 * mu
    sxx      = (lam + 2.0 * mu) * pxx + lam * pzz
    szz      = lam * pxx + (lam + 2.0 * mu) * pzz
    return -0.5 * (sxx + szz), sxx, szz, 2.0 * mu * pxz


def three_mean(g):
    '''(g[n-1] + 2 g[n] + g[n+1]) / 4 for n up to the last but one,
    g[-1] = 0: the two time means of spec sect. 3 and 4 (E10).'''
    before = np.concatenate([np.zeros(g.shape[:-1] + (1,)), g[..., :-2]], axis=-1)
    return 0.25 * (before + 2.0 * g[..., :-1] + g[..., 1:])


def e10_whole_fixture(h, comp):
    '''E8's whole space, an explosion between nodes, oblique receivers.'''
    al, be, rh = HALF
    nx = nz = 301
    src  = (300.7, 299.1)
    recs = [(450.3, 380.0), (231.1, 420.7), (391.1, 205.5)]
    args = [h.wavelet(1201, 5e-4, 10.0, 0.15),
            f'vp={h.model(np.full((nx, nz), al), 2.0, 2.0)}',
            f'vs={h.model(np.full((nx, nz), be), 2.0, 2.0)}',
            f'den={h.model(np.full((nx, nz), rh), 2.0, 2.0)}',
            f'recs={h.table(recs)}', f'sx={src[0]}', f'sz={src[1]}',
            'source=explosion', 'free=n', f'comp={comp}']
    return args, src, recs


def e10_mixed_fixture(h, order, free):
    '''E4's heterogeneous model; a in the background's homogeneous
    patch, b in the deep layer, or on the surface under a free one.'''
    vp, vs, rho = hetero_model(141, 101, 5.0)
    a  = (153.7, 121.2)
    b  = (521.9, 0.0) if free else (521.9, 383.4)
    lm = 1900.0 * (1800.0 ** 2 - 900.0 ** 2)
    base = [h.wavelet(1601, 5e-4, 8.0, 0.19), f'vp={h.model(vp, 5.0, 5.0)}',
            f'vs={h.model(vs, 5.0, 5.0)}', f'den={h.model(rho, 5.0, 5.0)}',
            f'order={order}', f'free={"y" if free else "n"}']
    return base, a, b, lm


def test_e10(h):
    al, be, rh = HALF
    ## an explosion in a whole space read as p and the three stresses
    args, src, recs = e10_whole_fixture(h, 'p,sxx,szz,sxz')
    g, _  = h.gather(args)
    t     = 5e-4 * np.arange(1201)
    worst = 0.0
    for i, (x, z) in enumerate(recs):
        refs = explosion_stress(t, x - src[0], z - src[1], al, be, rh, 10.0, 0.15)
        for k, name in enumerate(('p', 'sxx', 'szz', 'sxz')):
            e = peak(g[k, i] - refs[k]) / peak(refs[k])
            worst = max(worst, e)
            check(f'E10 {name} of an explosion in a whole space at '
                  f'({x - src[0]:.1f}, {z - src[1]:.1f}) m against the closed form',
                  e < TOL_E8W, f'{e:.3e} of the peak, gate {TOL_E8W:g}')
    note(f'E10: an explosion in a whole space read as p and the three stresses, '
         f'{worst:.1e} of each trace\'s peak (gate {TOL_E8W:g})')

    ## reciprocity between an explosion and a force
    out = {}
    for order, free in ((4, False), (8, False), (8, True)):
        base, a, b, lm = e10_mixed_fixture(h, order, free)
        tol   = TOL_E4F if free else TOL_E4
        where = ', b on the free surface' if free else ''
        for comp, force in (('vz', 'fz'), ('vx', 'fx')):
            if free and comp == 'vx':
                continue
            g1, _ = h.gather(base + ['source=explosion', f'sx={a[0]}', f'sz={a[1]}',
                                     f'recs={h.table([b])}', f'comp={comp}'])
            g2, _ = h.gather(base + [f'source={force}', f'sx={b[0]}', f'sz={b[1]}',
                                     f'recs={h.table([a])}', 'comp=p'])
            e = peak(g2[..., :-1] + lm * three_mean(g1)) / peak(g2)
            out[f'order {order}{where}, {comp}'] = e
            check(f'E10 order={order}{where}: an explosion read as {comp} is a force {force} '
                  f'read as p, by lambda + mu and the three-sample mean', e < tol,
                  f'differ by {e:.3e} of the peak, gate {tol:g}')
    note('E10: an explosion read as v against a force read as p: ' +
         ', '.join(f'{k} {v:.1e}' for k, v in out.items()) +
         f' of the peak (gates {TOL_E4:g} and {TOL_E4F:g})')

    ## the components side by side
    base, a, b, _ = e10_mixed_fixture(h, 6, True)
    one  = base + ['source=explosion', f'sx={a[0]}', f'sz={a[1]}',
                   f'recs={h.table([(521.9, 383.4), (333.3, 44.4)])}']
    names = ('vx', 'vz', 'p', 'sxx', 'szz', 'sxz')
    all6, _ = h.gather(one + ['comp=' + ','.join(names)])
    each = [h.gather(one + [f'comp={k}'])[0] for k in names]
    check('E10 the six components side by side are the six single runs, bit for bit',
          all(np.array_equal(all6[k], each[k]) for k in range(6)))
    both, _ = h.gather(one + ['comp=both'])
    check('E10 both is vx,vz, bit for bit', np.array_equal(both, all6[:2]))
    e = peak(all6[2] + 0.5 * (all6[3] + all6[4])) / peak(all6[2])
    check('E10 p is -(sxx + szz) / 2 of the same run', e < TOL_E10P,
          f'{e:.3e} of its peak, gate {TOL_E10P:g}')
    note(f'E10: the six components side by side bit for bit; p against '
         f'-(sxx + szz) / 2 {e:.1e} of its peak (gate {TOL_E10P:g})')


## ---- E11: wavefield snapshots ---------------------------------------------------

def e11_run(h, comp, free, extra, nx=61, nz=41, dx=10.0):
    '''E4's model on a coarser grid, an explosion, receivers on the
    component's points and its snapshots: the gather, the snapshots
    [snap][x][z], the header text, the receivers' indices in the
    snapshot, and (top, hz, hx): the rows it starts under a free
    surface and whether it lies on half points along z and x.'''
    vp, vs, rho = hetero_model(nx, nz, dx)
    hx  = comp in ('vx', 'sxz')
    hz  = comp in ('vz', 'sxz')
    top = 1 if free and comp in ('p', 'sxx', 'szz') else 0
    sx, sz = 0.5 * dx * hx, 0.5 * dx * hz + top * dx
    pts  = [(sx + 20 * dx, sz + 15 * dx), (sx, sz + 9 * dx),
            (sx + 7 * dx, sz + (nz - 2 - top - hz) * dx), (sx + 31 * dx, sz),
            (sx + 44 * dx, sz + dx)]
    snap = h.name('snap')
    args = [h.wavelet(601, 5e-4, 10.0, 0.15), f'vp={h.model(vp, dx, dx)}',
            f'vs={h.model(vs, dx, dx)}', f'den={h.model(rho, dx, dx)}', 'sx=203.7',
            'sz=151.2', 'source=explosion', f'recs={h.table(pts)}', f'comp={comp}',
            f'snapcomp={comp}', f'free={"y" if free else "n"}', 'order=6'] + extra
    g, _ = h.gather(args + [f'snapout={snap}'])
    with h.rsf.open(h.work / snap) as f:
        sn = np.array(f.array, dtype='=f4').reshape(f.shape)
    text = (h.work / snap).read_bytes().split(b'\x0c')[0].decode(errors='replace')
    idx  = [(int(round((x - sx) / dx)), int(round((z - sz) / dx))) for x, z in pts]
    return args, np.asarray(g, dtype='=f4'), sn, text, idx, (top, hz, hx)


def test_e11(h):
    for comp in ('vx', 'vz', 'p', 'sxx', 'szz', 'sxz'):
        for free in (False, True):
            where = ' under a free surface' if free else ''
            args, g, sn, text, idx, (top, hz, hx) = e11_run(h, comp, free, ['jt=3', 'jsnap=3'])
            same = all(np.array_equal(g[i], sn[:, i2, i1]) for i, (i2, i1) in enumerate(idx))
            check(f'E11 {comp}{where}: each receiver is the snapshots at its point, to the bit',
                  same and sn.shape[0] == g.shape[-1],
                  f'shapes {g.shape} {sn.shape}; ' + ', '.join(
                      f'{peak(g[i] - sn[:, i2, i1]):.2e}' for i, (i2, i1) in enumerate(idx)))
            want = [f'n1={41 - top - hz}', f'n2={61 - hx}', 'n3=201', 'd3=0.0015',
                    f'o1={10 * top + 5 * hz:g}', f'o2={5 * hx:g}',
                    f'elastic2d_snapcomp="{comp}"']
            check(f'E11 {comp}{where}: the snapshot file\'s axes',
                  all(w in text for w in want), f'want {want}; {text}')
            plain, _ = h.gather([a for a in args if not a.startswith('snapcomp=')])
            check(f'E11 {comp}{where}: snapout= leaves the gather as it was, bit for bit',
                  np.array_equal(np.asarray(plain, dtype='=f4'), g))
        args, g, sn, _, idx, _ = e11_run(h, comp, True, ['jt=1', 'jsnap=4'])
        check(f'E11 {comp}: jsnap=4 takes every fourth sample of the full trace, bit for bit',
              all(np.array_equal(g[i][::4], sn[:, i2, i1]) for i, (i2, i1) in enumerate(idx)))
    base = [a for a in e11_run(h, 'p', False, [])[0] if not a.startswith('snapcomp=')]
    for name, extra, want in (('a component it does not have', ['snapcomp=q'],
                               'snapcomp=q is not one of vz, vx, p, sxx, szz, or sxz'),
                              ('jsnap= under 1', ['jsnap=0'], 'jsnap=0 must be at least 1')):
        out  = h.name('refused')
        snap = h.name('snap')
        p    = h.run(base + extra + [f'snapout={snap}', f'out={out}'], expect_fail=True)
        msg  = p.stderr.decode()
        check(f'E11 {name} is refused', p.returncode != 0 and want in msg, msg)
        check(f'E11 {name} leaves no output', not (h.work / out).exists() and
              not (h.work / snap).exists())
    note('E11: every receiver on a grid point is the snapshots there, to the bit, for '
         'the six components, with and without the free surface; jsnap= apart from jt=, '
         'the axes, the gather unchanged, the refusals')


## ---- E9: the device story, and the cpu/gpu agreement gate ------------------

def test_device(h):
    '''the notices of the core's device story, on whatever this build
    and this machine are.'''
    base = h.speck()
    cpu  = h.name('dev')
    r    = h.run(base + [f'out={cpu}', 'pack=y', 'device=cpu'], expect_fail=True)
    check('E9 device=cpu runs and says nothing',
          r.returncode == 0 and r.stderr.decode().strip() == '', r.stderr.decode())
    auto = h.name('dev')
    r    = h.run(base + [f'out={auto}', 'pack=y', 'device=auto'], expect_fail=True)
    err  = r.stderr.decode().strip().splitlines()
    if h.card:
        check('E9 device=auto takes the card and says nothing',
              r.returncode == 0 and err == [], '\n'.join(err))
    else:
        want = 'elastic2d: device=cpu (not a cuda build)' if not h.cuda_built else 'elastic2d: device=cpu ('
        check('E9 device=auto falls back to the cpu and says so once',
              r.returncode == 0 and len(err) == 1 and err[0].startswith(want),
              '\n'.join(err))
        with h.rsf.open(h.work / cpu) as a, h.rsf.open(h.work / auto) as b:
            check('E9 device=auto, fallen back, writes what device=cpu writes',
                  np.array_equal(np.array(a.array), np.array(b.array)))
        out = h.name('dev')
        r   = h.run(base + [f'out={out}', 'device=cuda'], expect_fail=True)
        check('E9 device=cuda without a usable card is refused, with the reason',
              r.returncode != 0 and 'device=cuda' in r.stderr.decode(),
              r.stderr.decode())
        check('E9 the refusal leaves no output', not (h.work / out).exists())
    ## flush= moves the cpu gather by rounding alone, where it moves it at all
    vp, vs, rho = hetero_model(81, 71, 5.0)
    args = [h.wavelet(1201, 5e-4, 8.0, 0.19), f'vp={h.model(vp, 5.0, 5.0)}',
            f'vs={h.model(vs, 5.0, 5.0)}', f'den={h.model(rho, 5.0, 5.0)}',
            'sx=153.7', 'sz=0', f'recs={h.table([(300.0, 0.0), (233.3, 144.4)])}',
            'order=8', 'comp=both']
    y, _ = h.gather(args + ['device=cpu', 'flush=y'])
    n, _ = h.gather(args + ['device=cpu', 'flush=n'])
    d, _ = h.gather(args + ['device=cpu'])
    check('E9 flush=y is the default', np.array_equal(y, d))
    check('E9 flush= moves the cpu gather by rounding alone',
          peak(y - n) / peak(n) < TOL_E9, f'{peak(y - n) / peak(n):.3e} of the peak')
    note(f'E9: flush=y against flush=n on the cpu, {peak(y - n) / peak(n):.1e} of the peak')


def agree(h, name, args):
    '''one fixture on both backends; the difference of the gathers
    as a fraction of the cpu gather's peak. then the cpu loop with
    denormal numbers kept (flush=n), which is the cuda loop's
    arithmetic operation for operation: the same bytes.'''
    c, _ = h.gather(args + ['device=cpu'])
    g, _ = h.gather(args + ['device=cuda'])
    e = peak(g - c) / peak(c)
    check(f'E9 {name}: cuda agrees with cpu', e < TOL_E9 and c.shape == g.shape,
          f'differ by {e:.3e} of the peak, gate {TOL_E9:g}')
    k, _ = h.gather(args + ['device=cpu', 'flush=n'])
    check(f'E9 {name}: cuda and cpu under flush=n write the same bytes',
          np.array_equal(k, g),
          f'{int((k != g).sum())} of {k.size} samples differ, by at most '
          f'{peak(g - k) / peak(k):.3e} of the peak')
    return e


def agree_snap(h, name, args):
    '''one fixture's snapshots on the cpu with denormal numbers kept
    and on the card: the same bytes (spec sect. 10, E11).'''
    got = []
    for dev in (['device=cpu', 'flush=n'], ['device=cuda']):
        snap = h.name('snap')
        h.gather(args + dev + [f'snapout={snap}'])
        with h.rsf.open(h.work / snap) as f:
            got.append(np.array(f.array, dtype='=f4'))
    check(f'E9 {name}: the card and the cpu under flush=n write the same snapshots',
          got[0].shape == got[1].shape and np.array_equal(got[0], got[1]),
          f'{int((got[0] != got[1]).sum())} of {got[0].size} samples differ')


def test_e9(h):
    test_device(h)
    if not h.card:
        print(f'E9: skipped, {h.why}', file=sys.stderr)
        skips.append('E9')
        return
    al, be, rh = HALF
    worst = {}
    ## E1's fixture at 18 points: a force on the free surface, both
    ## components on it, the vertical force and the horizontal one
    ## with its doubled weight
    dx   = 2.0
    half = [h.wavelet(1601, 5e-4, 10.0, 0.15),
            f'vp={h.model(np.full((401, 201), al), dx, dx)}',
            f'vs={h.model(np.full((401, 201), be), dx, dx)}',
            f'den={h.model(np.full((401, 201), rh), dx, dx)}',
            f'recs={h.table([(400.0, 0.0), (500.0, 0.0), (533.3, 61.7)])}',
            'sx=200', 'sz=0', 'comp=both']
    worst['E1 fz'] = agree(h, "E1's fixture", half)
    worst['E1 fx'] = agree(h, "E1's fixture, a horizontal force", half + ['source=fx'])
    ## E8's fixture: an explosion half a row under the first, where its
    ## table is one-sided, and one in a whole space
    worst['E8'] = agree(h, "E8's fixture, a shallow explosion",
                        half[:5] + ['sx=200', 'sz=3', 'comp=both', 'source=explosion'])
    worst['E8 whole'] = agree(h, "E8's fixture, a whole space",
                              half[:5] + ['sx=200.7', 'sz=199.1', 'comp=both',
                                          'source=explosion', 'free=n'])
    ## E2's fixture, coarser: the layer over the half-space
    z    = 2.0 * np.arange(251)

    def mod(i):
        return np.where(z[None, :] < LAYERS[0][3], LAYERS[0][i], LAYERS[1][i]) * np.ones((451, 1))

    lay = [h.wavelet(2401, 4e-4, 8.0, 0.19), f'vp={h.model(mod(0), 2.0, 2.0)}',
           f'vs={h.model(mod(1), 2.0, 2.0)}', f'den={h.model(mod(2), 2.0, 2.0)}',
           f'recs={h.table([(400.0, 0.0), (600.0, 0.0)])}', 'sx=200', 'sz=0',
           'comp=both', 'jt=4']
    worst['E2'] = agree(h, "E2's fixture", lay)
    ## E4's fixture: heterogeneous, with and without the free surface,
    ## with and without the layer, orders 4 and 8, each component alone
    vp, vs, rho = hetero_model(141, 101, 5.0)
    het = [h.wavelet(1601, 5e-4, 8.0, 0.19), f'vp={h.model(vp, 5.0, 5.0)}',
           f'vs={h.model(vs, 5.0, 5.0)}', f'den={h.model(rho, 5.0, 5.0)}']
    a, b = (150.0, 0.0), (521.9, 383.4)
    for order in (4, 8):
        worst[f'E4 order {order}'] = max(
            agree(h, f"E4's fixture, order={order}, the surface to depth",
                  het + ['source=fx', f'sx={a[0]}', f'sz={a[1]}', 'comp=vz',
                         f'recs={h.table([b])}', f'order={order}']),
            agree(h, f"E4's fixture, order={order}, depth to the surface",
                  het + ['source=fz', f'sx={b[0]}', f'sz={b[1]}', 'comp=vx',
                         f'recs={h.table([a])}', f'order={order}']),
            agree(h, f"E4's fixture, order={order}, free=n",
                  het + ['source=fz', 'sx=153.7', 'sz=121.2', 'comp=both',
                         f'recs={h.table([b, (40.0, 0.0)])}', f'order={order}', 'free=n']))
    worst['E4 bare'] = agree(h, "E4's fixture with npml=0",
                             het + ['sx=153.7', 'sz=121.2', 'comp=both',
                                    f'recs={h.table([b, a])}', 'npml=0'])
    ## many sources that share nodes, each with its own trace, and jt=:
    ## the injection by node against the cpu's source by source, for a
    ## force and for an explosion
    t    = 5e-4 * np.arange(1201)
    srcs = [(300.0 + 3.5 * i, 100.0 + 1.5 * i) for i in range(12)]
    wavs = np.array([ricker(t, 8.0 + i, 0.2) for i in range(12)])
    wavs[:, 0] = 0.0
    many = [h.traces(wavs, 5e-4)] + het[1:] + \
           [f'srcs={h.table(srcs)}', f'recs={h.table([(600.0, 0.0), (333.3, 244.4), (100.0, 50.0)])}',
            'order=6', 'jt=3', 'comp=both']
    worst['many forces'] = agree(h, 'twelve forces sharing nodes, jt=3', many)
    worst['many explosions'] = agree(h, 'twelve explosions sharing nodes, jt=3',
                                     many + ['source=explosion'])
    ## E10's fixtures: the stresses, and an explosion against a force
    worst['E10 stresses'] = agree(h, "E10's explosion read as the stresses, jt=3",
                                  e10_whole_fixture(h, 'vz,p,sxx,szz,sxz')[0] + ['jt=3'])
    for free in (False, True):
        base, a, b, _ = e10_mixed_fixture(h, 8, free)
        worst[f'E10 mixed{" free" if free else ""}'] = max(
            agree(h, f"E10's explosion read as vz{', free' if free else ''}",
                  base + ['source=explosion', f'sx={a[0]}', f'sz={a[1]}',
                          f'recs={h.table([b])}', 'comp=vz']),
            agree(h, f"E10's force fz read as p{', free' if free else ''}",
                  base + ['source=fz', f'sx={b[0]}', f'sz={b[1]}',
                          f'recs={h.table([a])}', 'comp=p']))
    ## E11's snapshots: a velocity, p from two fields and the shear
    ## stress, each a mean of two levels, under the free surface
    for comp in ('vx', 'p', 'sxz'):
        agree_snap(h, f"E11's snapshots of {comp}", e11_run(h, comp, True, ['jt=3', 'jsnap=3'])[0])
    ## the card repeats itself to the bit
    g1, _ = h.gather(many + ['device=cuda'])
    g2, _ = h.gather(many + ['device=cuda'])
    check('E9 two cuda runs write the same bytes', np.array_equal(g1, g2))
    note('E9: cuda against cpu, of the peak (gate %g): ' % TOL_E9 +
         ', '.join(f'{k} {v:.1e}' for k, v in worst.items()))


GATES = [('E3', test_e3), ('E1', test_e1), ('E2', test_e2), ('E4', test_e4),
         ('E5', test_e5), ('E6', test_e6), ('E7', test_e7), ('E8', test_e8),
         ('E9', test_e9), ('E10', test_e10), ('E11', test_e11)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', required=True, help='the build directory')
    ap.add_argument('--core',  required=True, help='the core checkout')
    ap.add_argument('--only',  default='',    help='gates to run, comma-separated')
    ap.add_argument('--require-cuda', action='store_true',
                    help='a skipped E9 is a failure (the agreement gate)')
    args = ap.parse_args()
    only = {s for s in args.only.split(',') if s}
    with tempfile.TemporaryDirectory(prefix='gb_wave_') as work:
        h = harness(args.build, args.core, work)
        for name, fn in GATES:
            if not only or name in only:
                fn(h)
        why = h.why
    if args.require_cuda and 'E9' in skips:
        print(f'elastic2d gates: --require-cuda but E9 skipped: {why}',
              file=sys.stderr)
        return 1
    if fails:
        print(f'elastic2d gates: {len(fails)} of {checks} checks FAILED',
              file=sys.stderr)
        return 1
    print(f'elastic2d gates: {checks} checks, 0 failed' +
          (f', skipped: {", ".join(skips)}' if skips else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())
