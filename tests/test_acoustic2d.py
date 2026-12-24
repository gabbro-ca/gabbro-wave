#!/usr/bin/env python3
# the acoustic2d gates: docs/specs/acoustic2d-v1.md sect. 8, W1 to W12.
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
the acoustic2d gates: docs/specs/acoustic2d-v1.md sect. 8, W1 to W12.

W1 holds the tool in a homogeneous medium to the pressure of a line
source, the 2-D Green's function convolved with the wavelet, which
this file integrates itself. W2 measures the order of convergence
under grid refinement for order=2, 4, 6 and 8. W3 measures what the
absorbing layer sends back, against a run in a model so large that
nothing returns. W4 swaps a source and a receiver in a heterogeneous
model. W5 holds the stability limit to this file's own, runs just
under it and is refused just over it. W6 is the dispersion line, W7
the linearity and time invariance of the loop, W8 the refusals, each
leaving no output behind. W10 is the free surface: the method of
images in closed form and on the grid, the layer beside it,
reciprocity under it, a point on it, and the stability bound on the
model mirrored about it. W11 is the velocity receivers and the
forces: their closed forms in the whole space and under the free
surface, reciprocity between a volume source and a force and between
two forces, and the components side by side. W12 holds a wavefield
snapshot to the receivers on its points, to the bit. W9 is the cpu/gpu
agreement gate, run when
the build carries the cuda backend and a card is visible, skipped out
loud otherwise with the tool's own reason (--require-cuda makes the
skip a failure, the agreement target's setting); beside it, on every
build, the device story's notices: device=auto says once that it fell
back and why, device=cpu says nothing, device=cuda refuses before any
output exists. every reference is computed here in numpy; the
wavelets are the core's own tool's. every gate but W9 runs the tool
with device=cpu explicitly.

    tests/test_acoustic2d.py --build build --core <core checkout>
    tests/test_acoustic2d.py --build build --core <core> --only W1,W4
    tests/test_acoustic2d.py --build build-cuda --core <core> --require-cuda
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
skips  = []
checks = 0
notes  = []

## the tolerances of spec sect. 8
TOL_W1  = 1e-2              # largest error against the analytic trace, of its peak
TOL_W2A = 0.3               # measured order against the scheme's, order 2 and 4
LOW_W2S = 1.0               # between successive grids, order 6 and 8: no more than this under
TOP_W2S = 0.5               # and no more than this over
TOL_W3  = 1e-3              # what the default layer returns, of the reference's peak
MIN_W3  = 1e-1              # what an edge with no layer returns, at least
TOL_W4  = 1e-4              # reciprocity, of the trace's peak
TOL_W7  = 1e-4              # linearity, of the gather's peak
TOL_W9  = 1e-4              # cuda against cpu, of the gather's peak (spec sect. 10)
TOL_W10I = 1e-2             # the images in closed form, of each trace's peak (W1's)
TOL_W10G = 1e-4             # the images on the grid, of the gather's peak (rounding)
TOL_W10L = 1e-3             # what the layer returns beside the surface (W3's)
MIN_W10L = 1e-1             # what bare edges return beside it, at least
TOL_W10R = 1e-4             # reciprocity under the surface (W4's)
TOL_W10S = 1e-5             # the limit a refusal names, against this file's
TOL_W11C = 1e-2             # velocity and force in closed form, of each trace's peak (W1's)
TOL_W11R = 1e-4             # reciprocity across the two kinds, of the peak (W4's)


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
        self.bin   = str(self.build / 'gbacoustic2d')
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
        vel  = self.model(np.full((21, 21), 2000.0), 10.0, 10.0)
        recs = self.table([(150.0, 100.0)])
        wav  = self.traces(np.sin(np.linspace(0.0, 3.0, 40)) ** 2, 1e-3)
        return [wav, f'vel={vel}', f'recs={recs}', 'sx=100', 'sz=100', 'npml=5']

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
        '''the core's ricker: the source every gate fires.'''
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
            raise RuntimeError(f'acoustic2d {" ".join(args)}: {p.stderr.decode()}')
        return p

    def gather(self, args):
        '''run to a fresh output; the gather as [receiver][sample], or
        [component][receiver][sample] with several, and the run's
        stderr.'''
        out = self.name('out')
        p   = self.run(args + [f'out={out}', 'pack=y'])
        with self.rsf.open(self.work / out) as f:
            g = np.array(f.array, dtype='=f8').reshape(f.shape)
        return g, p.stderr.decode()

    def header(self, args):
        '''run to a fresh output; its header's text.'''
        out = self.name('hdr')
        self.run(args + [f'out={out}', 'pack=y'])
        return (self.work / out).read_bytes().split(b'\x0c')[0].decode(errors='replace')


## ---- references, written here from the literature -----------------------

def ricker(t, freq, t0):
    '''the ricker wavelet of peak frequency freq centred at t0.'''
    a = (np.pi * freq * (t - t0)) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def ricker_dt(t, freq, t0):
    '''its time derivative, in closed form.'''
    a  = (np.pi * freq * (t - t0)) ** 2
    da = 2.0 * (np.pi * freq) ** 2 * (t - t0)
    return -da * (3.0 - 2.0 * a) * np.exp(-a)


def line_source(t, r, c, rho, freq, t0, nq=1200):
    '''the pressure of a line source of volume injection rate q(t), a
    ricker, at the distance r in a homogeneous medium (spec sect. 8,
    W1): p = rho d/dt [G * q] with the 2-d green's function
    G = H(t - r/c) / (2 pi sqrt(t^2 - r^2/c^2)). with s the wavelet's
    own time and s = t - r/c - y^2, the inverse square root goes and

        p(t) = (rho / 2 pi) int_0^Y 2 q'(t - r/c - y^2) / sqrt(y^2 + 2 r/c) dy,

    Y = sqrt(t - r/c), by gauss-legendre.'''
    x, w = np.polynomial.legendre.leggauss(nq)
    tau  = np.maximum(t - r / c, 0.0)
    ymax = np.sqrt(tau)[:, None]
    y    = 0.5 * ymax * (x[None, :] + 1.0)
    f    = 2.0 * ricker_dt(tau[:, None] - y * y, freq, t0) / np.sqrt(y * y + 2.0 * r / c)
    return rho / (2.0 * np.pi) * 0.5 * ymax[:, 0] * (f * w[None, :]).sum(axis=1)


def line_source_dr(t, r, c, freq, t0, nq=1200):
    '''d/dr of [G * q](r, t), q the ricker, by W1's substitution,

        [G * q] = (1 / 2 pi) int_0^Y 2 q(t - r/c - y^2) / sqrt(y^2 + 2 r/c) dy,

    differentiated in r under the integral. the end point's term
    carries q at the wavelet's first instant, which is nil. a volume
    source's velocity is -grad [G * q] and a force's pressure is
    -d/de [G * F] (spec sect. 8, W11).'''
    x, w = np.polynomial.legendre.leggauss(nq)
    tau  = np.maximum(t - r / c, 0.0)
    ymax = np.sqrt(tau)[:, None]
    y    = 0.5 * ymax * (x[None, :] + 1.0)
    s    = tau[:, None] - y * y
    d    = y * y + 2.0 * r / c
    f    = 2.0 * (-ricker_dt(s, freq, t0) / c / np.sqrt(d) - ricker(s, freq, t0) / c / d ** 1.5)
    return 1.0 / (2.0 * np.pi) * 0.5 * ymax[:, 0] * (f * w[None, :]).sum(axis=1)


def three_mean(g):
    '''(g[n-1] + 2 g[n] + g[n+1]) / 4 for n up to the last but one,
    g[-1] = 0: the two time means of spec sect. 3 (W11).'''
    before = np.concatenate([np.zeros(g.shape[:-1] + (1,)), g[..., :-2]], axis=-1)
    return 0.25 * (before + 2.0 * g[..., :-1] + g[..., 1:])


def taylor_coef(order):
    '''the staggered first-derivative weights of a given even order,
    from the conditions they satisfy: sum_m c_m (2m-1)^(2k+1) is 1 for
    k = 0 and 0 for k = 1..M-1.'''
    m   = order // 2
    odd = 2.0 * np.arange(1, m + 1) - 1.0
    a   = np.array([odd ** (2 * k + 1) for k in range(m)])
    rhs = np.zeros(m)
    rhs[0] = 1.0
    return np.linalg.solve(a, rhs)


def dt_limit(order, c, dx, dz):
    '''the stability limit in a homogeneous medium.'''
    return 1.0 / (c * np.abs(taylor_coef(order)).sum() * np.sqrt(dx ** -2 + dz ** -2))


def dt_limit_model(order, vel, rho, dx, dz):
    '''the limit of spec sect. 6 for a model [ix][iz] with no layer:
    the smaller of the bound over the nodes and the bound over the
    half points.'''
    coef = np.abs(taylor_coef(order))
    m    = len(coef)
    nx, nz = vel.shape
    kap  = rho * vel ** 2
    bx   = np.zeros((nx + 2 * m, nz))
    bz   = np.zeros((nx, nz + 2 * m))
    bx[m:m + nx - 1] = 2.0 / (rho[:-1] + rho[1:])
    bz[:, m:m + nz - 1] = 2.0 / (rho[:, :-1] + rho[:, 1:])
    kx   = np.zeros((nx + 2 * m, nz))
    kz   = np.zeros((nx, nz + 2 * m))
    kx[m:m + nx] = kap
    kz[:, m:m + nz] = kap
    sn = np.zeros((nx, nz))
    sx = np.zeros((nx, nz))
    sz = np.zeros((nx, nz))
    for q in range(1, m + 1):
        sn += coef[q - 1] * ((bx[m - q:m - q + nx] + bx[m + q - 1:m + q - 1 + nx]) / dx ** 2 +
                             (bz[:, m - q:m - q + nz] + bz[:, m + q - 1:m + q - 1 + nz]) / dz ** 2)
        sx += coef[q - 1] * (kx[m + q:m + q + nx] + kx[m - q + 1:m - q + 1 + nx])
        sz += coef[q - 1] * (kz[:, m + q:m + q + nz] + kz[:, m - q + 1:m - q + 1 + nz])
    ln = 2.0 * coef.sum() * (kap * sn).max()
    lh = 2.0 * coef.sum() * (dx ** -2 + dz ** -2) * \
        max((bx[m:m + nx] * sx).max(), (bz[:, m:m + nz] * sz).max())
    return 2.0 / np.sqrt(min(ln, lh))


def peak(a):
    return np.abs(a).max()


## ---- W1: the homogeneous medium against the analytic solution -----------

def test_w1(h):
    c, rho  = 2000.0, 1300.0
    dx      = 5.0
    n       = 241
    freq    = 12.0
    t0      = 1.5 / freq
    dt, nt  = 2.5e-4, 2001
    src     = (600.0, 600.0)
    recs    = [(900.0, 600.0), (600.0, 852.5), (812.5, 812.5), (701.3, 388.7)]
    vel     = h.model(np.full((n, n), c), dx, dx)
    den     = h.model(np.full((n, n), rho), dx, dx)
    wav     = h.wavelet(nt, dt, freq, t0)
    g, err  = h.gather([wav, f'vel={vel}', f'den={den}', f'recs={h.table(recs)}',
                        f'sx={src[0]}', f'sz={src[1]}', 'order=8'])
    t       = dt * np.arange(nt)
    worst   = 0.0
    for i, (x, z) in enumerate(recs):
        r   = np.hypot(x - src[0], z - src[1])
        ref = line_source(t, r, c, rho, freq, t0)
        e   = peak(g[i] - ref) / peak(ref)
        worst = max(worst, e)
        check(f'W1 receiver {i + 1} at r={r:.1f} m against the line source',
              e < TOL_W1, f'largest error {e:.3e} of the peak, gate {TOL_W1:g}')
    check('W1 runs without a dispersion line', 'dispersion' not in err, err)
    note(f'W1: largest error {worst:.2e} of the analytic peak (gate {TOL_W1:g})')


## ---- W2: the measured convergence order ----------------------------------

def refinement(h, order, hs, freq, dt, nt, den_value=1.0):
    '''the traces of one source on grids of spacing hs, coarse to fine,
    at one time step; the source and receivers lie on nodes of all.'''
    c     = 2000.0
    ## every edge is 600 m from the source: nothing the layer returns
    ## reaches a receiver within the record
    size  = 1200.0
    src   = (600.0, 600.0)
    recs  = [(800.0, 600.0), (760.0, 720.0)]
    t0    = 1.5 / freq
    wav   = h.wavelet(nt, dt, freq, t0)
    out   = []
    for sp in hs:
        n   = int(round(size / sp)) + 1
        vel = h.model(np.full((n, n), c), sp, sp)
        g, _ = h.gather([wav, f'vel={vel}', f'recs={h.table(recs)}',
                         f'sx={src[0]}', f'sz={src[1]}', f'order={order}'])
        out.append(g)
    t   = dt * np.arange(nt)
    ref = np.array([line_source(t, np.hypot(x - src[0], z - src[1]), c, den_value, freq, t0)
                    for x, z in recs])
    return out, ref


def l2(a):
    return np.sqrt((a ** 2).sum())


def test_w2(h):
    ## against the analytic solution: the error's slope over three grids
    for order, hs, freq, dt, nt in ((2, (10.0, 5.0, 2.5), 10.0, 1e-4, 4201),
                                    (4, (20.0, 10.0, 5.0), 10.0, 1e-4, 4201)):
        g, ref = refinement(h, order, hs, freq, dt, nt)
        err    = [l2(a - ref) / l2(ref) for a in g]
        slope  = np.polyfit(np.log(hs), np.log(err), 1)[0]
        check(f'W2 order={order} converges at its order against the analytic solution',
              abs(slope - order) < TOL_W2A,
              f'measured {slope:.3f} from errors {err}, gate {order} +/- {TOL_W2A}')
        note(f'W2: order={order} measured {slope:.2f} against the analytic solution, '
             f'errors {err[0]:.2e} {err[1]:.2e} {err[2]:.2e}')
    ## between successive grids: the time step's error is common and cancels
    for order, hs, freq, dt, nt in ((6, (20.0, 10.0, 5.0), 10.0, 5e-4, 841),
                                    (8, (20.0, 10.0, 5.0), 10.0, 5e-4, 841)):
        g, ref = refinement(h, order, hs, freq, dt, nt)
        d1     = l2(g[0] - g[1]) / l2(ref)
        d2     = l2(g[1] - g[2]) / l2(ref)
        slope  = np.log2(d1 / d2)
        check(f'W2 order={order} converges above the order below it, between successive grids',
              order - LOW_W2S < slope < order + TOP_W2S,
              f'measured {slope:.3f} from differences {d1:.3e} {d2:.3e}, '
              f'gate {order - LOW_W2S} to {order + TOP_W2S}')
        note(f'W2: order={order} measured {slope:.2f} between successive grids, '
             f'differences {d1:.2e} {d2:.2e}')


## ---- W3: what the layer sends back ---------------------------------------

def test_w3(h):
    c      = 2000.0
    dx     = 10.0
    freq   = 10.0
    dt, nt = 1e-3, 801
    src    = (500.0, 100.0)
    ## along the top edge: the reflection from it arrives at incidences
    ## of 0, 31, 45 and 60 degrees
    recs   = [(500.0, 50.0), (590.0, 50.0), (650.0, 50.0), (760.0, 50.0)]
    wav    = h.wavelet(nt, dt, freq, 1.5 / freq)
    small  = h.model(np.full((101, 61), c), dx, dx)
    ## the same nodes, 900 m further out on every side: 0.8 s at 2000
    ## m/s is 1600 m, less than the 1800 m to an edge and back
    large  = h.model(np.full((281, 241), c), dx, dx, ox=-900.0, oz=-900.0)
    args   = [wav, f'recs={h.table(recs)}', f'sx={src[0]}', f'sz={src[1]}']
    ref, _ = h.gather(args + [f'vel={large}'])
    got, _ = h.gather(args + [f'vel={small}'])
    bare, _ = h.gather(args + [f'vel={small}', 'npml=0'])
    back   = peak(got - ref) / peak(ref)
    wall   = peak(bare - ref) / peak(ref)
    check('W3 the default layer returns less than the gate', back < TOL_W3,
          f'returns {back:.3e} of the reference peak, gate {TOL_W3:g}')
    check('W3 an edge with no layer returns what the gate would catch',
          wall > MIN_W3, f'returns {wall:.3e}, expected more than {MIN_W3:g}')
    note(f'W3: the default layer returns {back:.2e} of the peak '
         f'({20 * np.log10(back):.0f} dB; gate {TOL_W3:g}); no layer returns {wall:.2f}')


## ---- W4: reciprocity ------------------------------------------------------

def hetero_model(nx, nz, dx):
    '''a dipping interface and an inclusion, contrasts in c and rho.'''
    x, z = np.meshgrid(dx * np.arange(nx), dx * np.arange(nz), indexing='ij')
    vel  = np.full((nx, nz), 1500.0)
    rho  = np.full((nx, nz), 1000.0)
    deep = z > 420.0 + 0.25 * x
    vel[deep], rho[deep] = 3000.0, 2200.0
    ball = (x - 450.0) ** 2 + (z - 300.0) ** 2 < 90.0 ** 2
    vel[ball], rho[ball] = 4500.0, 2800.0
    return vel, rho


def test_w4(h):
    dx       = 10.0
    vel, rho = hetero_model(121, 101, dx)
    vfile    = h.model(vel, dx, dx)
    dfile    = h.model(rho, dx, dx)
    a, b     = (203.7, 151.2), (871.9, 618.4)
    wav      = h.wavelet(2001, 5e-4, 8.0, 1.5 / 8.0)
    for order in (4, 8):
        base = [wav, f'vel={vfile}', f'den={dfile}', f'order={order}']
        ab, _ = h.gather(base + [f'sx={a[0]}', f'sz={a[1]}', f'recs={h.table([b])}'])
        ba, _ = h.gather(base + [f'sx={b[0]}', f'sz={b[1]}', f'recs={h.table([a])}'])
        e = peak(ab - ba) / peak(ab)
        check(f'W4 order={order} source and receiver swapped', e < TOL_W4,
              f'differ by {e:.3e} of the peak, gate {TOL_W4:g}')
        note(f'W4: order={order} swapped traces differ by {e:.2e} of the peak '
             f'(gate {TOL_W4:g})')
    ## the gate would catch a model the swap does not commute with: the
    ## two traces are far from equal to one in a different medium
    homo, _ = h.gather([wav, f'vel={h.model(np.full((121, 101), 1500.0), dx, dx)}',
                        f'sx={a[0]}', f'sz={a[1]}', f'recs={h.table([b])}'])
    check('W4 the heterogeneous trace is not the homogeneous one',
          peak(ab / peak(ab) - homo / peak(homo)) > 0.1)


## ---- W5: the stability limit ----------------------------------------------

def bounded(g):
    '''a record that has not grown: finite, and in its last quarter
    within ten times its largest before. an unstable run grows by
    orders of magnitude each hundred steps; one between reflecting
    edges keeps its energy and may peak late.'''
    n = g.shape[-1]
    return bool(np.isfinite(g).all()) and \
        peak(g[..., 3 * n // 4:]) <= 10.0 * peak(g[..., :3 * n // 4])


def test_w5(h):
    c, dx, dz = 2000.0, 10.0, 8.0
    recs      = h.table([(410.0, 240.0), (150.0, 100.0)])
    vel       = h.model(np.full((61, 51), c), dx, dz)
    for order in (2, 4, 8):
        lim  = dt_limit(order, c, dx, dz)
        base = [f'vel={vel}', f'recs={recs}', 'sx=300', 'sz=200', f'order={order}']
        for npml in (0, 10):
            g, _ = h.gather([h.wavelet(6001, 0.99 * lim, 15.0, 0.1)] + base + [f'npml={npml}'])
            check(f'W5 order={order} npml={npml} stays bounded 1 percent under the limit',
                  bounded(g), f'peak {peak(g):.3e}, last quarter {peak(g[..., 4500:]):.3e}')
        out = h.name('refused')
        p   = h.run([h.wavelet(101, 1.001 * lim, 15.0, 0.1)] + base + [f'out={out}'],
                    expect_fail=True)
        msg = p.stderr.decode()
        check(f'W5 order={order} is refused 0.1 percent over the limit',
              p.returncode != 0 and 'past the stability limit' in msg, msg)
        said = float(msg.split('stability limit ')[1].split(' s')[0]) if 'stability limit ' in msg else 0.0
        check(f'W5 order={order} names the limit', abs(said / lim - 1.0) < 1e-5,
              f'says {said!r}, this file computes {lim!r}')
        check(f'W5 order={order} the refusal leaves no output',
              not (h.work / out).exists())
    ## a density contrast: the limit is the spec's bound, under the one
    ## the velocity alone gives, and the run just under it stays bounded
    rho = np.full((61, 51), 1000.0)
    rho[:, 25:] = 100.0
    den = h.model(rho, dx, dz)
    for order in (4, 8):
        lim  = dt_limit_model(order, np.full((61, 51), c), rho, dx, dz)
        base = [f'vel={vel}', f'den={den}', f'recs={recs}', 'sx=300', 'sz=180',
                f'order={order}', 'npml=0']
        p    = h.run([h.wavelet(101, dt_limit(order, c, dx, dz), 15.0, 0.1)] + base +
                     [f'out={h.name("refused")}'], expect_fail=True)
        msg  = p.stderr.decode()
        said = float(msg.split('stability limit ')[1].split(' s')[0]) if 'stability limit ' in msg else 0.0
        check(f'W5 order={order} a density contrast lowers the limit as the spec says',
              p.returncode != 0 and abs(said / lim - 1.0) < 1e-5 and
              lim < dt_limit(order, c, dx, dz),
              f'says {said!r}, this file computes {lim!r}; {msg}')
        g, _ = h.gather([h.wavelet(6001, 0.99 * lim, 15.0, 0.1)] + base)
        check(f'W5 order={order} stays bounded under the lowered limit', bounded(g),
              f'peak {peak(g):.3e}')
    note('W5: bounded 1 percent under the limit, refused 0.1 percent over, '
         'order 2, 4 and 8, with and without a density contrast')


## ---- W6: the dispersion line ----------------------------------------------

def test_w6(h):
    c, dx  = 2000.0, 20.0
    vel    = h.model(np.full((51, 51), c), dx, dx)
    recs   = h.table([(700.0, 500.0)])
    base   = [f'vel={vel}', f'recs={recs}', 'sx=500', 'sz=500', 'order=4']
    ## a 25 Hz ricker's spectrum reaches 1 percent of its peak near
    ## 69 Hz: 29 m of wavelength on a 20 m grid
    _, err = h.gather([h.wavelet(401, 1e-3, 25.0, 0.06)] + base)
    check('W6 a coarse grid is warned of', 'points per shortest wavelength' in err, err)
    if 'grid has ' in err:
        said = float(err.split('grid has ')[1].split(' points')[0])
        fmax = float(err.split(' m/s at ')[1].split(' Hz')[0])
        w    = np.array(h.rsf.open(h.work / f'ricker{h.n - 1}.rsf').array, dtype='=f8').ravel()
        amp  = np.abs(np.fft.rfft(w))
        top  = np.nonzero(amp >= 0.01 * amp.max())[0].max() / (len(w) * 1e-3)
        check('W6 the frequency it names is the spectrum at 1 percent of its peak',
              abs(fmax - top) < 1e-6 * top + 1e-9, f'says {fmax}, this file finds {top}')
        check('W6 the points per wavelength it names are the count',
              abs(said - c / (top * dx)) < 0.01 * said, f'says {said}, count {c / (top * dx)}')
    _, err = h.gather([h.wavelet(1201, 1e-3, 5.0, 0.3)] + base)
    check('W6 a fine grid is not warned of', err.strip() == '', err)
    note('W6: the dispersion line is printed on a coarse grid and absent on a fine one')


## ---- W7: the loop is linear and time-invariant -----------------------------

def test_w7(h):
    dx       = 10.0
    vel, rho = hetero_model(81, 71, dx)
    vfile    = h.model(vel, dx, dx)
    dfile    = h.model(rho, dx, dx)
    nt, dt   = 1201, 5e-4
    t        = dt * np.arange(nt)
    q1       = ricker(t, 10.0, 0.15)
    q2       = ricker(t, 18.0, 0.10)
    ## a first sample of exactly zero, so that a delayed copy is the
    ## same wavelet later and not one with a different first step
    q1[0]    = 0.0
    s1, s2   = (203.7, 151.2), (611.0, 80.0)
    recs     = h.table([(700.0, 600.0), (333.3, 444.4), (100.0, 50.0)])
    base     = [f'vel={vfile}', f'den={dfile}', f'recs={recs}', 'order=6']
    one      = [f'sx={s1[0]}', f'sz={s1[1]}']
    g1, _    = h.gather([h.traces(q1, dt)] + base + one)
    g2, _    = h.gather([h.traces(q2, dt)] + base + one)
    g12, _   = h.gather([h.traces(2.0 * q1 - 3.0 * q2, dt)] + base + one)
    e = peak(g12 - (2.0 * g1 - 3.0 * g2)) / peak(g12)
    check('W7 the gather is linear in the wavelet', e < TOL_W7, f'{e:.3e}')
    ## two sources from a two-trace wavelet, against the single runs
    gb, _    = h.gather([h.traces(q2, dt)] + base + [f'sx={s2[0]}', f'sz={s2[1]}'])
    both, _  = h.gather([h.traces(np.array([q1, q2]), dt)] + base +
                        [f'srcs={h.table([s1, s2])}'])
    e2 = peak(both - (g1 + gb)) / peak(both)
    check('W7 two sources give the sum of the single-source gathers', e2 < TOL_W7,
          f'{e2:.3e}')
    ## one trace fired at both sources
    same, _  = h.gather([h.traces(q1, dt)] + base + [f'srcs={h.table([s1, s2])}'])
    ga, _    = h.gather([h.traces(q1, dt)] + base + [f'sx={s2[0]}', f'sz={s2[1]}'])
    e3 = peak(same - (g1 + ga)) / peak(same)
    check('W7 one trace is fired at every source', e3 < TOL_W7, f'{e3:.3e}')
    ## a delay of k samples is a delay of k samples, bit for bit
    k        = 37
    late     = np.concatenate([np.zeros(k), q1[:-k]])
    gl, _    = h.gather([h.traces(late, dt)] + base + one)
    check('W7 a wavelet delayed by k samples delays the gather by k samples',
          np.array_equal(gl[:, k:], g1[:, :-k]) and not gl[:, :k].any(),
          f'largest difference {peak(gl[:, k:] - g1[:, :-k]):.3e}')
    ## the output's origin is the wavelet's
    go, _    = h.gather([h.traces(q1, dt, o1=-0.25)] + base + one)
    check('W7 a shifted time origin changes no sample', np.array_equal(go, g1))
    ## jt= keeps every jt-th sample of the full gather
    gj, _    = h.gather([h.traces(q1, dt)] + base + one + ['jt=7'])
    check('W7 jt= keeps every jt-th sample exactly', np.array_equal(gj, g1[:, ::7]),
          f'shapes {gj.shape} {g1[:, ::7].shape}')
    note(f'W7: linear to {max(e, e2, e3):.1e} of the peak (gate {TOL_W7:g}); a delay '
         f'and jt= are exact')


def test_w7_header(h):
    '''the output's axes: the wavelet's time axis, decimated, and one
    trace per receiver.'''
    vel  = h.model(np.full((41, 31), 2000.0), 10.0, 10.0)
    recs = h.table([(100.0, 100.0), (200.0, 150.0), (300.0, 200.0)])
    wav  = h.traces(ricker(1e-3 * np.arange(301) - 0.25, 15.0, -0.15), 1e-3, o1=-0.25)
    out  = h.name('hdr')
    h.run([wav, f'vel={vel}', f'recs={recs}', 'sx=200', 'sz=100', 'jt=4',
           f'out={out}', 'pack=y'])
    text = (h.work / out).read_bytes().split(b'\x0c')[0].decode(errors='replace')
    for want in ('n1=76', 'd1=0.004', 'o1=-0.25', 'n2=3', '# acoustic2d'):
        check(f'W7 the output header holds {want}', want in text, text)


## ---- W8: the refusals -------------------------------------------------------

def test_w8(h):
    c, dx  = 2000.0, 10.0
    vel    = h.model(np.full((41, 31), c), dx, dx)
    den    = h.model(np.full((41, 31), 1000.0), dx, dx)
    recs   = h.table([(100.0, 100.0)])
    wav    = h.wavelet(201, 1e-3, 15.0, 0.1)
    ok     = [wav, f'vel={vel}', f'recs={recs}', 'sx=200', 'sz=100']
    bad_v  = np.full((41, 31), c)
    bad_v[7, 3] = -1.0
    nan_d  = np.full((41, 31), 1000.0)
    nan_d[2, 2] = np.nan
    cases = [
        ('no vel=',                 [wav, f'recs={recs}', 'sx=200', 'sz=100'],            'vel= must be given'),
        ('no recs=',                [wav, f'vel={vel}', 'sx=200', 'sz=100'],               'recs= must be given'),
        ('no source',               [wav, f'vel={vel}', f'recs={recs}'],                   'the source is srcs='),
        ('srcs= and sx=',           ok + [f'srcs={recs}'],                                 'the source is srcs='),
        ('sx= alone',               [wav, f'vel={vel}', f'recs={recs}', 'sx=200'],         'sx= and sz= go together'),
        ('an odd order',            ok + ['order=5'],                                      'order=5 must be even'),
        ('order past 16',           ok + ['order=18'],                                     'order=18 must be even'),
        ('a negative npml',         ok + ['npml=-1'],                                      'npml=-1 must be'),
        ('pmlr at 1',               ok + ['pmlr=1'],                                       'pmlr=1 must lie between 0 and 1'),
        ('jt at 0',                 ok + ['jt=0'],                                         'jt=0 must be at least 1'),
        ('a source outside',        [wav, f'vel={vel}', f'recs={recs}', 'sx=401', 'sz=100'], 'source 1 at x=401 z=100 is outside the model'),
        ('a receiver outside',      [wav, f'vel={vel}', f'recs={h.table([(100.0, 100.0), (50.0, 301.0)])}', 'sx=200', 'sz=100'], 'receiver 2 at x=50 z=301 is outside the model'),
        ('a negative velocity',     [wav, f'vel={h.model(bad_v, dx, dx)}', f'recs={recs}', 'sx=200', 'sz=100'], 'vel= holds a value that is not positive and finite, at sample 4 of axis 1 and 8 of axis 2'),
        ('a density that is nan',   ok + [f'den={h.model(nan_d, dx, dx)}'],                'den= holds a value that is not positive and finite'),
        ('a density on another grid', ok + [f'den={h.model(np.full((41, 31), 1000.0), dx, 5.0)}'], 'den= must have the shape and the sampling of vel='),
        ('a 1-d model',             [wav, f'vel={wav}', f'recs={recs}', 'sx=200', 'sz=100'], 'vel= must be a 2-d model'),
        ('a table that is not n1=2', [wav, f'vel={vel}', f'recs={vel}', 'sx=200', 'sz=100'], 'recs= must be a float table, n1=2'),
        ('two wavelet traces, one source', [h.traces(np.ones((2, 50)), 1e-3)] + ok[1:],   'the wavelet holds 2 traces for 1 sources'),
        ('a wavelet of one sample', [h.traces(np.ones((1, 1)), 1e-3)] + ok[1:],           'at least two samples'),
        ('a wavelet of zeros',      [h.traces(np.zeros((1, 50)), 1e-3)] + ok[1:],         'the wavelet is all zeros'),
        ('a model smaller than the order', [wav, f'vel={h.model(np.full((41, 5), c), dx, dx)}', f'recs={h.table([(100.0, 20.0)])}', 'sx=200', 'sz=20', 'order=8'], 'fewer than order=8 on an axis'),
        ('a run past mem=',         ok + ['mem=1e-6'],                                     'more than the'),
        ('a parameter it does not have', ok + ['nosuch=1'],                                "no option named 'nosuch'"),
        ('a device it does not know', ok + ['device=gpu'],                                 'device=gpu'),
        ('a source it does not know', ok + ['source=dipole'],                              'source=dipole is not one of volume, fx, or fz'),
        ('a component it does not know', ok + ['comp=p,q'],                                'comp=p,q must be a comma list of p, vx and vz'),
        ('a component twice',       ok + ['comp=vz,p,vz'],                                 'comp=vz,p,vz names vz twice'),
        ('a velocity on too small a model', [wav, f'vel={h.model(np.full((41, 8), c), dx, dx)}', f'recs={h.table([(100.0, 20.0)])}', 'sx=200', 'sz=20', 'order=8', 'comp=vz'], 'fewer than order=8 plus one on an axis'),
        ('a force on too small a model', [wav, f'vel={h.model(np.full((41, 8), c), dx, dx)}', f'recs={h.table([(100.0, 20.0)])}', 'sx=200', 'sz=20', 'order=8', 'source=fx'], 'fewer than order=8 plus one on an axis'),
    ]
    for name, args, want in cases:
        out = h.name('refused')
        p   = h.run(args + [f'out={out}'], expect_fail=True)
        msg = p.stderr.decode()
        check(f'W8 {name} is refused', p.returncode != 0 and want in msg,
              f'exit {p.returncode}, stderr: {msg}')
        check(f'W8 {name} leaves no output', not (h.work / out).exists())
    ## a wavelet that starts with a step is warned of, and the run goes on
    g, err = h.gather([h.traces(np.ones((1, 50)), 1e-3)] + ok[1:])
    check('W8 a wavelet that is not at rest is warned of',
          'switched on with a step' in err and np.isfinite(g).all(), err)
    note(f'W8: {len(cases)} refusals, each with its message and no output left')


## ---- W10: the free surface ----------------------------------------------------

def mirror_up(a):
    '''a model [ix][iz] mirrored about its first row: the rows above
    the surface are the images of those under it.'''
    return np.concatenate([a[:, :0:-1], a], axis=1)


def w10_images_fixture(h):
    '''W1's medium under a free surface, a source between nodes, and
    receivers from within the first cell to 120 m down.'''
    c, rho = 2000.0, 1300.0
    dx     = 5.0
    src    = (600.0, 47.3)
    ## every receiver lies outside the source's stencil: one 15.6 m
    ## over it, inside the 8 nodes of order 8, measured the source's
    ## near field and not the surface (spec sect. 8, W10)
    recs   = [(900.0, 2.1), (680.3, 31.7), (812.5, 120.0), (701.3, 88.7), (1000.0, 47.3),
              (450.0, 4.4)]
    args   = [h.wavelet(2001, 2.5e-4, 12.0, 0.125),
              f'vel={h.model(np.full((241, 241), c), dx, dx)}',
              f'den={h.model(np.full((241, 241), rho), dx, dx)}',
              f'recs={h.table(recs)}', f'sx={src[0]}', f'sz={src[1]}', 'order=8', 'free=y']
    return args, c, rho, src, recs


def w10_layer_fixture(h, ox=0.0, nx=101, nz=61):
    '''a source 20 m under the surface near the left side, receivers
    along the first rows under the surface toward the corner and down
    that side.'''
    recs = [(100.0, 5.0), (50.0, 5.0), (10.0, 5.0), (30.0, 12.0), (10.0, 100.0),
            (10.0, 300.0)]
    return [h.wavelet(801, 1e-3, 10.0, 0.15),
            f'vel={h.model(np.full((nx, nz), 2000.0), 10.0, 10.0, ox=ox)}',
            f'recs={h.table(recs)}', 'sx=100', 'sz=20', 'free=y']


def test_w10(h):
    ## the images in closed form: the line source less its image
    args, c, rho, src, recs = w10_images_fixture(h)
    g, err = h.gather(args)
    t      = 2.5e-4 * np.arange(2001)
    worst  = 0.0
    for i, (x, z) in enumerate(recs):
        r1  = np.hypot(x - src[0], z - src[1])
        r2  = np.hypot(x - src[0], z + src[1])
        ref = line_source(t, r1, c, rho, 12.0, 0.125) - line_source(t, r2, c, rho, 12.0, 0.125)
        e   = peak(g[i] - ref) / peak(ref)
        worst = max(worst, e)
        check(f'W10 receiver {i + 1} at z={z} m against the source and its image',
              e < TOL_W10I, f'largest error {e:.3e} of the peak, gate {TOL_W10I:g}')
    check('W10 the images run says nothing on stderr', err.strip() == '', err)
    note(f'W10: the images in closed form, largest error {worst:.2e} of each '
         f'trace\'s peak (gate {TOL_W10I:g})')

    ## the images on the grid: the whole space mirrored about the
    ## surface, a source and its negative image, the layer all round
    dx   = 5.0
    vel  = np.full((161, 81), 2000.0)
    vel[:, 30:] = 2600.0
    rho  = np.full((161, 81), 1000.0)
    rho[:, 30:] = 1800.0
    sx, sz = 401.7, 0.37 * dx
    recs = [(300.0, 2.5), (520.3, 7.9), (401.7, 19.0), (650.0, 0.9), (400.0, 200.0)]
    q    = ricker(5e-4 * np.arange(1201), 15.0, 0.1)
    q[0] = 0.0
    free, _ = h.gather([h.traces(q, 5e-4), f'vel={h.model(vel, dx, dx)}',
                        f'den={h.model(rho, dx, dx)}', f'recs={h.table(recs)}',
                        f'sx={sx}', f'sz={sz}', 'order=8', 'free=y'])
    whole, _ = h.gather([h.traces(np.array([q, -q]), 5e-4),
                         f'vel={h.model(mirror_up(vel), dx, dx, oz=-400.0)}',
                         f'den={h.model(mirror_up(rho), dx, dx, oz=-400.0)}',
                         f'recs={h.table(recs)}', f'srcs={h.table([(sx, sz), (sx, -sz)])}',
                         'order=8'])
    e = peak(free - whole) / peak(whole)
    check('W10 the free surface is the whole space with a negative image source',
          e < TOL_W10G, f'differ by {e:.3e} of the peak, gate {TOL_W10G:g}')
    near = peak(free[:4]) / peak(whole)
    check('W10 the receivers near the surface record what the gate compares',
          near > 1e-2, f'their peak is {near:.3e} of the gather\'s')
    note(f'W10: the images on the grid, the free surface against the whole space '
         f'{e:.1e} of the peak (gate {TOL_W10G:g})')

    ## the layer on the other three sides, against a larger model under
    ## the same surface
    ref, _  = h.gather(w10_layer_fixture(h, ox=-900.0, nx=281, nz=151))
    got, _  = h.gather(w10_layer_fixture(h))
    bare, _ = h.gather(w10_layer_fixture(h) + ['npml=0'])
    back    = peak(got - ref) / peak(ref)
    wall    = peak(bare - ref) / peak(ref)
    check('W10 the layer beside the free surface returns less than the gate',
          back < TOL_W10L, f'returns {back:.3e} of the reference peak, gate {TOL_W10L:g}')
    check('W10 bare edges beside the free surface return what the gate would catch',
          wall > MIN_W10L, f'returns {wall:.3e}, expected more than {MIN_W10L:g}')
    note(f'W10: the layer beside the surface returns {back:.2e} of the peak '
         f'({20 * np.log10(back):.0f} dB; gate {TOL_W10L:g}); bare edges {wall:.2f}')

    ## reciprocity under the surface, and a point on it
    dx       = 10.0
    vel, rho = hetero_model(121, 101, dx)
    vfile    = h.model(vel, dx, dx)
    dfile    = h.model(rho, dx, dx)
    a, b     = (203.7, 0.37 * dx), (871.9, 618.4)
    wav      = h.wavelet(2001, 5e-4, 8.0, 1.5 / 8.0)
    worst    = 0.0
    for order in (4, 8):
        base  = [wav, f'vel={vfile}', f'den={dfile}', f'order={order}', 'free=y']
        ab, _ = h.gather(base + [f'sx={a[0]}', f'sz={a[1]}', f'recs={h.table([b])}'])
        ba, _ = h.gather(base + [f'sx={b[0]}', f'sz={b[1]}', f'recs={h.table([a])}'])
        e = peak(ab - ba) / peak(ab)
        worst = max(worst, e)
        check(f'W10 order={order} swapped under the free surface', e < TOL_W10R,
              f'differ by {e:.3e} of the peak, gate {TOL_W10R:g}')
    base   = [wav, f'vel={vfile}', f'den={dfile}', 'free=y']
    on, w1 = h.gather(base + ['sx=500', 'sz=0', f'recs={h.table([b, (300.0, 400.0)])}'])
    rd, w2 = h.gather(base + [f'sx={b[0]}', f'sz={b[1]}',
                              f'recs={h.table([(300.0, 0.0), (300.0, 400.0)])}'])
    check('W10 a source on the surface fires nothing, to the bit',
          not on.any(), f'peak {peak(on):.3e}')
    check('W10 a receiver on the surface reads nothing, to the bit',
          not rd[0].any() and rd[1].any(), f'peak {peak(rd[0]):.3e}')
    check('W10 a source on the surface is said',
          '1 of 1 sources and 0 of 2 receivers lie on the free surface' in w1, w1)
    check('W10 a receiver on the surface is said',
          '0 of 1 sources and 1 of 2 receivers lie on the free surface' in w2, w2)
    note(f'W10: reciprocity under the surface {worst:.1e} of the peak '
         f'(gate {TOL_W10R:g}); a point on it fires and reads zeros')

    ## the stability limit under the surface: the bound on the mirrored
    ## model, in a homogeneous one and under light top rows
    c, dx, dz = 2000.0, 10.0, 8.0
    recs = h.table([(410.0, 240.0), (150.0, 16.0)])
    vel  = np.full((61, 51), c)
    rho  = np.full((61, 51), 1000.0)
    rho[:, :2] = 100.0
    for name, den in (('a homogeneous model', None), ('light top rows', rho)):
        for order in (4, 8):
            lim  = dt_limit_model(order, mirror_up(vel),
                                  mirror_up(den if den is not None else np.ones_like(vel)), dx, dz)
            base = [f'vel={h.model(vel, dx, dz)}', f'recs={recs}', 'sx=300', 'sz=12.3',
                    f'order={order}', 'npml=0', 'free=y']
            if den is not None:
                base.append(f'den={h.model(den, dx, dz)}')
                plain = dt_limit_model(order, vel, den, dx, dz)
                check(f'W10 order={order} {name}: the mirrored bound is not the plain one',
                      lim < plain * (1.0 - 1e-3), f'{lim!r} against {plain!r}')
            else:
                check(f'W10 order={order} {name}: the limit is the one without the surface',
                      abs(lim / dt_limit(order, c, dx, dz) - 1.0) < 1e-12)
            p    = h.run([h.wavelet(101, 1.001 * lim, 15.0, 0.1)] + base +
                         [f'out={h.name("refused")}'], expect_fail=True)
            msg  = p.stderr.decode()
            said = float(msg.split('stability limit ')[1].split(' s')[0]) if 'stability limit ' in msg else 0.0
            check(f'W10 order={order} {name}: the refusal names the mirrored bound',
                  p.returncode != 0 and abs(said / lim - 1.0) < TOL_W10S,
                  f'says {said!r}, this file computes {lim!r}; {msg}')
            g, _ = h.gather([h.wavelet(6001, 0.99 * lim, 15.0, 0.1)] + base)
            check(f'W10 order={order} {name}: bounded 1 percent under it', bounded(g),
                  f'peak {peak(g):.3e}, last quarter {peak(g[..., 4500:]):.3e}')
    note('W10: the stability limit under the surface is the bound on the mirrored '
         'model; bounded 1 percent under it, orders 4 and 8')


## ---- W11: velocity receivers and forces ------------------------------------

def w11_whole_fixture(h, extra):
    '''W1's medium, a source at its centre, oblique receivers on and
    between nodes.'''
    c, rho = 2000.0, 1300.0
    recs   = [(900.0, 650.0), (650.0, 852.5), (812.5, 812.5), (701.3, 388.7)]
    args   = [h.wavelet(2001, 2.5e-4, 12.0, 0.125),
              f'vel={h.model(np.full((241, 241), c), 5.0, 5.0)}',
              f'den={h.model(np.full((241, 241), rho), 5.0, 5.0)}',
              f'recs={h.table(recs)}', 'sx=600', 'sz=600', 'order=8'] + extra
    return args, c, (600.0, 600.0), recs


def w11_mixed_fixture(h, order, free):
    '''W4's heterogeneous model; a and b between nodes, b on the
    surface under a free one.'''
    vel, rho = hetero_model(121, 101, 10.0)
    a  = (203.7, 151.2)
    b  = (871.9, 0.0) if free else (871.9, 618.4)
    base = [h.wavelet(2001, 5e-4, 8.0, 1.5 / 8.0), f'vel={h.model(vel, 10.0, 10.0)}',
            f'den={h.model(rho, 10.0, 10.0)}', f'order={order}'] + (['free=y'] if free else [])
    return base, a, b


def test_w11(h):
    t = 2.5e-4 * np.arange(2001)
    ## in closed form: a volume source's velocity, a force's pressure
    worst = 0.0
    args, c, src, recs = w11_whole_fixture(h, ['comp=vx,vz'])
    g, _ = h.gather(args)
    for i, (x, z) in enumerate(recs):
        r  = np.hypot(x - src[0], z - src[1])
        dr = line_source_dr(t, r, c, 12.0, 0.125)
        for k, (name, ref) in enumerate((('vx', -(x - src[0]) / r * dr),
                                         ('vz', -(z - src[1]) / r * dr))):
            e = peak(g[k, i] - ref) / peak(ref)
            worst = max(worst, e)
            check(f'W11 {name} of a volume source at receiver {i + 1} in closed form',
                  e < TOL_W11C, f'largest error {e:.3e} of the peak, gate {TOL_W11C:g}')
    for force, axis in (('fx', 0), ('fz', 1)):
        args, c, src, recs = w11_whole_fixture(h, [f'source={force}'])
        g, _ = h.gather(args)
        for i, (x, z) in enumerate(recs):
            r   = np.hypot(x - src[0], z - src[1])
            ref = -((x, z)[axis] - src[axis]) / r * line_source_dr(t, r, c, 12.0, 0.125)
            e   = peak(g[i] - ref) / peak(ref)
            worst = max(worst, e)
            check(f'W11 p of a force {force} at receiver {i + 1} in closed form',
                  e < TOL_W11C, f'largest error {e:.3e} of the peak, gate {TOL_W11C:g}')
    note(f'W11: a volume source\'s velocity and a force\'s pressure in closed form, '
         f'largest error {worst:.2e} of each trace\'s peak (gate {TOL_W11C:g})')

    ## under the free surface: the source less its image, v_z on the surface
    args, c, rho, src, _ = w10_images_fixture(h)
    recs = [(900.0, 0.0), (900.0, 2.1), (680.3, 31.7), (812.5, 120.0), (1000.0, 47.3)]
    args = [a for a in args if not a.startswith('recs=')] + [f'recs={h.table(recs)}',
                                                             'comp=vx,vz']
    g, _ = h.gather(args)
    worst = 0.0
    for i, (x, z) in enumerate(recs):
        r1, r2 = np.hypot(x - src[0], z - src[1]), np.hypot(x - src[0], z + src[1])
        d1, d2 = line_source_dr(t, r1, c, 12.0, 0.125), line_source_dr(t, r2, c, 12.0, 0.125)
        refs   = (-(x - src[0]) / r1 * d1 + (x - src[0]) / r2 * d2,
                  -(z - src[1]) / r1 * d1 + (z + src[1]) / r2 * d2)
        for k, name in enumerate(('vx', 'vz')):
            if z == 0.0 and name == 'vx':
                check('W11 vx on the free surface reads nothing, to the bit',
                      not g[k, i].any(), f'peak {peak(g[k, i]):.3e}')
                continue
            e = peak(g[k, i] - refs[k]) / peak(refs[k])
            worst = max(worst, e)
            check(f'W11 {name} under the free surface at z={z} m against the source and its image',
                  e < TOL_W11C, f'largest error {e:.3e} of the peak, gate {TOL_W11C:g}')
    note(f'W11: the velocity under the free surface, v_z on it included, largest '
         f'error {worst:.2e} of each trace\'s peak (gate {TOL_W11C:g})')

    ## reciprocity across the two kinds, and between two forces
    worst = 0.0
    for order, free in ((4, False), (8, False), (8, True)):
        base, a, b = w11_mixed_fixture(h, order, free)
        where = ' under the free surface, b on it' if free else ''
        for comp, force in (('vz', 'fz'), ('vx', 'fx')):
            if free and comp == 'vx':
                continue
            g1, _ = h.gather(base + [f'sx={a[0]}', f'sz={a[1]}', f'recs={h.table([b])}',
                                     f'comp={comp}'])
            g2, _ = h.gather(base + [f'sx={b[0]}', f'sz={b[1]}', f'recs={h.table([a])}',
                                     f'source={force}'])
            e = peak(g1[..., :-1] + three_mean(g2)) / peak(g1)
            worst = max(worst, e)
            check(f'W11 order={order}{where}: a volume source read as {comp} is a force '
                  f'{force} read as p, by the three-sample mean',
                  e < TOL_W11R, f'differ by {e:.3e} of the peak, gate {TOL_W11R:g}')
        if not free:
            g1, _ = h.gather(base + [f'sx={a[0]}', f'sz={a[1]}', f'recs={h.table([b])}',
                                     'source=fz', 'comp=vx'])
            g2, _ = h.gather(base + [f'sx={b[0]}', f'sz={b[1]}', f'recs={h.table([a])}',
                                     'source=fx', 'comp=vz'])
            e = peak(g1 - g2) / peak(g1)
            worst = max(worst, e)
            check(f'W11 order={order}: fz read as vx is fx read as vz, swapped',
                  e < TOL_W11R, f'differ by {e:.3e} of the peak, gate {TOL_W11R:g}')
    note(f'W11: reciprocity across the two kinds and between two forces, '
         f'{worst:.1e} of the peak (gate {TOL_W11R:g})')

    ## the components side by side, and jt=
    base, a, b = w11_mixed_fixture(h, 6, False)
    one  = base + [f'sx={a[0]}', f'sz={a[1]}', f'recs={h.table([b, (333.3, 444.4)])}']
    all3, _ = h.gather(one + ['comp=p,vx,vz'])
    each = [h.gather(one + [f'comp={k}'])[0] for k in ('p', 'vx', 'vz')]
    check('W11 comp=p,vx,vz is the three side by side, bit for bit',
          all(np.array_equal(all3[k], each[k]) for k in range(3)))
    rev, _ = h.gather(one + ['comp=vz,p'])
    check('W11 the components are in the order comp= names them',
          np.array_equal(rev[0], each[2]) and np.array_equal(rev[1], each[0]))
    vj, _ = h.gather(one + ['comp=vz', 'jt=7'])
    check('W11 jt= keeps every jt-th velocity sample exactly',
          np.array_equal(vj, each[2][:, ::7]), f'shapes {vj.shape} {each[2][:, ::7].shape}')
    text = h.header(one + ['comp=p,vx,vz'])
    check('W11 the header names the components and axis 3',
          'acoustic2d_comp="p,vx,vz"' in text and 'n3=3' in text and 'Component' in text, text)
    text = h.header(one + ['comp=vz'])
    check('W11 one component writes no axis 3', 'n3=' not in text and
          'acoustic2d_comp="vz"' in text, text)
    note('W11: the components side by side and in their order, bit for bit; jt= exact')


## ---- W12: wavefield snapshots ---------------------------------------------------

def snap_points(comp, free, nx, nz, dx):
    '''points of a component's grid: inside, at the left and bottom
    edges of the model, and just under the top.'''
    sx = 0.5 * dx if comp == 'vx' else 0.0
    sz = 0.5 * dx if comp == 'vz' else 0.0
    top = 0.0 if free else dx
    return [(sx + 20 * dx, sz + 15 * dx), (sx, sz + 9 * dx), (sx + 7 * dx, sz + (nz - 2) * dx),
            (sx + 31 * dx, sz + top), (sx + 44 * dx, sz + dx)]


def w12_run(h, comp, free, extra, nx=61, nz=41, dx=10.0):
    '''W4's model, a volume source, receivers on the component's points
    and its snapshots; the gather, the snapshots [snap][x][z], the
    snapshot file's header text, and the receivers' grid indices.'''
    vel, rho = hetero_model(nx, nz, dx)
    pts  = snap_points(comp, free, nx, nz, dx)
    snap = h.name('snap')
    args = [h.wavelet(601, 5e-4, 10.0, 0.15), f'vel={h.model(vel, dx, dx)}',
            f'den={h.model(rho, dx, dx)}', 'sx=203.7', 'sz=151.2', f'recs={h.table(pts)}',
            f'comp={comp}', f'snapcomp={comp}', f'free={"y" if free else "n"}',
            'order=6'] + extra
    g, _ = h.gather(args + [f'snapout={snap}'])
    with h.rsf.open(h.work / snap) as f:
        sn = np.array(f.array, dtype='=f4').reshape(f.shape)
    text = (h.work / snap).read_bytes().split(b'\x0c')[0].decode(errors='replace')
    idx  = [(int(round((x - (0.5 * dx if comp == 'vx' else 0.0)) / dx)),
             int(round((z - (0.5 * dx if comp == 'vz' else 0.0)) / dx))) for x, z in pts]
    return args, np.asarray(g, dtype='=f4'), sn, text, idx


def test_w12(h):
    for comp in ('p', 'vx', 'vz'):
        for free in (False, True):
            where = ' under a free surface' if free else ''
            args, g, sn, text, idx = w12_run(h, comp, free, ['jt=3', 'jsnap=3'])
            same = all(np.array_equal(g[i], sn[:, i2, i1]) for i, (i2, i1) in enumerate(idx))
            check(f'W12 {comp}{where}: each receiver is the snapshots at its point, to the bit',
                  same and sn.shape[0] == g.shape[-1],
                  f'shapes {g.shape} {sn.shape}; ' + ', '.join(
                      f'{peak(g[i] - sn[:, i2, i1]):.2e}' for i, (i2, i1) in enumerate(idx)))
            n1 = 41 - (1 if comp == 'vz' else 0)
            n2 = 61 - (1 if comp == 'vx' else 0)
            want = [f'n1={n1}', f'n2={n2}', 'n3=201', 'd3=0.0015',
                    f'o1={5 if comp == "vz" else 0}', f'o2={5 if comp == "vx" else 0}',
                    f'acoustic2d_snapcomp="{comp}"']
            check(f'W12 {comp}{where}: the snapshot file\'s axes', all(w in text for w in want),
                  text)
            plain, _ = h.gather([a for a in args if not a.startswith('snapcomp=')])
            check(f'W12 {comp}{where}: snapout= leaves the gather as it was, bit for bit',
                  np.array_equal(np.asarray(plain, dtype='=f4'), g))
        ## jsnap= apart from jt=
        args, g, sn, _, idx = w12_run(h, comp, True, ['jt=1', 'jsnap=4'])
        check(f'W12 {comp}: jsnap=4 takes every fourth sample of the full trace, bit for bit',
              all(np.array_equal(g[i][::4], sn[:, i2, i1]) for i, (i2, i1) in enumerate(idx)))
    ## the refusals, and the memory the snapshots take
    base = [a for a in w12_run(h, 'vz', False, [])[0] if not a.startswith('snapcomp=')]
    for name, extra, want in (('a component it does not have', ['snapcomp=sxx'],
                               'snapcomp=sxx is not one of p, vx, or vz'),
                              ('jsnap= under 1', ['jsnap=0'], 'jsnap=0 must be at least 1')):
        out = h.name('refused')
        snap = h.name('snap')
        p   = h.run(base + extra + [f'snapout={snap}', f'out={out}'], expect_fail=True)
        msg = p.stderr.decode()
        check(f'W12 {name} is refused', p.returncode != 0 and want in msg, msg)
        check(f'W12 {name} leaves no output', not (h.work / out).exists() and
              not (h.work / snap).exists())
    said = []
    for extra in ([], ['snapcomp=vz', f'snapout={h.name("snap")}']):
        p = h.run(base + extra + ['mem=1e-9', f'out={h.name("refused")}'], expect_fail=True)
        msg = p.stderr.decode()
        said.append(float(msg.split('holds ')[1].split(' GB')[0]) if 'holds ' in msg else 0.0)
    ## the need is printed to three figures: half a unit of the third
    ## figure of each is what the difference can be off by
    grow = (said[1] - said[0]) * 1073741824.0
    tol  = 0.005 * (said[0] + said[1]) * 1073741824.0 + 1.0
    check('W12 the snapshots\' memory is in the need against mem=',
          abs(grow - 40 * 61 * 12) < tol,
          f'the need grew by {grow:.0f} bytes, a snapshot of vz and its level are '
          f'{40 * 61 * 12}, to {tol:.0f}')
    note('W12: every receiver on a grid point is the snapshots there, to the bit, for p, '
         'vx and vz, with and without the free surface; jsnap= apart from jt=, the axes, '
         'the gather unchanged, the refusals')


## ---- W9: the device story, and the cpu/gpu agreement gate ------------------

def test_device(h):
    '''the notices of the core's device story, on whatever this build
    and this machine are.'''
    base = h.speck()
    cpu  = h.name('dev')
    r    = h.run(base + [f'out={cpu}', 'pack=y', 'device=cpu'], expect_fail=True)
    check('W9 device=cpu runs and says nothing',
          r.returncode == 0 and r.stderr.decode().strip() == '', r.stderr.decode())
    auto = h.name('dev')
    r    = h.run(base + [f'out={auto}', 'pack=y', 'device=auto'], expect_fail=True)
    err  = r.stderr.decode().strip().splitlines()
    if h.card:
        check('W9 device=auto takes the card and says nothing',
              r.returncode == 0 and err == [], '\n'.join(err))
    else:
        want = 'acoustic2d: device=cpu (not a cuda build)' if not h.cuda_built else 'acoustic2d: device=cpu ('
        check('W9 device=auto falls back to the cpu and says so once',
              r.returncode == 0 and len(err) == 1 and err[0].startswith(want),
              '\n'.join(err))
        with h.rsf.open(h.work / cpu) as a, h.rsf.open(h.work / auto) as b:
            check('W9 device=auto, fallen back, writes what device=cpu writes',
                  np.array_equal(np.array(a.array), np.array(b.array)))
        out = h.name('dev')
        r   = h.run(base + [f'out={out}', 'device=cuda'], expect_fail=True)
        check('W9 device=cuda without a usable card is refused, with the reason',
              r.returncode != 0 and 'device=cuda' in r.stderr.decode(),
              r.stderr.decode())
        check('W9 the refusal leaves no output', not (h.work / out).exists())
    ## flush= moves the cpu gather by rounding alone, where it moves it at all
    vel, rho = hetero_model(81, 71, 10.0)
    args = [h.wavelet(1201, 5e-4, 10.0, 0.15), f'vel={h.model(vel, 10.0, 10.0)}',
            f'den={h.model(rho, 10.0, 10.0)}', 'sx=203.7', 'sz=151.2',
            f'recs={h.table([(700.0, 600.0), (333.3, 444.4)])}', 'order=8']
    y, _ = h.gather(args + ['device=cpu', 'flush=y'])
    n, _ = h.gather(args + ['device=cpu', 'flush=n'])
    d, _ = h.gather(args + ['device=cpu'])
    check('W9 flush=y is the default', np.array_equal(y, d))
    check('W9 flush= moves the cpu gather by rounding alone',
          peak(y - n) / peak(n) < TOL_W9, f'{peak(y - n) / peak(n):.3e} of the peak')
    note(f'W9: flush=y against flush=n on the cpu, {peak(y - n) / peak(n):.1e} of the peak')


def agree(h, name, args):
    '''one fixture on both backends; the difference of the gathers
    as a fraction of the cpu gather's peak. then the cpu loop with
    denormal numbers kept (flush=n), which is the cuda loop's
    arithmetic operation for operation: the same bytes.'''
    c, _ = h.gather(args + ['device=cpu'])
    g, _ = h.gather(args + ['device=cuda'])
    e = peak(g - c) / peak(c)
    check(f'W9 {name}: cuda agrees with cpu', e < TOL_W9 and c.shape == g.shape,
          f'differ by {e:.3e} of the peak, gate {TOL_W9:g}')
    k, _ = h.gather(args + ['device=cpu', 'flush=n'])
    check(f'W9 {name}: cuda and cpu under flush=n write the same bytes',
          np.array_equal(k, g),
          f'{int((k != g).sum())} of {k.size} samples differ, by at most '
          f'{peak(g - k) / peak(k):.3e} of the peak')
    return e


def agree_snap(h, name, args):
    '''one fixture's snapshots on the cpu with denormal numbers kept
    and on the card: the same bytes (spec sect. 10, W12).'''
    got = []
    for dev in (['device=cpu', 'flush=n'], ['device=cuda']):
        snap = h.name('snap')
        h.gather(args + dev + [f'snapout={snap}'])
        with h.rsf.open(h.work / snap) as f:
            got.append(np.array(f.array, dtype='=f4'))
    check(f'W9 {name}: the card and the cpu under flush=n write the same snapshots',
          got[0].shape == got[1].shape and np.array_equal(got[0], got[1]),
          f'{int((got[0] != got[1]).sum())} of {got[0].size} samples differ')


def test_w9(h):
    test_device(h)
    if not h.card:
        print(f'W9: skipped, {h.why}', file=sys.stderr)
        skips.append('W9')
        return
    worst = {}
    ## W1's fixture: homogeneous, a density, receivers on and off nodes
    n, dx = 241, 5.0
    w1 = [h.wavelet(2001, 2.5e-4, 12.0, 0.125),
          f'vel={h.model(np.full((n, n), 2000.0), dx, dx)}',
          f'den={h.model(np.full((n, n), 1300.0), dx, dx)}',
          f'recs={h.table([(900.0, 600.0), (600.0, 852.5), (812.5, 812.5), (701.3, 388.7)])}',
          'sx=600', 'sz=600', 'order=8']
    worst['W1'] = agree(h, "W1's fixture", w1)
    ## W3's fixture: the layer at work, and no layer at all
    w3 = [h.wavelet(801, 1e-3, 10.0, 0.15),
          f'vel={h.model(np.full((101, 61), 2000.0), 10.0, 10.0)}',
          f'recs={h.table([(500.0, 50.0), (590.0, 50.0), (650.0, 50.0), (760.0, 50.0)])}',
          'sx=500', 'sz=100']
    worst['W3'] = agree(h, "W3's fixture", w3)
    worst['W3 bare'] = agree(h, "W3's fixture with npml=0", w3 + ['npml=0'])
    ## W4's fixture: heterogeneous, both ways, orders 4 and 8
    vel, rho = hetero_model(121, 101, 10.0)
    a, b     = (203.7, 151.2), (871.9, 618.4)
    for order in (4, 8):
        w4 = [h.wavelet(2001, 5e-4, 8.0, 1.5 / 8.0), f'vel={h.model(vel, 10.0, 10.0)}',
              f'den={h.model(rho, 10.0, 10.0)}', f'order={order}']
        worst[f'W4 order {order}'] = max(
            agree(h, f"W4's fixture, order={order}, a to b",
                  w4 + [f'sx={a[0]}', f'sz={a[1]}', f'recs={h.table([b])}']),
            agree(h, f"W4's fixture, order={order}, b to a",
                  w4 + [f'sx={b[0]}', f'sz={b[1]}', f'recs={h.table([a])}']))
    ## many sources that share nodes, each with its own trace, and jt=:
    ## the injection by node against the cpu's source by source
    t    = 5e-4 * np.arange(1201)
    srcs = [(300.0 + 7.0 * i, 200.0 + 3.0 * i) for i in range(12)]
    wavs = np.array([ricker(t, 8.0 + i, 0.2) for i in range(12)])
    many = [h.traces(wavs, 5e-4), f'vel={h.model(vel, 10.0, 10.0)}',
            f'den={h.model(rho, 10.0, 10.0)}', f'srcs={h.table(srcs)}',
            f'recs={h.table([(700.0, 600.0), (333.3, 444.4), (100.0, 50.0)])}',
            'order=6', 'jt=3']
    worst['many sources'] = agree(h, 'twelve sources sharing nodes, jt=3', many)
    ## W10's fixtures: the free surface's images, the layer beside it,
    ## and reciprocity under it
    worst['W10 images'] = agree(h, "W10's images", w10_images_fixture(h)[0])
    worst['W10 layer'] = agree(h, "W10's layer beside the surface", w10_layer_fixture(h))
    for order in (4, 8):
        w10 = [h.wavelet(2001, 5e-4, 8.0, 1.5 / 8.0), f'vel={h.model(vel, 10.0, 10.0)}',
               f'den={h.model(rho, 10.0, 10.0)}', f'order={order}', 'free=y']
        worst[f'W10 order {order}'] = max(
            agree(h, f"W10's reciprocity, order={order}, a to b",
                  w10 + [f'sx={a[0]}', 'sz=3.7', f'recs={h.table([b])}']),
            agree(h, f"W10's reciprocity, order={order}, b to a",
                  w10 + [f'sx={b[0]}', f'sz={b[1]}', f'recs={h.table([(a[0], 3.7)])}']))
    ## W11's fixtures: velocities and forces, in the whole space and
    ## under the free surface
    worst['W11 velocity'] = agree(h, "W11's velocity of a volume source",
                                  w11_whole_fixture(h, ['comp=p,vx,vz', 'jt=3'])[0])
    worst['W11 force'] = agree(h, "W11's pressure of a force fz",
                               w11_whole_fixture(h, ['source=fz', 'comp=vz,p'])[0])
    for free in (False, True):
        base, a2, b2 = w11_mixed_fixture(h, 8, free)
        worst[f'W11 mixed{" free" if free else ""}'] = max(
            agree(h, f"W11's volume source read as vz{', free' if free else ''}",
                  base + [f'sx={a2[0]}', f'sz={a2[1]}', f'recs={h.table([b2])}', 'comp=vz']),
            agree(h, f"W11's force fz read as p{', free' if free else ''}",
                  base + [f'sx={b2[0]}', f'sz={b2[1]}', f'recs={h.table([a2])}',
                          'source=fz']))
    ## W12's snapshots: p at the nodes, vz as a mean of two levels,
    ## under the free surface
    for comp in ('p', 'vz'):
        agree_snap(h, f"W12's snapshots of {comp}",
                   [a for a in w12_run(h, comp, True, ['jt=3', 'jsnap=3'])[0]])
    ## the card repeats itself to the bit
    g1, _ = h.gather(many + ['device=cuda'])
    g2, _ = h.gather(many + ['device=cuda'])
    check('W9 two cuda runs write the same bytes', np.array_equal(g1, g2))
    note('W9: cuda against cpu, of the peak (gate %g): ' % TOL_W9 +
         ', '.join(f'{k} {v:.1e}' for k, v in worst.items()))


GATES = [('W1', test_w1), ('W2', test_w2), ('W3', test_w3), ('W4', test_w4),
         ('W5', test_w5), ('W6', test_w6), ('W7', test_w7), ('W7', test_w7_header),
         ('W8', test_w8), ('W9', test_w9), ('W10', test_w10), ('W11', test_w11),
         ('W12', test_w12)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', required=True, help='the build directory')
    ap.add_argument('--core',  required=True, help='the core checkout')
    ap.add_argument('--only',  default='',    help='gates to run, comma-separated')
    ap.add_argument('--require-cuda', action='store_true',
                    help='a skipped W9 is a failure (the agreement gate)')
    args = ap.parse_args()
    only = {s for s in args.only.split(',') if s}
    with tempfile.TemporaryDirectory(prefix='gb_wave_') as work:
        h = harness(args.build, args.core, work)
        for name, fn in GATES:
            if not only or name in only:
                fn(h)
        why = h.why
    if args.require_cuda and 'W9' in skips:
        print(f'acoustic2d gates: --require-cuda but W9 skipped: {why}',
              file=sys.stderr)
        return 1
    if fails:
        print(f'acoustic2d gates: {len(fails)} of {checks} checks FAILED',
              file=sys.stderr)
        return 1
    print(f'acoustic2d gates: {checks} checks, 0 failed' +
          (f', skipped: {", ".join(skips)}' if skips else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())
