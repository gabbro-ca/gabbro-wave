#!/usr/bin/env python3
# the double build's gates: docs/specs/acoustic2d-v1.md sect. 8, W13, and docs/specs/elastic2d-v1.md sect. 8, E12.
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
the double build's gates: acoustic2d's W13 and elastic2d's E12.

the double build (make WAVE_DOUBLE=1, the cpu backend with the time
loop in double) is held to the single one to single precision's
rounding on W1's, E1's and E8's fixtures; W2's order 8 is measured
past the single floor, between grids of 10, 5 and 2.5 m, each gather
through the same low-pass at six times the wavelet's peak frequency
(the float wavelet's rounding is white noise, which each grid
propagates differently); and a file
of the double build says so in its header. the fixtures and the
references are the two suites' own, imported from beside this file.

    tests/test_double.py --single build --double build-double --core <core checkout>
'''
import argparse
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

fails  = []
checks = 0

## the tolerances of the specs' sect. 8
TOL_ROUND = 1e-4            # double against single, of the peak (W4's, W7's, E4's)
TOL_W13S  = 0.3             # W2's order 8 in double, against 8
LOWPASS   = 6.0             # the low-pass of W13's measure, in peak frequencies


def check(name, ok, detail=''):
    global checks
    checks += 1
    if not ok:
        fails.append(name)
        print(f'FAIL {name}\n  {detail}', file=sys.stderr)


def suite(name):
    '''one of the two gate files, as a module.'''
    path = Path(__file__).resolve().parent / f'test_{name}.py'
    spec = importlib.util.spec_from_file_location(f'gates_{name}', path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lowpass(g, dt, fc):
    '''g along its last axis through a low-pass that passes up to fc
    and is zero from 1.5 fc, a cosine between: the same filter on every
    grid, so that what it takes away is the float wavelet's rounding,
    which is white and which each grid propagates differently.'''
    spec = np.fft.rfft(g, axis=-1)
    f    = np.fft.rfftfreq(g.shape[-1], dt)
    tap  = np.where(f < fc, 1.0, np.where(f < 1.5 * fc,
                                           0.5 * (1.0 + np.cos(np.pi * (f - fc) / (0.5 * fc))),
                                           0.0))
    return np.fft.irfft(spec * tap, g.shape[-1], axis=-1)


def header(h, args):
    '''a run's output header, as text.'''
    out = h.name('hdr')
    h.run(args + [f'out={out}', 'pack=y'])
    return (h.work / out).read_bytes().split(b'\x0c')[0].decode(errors='replace')


def test_w13(ac, single, double):
    c, rho  = 2000.0, 1300.0
    dx, n   = 5.0, 241
    freq    = 12.0
    t0      = 1.5 / freq
    dt, nt  = 2.5e-4, 2001
    src     = (600.0, 600.0)
    recs    = [(900.0, 600.0), (600.0, 852.5), (812.5, 812.5), (701.3, 388.7)]
    got     = []
    for h in (single, double):
        args = [h.wavelet(nt, dt, freq, t0), f'vel={h.model(np.full((n, n), c), dx, dx)}',
                f'den={h.model(np.full((n, n), rho), dx, dx)}', f'recs={h.table(recs)}',
                f'sx={src[0]}', f'sz={src[1]}', 'order=8']
        got.append(h.gather(args)[0])
        text = header(h, args)
        if h is double:
            check('W13 the double build says so in its header',
                  'acoustic2d_real="double"' in text, text)
        else:
            check('W13 the single build does not', 'acoustic2d_real' not in text, text)
    e = ac.peak(got[1] - got[0]) / ac.peak(got[1])
    check("W13 on W1's fixture the double gather is the single one to rounding",
          e < TOL_ROUND, f'{e:.3e} of the peak, gate {TOL_ROUND:g}')
    t = dt * np.arange(nt)
    worst = 0.0
    for i, (x, z) in enumerate(recs):
        ref   = ac.line_source(t, np.hypot(x - src[0], z - src[1]), c, rho, freq, t0)
        worst = max(worst, ac.peak(got[1][i] - ref) / ac.peak(ref))
    check("W13 on W1's fixture the double gather holds W1's gate", worst < ac.TOL_W1,
          f'{worst:.3e} of the peak, gate {ac.TOL_W1:g}')
    print(f'W13: double against single on W1\'s fixture {e:.1e} of the peak '
          f'(gate {TOL_ROUND:g}); against the line source {worst:.1e}')
    ## W2's order 8, between successive grids, past the single floor,
    ## each grid's gather through the same low-pass (spec sect. 8, W13)
    hs      = (10.0, 5.0, 2.5)
    for h, label in ((double, 'double'), (single, 'single')):
        g, ref = ac.refinement(h, 8, hs, 10.0, 5e-4, 841)
        g      = [lowpass(a, 5e-4, LOWPASS * 10.0) for a in g]
        d1     = ac.l2(g[0] - g[1]) / ac.l2(ref)
        d2     = ac.l2(g[1] - g[2]) / ac.l2(ref)
        slope  = np.log2(d1 / d2)
        if h is double:
            check('W13 order 8 in double reaches its asymptote between grids of 10, 5 '
                  'and 2.5 m', abs(slope - 8.0) < TOL_W13S,
                  f'measured {slope:.3f} from differences {d1:.3e} {d2:.3e}, '
                  f'gate 8 +/- {TOL_W13S}')
        print(f'W13: order 8 in {label}, between grids of 10, 5 and 2.5 m through the '
              f'low-pass, measured {slope:.2f} from differences {d1:.2e} {d2:.2e}')


def test_e12(el, single, double):
    al, be, rh = el.HALF
    out = {}
    for name, run in (("E1's fixture", lambda h: el.lamb_run(
                           h, 2.0, 5e-4, [(400.0, 0.0), (500.0, 0.0), (600.0, 0.0)], 10.0, 0.15, 0.8)),
                      ("E8's whole space", lambda h: el.explosion_run(
                           h, 2.0, 5e-4, (300.7, 299.1), [(450.3, 300.0), (391.1, 205.5)],
                           10.0, 0.15, 0.6, (600.0, 600.0), 'n'))):
        g = [np.asarray(run(h)[0]) for h in (single, double)]
        e = el.peak(g[1] - g[0]) / el.peak(g[1])
        out[name] = e
        check(f'E12 on {name} the double gather is the single one to rounding',
              e < TOL_ROUND, f'{e:.3e} of the peak, gate {TOL_ROUND:g}')
    vp = double.model(np.full((41, 31), al), 10.0, 10.0)
    vs = double.model(np.full((41, 31), be), 10.0, 10.0)
    text = header(double, [double.wavelet(201, 1e-3, 12.0, 0.125), f'vp={vp}', f'vs={vs}',
                           f'recs={double.table([(100.0, 0.0)])}', 'sx=200', 'sz=0'])
    check('E12 the double build says so in its header', 'elastic2d_real="double"' in text,
          text)
    print('E12: double against single, of the peak (gate %g): ' % TOL_ROUND +
          ', '.join(f'{k} {v:.1e}' for k, v in out.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--single', required=True, help='the single build directory')
    ap.add_argument('--double', required=True, help='the double build directory')
    ap.add_argument('--core',   required=True, help='the core checkout')
    args = ap.parse_args()
    ac, el = suite('acoustic2d'), suite('elastic2d')
    with tempfile.TemporaryDirectory(prefix='gb_wave_') as work:
        for mod, fn in ((ac, test_w13), (el, test_e12)):
            single = mod.harness(args.single, args.core, Path(work) / 'single')
            double = mod.harness(args.double, args.core, Path(work) / 'double')
            fn(mod, single, double)
    if fails:
        print(f'double build gates: {len(fails)} of {checks} checks FAILED', file=sys.stderr)
        return 1
    print(f'double build gates: {checks} checks, 0 failed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
