# gabbro-wave

Updated 2026-12-19 17:54 MST

Wave modelling for gabbro: finite-difference engines, acoustic first,
as a 1.x sibling of the core,
[gabbro](https://github.com/gabbro-ca/gabbro). Phase 11 opened on
2026-10-30 beside the 1.0 release work (the core's ADR 0070); no item
here gates the release, and 1.0's promise, a passive and continuous
processing framework, is unchanged.

**Status: items 1 to 3 of the order below are built, 2026-12-19.**
The repository holds two tools: `acoustic2d` (2-D acoustic finite
differences) and `elastic2d` (2-D elastic velocity-stress finite
differences with a free surface), each with a cpu backend and a cuda
backend, each with its specification under `docs/specs/` and its
gates under `tests/`, beside the core pin, the ci that runs
the core's gates against this tree, and a stub python package.
[`tools/README.md`](tools/README.md) lists the tools and what each
is held to. Phase 11's step 0 (the audit re-pinned,
`docs/design/wave-suite.md` and the phase 11 handoff, all in the
core) was waived for items 1 to 3 by the maintainer's ruling of
2026-12-19, since the three are built from the literature alone; it
is still due before item 4.

## The order of work

From ADR 0070, each with its gates:

1. 2-D acoustic finite differences on the CPU: the homogeneous-medium
   analytic solution, a measured convergence order, the absorbing
   boundary's reflection coefficient, reciprocity; the core's
   `wavelet` tool supplies the source.
2. The CUDA backend of the same tool, one tool with two backends as
   gabbro-passive does it, held to the CPU path at `rtol=1e-4`.
3. 2-D elastic velocity-stress with a free surface: Lamb's problem
   against its analytic solution, and a layer over a half-space
   against a reflectivity reference.
4. 3-D acoustic and elastic; domain decomposition only where the
   Overthrust runs demand it (ADR 0039 settled the partition pattern
   for `xcorr`).
5. Topography through the mimetic fully-staggered-grid line, last.

The imaging that runs on these engines is
[gabbro-image](https://github.com/gabbro-ca/gabbro-image)'s.

## Building

The build needs a C99 compiler, make, git, python 3.11 or newer with
numpy (for the gates), and a checkout of the core at the pin
`meta/CORE_PIN` names, one line, the tag and the full sha it resolves
to:

```sh
read -r tag sha < meta/CORE_PIN                 # the pin's tag and its sha
git clone https://github.com/gabbro-ca/gabbro.git ../gabbro
git -C ../gabbro checkout "$tag"                # the core at the pin
make core-pin CORE=../gabbro                    # the checkout is at the pin's sha
make CORE=../gabbro                             # build/gbwave, gbacoustic2d, gbelastic2d
make test CORE=../gabbro                        # the gates of the specs, W1 to W13 and E1 to E12
make WAVE_DOUBLE=1 CORE=../gabbro               # build-double/: the cpu backend in double, for gradient checks
make examples CORE=../gabbro                    # every example of the manual runs
```

With a card, nvcc of the CUDA 12.x line and a C++ compiler:

```sh
make GB_WITH_CUDA=1 CORE=../gabbro              # build-cuda/, both backends
make agreement CORE=../gabbro                   # the gates, with W9 and E9 on the card
```

A tool with two backends takes `device=`: `auto` (the default) runs
the card when one is usable and otherwise the cpu with one stderr
line saying why, `cuda` refuses without a card, `cpu` forces the cpu
path. A build without `GB_WITH_CUDA=1` is the cpu build exactly. The
cpu backend is the reference: the agreement gate holds the card to it
at one part in ten thousand, and under `flush=n` the two write the
same bytes.

The repository is public, so ci does not run the agreement gate: a
runner with a card attached to a public repository would run
whatever a fork's pull request brought. `scripts/gpu_nightly.sh`
runs it each night on the maintainer's machine with a card, on
`main` at the core pin, gives way when the card is busy with other
work, and posts the result on `main` as the commit status "gpu
agreement"; its header has the one-time setup.

The binary is one launcher, `gbwave`, with each tool linked beside it
under its own name: `gbacoustic2d ...` and `gbwave acoustic2d ...`
are the same call, and `gbwave doc acoustic2d` prints the manual
([`docs/tools/acoustic2d.md`](docs/tools/acoustic2d.md),
[`docs/tools/elastic2d.md`](docs/tools/elastic2d.md)). A first
gather, with the core's `gbspike` and `gbwavelet` on the path
(`make core-tools` links them into `build/`):

```sh
gbspike n1=201 n2=301 d1=5 d2=5 mag=2000 > vel.rsf          # 1000 m deep, 1500 m wide, 2000 m/s
gbspike n1=2 n2=1 nsp=2 k1=1,2 mag=1200,50 > recs.rsf       # one receiver at x=1200 m, z=50 m
gbwavelet n1=1501 d1=0.0005 freq=15 t0=0.1 |
gbacoustic2d vel=vel.rsf recs=recs.rsf sx=300 sz=50 > gather.rsf
```

The python package (`pip install -e .`, python 3.11 or newer) is a
stub: it carries the version and nothing else. Its one dependency is
the core at the pinned sha, over git, until the core publishes a
wheel.

## How this repo relates to the core

- **The core is pinned**, at the tag named in `meta/CORE_PIN`, both
  as the python dependency in `pyproject.toml` (at the pinned sha)
  and as the checkout this repo's ci runs gates from. The pin is
  bumped deliberately, never floated (ADR 0014).
- **The core is the tooling's single home.** No script in this tree
  is a copy of a core script; ci checks out the core at the pin into
  `build-core/` and runs the core's gates against this tree with
  their `--root` argument.
- **The device story binds here** (core
  `docs/design/gpu-device-story.md`): every device-capable tool has
  a cpu backend as its reference, and the cpu/gpu agreement gate
  runs wherever a card exists.
- **The core's code is compiled from the checkout**, never copied:
  libgb, the command-line layer and the vendored PocketFFT (`NOTICE`
  names it). The registry and the manuals under `docs/tools/` are
  generated by the core's `codegen --root` (`make gen`), and
  `make check` holds the committed files to it.

## Clean room

The core's `CLEANROOM.md` binds this repository identically, and
`CLEANROOM.md` here adds phase 11's rules: the literature first, the
CWP_CTEAM audit as the provenance record, flagged files unread.

## License

Apache-2.0 for code (`LICENSE`), CC-BY-4.0 for documentation
(`LICENSE-docs`), the same split as the core. The copyright holders
are named in `AUTHORS`.
