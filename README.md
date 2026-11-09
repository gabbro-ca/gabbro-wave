# gabbro-wave

Updated 2026-11-09 13:06 MST

Wave modelling for gabbro: finite-difference engines, acoustic first,
as a 1.x sibling of the core,
[gabbro](https://github.com/gabbro-ca/gabbro). Phase 11 opened on
2026-10-30 beside the 1.0 release work (the core's ADR 0070); no item
here gates the release, and 1.0's promise, a passive and continuous
processing framework, is unchanged.

**Status: scaffolded 2026-11-09, nothing built.** The repository
holds the core pin, the ci that runs the core's gates against this
tree, and a stub python package. No tool, kernel or specification
exists yet. Phase 11's step 0 (the audit re-pinned, the landing map
`docs/design/wave-suite.md` and the phase 11 handoff, all in the
core) comes before any specification.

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

Nothing builds yet. The checks need make, git, and a checkout of the
core at the pin `meta/CORE_PIN` names, one line, the tag and the full
sha it resolves to:

```sh
read -r tag sha < meta/CORE_PIN                 # the pin's tag and its sha
git clone https://github.com/gabbro-ca/gabbro.git ../gabbro
git -C ../gabbro checkout "$tag"                # the core at the pin
make core-pin CORE=../gabbro                    # the checkout is at the pin's sha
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

## Clean room

The core's `CLEANROOM.md` binds this repository identically, and
`CLEANROOM.md` here adds phase 11's rules: the literature first, the
CWP_CTEAM audit as the provenance record, flagged files unread.

## License

Apache-2.0 for code (`LICENSE`), CC-BY-4.0 for documentation
(`LICENSE-docs`), the same split as the core. The copyright holders
are named in `AUTHORS`.
