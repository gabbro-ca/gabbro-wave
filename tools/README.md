# Tools

Updated 2026-12-21 11:49 MST

One directory per tool, each with a `tool.toml`, the same registry
pattern as the core: the toml is the single source of truth and the
core's `scripts/codegen.py` generates the rest (`make gen CORE=<core>`
writes it, `make check CORE=<core>` holds the committed files to it).
What the engines share is in `src/wave/`: the difference weights, the
absorbing layer's profiles, the Lagrange stencils that sources and
receivers use, the wavelet's spectrum, and the readers of models and
coordinate tables.

Two tools live here, each with a generated manual under `docs/tools/`
(`gbacoustic2d --help` prints the usage, `gbwave doc acoustic2d` the
whole manual, references included):

| tool | what it does | backends | spec | what the tests hold it to |
|---|---|---|---|---|
| `acoustic2d` | the pressure gather of line sources in a 2-D acoustic medium of velocity and density, by staggered finite differences of order 2 to 16 with a convolutional perfectly matched layer and, on request, a free surface on top (the image of the pressure); volume sources or forces, pressure or particle-velocity receivers, by coordinate | cpu, cuda | `docs/specs/acoustic2d-v1.md` | the gates W1 to W13 of the spec: the analytic line-source solution, the measured convergence order, the layer's reflection, reciprocity, the stability limit, the dispersion line, linearity and time invariance, the refusals, W9, the cpu/gpu agreement gate, W10, the free surface against the method of images in closed form and on the grid, W11, the velocity receivers and the forces in closed form and in reciprocity with each other, W12, the wavefield snapshots against the receivers on their points, and W13, the double build against the single one and order 8 measured past the single floor |
| `elastic2d` | the gather of particle velocity, pressure or stress from line forces or line explosions in a 2-D isotropic elastic medium of P velocity, S velocity and density, P-SV motion, by staggered velocity-stress finite differences with a free surface (stress imaging) and a convolutional perfectly matched layer |cpu, cuda | `docs/specs/elastic2d-v1.md` | the gates E1 to E12 of the spec: Lamb's problem against its closed form, a layer over a half-space against a reflectivity reference, the two references against each other, reciprocity, the stability limit, linearity and time invariance, the refusals, and the explosion against its closed form in a whole space and against Garvin's solution under the free surface, the cpu/gpu agreement gate, the pressure and stress receivers against an explosion's closed form and in reciprocity with a force, the wavefield snapshots against the receivers on their points, and the double build against the single one |

Building needs a core checkout at the pin (`README.md`, Building).
Each file of a tool has one job: `main.c` is the command line and the
refusals, `<tool>_plan.c` builds the plan every backend runs (the
coefficients, the padded model, the layer, the stencils, the stability
limit), `<tool>_cpu.c` is the reference time loop, written as
separate linear operators (the spec's sect. 9 says why), and
`<tool>_cuda.cu` is the same loop on the card, one kernel per
operator, compiled only under `GB_WITH_CUDA=1`. A tool with two
backends takes `device=` (`auto`, `cpu`, `cuda`), and where a card is
present the agreement gate (`make agreement`) holds the card to the
cpu at one part in ten thousand, and to the same bytes under
`flush=n`. Every
`tool.toml` example runs in ci and prints what it says it prints
(`make examples`).
