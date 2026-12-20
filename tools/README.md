# Tools

Updated 2026-12-19 16:56 MST

One directory per tool, each with a `tool.toml`, the same registry
pattern as the core: the toml is the single source of truth and the
core's `scripts/codegen.py` generates the rest (`make gen CORE=<core>`
writes it, `make check CORE=<core>` holds the committed files to it).
What the engines share is in `src/wave/`: the difference weights, the
absorbing layer's profiles, the Lagrange stencils that sources and
receivers use, the wavelet's spectrum, and the readers of models and
coordinate tables.

One tool lives here, with a generated manual, `docs/tools/acoustic2d.md`
(`gbacoustic2d --help` prints the usage, `gbwave doc acoustic2d` the
whole manual, references included):

| tool | what it does | backends | spec | what the tests hold it to |
|---|---|---|---|---|
| `acoustic2d` | the pressure gather of line sources in a 2-D acoustic medium of velocity and density, by staggered finite differences of order 2 to 16 with a convolutional perfectly matched layer; sources and receivers by coordinate | cpu | `docs/specs/acoustic2d-v1.md` | the gates W1 to W8 of the spec: the analytic line-source solution, the measured convergence order, the layer's reflection, reciprocity, the stability limit, the dispersion line, linearity and time invariance, the refusals |

Building needs a core checkout at the pin (`README.md`, Building).
Each file of a tool has one job: `main.c` is the command line and the
refusals, `<tool>_plan.c` builds the plan every backend runs (the
coefficients, the padded model, the layer, the stencils, the stability
limit), and `<tool>_cpu.c` is the reference time loop, written as
separate linear operators (the spec's sect. 9 says why). Every
`tool.toml` example runs in ci and prints what it says it prints
(`make examples`).
