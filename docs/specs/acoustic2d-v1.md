# 2-D acoustic finite differences: spec, v1

Updated 2026-12-24 00:08 MST

**Status: spec, written 2026-12-19 before any code here**, per the
spec-before-code rule (`CONTRIBUTING.md`). *Amended 2026-12-19 16:56
MST, the day the cpu tool and its gates were built: the stability
limit of sect. 6 became the smaller of two bounds after a numerical
check, the gates of sect. 8 carry their measured values, and W2's gate
for orders 6 and 8 and W7's wording were restated from what was
measured; each change is marked where it was made. Amended 2026-12-19 17:18 MST
with the cuda backend, item 2: sect. 10 carries what was built and
measured, and the denormal flush of sect. 3 became the parameter
`flush=`. Amended 2026-12-20 10:40 MST: what a kernel of sect. 10 is handed, and
the card's speed, measured before and after. Amended 2026-12-21 10:59 MST, before
its code: the free surface, `free=`, in sect. 1, 2, 4, 5, 6, 7, 8
(gate W10), 9, 10, 11 and 12; and in sect. 9, where the adjoint is
written, by the maintainer's ruling of 2026-12-21. Amended 2026-12-21 11:13 MST, before its
code: receivers of particle velocity, `comp=`, and the force sources
that are their counterparts, `source=`, in sect. 1, 2, 3, 4, 6, 7, 8
(gate W11), 9, 10, 11 and 12. Amended 2026-12-21 11:34 MST, before its code: wavefield
snapshots, `snapout=`, in sect. 7, 8 (gate W12), 9, 10, 11, 12 and
13. Amended 2026-12-21 11:43 MST, before its code: a double-precision build of the cpu
backend, in sect. 3, 8 (gate W13), 10 and 11.* It governs the tool
`acoustic2d`, item 1 of phase 11's order of work (the core's ADR
0070), and its CUDA backend, item 2 (sect. 10). The engine is the one
the core's ADR 0079 builds full-waveform inversion on, and sect. 9
says how the time loop is laid out so that its adjoint can be written.

**Clean room.** Every method here is a textbook one, taken from the
papers of sect. 13 and from nothing else. Nothing under `~/CWP_CTEAM`
or any Madagascar tree was opened for this spec or the code it
governs, and no source of Deepwave, SPECFEM or Devito was read.
ADR 0070's step 0 (the audit re-pinned from headers and filenames,
`docs/design/wave-suite.md`, the phase 11 handoff) **is waived for
items 1 to 3 by the maintainer's ruling of 2026-12-19**, since the
three are built from the literature alone. Step 0 is still due before
item 4.

**How the choices were made.** Where the literature leaves a choice,
it was decided by the maintainer's five rules, in their order:
(1) reproducibility, (2) correct and smart computation, fast where it
matters, (3) interoperability, (4) minimal dependencies, (5)
documentation a reader can use. Sect. 11 lists each choice with the
rule that decided it.

## 1. What the tool computes

`acoustic2d` solves the first-order acoustic system for pressure $p$
and particle velocity $(v_x, v_z)$ in a 2-D medium of bulk modulus
$\kappa = \rho c^2$ and density $\rho$:

$$
\frac{1}{\kappa}\frac{\partial p}{\partial t}
  + \frac{\partial v_x}{\partial x} + \frac{\partial v_z}{\partial z}
  = \sum_s q_s(t)\,\delta(\mathbf{x}-\mathbf{x}_s),
\qquad
\rho\frac{\partial v_x}{\partial t} = -\frac{\partial p}{\partial x} + f_x,
\qquad
\rho\frac{\partial v_z}{\partial t} = -\frac{\partial p}{\partial z} + f_z.
$$

The source $q_s(t)$ is a **volume injection rate** per unit length of
the line source, in $\mathrm{m^2/s}$: the wavelet the tool is given.
With `source=fx` or `fz` the source is instead a **line force** per
unit length, $\mathbf{f} = F(t)\,\hat{\mathbf e}\,\delta(\mathbf{x}-\mathbf{x}_s)$
in N/m along $x$ or $z$ (down), as the elastic tool's forces are, and
the wavelet is $F(t)$ (*added 2026-12-21 11:13 MST*). Eliminating the velocity gives the second-order equation the pressure
satisfies,

$$
\frac{1}{\kappa}\frac{\partial^2 p}{\partial t^2}
  - \nabla\cdot\Big(\frac{1}{\rho}\nabla p\Big)
  = \sum_s \frac{dq_s}{dt}\,\delta(\mathbf{x}-\mathbf{x}_s),
$$

so with no density given ($\rho = 1\ \mathrm{kg/m^3}$) the tool solves
the constant-density wave equation
$c^{-2}\,\partial_t^2 p - \nabla^2 p = \dot q\,\delta$; a force
enters it as $-\nabla\cdot(\mathbf f/\rho)$. The fields are
at rest before the wavelet's first sample. The output is the pressure
at the receivers, in Pa for SI inputs, or with `comp=` the particle
velocity's components in m/s, or several of the three. With `free=y` the top of the
model, $z = o_1$, is a free surface, $p = 0$ there (sect. 5); by
default it is not, and the layer of sect. 5 is on all four sides.

## 2. Inputs and outputs

All files are rsf, float. Depth is on axis 1 and increases downward,
$x$ is on axis 2, as the core's `ttfield` reads a velocity model.

| file | shape | meaning |
|---|---|---|
| the input (positional, or stdin) | `n1` = $n_t$ samples at `d1` = $\Delta t$ from `o1`; `n2` = 1 or the number of sources | the wavelet $q(t)$, or $F(t)$ with a force, the core's `wavelet` tool's output. One trace is fired at every source; else trace $s$ is fired at source $s$ |
| `vel=` | `n1` = $n_z$ at `d1` = $\Delta z$ from `o1`; `n2` = $n_x$ at `d2` = $\Delta x$ from `o2` | the velocity $c$ in m/s, positive and finite |
| `den=` (optional) | the shape and sampling of `vel=` | the density $\rho$ in $\mathrm{kg/m^3}$, positive and finite; 1 everywhere when omitted |
| `srcs=`, or `sx=` and `sz=` | `n1` = 2, `n2` = sources | source coordinates $(x, z)$ in metres; `sx=`, `sz=` name one source |
| `recs=` | `n1` = 2, `n2` = receivers | receiver coordinates $(x, z)$ in metres |
| the output | `n1` = $\lfloor (n_t-1)/j_t \rfloor + 1$ at `d1` = $j_t\,\Delta t$ from the wavelet's `o1`; `n2` = receivers; `n3` = the components, when `comp=` names more than one | the pressure at each receiver, or each component `comp=` names, in its order |

**The wavelet's time axis is the modelling time axis.** The time step
is the wavelet's `d1`, the number of steps is its `n1`, and the tool
never resamples: a user who wants a finer step makes a finer wavelet.
`jt=` keeps every $j_t$-th sample of the output. The model file is the
physical domain; the absorbing layer is added outside it (sect. 5), so
every coordinate is a model coordinate. A source or receiver outside
the model's extent is refused.

Parameters: `order=4` (the spatial order, even, 2 to 16), `npml=20`
(cells of absorbing layer on each side; 0 leaves the reflecting edge
of sect. 3), `pmlr=1e-6` (the layer's theoretical
reflection coefficient at normal incidence, sect. 5), `free=n` (a
free surface on top, sect. 5), `source=volume` (`volume`, or a force
`fx` or `fz`), `comp=p` (a comma list of `p`, `vx` and `vz`, each at
most once, written on axis 3 in that order and named in the header
key `acoustic2d_comp`, as the elastic tool does), `jt=1`, `mem=`
(the gigabytes the run may hold, sect. 7), `flush=y` (sect. 3),
`device=auto` (sect. 10) and the universal `verbose=`.

The output's history line is the core's stamp (the tool, its version,
every parameter as typed, and the inputs), so the file says how it was
made, and the same call writes the same bytes.

## 3. The grid and the scheme

The staggered grid is Virieux's (1984, 1986) with Levander's (1988)
higher order in space. With $i$ along $x$ and $j$ along $z$:

| field | position | time level |
|---|---|---|
| $p$, $\kappa$ | $(i\,\Delta x,\ j\,\Delta z)$, the model's own nodes | $t_n = o_1 + n\,\Delta t$ |
| $v_x$, $b_x$ | $((i+\tfrac12)\Delta x,\ j\,\Delta z)$ | $t_{n+1/2}$ |
| $v_z$, $b_z$ | $(i\,\Delta x,\ (j+\tfrac12)\Delta z)$ | $t_{n+1/2}$ |

$\kappa_{i,j} = \rho_{i,j}\,c_{i,j}^2$ at the nodes. The buoyancy at a
velocity point is the reciprocal of the arithmetic mean of the two
densities it lies between (Moczo and others, 2002):
$b_{x;\,i+1/2,j} = 2/(\rho_{i,j}+\rho_{i+1,j})$ and
$b_{z;\,i,j+1/2} = 2/(\rho_{i,j}+\rho_{i,j+1})$.

**Space.** A first derivative of order $2M$ (`order=` is $2M$) at the
midpoint of a staggered pair is

$$
(D f)_{k+1/2} = \frac{1}{h}\sum_{m=1}^{M} c_m\,\big(f_{k+m} - f_{k-m+1}\big),
\qquad
c_m = \frac{(-1)^{m+1}}{2m-1}\prod_{l\ne m}\frac{(2l-1)^2}{\big|(2l-1)^2-(2m-1)^2\big|},
$$

the Taylor (maximal order) weights (Fornberg, 1988; Kindelan and
others, 1990): $c_1 = 1$ for order 2, and $9/8,\ -1/24$ for order 4.
$D^+$ takes nodes to the half points after them and $D^-$ takes half
points to nodes. Outside the computational grid every field is zero:
the pressure beyond the outermost nodes, and the velocity at every
half point that does not lie between two nodes. So
$D^- = -(D^+)^{\mathsf T}$ exactly, and the edge of the grid reflects
everything that reaches it.

**Time.** Leapfrog, second order. From rest ($p^0 = 0$,
$v^{-1/2} = 0$), for $n = 0, \dots, n_t-2$:

$$
v_x^{n+1/2} = v_x^{n-1/2} - \Delta t\; b_x\, D_x^+ p^n,
\qquad
v_z^{n+1/2} = v_z^{n-1/2} - \Delta t\; b_z\, D_z^+ p^n,
$$

$$
p^{n+1} = p^n - \Delta t\,\kappa\,\big(D_x^- v_x^{n+1/2} + D_z^- v_z^{n+1/2}\big)
        + \Delta t\,\kappa\; J\,\tfrac12\big(q^n + q^{n+1}\big).
$$

The source enters the pressure update at the half step, as the mean of
the two wavelet samples around it, which keeps the scheme second order
in time with the wavelet sampled where the pressure is. Sample $n$ of
the output is $R\,p^n$ for $n = 0, j_t, 2 j_t, \dots$. $J$ and $R$ are
sect. 4's.

**Forces and velocities.** *Added 2026-12-21 11:13 MST.* A force enters the velocity
update, which steps from $t_{n-1/2}$ to $t_{n+1/2}$ and so is centred
on $t_n$, with the wavelet's own sample $n$ and nothing averaged, as
the elastic tool's explosion enters its stresses:

$$
v_z^{n+1/2} = v_z^{n-1/2} - \Delta t\; b_z\, D_z^+ p^n + \Delta t\; b_z\, J_z F^n
$$

for `fz`, and the same along $x$ for `fx`; $J_x$, $J_z$ are sect. 4's
tables on the two velocity grids. Sample $n$ of a velocity component
is the mean of the two half levels around $t_n$,
$\tfrac12 R_z\big(v_z^{n-1/2} + v_z^{n+1/2}\big)$, which is $v_z(t_n)$
to second order: every component of the output is on the time axis
the output states, and a pressure and a velocity trace of one file
can be summed sample by sample. The last sample takes one more
velocity half step, which no pressure sample sees.

**Precision.** The fields and the arithmetic of the time loop are
single precision, as the files are; the setup (the coefficients, the
layer's profiles, the weights, the limits) is computed in double.

**A double-precision build.** *Added 2026-12-21 11:43 MST.* `make WAVE_DOUBLE=1` (into
`build-double` by default) builds the cpu backend with the fields,
the coefficient arrays, the difference weights, the layer's profiles
and the cell area of the time loop in double, the one type
`wave_real`, and writes its gather and its snapshots in double
(`native_double`), as it computed them; the inputs stay as they are
read, single, and so do the Lagrange weights of sources and
receivers, which a gradient check holds fixed. *Restated 2026-12-21 11:49 MST, before
the code was committed: first written with the files single. A
gradient checked by finite differences is a difference of two misfits
of relative size $\delta$, which a single file rounds at $6\times10^{-8}$.* It is a build option and not a parameter, so the single
build's loop is not slowed by a branch and writes the bytes it wrote.
It is for gradient checks by finite differences and for convergence
measured past single precision's floor; the card's backend is single
only, and `WAVE_DOUBLE=1` with `GB_WITH_CUDA=1` is refused by the
Makefile. A file written by the double build says so in its header,
`acoustic2d_real="double"`, so the bytes say which arithmetic made
them, as `flush=` does on the history line.

**Denormal numbers, `flush=`.** The numerical precursor that runs
ahead of a wavefront decays through the numbers below the smallest
normal single, $1.2\times10^{-38}$, and an x86 processor does
arithmetic on those some hundred times slower. With `flush=y`, the
default, the cpu time loop on x86 takes them as zero (the processor's
flush-to-zero and denormals-are-zero modes, set for the loop and
restored after it). With `flush=n` it keeps them, as IEEE 754 has it.
Other processors and the card pay no such cost, and `flush=` changes
nothing there.

What it buys and what it costs, measured on agirard-gpu (an i7-9750H,
gcc 13.3) on a 1001 by 1001 model over 2000 steps: 15.6 s against
21.0 s at order 4, and 20.8 s against 34.8 s at order 8. The gather
moves by rounding alone, $5\times10^{-7}$ of its largest value on
the fixture that measures it (W9), because a flushed number changes
the last bit of what is later computed from it, as any change of
rounding does. `flush=` is on the command line, so it is in the
output's history line: a file says which arithmetic made it. *The
flush was added 2026-12-19 from the first run on a Linux x86 machine,
and became a parameter the same day, 2026-12-19 17:18 MST, when the cuda backend
showed what it costs: under `flush=n` the two backends write the same
bytes (sect. 10).*

## 4. Sources and receivers by coordinate

A coordinate $x$ is taken to grid units, $\xi = (x - o)/h$, on each
axis. Along each axis the weights are those of the Lagrange polynomial
through $2M$ consecutive nodes $k_0, \dots, k_0+2M-1$, where
$k_0 = \lfloor\xi\rfloor - M + 1$ moved, where needed, so that the
stencil stays inside the computational grid:

$$
w_k(\xi) = \prod_{l\ne k}\frac{\xi - l}{k - l}.
$$

The 2-D weight of node $(i,j)$ is the product $w_i(\xi_x)\,w_j(\xi_z)$.

- **Sampling**, $R$: the output is $\sum_{i,j} w_i w_j\,p_{i,j}$,
  polynomial interpolation of degree $2M-1$, whose error is of the
  scheme's own order.
- **Injection**, $J$: the source adds
  $w_i w_j\,/(\Delta x\,\Delta z)$ times its amplitude at node $(i,j)$,
  a discrete delta of unit integral whose first $2M-1$ moments about
  the source position are those of the delta (the moment conditions of
  Waldén, 1999).

The two use one weight function, so **$R$ at a point is the transpose
of $J$ at that point, times the cell area**. On a node the weights are
1 at that node and 0 elsewhere: a source or a receiver on a node is
exactly that node, and order 2 is bilinear. Hicks's (2002)
Kaiser-windowed sinc was the alternative; it was not taken because it
carries a tuned window parameter (sect. 11).

**Under a free surface** (`free=y`, sect. 5) the stencil along $z$ is
not moved down at the top. It reaches above the surface, as the one
of a point in the whole space would, and what it reaches there is
folded back: the weight of node $-k$ is taken from node $k$ with its
sign turned, since the pressure above the surface is the odd image of
the pressure under it. Node $j \ge 0$ then has the weight
$w_j - w_{-j}$, and the surface row's own weight is
$w_0 - w_0 = 0$. Injection with the folded weights is the source and
its negative image (the method of images, Morse and Feshbach, 1953)
spread by the same Lagrange polynomial, and sampling with them is
that polynomial through the odd extension of the field, so both keep
the scheme's order up to the surface, and $R$ is still $J$'s
transpose times the cell area. *Added 2026-12-21 10:59 MST.*

**Forces and velocity receivers** (*added 2026-12-21 11:13 MST*) use the same weights
on the grid of their component: $v_x$'s points, half a cell along $x$
from the nodes, and $v_z$'s, half a cell along $z$. A force is spread
with $w_i w_j\,/(\Delta x\,\Delta z)$, scaled by the buoyancy at each
point as the velocity update scales it; a receiver reads its
component's points with $w_i w_j$. Under a free surface $v_x$ is odd
about it, as $p$ is, and $v_z$ even, so their stencils fold with the
sign turned and kept: point $j$ of $v_z$, at $(j+\tfrac12)\Delta z$,
takes $w_j + w_{-1-j}$. A $v_z$ receiver on the surface reads the
value there of the even extension, which is not zero, and a vertical
force on it is the limit of a buried one and its image; $v_x$ and a
horizontal force on it read and fire nothing, as $p$ and a volume
source do.

## 5. The absorbing boundary

The computational grid is the model padded by `npml` cells on each of
its four sides, with the edge values of $c$ and $\rho$ carried
outward. Beyond the padded grid the fields are zero (sect. 3), a
reflecting edge, which is all that remains with `npml=0`.

Inside the layer each spatial derivative is replaced by its
convolutional PML form with the complex-frequency-shifted stretch
(Roden and Gedney, 2000; Komatitsch and Martin, 2007), with
$\kappa_{\mathrm{PML}} = 1$:

$$
\tilde\partial_x f = \partial_x f + \psi,
\qquad
\psi^{n} = \beta\,\psi^{n-1} + a\,(\partial_x f)^{n},
\qquad
\beta = e^{-(d+\alpha)\Delta t},
\quad
a = \frac{d}{d+\alpha}\,(\beta - 1),
$$

one memory variable $\psi$ per derivative and per point of the layer:
$\partial_x p$ at the $v_x$ points and $\partial_x v_x$ at the nodes
in the two layers across $x$, the same in $z$. The profiles depend on
the depth into the layer as a fraction $\zeta \in [0, 1]$ of its
thickness $L = \mathtt{npml}\cdot h$, evaluated at each point's own
position (the nodes and the half points differ by half a cell):

$$
d(\zeta) = d_0\,\zeta^2,
\quad
d_0 = -\frac{3\,c_{\max}\,\ln(\mathtt{pmlr})}{2L},
\qquad
\alpha(\zeta) = \pi f_{\mathrm{peak}}\,(1-\zeta),
$$

$d_0$ after Collino and Tsogka (2001), with $c_{\max}$ the model's
largest velocity and $f_{\mathrm{peak}}$ the frequency at which the
wavelet's amplitude spectrum is largest (sect. 6).

**The free surface, `free=y`.** *Added 2026-12-21 10:59 MST.* The top of the model
is a pressure-release surface, $p = 0$ on the row of nodes at
$z = o_1$, row $j = 0$. No layer is added above the model; the layer
is on the two sides and under it, and reaches the surface at the two
top corners. The method is the image of the pressure across that
row, the acoustic case of Levander's (1988) stress imaging:

1. $p_{i,0} = 0$, always.
2. Above the surface the pressure is its odd image,
   $p_{i,-j} = -p_{i,j}$, and the vertical velocity its even image,
   $v_{z;\,i,-j-1/2} = v_{z;\,i,j+1/2}$. Before each half step the
   images are written into the $M$ rows of halo above row 0, and the
   half steps then run at full order on every row, the surface's
   neighbours included.
3. Nothing else changes: $v_x$ on row 0 stays zero because $p$ does,
   and no coefficient above the surface is ever read.

With the images the scheme on the half-space **is** the scheme on the
whole space, the model mirrored about row 0, restricted to fields odd
about that row: every operator of sect. 3 maps such fields to such
fields, and the images write exactly the values the whole-space
scheme would hold there. So the surface is exact to the interior's
order, with no lowering of order at the top as the elastic tool needs
(its spec, sect. 4), and the free-surface run is the whole-space run
of a source and its negative image (W10 holds it to that). It is also
why the scheme keeps the symmetry of sect. 9: the restricted operators
are symmetric under the same weights.

`free=n`, the default, leaves everything as it was before `free=`
existed: the layer on all four sides, and the same bytes from every
call. The vacuum formulation (zero velocity above the surface) and
the surface between grid rows were not taken, for the reasons the
elastic spec's sect. 4 gives and because the images are exact here.

## 6. What the tool refuses, and what it warns of

Everything below is settled before the output is opened, so a refusal
leaves no file.

**The wavelet's spectrum.** The amplitude spectrum of the wavelet
(the sum over traces when there are several) gives two frequencies:
$f_{\mathrm{peak}}$, where it is largest, and $f_{\max}$, the highest
frequency at which it is at least 1 percent of that largest value.

**Stability: refused.** Eliminating the velocity, the scheme is
$M\,\delta_t^2 p + K p = \dots$ with $M = \mathrm{diag}(1/\kappa)$ and
$K = (D^+)^{\mathsf T} b\, D^+$, stable when
$\Delta t^2\,\lambda_{\max}(M^{-1}K) \le 4$ (Courant, Friedrichs and
Lewy, 1928). With $C = \sum_m |c_m|$, the Cauchy-Schwarz inequality
bounds the largest eigenvalue twice over, once summing over the nodes
and once over the half points:

$$
\Lambda_{\mathrm n} = 2C\,\max_{i,j}\ \kappa_{i,j} \sum_{m=1}^{M} |c_m|
  \left[\frac{b_{x;\,i-m+1/2,j} + b_{x;\,i+m-1/2,j}}{\Delta x^2}
      + \frac{b_{z;\,i,j-m+1/2} + b_{z;\,i,j+m-1/2}}{\Delta z^2}\right],
$$

$$
\Lambda_{\mathrm h} = 2C\Big(\frac{1}{\Delta x^2}+\frac{1}{\Delta z^2}\Big)
  \max_{s}\ b_s \sum_{m=1}^{M} |c_m|\,\big(\kappa_{s+m-1/2} + \kappa_{s-m+1/2}\big),
$$

the second over every half point $s$ of either kind, with the moduli
taken along that half point's own axis. Both are bounds, so

$$
\Delta t_{\max} = \frac{2}{\sqrt{\min(\Lambda_{\mathrm n},\,\Lambda_{\mathrm h})}} .
$$

In a homogeneous medium both give the familiar limit
$\Delta t_{\max} = 1 \big/ \big(c\,C\sqrt{\Delta x^{-2}+\Delta z^{-2}}\big)$,
which is sharp. That limit taken from the largest velocity alone is
not a bound once density varies (in one dimension, at order 4 across
a hundredfold density step, the true limit lies 0.9 percent under
it); $\Delta t_{\max}$ above always is. It costs little: on small
models whose largest eigenvalue was computed outright it lay 1 to 3
percent under the true limit for a water-over-rock contrast and for a
density step of 2.5, and 13 percent under at order 8 across a tenfold
density step. A wavelet whose `d1` exceeds $\Delta t_{\max}$ is
refused, and the message gives the limit.

*Under a free surface* (added 2026-12-21 10:59 MST) the two bounds are taken over
the model mirrored about the surface: a stencil that reaches above it
reads the images of the moduli and buoyancies under it, not the zeros
of an edge. The free-surface scheme is the whole-space scheme on that
mirrored model restricted to odd fields (sect. 5), so its eigenvalues
are among the whole-space ones and the bound holds. In a homogeneous
medium the limit is the one without the surface.

**Dispersion: warned of.** Along a grid axis the scheme carries a
wavenumber $k$ at the phase velocity $c\,(1-\varepsilon)$ in the limit
of a small time step, with

$$
\varepsilon(kh) = 1 - \frac{2}{kh}\sum_{m=1}^{M} c_m \sin\!\big((2m-1)\,kh/2\big).
$$

The tool evaluates it at the shortest wavelength of the run,
$kh = 2\pi f_{\max}\,h_{\max}/c_{\min}$ with $h_{\max}$ the larger of
$\Delta x$ and $\Delta z$, and prints one line on stderr when
$\varepsilon > 0.02$, or when that wavelength has fewer than two
points: the points per wavelength, the error, and the remedy. Two
percent is where the rules of thumb lie: 10 points per wavelength at
order 2 (Alford and others, 1974) gives 1.6 percent, 5 at order 4
(Levander, 1988) gives 1.1 percent. The run goes on: a coarse run is a
legitimate first look, and the line says what it costs.

**A wavelet that does not start at rest: warned of.** When the first
sample exceeds $10^{-3}$ of the wavelet's largest, one line says so:
the fields start from rest, so the wavelet is switched on with a step.

**A point on the free surface: warned of.** *Added 2026-12-21 10:59 MST.* The
pressure on the surface is held at zero, so a source on it fires
nothing and a receiver on it reads zeros, which is the right answer
and not an error. One line says how many sources and how many
receivers lie on it (within $10^{-6}$ of a cell), and that a point
under it, however shallow, does fire and record. *Since 2026-12-21 11:13 MST:* the
sources counted are volume sources and forces along $x$, the
receivers counted are those whose components include $p$ or $v_x$;
a vertical force and $v_z$ on the surface are not zero.

**Also refused:** a `vel=` or `den=` that is not float, not 2-D, or
holds a value that is not positive and finite; a `den=` whose shape or
sampling differs from `vel=`; `order=` not even or outside 2 to 16; a
model with fewer than `order` nodes on an axis; `npml` or `jt` out of
range; `pmlr` outside $(0, 1)$; `source=` not `volume`, `fx` or
`fz`, or `comp=` naming anything but `p`, `vx` and `vz`, or one of
them twice (*added 2026-12-21 11:13 MST*); with a force or a velocity component, a
model with fewer than `order` + 1 nodes on an axis, since the
velocity grids hold one point fewer; no source, or both `srcs=` and
`sx=`/`sz=`; no `recs=`; a coordinate table that is not `n1` = 2; a
source or receiver outside the model; a wavelet with fewer than two
samples, a `d1` that is not positive, or an `n2` that is neither 1 nor
the number of sources; a run whose memory exceeds `mem=`.

## 7. Memory and progress

The run holds the wavelet, the output, and on the padded grid three
fields and three coefficient arrays ($\kappa\,\Delta t$,
$b_x\,\Delta t$, $b_z\,\Delta t$), single precision, plus the layer's
memory variables on the layers alone. With `free=y` the padded grid
has no layer rows above the model. A velocity component or a force
adds its table, and the gather holds every component `comp=` names. The need is stated against
`mem=` before anything is allocated. One call runs one process on one
core; many shots are many calls, which the flow engine's pool runs
side by side.

Progress: on a terminal, one updating stderr line (steps done, time
elapsed and left) and the total runtime at the end; the same as lines
under `verbose=y`; nothing when stderr is redirected. `verbose=y` also
prints the setup in one line: the padded grid, the time step against
its limit, $f_{\mathrm{peak}}$ and $f_{\max}$, and the velocity range.

**Wavefield snapshots.** *Added 2026-12-21 11:34 MST.* `snapout=` names a second
output, which holds one component of the wavefield, `snapcomp=` (`p`,
the default, `vx` or `vz`), on the model's own points of that
component's grid every `jsnap=`-th step (by default `jt=`'s):

- axis 1, depth: the component's points within the model, $n_z$ for
  $p$ and $v_x$, $n_z - 1$ for $v_z$, from $o_1$, or $o_1 + \Delta z/2$
  for $v_z$; axis 2, $x$, the same with $v_x$ on the half points;
  axis 3, time: $\lfloor (n_t-1)/j_{\rm snap} \rfloor + 1$ snapshots at
  $j_{\rm snap}\,\Delta t$ from the wavelet's `o1`. The header key
  `acoustic2d_snapcomp` names the component.
- **A snapshot's sample at a point is the sample a receiver at that
  point would record at that time**, to the bit: $p^n$, or a
  velocity's mean of its two half levels (sect. 3), each taken in
  double as the receiver's sum takes it. The absorbing layer is not
  in the file.
- Memory: one snapshot of the component in single precision, and for
  a velocity the level before $t_n$ in double, on the host (and on
  the card, with `device=cuda`); they are in the need checked against
  `mem=`. Each snapshot is written as it is taken, so the file's size
  on disk, $4\,n_1 n_2 n_3$ bytes, is not held in memory: `verbose=y`
  states it, with the memory need.

**Checkpoints, not in this item.** An adjoint run reads the forward
field backward in time. The snapshots above store it all, at $n_t$
fields; a long run cannot. The scheme is a fixed linear recursion on
the state of sect. 9 (three fields and the layer's memory variables),
so the forward field can be recomputed from saved states: with $s$
saved states and the binomial schedule of Griewank and Walther (2000)
the number of forward steps recomputed grows like $\log n_t$ per step
for $s$ of order $\log n_t$, and Symes (2007) gives the same schedule
for reverse time migration. Saving only the outermost $M$ rows and
columns at every step and running the recursion backward is the other
known route; the absorbing layer is not reversible, so it saves the
layer's state too. Both need the state to be saved and restored
whole, which sect. 9's layout allows, and neither is built here.

## 8. Verification: the gates

Each is a test in `tests/test_acoustic2d.py`, run by `make test`, with
its reference computed independently in numpy inside the test. The
tolerances are stated here first; a measured value is recorded beside
each when the gate first passes.

- **W1, the homogeneous medium against the analytic solution.** In a
  homogeneous medium the pressure of a line source is
  $p(r,t) = \rho\,\partial_t\,[\,G * q\,]$ with the 2-D Green's
  function $G(r,t) = H(t - r/c)\,\big/\,\big(2\pi\sqrt{t^2 - r^2/c^2}\big)$
  (Morse and Feshbach, 1953, sect. 7.3). The test evaluates the
  convolution by the substitution $\tau = (r/c)\cosh u$, which removes
  the square-root singularity, with the Ricker wavelet's derivative in
  closed form. Receivers on nodes and between nodes, along an axis and
  oblique. Gate: the largest difference is below **1 percent** of the
  analytic trace's largest value, at every receiver, at `order=8`.
  *Measured 2026-12-19: 0.05 percent, with $\rho = 1300$ and 12 points
  per shortest wavelength.*
- **W2, the measured convergence order.** The same medium on grids of
  spacing $h$, $h/2$, $h/4$ at one fixed, small time step, the source
  and receivers on nodes of all three, in a model whose edges are too
  far for anything to return. The order is the slope of the error
  against $h$. Gate: for `order=2` and `order=4`, measured against the
  analytic solution, the slope is within **0.3** of the order. For
  `order=6` and `order=8`, where the error against the analytic
  solution reaches the time step's own, the slope is measured between
  successive grids (the time step's error is the same on all three and
  cancels) and lies **between the order less 1 and the order plus
  0.5**, which tells each order from the one below it.
  *Measured 2026-12-19: 2.04, 4.13, 5.80 and 7.56. The gate for orders
  6 and 8 was first written as within 0.5 of the order and restated
  the same day: the slope approaches the order from below as the grid
  is refined, and in single precision the differences between grids
  reach the rounding floor (about $3\times10^{-6}$ of the trace)
  before order 8 comes within 0.5 of its asymptote. Order 8 was
  measured the same, 7.5 to 7.6, at three time steps and two model
  sizes.*
- **W3, the layer's reflection.** A source near one edge of a
  homogeneous model, receivers along that edge seeing the layer at
  incidences from normal to 60 degrees, against the same run in a
  model so large that nothing returns from its edges within the
  record. Gate: with the defaults (`npml=20`, `pmlr=1e-6`,
  `order=4`), the largest difference is below **0.1 percent**
  ($-60$ dB) of the reference's largest value; with `npml=0` the same
  measure exceeds 10 percent, so the gate measures what it claims to.
  *Measured 2026-12-19: the default layer returns $1.0\times10^{-5}$
  ($-100$ dB), a bare edge 91 percent.*
- **W4, reciprocity.** A heterogeneous model (a dipping interface, an
  inclusion, contrasts in both $c$ and $\rho$), a source and a
  receiver at points between nodes; the trace with the two swapped.
  Gate: the two agree to **$10^{-4}$** of the trace's largest value.
  The scheme is reciprocal to rounding, not only to truncation:
  $M$ and $K$ of sect. 6 are symmetric, $R$ is $J$'s transpose, and
  the layer multiplies each derivative by a diagonal operator, which
  leaves the frequency-domain operator complex-symmetric.
  *Measured 2026-12-19: $1.5\times10^{-6}$ at order 4 and at order 8.*
- **W5, the stability limit.** A time step 1 percent under
  $\Delta t_{\max}$ runs and stays bounded over a long record; one
  0.1 percent over is refused, with the limit in the message and no
  output left; a density contrast lowers the limit as sect. 6 says,
  and the run just under that limit stays bounded.
- **W6, the dispersion line.** Printed on a grid too coarse for the
  wavelet, with the points per wavelength it states equal to the
  test's own count; absent on a fine one.
- **W7, the loop is linear and time-invariant.** The gather of
  $a\,q_1 + b\,q_2$ is $a$ times that of $q_1$ plus $b$ times that of
  $q_2$, and two sources fired from a two-trace wavelet give the sum
  of the two single-source gathers, each to **$10^{-4}$** of the
  gather's largest value (*measured 2026-12-19:* $2\times10^{-5}$, the
  rounding of single precision). A wavelet whose first sample is zero,
  delayed by $k$ samples, gives the gather delayed by $k$ samples, bit
  for bit; so does a shifted time origin; and `jt=` keeps every
  $j_t$-th sample of the full gather, bit for bit. *The condition on
  the first sample was added 2026-12-19: a wavelet that starts off
  zero is, once delayed, a different wavelet at its first step.*
- **W8, the refusals** of sect. 6, each leaving no output behind.
- **W10, the free surface** (`free=y`, sect. 5). *Added 2026-12-21 10:59 MST, before
  its code.* Six parts.
  - *The images in closed form.* W1's homogeneous medium under the
    surface, a source between nodes 47.3 m down, receivers from 2.1
    m under the surface (within the first cell) to 120 m, near and
    far. The reference is W1's line source less the same source at
    the image point, $z \to -z_s$, which is the exact solution of the
    half-space. Gate: **1 percent** of each trace's largest value at
    `order=8`, W1's gate.
  - *The images on the grid.* The same scheme with `free=n` on the
    model mirrored upward about the surface row, with the layer on
    every side, a source and its image fired from a two-trace wavelet
    $(q, -q)$: the free-surface gather equals that one to
    **$10^{-4}$** of its peak, the rounding of single precision
    (W4's and W7's gate), at `order=8`, with the source 0.37 of a cell
    under the surface, where its stencil folds over three rows, and
    receivers within four cells of it. An image written into a wrong
    row or with a wrong sign moves this by orders of magnitude more.
  - *The layer on the other three sides.* As W3, a source 20 m under
    the surface near one side, receivers along the first rows under
    the surface and down that side, past the corner where the side
    layer meets the surface; against the same run in a model 900 m
    larger to the sides and below, the surface where it was. Gate:
    with the defaults, **$10^{-3}$** of the reference's peak (W3's);
    with `npml=0` more than 10 percent.
  - *Reciprocity under the surface.* W4's heterogeneous model with
    `free=y`, a point 0.37 of a cell under the surface and between
    nodes in $x$, and a point at depth, swapped: **$10^{-4}$** of the
    trace's peak at orders 4 and 8 (W4's gate, since sect. 5 says the
    symmetry is kept). A point **on** the surface fires nothing and
    reads nothing: its gathers are zero to the bit, and the line of
    sect. 6 is printed.
  - *Stability under the surface.* The limit a refusal names is this
    file's bound on the model mirrored about the surface (sect. 6), to
    $10^{-5}$, in a homogeneous model (where it is the limit without
    the surface) and under a density step two rows under it (where
    it is not); a run 1 percent under it, every other edge reflecting
    (`npml=0`), stays bounded.
  - *The card*: W9's agreement, on the fixtures of the first, third
    and fourth parts.

  `free=n` is the default, and W1 to W9 hold unchanged under it.
  That the gathers of `free=n` are the bytes the tool wrote before
  `free=` existed is measured once, by hand, against the build of
  the commit before it, and recorded here.
  *Measured 2026-12-21 11:09 MST on the cpu (an arm64 mac, clang 21): the images in
  closed form 0.09 percent, the receiver 2.1 m under the surface
  0.07 percent; on the grid $8\times10^{-7}$; the layer beside the
  surface $8\times10^{-6}$ ($-102$ dB), bare edges 89 percent;
  reciprocity $5\times10^{-6}$; the limits named to the bound, which
  the light top rows put 0.8 percent (order 4) and 2.7 percent (order
  8) under the one without the surface. A receiver first placed 15.6
  m over the source measured 0.7 percent: it lay inside the source's
  stencil of 8 nodes, which is the source's near field and not the
  surface, and order 16 made it 1.8 percent. It was moved 80 m to
  the side before the gate was run again. The gathers of `free=n`
  are the bytes of the build before `free=` on the fixtures of W1,
  W3 (with the layer and without), W4 at order 8 and W9's twelve
  sources.*

  *Measured on the card 2026-12-24 00:08 MST on agirard-gpu (Quadro RTX 4000,
  CUDA 12.9, gcc 13.3), from fresh clones of the branch and of the
  core at the pin, built with warnings as errors: W9 on W10's
  fixtures $2.5\times10^{-7}$ (the layer beside the surface) to
  $5.6\times10^{-6}$ (reciprocity at order 8) of the peak, and the
  same bytes under `flush=n`.*

- **W11, velocity receivers and forces** (`comp=`, `source=`,
  sect. 3 and 4). *Added 2026-12-21 11:13 MST, before their code.* Five parts.
  - *In closed form.* W1's medium. The velocity of a volume source is
    $\mathbf v = -\nabla[G * q]$ (from $\rho\,\partial_t\mathbf v =
    -\nabla p$ and W1's $p$), and the pressure of a force along
    $\hat{\mathbf e}$ is $p = -\partial_e[G * F]$, the derivative taken
    at the receiver; both are written in the test by W1's substitution,
    differentiated in $r$ under the integral. Receivers on nodes and
    between them, along an axis and oblique, $v_x$ and $v_z$ of a
    volume source, $p$ of `fx` and of `fz`. Gate: **1 percent** of
    each trace's peak at `order=8`, W1's, with the velocity compared at
    the output's own times (sect. 3). The same under a free surface,
    against the source less its image (W10's first part), with $v_z$
    and $v_x$ receivers on the surface and under it.
  - *Reciprocity between the two kinds.* From the scheme alone (sect.
    9): a volume source at $A$ read as $v_z$ at $B$ gives $g_1$, a
    force `fz` at $B$ read as $p$ at $A$ gives $g_2$, each fired with
    the same wavelet, and
    $g_1[n] = -\tfrac14\big(g_2[n-1] + 2g_2[n] + g_2[n+1]\big)$ for
    $n \le n_t - 2$, $g_2[-1] = 0$; the same along $x$. The minus is
    the continuum's: the divergence of $p_1\mathbf v_2 - p_2\mathbf v_1$
    integrates to zero over the whole space, so
    $\mathbf f_1\cdot\mathbf v_2 + p_1 q_2 = \mathbf f_2\cdot\mathbf v_1
    + p_2 q_1$ at the sources. The three-sample mean is the two time means of
    sect. 3, the source's and the receiver's, which the force does not
    carry. Gate: **$10^{-4}$** of the peak, W4's, in W4's heterogeneous
    model at orders 4 and 8, both points between nodes; and under a
    free surface with $B$ **on** it, $v_z$ read there and `fz` fired
    there.
  - *Reciprocity between two forces*: `fz` at $A$ read as $v_x$ at
    $B$ against `fx` at $B$ read as $v_z$ at $A$, equal sample for
    sample, to **$10^{-4}$**.
  - *The components side by side.* `comp=p,vx,vz` is `comp=p`,
    `comp=vx` and `comp=vz` on axis 3 in that order, bit for bit; one
    component writes no axis 3; the header names them.
  - *The card*: W9's agreement on the fixtures of the first two parts.

  *Measured 2026-12-21 11:21 MST on the cpu (an arm64 mac, clang 21): in closed form 0.05
  percent in the whole space and 0.09 percent under the free surface,
  $v_z$ on it included; reciprocity across the two kinds and between
  two forces $2\times10^{-6}$, with $B$ on the surface too. Without
  the three-sample mean the same two gathers differ by
  $2.4\times10^{-4}$ of the peak, past the gate: the gate measures
  the mean. With `source=volume` and `comp=p`, the defaults, the
  gathers are the bytes of the build before `free=` on the fixtures
  of W1, W3, W4 and W9's twelve sources, as for W10.*

  *Measured on the card 2026-12-24 00:08 MST on agirard-gpu, as for W10: W9 on W11's
  fixtures $1.0\times10^{-6}$ (a volume source read as velocity),
  $1.4\times10^{-6}$ (a force read as pressure), $2.0\times10^{-6}$
  (the two kinds swapped) and $1.4\times10^{-6}$ (the same under the
  free surface) of the peak, and the same bytes under `flush=n`. On
  sect. 10's benchmark the defaults write the bytes of the build before
  `free=` on both backends, the card in 0.75 s.*

- **W12, wavefield snapshots** (`snapout=`, sect. 7). *Added 2026-12-21 11:34 MST,
  before their code.* For each component, a run with receivers on
  points of that component's grid (between, at and near the layer's
  edge, and under a free surface just under it) and `snapout=`: each
  receiver's trace is, sample for sample and **to the bit**, the
  snapshot's samples at its point, with `jsnap=` and `jt=` equal; a
  `jsnap=` that is not `jt=` takes every `jsnap=`-th of the full
  trace's samples, bit for bit; the file's axes are the ones stated;
  the gather of a run with `snapout=` is the bytes of the same run
  without it; a run whose snapshot buffers pass `mem=` is refused with
  the need, as is a `snapcomp=` the tool does not have, or a
  `jsnap=` under 1. On the card, W9: the cpu and the card write the
  same snapshot bytes with `flush=n`.
  *Measured 2026-12-21 11:42 MST on the cpu (an arm64 mac, clang 21): every receiver
  is its point's snapshots to the bit, for $p$, $v_x$ and $v_z$, with and
  without the free surface; the need against `mem=` grows by one
  snapshot and its level, $12\,n_1 n_2$ bytes for $v_z$.*
  *Measured on the card 2026-12-24 00:08 MST on agirard-gpu, as for W10: the card and
  the cpu write the same snapshot bytes under `flush=n`, for $p$,
  $v_x$ and $v_z$, with and without the free surface. On sect. 10's
  benchmark, 100 snapshots of $p$ (`jsnap=20`, 400 MB) cost the card
  0.45 s (1.19 s against 0.74 s) and the cpu about 0.3 s, and the
  gather is the bytes of the run without `snapout=`.*

- **W13, the double build** (sect. 3). *Added 2026-12-21 11:43 MST, before its code.*
  Run by `make test` beside the suite, against `build-double`.
  - On W1's fixture the double gather agrees with the single one to
    **$10^{-4}$** of its peak, single precision's rounding (W4's and
    W7's gate), and with the analytic trace to W1's gate.
  - W2's order 8, measured between successive grids of 10, 5 and 2.5
    m in the double build, each gather first through the same low-pass
    at six times the wavelet's peak frequency, lies **within 0.3 of
    8**, which single precision could not show (W2's note): its
    differences between grids reach the single floor first.
    *Restated 2026-12-21 11:49 MST from what was measured: first written without the
    low-pass, the slope was 5.98 with the files single and 6.03 with
    them double. The wavelet is a single file, and its rounding, white
    and some $6\times10^{-8}$ of its peak, is propagated differently by
    each grid at the frequencies none of them resolves: the difference
    between 5 and 2.5 m stopped near $1.5\times10^{-7}$ of the trace,
    and fell with the time step to $7\times10^{-8}$ at a quarter of it.
    Through the low-pass it is $4.2\times10^{-8}$. The filter takes
    nothing of the signal: the difference between 10 and 5 m is the
    same with it and without, to four figures.*

  *Measured 2026-12-21 11:49 MST on the cpu (an arm64 mac, clang 21): double against
  single on W1's fixture $1.0\times10^{-6}$ of the peak, and against
  the line source $4.9\times10^{-4}$; order 8 in double 7.88, in single
  under the same measure 5.62.*
  - The header says `acoustic2d_real="double"`, and the single build's
    does not.

**W9**, the cpu/cuda agreement gate, is sect. 10's.

## 9. The adjoint, later

ADR 0079 asks that the engine be built so its adjoint can be written.
Nothing below is built in item 1 beyond the structure. The adjoint
propagation is written in this repository, beside the loop it
transposes, and its dot-product test is a gate here; `gabbro-image`
keeps the dot-product test of the RTM operator (ADR 0070) and
`gabbro-inversion` the gradient (ADR 0079). *Restated 2026-12-21 10:59 MST by
the maintainer's ruling of 2026-12-21; until then this paragraph said
that the adjoint and its dot-product test were `gabbro-inversion`'s
first FWI item.*

**The loop is a product of linear operators.** With the state
$u^n = (p^n,\ v^{n-1/2},\ \psi^{n})$, one step is
$u^{n+1} = S\,u^n + F\,\bar q^{\,n}$, with $S$ a fixed matrix (it
depends on the model, not on time or on the fields),
$\bar q^{\,n} = \tfrac12(q^n + q^{n+1})$, and the gather is
$d^n = R\,u^n$. The whole run is therefore
$d = \mathcal{R}\,\mathcal{P}\,\mathcal{F}\,\mathcal{A}\;q$: the
two-sample mean $\mathcal{A}$, the injection $\mathcal{F}$
($J$ scaled by $\kappa\,\Delta t$), the propagation $\mathcal{P}$
(the recursion with $S$), and the sampling $\mathcal{R}$. Its adjoint
is $\mathcal{A}^{\mathsf T}\mathcal{F}^{\mathsf T}\mathcal{P}^{\mathsf T}\mathcal{R}^{\mathsf T}$:
the recursion $\lambda^{n} = S^{\mathsf T}\lambda^{n+1} + R^{\mathsf T} r^n$
run backward in time.

**The code keeps the four apart.** The kernel is written as separate
functions, each one linear operator on plain arrays: the velocity
half step, the pressure half step, the layer's correction to each,
the injection, and the sampling. None reads a parameter or a file,
and the time loop is a short driver over them. So each can be
transposed on its own:

- *Injection and sampling are one pair.* Both take the same table of
  nodes and weights (sect. 4); injection scatters with it and sampling
  gathers with it. The transpose of either is the other, with the
  diagonal scalings ($\kappa\,\Delta t$, the cell area) kept as
  separate factors.
- *The steps transpose to steps.* Since $D^- = -(D^+)^{\mathsf T}$,
  the transpose of a velocity half step is a pressure-like half step
  with the coefficient applied before the derivative instead of
  after, and the reverse; the transposed recursion calls the same
  derivative kernels. The layer's recursion
  $\psi^n = \beta\psi^{n-1} + a\,D f$ is linear in the state and
  transposes the same way.
- *The mean of two samples* transposes to the mean of two samples,
  shifted by one.

**The shortcut the symmetry gives.** In the interior the scheme is
self-adjoint under the $1/\kappa$ and $1/b$ weights (W4 is the
discrete evidence), so the adjoint field of a pressure residual is a
forward run of this tool with the receivers as sources, each fired
with its own time-reversed residual: the many-trace wavelet of sect. 2
is there for that. The exact discrete adjoint, the layer included, is
the transposed recursion above. Forces and velocity receivers are the second pair (*added
2026-12-21 11:13 MST*): one table per velocity grid, scattered with by a force and
gathered with by a receiver, with the buoyancy as the separate
diagonal factor. The two pairs meet in the reciprocity of W11: the
scheme's operator from a volume source to the velocity is the
transpose of the one from a force to the pressure, and in the
transform of the time index the first carries the source's
two-sample mean $(1+z)/2$ and the receiver's $(1+z^{-1})/2$, which
the second does not: hence the three-sample mean $(z^{-1}+2+z)/4$
of W11, and the minus sign of $D^- = -(D^+)^{\mathsf T}$. The free surface keeps all of this
(sect. 5): the images make the scheme the whole-space one restricted
to odd fields, and the folded weights of sect. 4 keep $R$ and $J$ a
pair; W10 measures reciprocity under it to rounding. The images are
linear too, and their transpose adds each halo row back onto its
mirror row with the image's sign. *Added 2026-12-21 10:59 MST.*

**What the gradient still needs**, and its own specification decides:
where the forward field is kept or recomputed while the adjoint field
runs (checkpoints or boundary values), and the imaging condition in
terms of $\kappa$ and $b$. The state of a run is three fields and the
layer's memory variables, held in one structure that a driver can save
and restore.

## 10. The CUDA backend (item 2)

One tool, two backends, as `gabbro-passive` does it (the core's
`docs/design/gpu-device-story.md`): the `tool.toml` has a `[device]`
table and with it `device=auto|cpu|cuda`. Everything of sect. 3 to 6
that is not the time loop (the coefficients, the profiles, the
weights, the limits, the refusals) is one shared file that both
backends call, `acoustic2d_plan.c`; a backend is the time loop and
the movement of memory. The cpu backend is the reference.

*Built 2026-12-19, 2026-12-19 17:18 MST* (`acoustic2d_cuda.cu`):

- **One kernel per operator of the cpu loop**, each with that
  operator's arithmetic in that operator's order: the two half steps,
  the layer's correction to each along $x$ and along $z$, the
  injection, the sampling. The plan is built on the host and copied
  to the card; the fields and the layer's memory variables live on
  the card, and the gather comes back once, at the end.
- **Every element is written by one thread**, so a run on the card
  repeats to the bit. The injection is where two threads could meet,
  since the stencils of two sources can share a node: its table is
  laid out by node, each node summing its sources in the order the
  cpu adds them.
- **No fused multiply-add on either side.** nvcc fuses a multiply and
  an add into one rounding unless told not to (`--fmad=false`); gcc
  under `-std=c99` never fuses, and clang is told the same
  (`-ffp-contract=off`). The card then does the cpu's arithmetic
  operation for operation. Fusing would be 3 to 6 percent faster on
  the card (2.28 s against 2.43 s at order 4 on a 1001 by 1001 model
  over 2000 steps, measured 2026-12-19 on the kernels as they then
  were) and would move the gather by
  $5\times10^{-7}$ to $9\times10^{-7}$ of its largest value.
- **What a kernel is handed.** *Added 2026-12-20 10:40 MST.* The plan's scalars
  go to every kernel by value in one small struct; the stencil
  weights go to the card once and the struct holds pointers to
  them. As first built the weights were inside the struct, 96 bytes
  in all, and the compiler had every thread copy the struct to its
  own stack before reading a weight: each grid kernel ran 2.5 to 4
  times slower than it had to. A kernel numbers its threads in 32
  bits, since a 64-bit divide per thread is a routine call on the
  card, and a padded grid of more than $2^{31}-1$ points is refused
  on the card. The host waits for the card asleep, not spinning.
  None of the three changes a sample of the gather.
- **The free surface.** *Added 2026-12-21 10:59 MST.* The images of sect. 5 are two
  more kernels, one thread per column: the first zeroes the surface
  row of the pressure and writes its odd images, the second writes
  the even images of $v_z$, each into its own column's halo, at the
  points of the loop where the cpu writes them. The kernels of the
  half steps and the layer are the same with `free=y`; only the rows
  the layer occupies differ.
- **Forces and velocity receivers.** *Added 2026-12-21 11:13 MST.* A force is one more
  kernel laid out by node, as the volume source's, on its velocity
  grid. A velocity receiver's two half levels are two passes of one
  sampling kernel: the first keeps each receiver's sum over its
  stencil, in double, before the velocity half step, and the second
  writes the mean of that and the new sum, in double, then rounds it
  to single, as the cpu does.
- **Snapshots.** *Added 2026-12-21 11:34 MST.* One kernel per snapshot packs the
  model's points of the component into a buffer on the card, the
  mean of two half levels taken there in double; the buffer comes to
  the host and is written, so the card holds one snapshot and, for a
  velocity, one level in double.
- **A card counts only when the build runs on it.** The probe asks
  the runtime for every kernel's image on device 0; a card of an
  architecture left out of `CUDA_ARCH` is named with the remedy, not
  run. A run larger than the card's free memory is refused with both
  numbers.
- `device=auto` takes the card when one is usable and otherwise runs
  the cpu with one stderr line saying why; `device=cuda` refuses
  without one, before any output exists; `device=cpu` says nothing.

**W9, the agreement gate.** On the fixtures of W1, W3 (with the layer
and without) and W4 (orders 4 and 8, both directions), and on twelve
sources that share nodes, each with its own trace, under `jt=3`;
and, since 2026-12-21 10:59 MST, on W10's free-surface fixtures (sect. 8):

- the cuda gather agrees with the cpu gather to **$10^{-4}$** of the
  gather's largest value. This is the contract (ADR 0070).
  *Measured 2026-12-19 on agirard-gpu (Quadro RTX 4000, CUDA 12.9):
  $1\times10^{-7}$ to $2\times10^{-6}$, all of it the cpu's
  `flush=y`.*
- under `flush=n` **the two gathers are the same bytes**. *Measured
  the same day: every sample of every fixture.* This leg is sharper
  than the contract and is there to catch what $10^{-4}$ would let
  by: an indexing slip in a corner of the layer moves a gather by
  less than that. It holds for the flags the Makefile sets; a build
  that fuses, or relaxes the arithmetic, will fail it and should.
- two runs on the card write the same bytes.

It runs wherever a card exists (`make agreement`) and says out loud
when it skips; `--require-cuda` makes a skip a failure. Beside it,
on every build, the suite holds the three `device=` behaviours above
and that `flush=` moves the cpu gather by rounding alone.

Speed, for the record and not a gate: on the 1001 by 1001 model over
2000 steps the card took 2.4 s at order 4 and at order 8 as first
built, the cpu 15.6 s and 20.8 s. *Measured 2026-12-20 10:40 MST, same machine,
after the change above to what a kernel is handed: 0.72 s at order 4
and 0.73 s at order 8 against 2.21 s and 2.24 s before it, the same
bytes written; of that, the weights by pointer are 2.21 s to 0.71 s,
the 32-bit thread numbers 2 to 3 percent, and the sleeping wait
costs 3 percent of wall time and takes the host's cpu time from
1.99 s to 0.10 s. About 0.25 s of every run is the CUDA context.*
*Measured 2026-12-24 00:08 MST, same machine, with `free=` built, on a 1001 by 1001
model whose velocity rises from 2000 to 3500 m/s with depth (density
2000, 201 receivers and the source 10 m down, order 4, 2000 steps of
0.5 ms): with `free=n` the card 0.76 s against 0.75 s for the build
before `free=`, the cpu 8.2 s against 8.7 s, and the same bytes from
both builds on both backends; with `free=y` the card 0.73 s and the
cpu 7.8 s. Under `flush=n` the card and the cpu write the same bytes,
with the free surface and without it. One cpu run varies by about 10
percent from the next.*
The kernels are the plain ones; the roofline
measure of ADR 0070's exit is for the 3-D kernels and an A100.

## 11. The choices, and the rule that decided each

| choice | decided by |
|---|---|
| The wavelet's time axis is the modelling time axis; no resampling inside the tool | reproducibility: no sample is invented, and the step is on the command line that made the wavelet |
| The stability limit is a refusal, and is a bound proved for the model at hand | correct computation: past it the output is wrong, and the limit from the largest velocity alone is not a bound when density varies |
| Dispersion is a stderr line, not a refusal | the standing preference for a line over a refusal where the output is not wrong, only coarse |
| The source is a volume injection rate, and density is 1 when not given | documentation: the equation solved is then the textbook one, and the output's unit follows from the inputs' |
| Lagrange weights of the scheme's order for sources and receivers, not a windowed sinc | reproducibility and correct computation: no tuned constant, exact on a node, the same order as the scheme, and one function for both directions |
| The layer is added outside the model | interoperability: the model file is the physical domain and every coordinate is a model coordinate |
| Depth on axis 1, $x$ on axis 2; coordinates as `n1` = 2 tables | interoperability: as `ttfield` and the passive tools read them, and as other rsf readers expect a model |
| Single precision fields | fast where it matters: half the memory traffic of double, on the cpu and on the card; the rounding it costs is measured by W4 and W7 |
| `flush=y` by default, and a parameter | the two first rules pulled apart here: strict arithmetic gives the same bytes from both backends, the flush runs 1.3 to 1.7 times faster on an x86 cpu. The fast setting is the default because the difference is rounding alone, and it is a parameter so that the output's history line says which was used and the strict one is one word away |
| The sibling's sources compiled at `-O3`, with no fused multiply-add on the cpu or on the card | fast where it matters, 2.4-fold on gcc with the same bytes written; and reproducibility, since the card then does the cpu's arithmetic operation for operation |
| No threads in the tool | minimal dependencies: one shot is one process, and the flow engine's pool already runs many |
| The wavelet's spectrum by the core's vendored PocketFFT | minimal dependencies: no new one |
| $\kappa_{\mathrm{PML}} = 1$, a quadratic profile, $\alpha$ from the wavelet's peak frequency | documentation: two parameters a user can reason about (`npml`, `pmlr`) and none to tune |
| The free surface by the image of the pressure across a row of nodes | correct computation: the half-space scheme is then the whole-space one on odd fields, exact to the interior's order and reciprocal to rounding, which a vacuum above the surface is not |
| `free=n` by default | reproducibility: every call written before `free=` existed writes the same bytes |
| A velocity sample is the mean of the two half levels around its time | documentation: every component is on the time axis the output states, and $p$ and $v_z$ of one file sum sample by sample, which a record half a step off would silently break |
| A force enters with its own sample $n$, unaveraged | correct computation: the velocity step is centred on $t_n$; the price is that reciprocity with a volume source carries a stated three-sample mean, which W11 holds to rounding |
| Double precision a build option, not a parameter | fast where it matters: the single loop keeps no branch on the type; and reproducibility, since the header says which build wrote a file |
| A snapshot sample is the receiver's sample at that point | reproducibility and documentation: one definition, which W12 holds to the bit, and the snapshot and the gather of one run can be compared without interpolation |
| Snapshots written as they are taken, one component per file | fast where it matters: memory is one snapshot whatever $n_t$; and the components lie on different grids, so one file each keeps every axis exact |
| `comp=` a list and `source=volume\|fx\|fz` | interoperability: the elastic tool's names for the same things (`fx`, `fz`, `vx`, `vz`, the `Component` axis, the header key), and one call for a dual-sensor record |
| Sources and receivers near the surface by the folded stencil, not one moved down | correct computation: the fold is the method of images on the stencil, of the scheme's order, and keeps sampling the transpose of injection |
| A point on the surface is a stderr line, not a refusal | the standing preference for a line over a refusal: the zeros it gives are the right answer |
| The stability bound under a free surface on the model mirrored about it | correct computation: it is then a bound, by the restriction of sect. 6, and it costs nothing in a homogeneous medium |

## 12. What v1 does not do

Checkpoints for long runs (sect. 7 says what they would be); 3-D
(item 4); topography (item 5); attenuation; a free surface anywhere
but the model's top. (*Velocity receivers and force sources were on
this list until 2026-12-21 11:13 MST: sect. 3 and 4; wavefield snapshots until
2026-12-21 11:34 MST: sect. 7.*) The elastic tool with its free surface is item
3 and has its own spec. (*A free surface for the acoustic tool was
on this list until 2026-12-21 10:59 MST: sect. 5.*)

## 13. Sources

Each journal article was checked against its DOI (Crossref,
2026-12-19) before it was cited; the book has none.

- Alford, R. M., Kelly, K. R., and Boore, D. M., 1974, Accuracy of
  finite-difference modeling of the acoustic wave equation:
  Geophysics, 39, 834-842, doi:10.1190/1.1440470.
- Collino, F., and Tsogka, C., 2001, Application of the perfectly
  matched absorbing layer model to the linear elastodynamic problem in
  anisotropic heterogeneous media: Geophysics, 66, 294-307,
  doi:10.1190/1.1444908.
- Courant, R., Friedrichs, K., and Lewy, H., 1928, Über die partiellen
  Differenzengleichungen der mathematischen Physik: Mathematische
  Annalen, 100, 32-74, doi:10.1007/BF01448839.
- Fornberg, B., 1988, Generation of finite difference formulas on
  arbitrarily spaced grids: Mathematics of Computation, 51, 699-706,
  doi:10.1090/S0025-5718-1988-0935077-0.
- Griewank, A., and Walther, A., 2000, Algorithm 799: revolve: ACM
  Transactions on Mathematical Software, 26, 19-45,
  doi:10.1145/347837.347846. (*Checked against Crossref 2026-12-21 11:34 MST.*)
- Hicks, G. J., 2002, Arbitrary source and receiver positioning in
  finite-difference schemes using Kaiser windowed sinc functions:
  Geophysics, 67, 156-166, doi:10.1190/1.1451454.
- Kindelan, M., Kamel, A., and Sguazzero, P., 1990, On the
  construction and efficiency of staggered numerical differentiators
  for the wave equation: Geophysics, 55, 107-110,
  doi:10.1190/1.1442763.
- Komatitsch, D., and Martin, R., 2007, An unsplit convolutional
  perfectly matched layer improved at grazing incidence for the
  seismic wave equation: Geophysics, 72, SM155-SM167,
  doi:10.1190/1.2757586.
- Levander, A. R., 1988, Fourth-order finite-difference P-SV
  seismograms: Geophysics, 53, 1425-1436, doi:10.1190/1.1442422.
- Moczo, P., Kristek, J., Vavryčuk, V., Archuleta, R. J., and Halada,
  L., 2002, 3D heterogeneous staggered-grid finite-difference modeling
  of seismic motion with volume harmonic and arithmetic averaging of
  elastic moduli and densities: Bulletin of the Seismological Society
  of America, 92, 3042-3066, doi:10.1785/0120010167.
- Morse, P. M., and Feshbach, H., 1953, Methods of theoretical
  physics: McGraw-Hill.
- Roden, J. A., and Gedney, S. D., 2000, Convolution PML (CPML): An
  efficient FDTD implementation of the CFS-PML for arbitrary media:
  Microwave and Optical Technology Letters, 27, 334-339,
  doi:10.1002/1098-2760(20001205)27:5<334::AID-MOP14>3.0.CO;2-A.
- Symes, W. W., 2007, Reverse time migration with optimal
  checkpointing: Geophysics, 72, SM213-SM221, doi:10.1190/1.2742686.
  (*Checked against Crossref 2026-12-21 11:34 MST.*)
- Virieux, J., 1984, SH-wave propagation in heterogeneous media:
  Velocity-stress finite-difference method: Geophysics, 49, 1933-1942,
  doi:10.1190/1.1441605.
- Virieux, J., 1986, P-SV wave propagation in heterogeneous media:
  Velocity-stress finite-difference method: Geophysics, 51, 889-901,
  doi:10.1190/1.1442147.
- Waldén, J., 1999, On the approximation of singular source terms in
  differential equations: Numerical Methods for Partial Differential
  Equations, 15, 503-520,
  doi:10.1002/(SICI)1098-2426(199907)15:4<503::AID-NUM6>3.0.CO;2-Q.
