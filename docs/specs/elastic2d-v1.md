# 2-D elastic velocity-stress finite differences with a free surface: spec, v1

Updated 2026-12-24 00:08 MST

**Status: spec, written 2026-12-19 17:29 MST before any code of the
tool**, per the spec-before-code rule (`CONTRIBUTING.md`). It governs
the tool `elastic2d`, item 3 of phase 11's order of work (the core's
ADR 0070). *Amended 2026-12-19 17:54 MST, the day the tool and its gates were
built: the gates of sect. 8 carry their measured values, E1's gate
was restated from what was measured, and sect. 5 gained the weight of
a horizontal force on the surface row; each change is marked where it
was made.* *Amended 2026-12-20 08:57 MST: the explosive source, in sect. 1, 2, 3, 5,
7, 8 (gate E8), 9, 10 and 11; each change is marked where it was
made.* *Amended 2026-12-20 09:16 MST: the CUDA backend, sect. 12, with its
agreement gate E9.* *Amended 2026-12-20 10:40 MST: sect. 12, what a kernel is
handed, measured.* *Amended 2026-12-21 11:24 MST, before its code: receivers of
pressure and of the three stresses, in sect. 1, 2, 3, 4, 5, 7, 8
(gate E10), 9, 10 and 12. Amended 2026-12-21 11:34 MST, before its code: wavefield
snapshots, in sect. 7, 8 (gate E11), 9, 10 and 12. Amended 2026-12-21 11:43 MST,
before its code: the double-precision build, in sect. 3 and 8 (gate
E12).* It stands on `docs/specs/acoustic2d-v1.md`, which it cites
by section for everything the two tools share, and says only what
differs.

**Clean room.** Every method here is from the papers of sect. 11 and
from nothing else. Nothing under `~/CWP_CTEAM` or any Madagascar tree
was opened, and no source of Deepwave, SPECFEM or Devito was read.
ADR 0070's step 0 is waived for items 1 to 3 by the maintainer's
ruling of 2026-12-19 and is still due before item 4.

**The choices** were decided by the maintainer's five rules, as in
the acoustic spec; sect. 9 lists the ones made here.

## 1. What the tool computes

`elastic2d` solves the velocity-stress system of P-SV motion in a 2-D
isotropic medium of Lamé moduli $\lambda$, $\mu$ and density $\rho$
(Virieux, 1986):

$$
\rho\,\partial_t v_x = \partial_x\sigma_{xx} + \partial_z\sigma_{xz} + f_x,
\qquad
\rho\,\partial_t v_z = \partial_x\sigma_{xz} + \partial_z\sigma_{zz} + f_z,
$$

$$
\partial_t\sigma_{xx} = (\lambda+2\mu)\,\partial_x v_x + \lambda\,\partial_z v_z,
\quad
\partial_t\sigma_{zz} = \lambda\,\partial_x v_x + (\lambda+2\mu)\,\partial_z v_z,
\quad
\partial_t\sigma_{xz} = \mu\,(\partial_z v_x + \partial_x v_z),
$$

with $\lambda + 2\mu = \rho\,\alpha^2$ and $\mu = \rho\,\beta^2$ from
the P velocity $\alpha$ and the S velocity $\beta$. The source is a
line force per unit length, $\mathbf{f} = F(t)\,\hat{\mathbf{e}}\,
\delta(\mathbf{x}-\mathbf{x}_s)$ in N/m, along $z$ (down) or along
$x$: the wavelet is $F(t)$. Or it is a line explosion, the isotropic
moment per unit length $M(t)$ in N, whose body force is
$-M(t)\,\nabla\delta(\mathbf{x}-\mathbf{x}_s)$ (Aki and Richards,
2002, sect. 3.3): it takes $\dot M(t)\,\delta(\mathbf{x}-\mathbf{x}_s)$
from the right side of the equations of $\sigma_{xx}$ and
$\sigma_{zz}$, and the wavelet is the moment rate $\dot M(t)$ in N/s.
*The explosion was added 2026-12-20 08:57 MST.* The output is the particle velocity at
the receivers, in m/s for SI inputs, or, with `comp=`, the stresses
$\sigma_{xx}$, $\sigma_{zz}$, $\sigma_{xz}$ in Pa (tension positive) and
the pressure

$$
p = -\tfrac12\big(\sigma_{xx} + \sigma_{zz}\big),
$$

the negative mean of the two normal stresses of the plane. It is the
fluid's pressure when $\mu = 0$ (then $\sigma_{xx} = \sigma_{zz} = -p$),
and $p = -(\lambda+\mu)\,\nabla\cdot\mathbf u$ in plane strain, so it
is the receiver an explosion is the source of (sect. 4). *Added
2026-12-21 11:24 MST.* The top of the model is a free
surface, $\sigma_{zz} = \sigma_{xz} = 0$ at $z = o_1$, unless the
call says otherwise.

## 2. Inputs and outputs

As the acoustic tool's (its sect. 2), with these differences.

| file | meaning |
|---|---|
| the input (positional, or stdin) | the wavelet: $F(t)$, a force per unit length in N/m, or with `source=explosion` $\dot M(t)$, a moment rate per unit length in N/s; its time axis is the modelling time axis |
| `vp=`, `vs=` | $\alpha$ and $\beta$ in m/s, depth on axis 1 and $x$ on axis 2, positive and finite, $\beta < \alpha$ everywhere |
| `den=` (optional) | $\rho$ in $\mathrm{kg/m^3}$; 1 everywhere when omitted |
| `srcs=`, or `sx=` and `sz=`; `recs=` | coordinate tables, as the acoustic tool's |
| the output | time on axis 1, receivers on axis 2, and on axis 3 the components `comp=` asks for, in its order, when it asks for more than one |

Parameters beyond the acoustic tool's `order=`, `npml=`, `pmlr=`,
`jt=`, `flush=`, `mem=`: `source=fz` (a force, `fz` down or `fx`, or
`explosion`), `comp=vz` (a comma list of `vx`, `vz`, `p`, `sxx`,
`szz` and `sxz`, each at most once, written on axis 3 in that order;
`both` is `vx,vz`, as it was before the list, *since 2026-12-21 11:24 MST*), and `free=y` (the top is a free surface; `n`
puts the absorbing layer there too).

A fluid ($\beta = 0$) is refused: fluids are `acoustic2d`'s, and a
fluid beside a solid is not in v1.

## 3. The grid and the scheme

Virieux's (1986) staggered grid, of order $2M$ in space (Levander,
1988), with the differences $D^\pm$ and the weights of the acoustic
spec's sect. 3:

| field | position | time level |
|---|---|---|
| $\sigma_{xx}$, $\sigma_{zz}$, $\lambda$, $\lambda+2\mu$ | $(i,\ j)$, the model's own nodes | $t_{n+1/2}$ |
| $v_x$, $b_x$ | $(i+\tfrac12,\ j)$ | $t_n$ |
| $v_z$, $b_z$ | $(i,\ j+\tfrac12)$ | $t_n$ |
| $\sigma_{xz}$, $\mu_{xz}$ | $(i+\tfrac12,\ j+\tfrac12)$ | $t_{n+1/2}$ |

**The velocities are at the wavelet's own time levels**, the reverse
of the acoustic tool, because the velocities are what this tool
records and a force is what it fires: sample $n$ of the output is
$R\,v^n$ exactly.

The buoyancies $b_x$, $b_z$ are the reciprocals of the arithmetic
mean of the two densities a velocity point lies between, and
$\mu_{xz}$ is the harmonic mean of $\mu$ at the four nodes around a
shear point (Moczo and others, 2002).

From rest, for $n = 0, \dots, n_t - 2$:

$$
\sigma^{n+1/2} = \sigma^{n-1/2} + \Delta t\; C\, D\, v^n,
\qquad
v^{n+1} = v^n + \Delta t\; b\,\big(D\,\sigma^{n+1/2}\big)
        + \Delta t\; b\; J\,\tfrac12\big(F^n + F^{n+1}\big)\,\hat{\mathbf e},
$$

where $C\,D\,v$ stands for the three stress equations of sect. 1 and
$D\,\sigma$ for the two divergences. The force enters at the half
step as the mean of two wavelet samples, as the acoustic source does.
An explosion enters the stresses instead, which step from
$t_{n-1/2}$ to $t_{n+1/2}$: it takes
$\Delta t\,J\,\dot M^n$ from $\sigma_{xx}$ and $\sigma_{zz}$ with the
wavelet's own sample $n$, the middle of that step, and nothing is
averaged.
Precision, `flush=` and the double-precision build (`make
WAVE_DOUBLE=1`, the cpu backend only, its gathers and snapshots
written in double and saying `elastic2d_real="double"`) are the
acoustic spec's sect. 3.

**The stresses at the output's times.** *Added 2026-12-21 11:24 MST.* The stresses
are at the half levels, so sample $n$ of a stress or of $p$ is the
mean of its levels at $t_{n-1/2}$ and $t_{n+1/2}$, the second taken
after the explosion and the free surface's rule 1 have acted on it:
the acoustic tool's velocity receivers do the same (its sect. 3). The
last sample takes one more stress half step, which no velocity sample
sees. $p$ is $-\tfrac12$ of the sum of the two normal stresses' samples,
each summed over its stencil in double.

## 4. The free surface

**Method: stress imaging, with the surface on the row of the normal
stresses**, $j = 0$ (Levander, 1988; Graves, 1996; Robertsson, 1996),
and the order of the velocity differences lowered toward the surface.
In full:

1. $\sigma_{zz} = 0$ on row $j = 0$, always.
2. Above the surface the two stresses that vanish on it are its odd
   images: $\sigma_{zz}(i, -j) = -\sigma_{zz}(i, j)$ and
   $\sigma_{xz}(i+\tfrac12, -j-\tfrac12) = -\sigma_{xz}(i+\tfrac12, j+\tfrac12)$.
   The velocity updates use them at full order: $v_x$ on the surface
   row and $v_z$ half a cell under it are computed as everywhere else.
3. On the surface row, $\sigma_{xx}$ follows from $\partial_x v_x$
   alone. With $\sigma_{zz} = 0$ there,
   $\partial_z v_z = -\lambda/(\lambda+2\mu)\,\partial_x v_x$, so
   $\partial_t\sigma_{xx} = \big[4\mu(\lambda+\mu)/(\lambda+2\mu)\big]\,\partial_x v_x$.
4. No velocity above the surface is ever used. Under the surface, a
   $z$-difference of a velocity whose full stencil would reach above
   it is taken at the highest order that does not: order $2j$ for
   $\partial_z v_z$ on node row $j < M$, order $2(j+1)$ for
   $\partial_z v_x$ on the shear row $j + \tfrac12$ with $j + 1 < M$.
   At `order=2` nothing is lowered.

**Why this one and not the vacuum formulation.** Setting $\mu$,
$\lambda$ and $\rho$ to (nearly) zero above the surface and letting
the scheme find it needs no special rows and follows topography
(Zahradník and others, 1993; Graves, 1996). Its known limits are that
the surface condition is then met to low order whatever the
interior's order, and that the surface lies between grid rows and not
on one; the remedy is more points per wavelength. Topography is item
5 and has its own method. For a flat surface, imaging puts the
surface exactly on a grid row, keeps the interior's order in $x$, and
is second order in $z$ on the first rows only; Lamb's problem (E1)
measures what that costs. The adjusted one-sided stencils of Kristek
and others (2002) are reported as more accurate still and are noted
for a later version.

**The explosion and the pressure are a pair** (*added 2026-12-21 11:24 MST*): the
explosion's table, scattered with onto both normal stresses, is the
transpose of $p$'s, gathered with from them, up to the cell area and
the $-\tfrac12$. In the transform of the time index a force carries its
two-sample mean $(1+z)/2$ and a stress receiver its mean of half
levels $(1+z^{-1})/2$, which an explosion and a velocity receiver do
not; and $\sigma_{xx} + \sigma_{zz} = 2(\lambda+\mu)\,\nabla\cdot\mathbf u$ at the
receiver. Hence E10's relation, its three-sample mean and its
modulus. The minus is the continuum's: $v_z$ at $B$ from an explosion
at $A$ is the moment rate convolved with the dilatation at $A$ of a
vertical force at $B$ (E8's reference is built on it), and
$p = -(\lambda+\mu)\,\nabla\cdot\mathbf u$.

**What it costs the adjoint.** Away from a free surface the scheme
has the acoustic one's symmetry (its sect. 9): the stress differences
are the negative transposes of the velocity differences, and
reciprocity holds to rounding (E4). With imaging in one direction and
lowered order in the other, the rows at the surface are not each
other's transposes, so reciprocity there holds to the scheme's
accuracy and not to rounding; E4 measures it. The adjoint can still
be written operator by operator, since every operator is linear: on
the surface rows the transposed stencils are simply not the forward
ones.

## 5. Sources and receivers

The acoustic spec's sect. 4, applied in each field's own staggered
grid: a force along $x$ is spread onto the $v_x$ points and one along
$z$ onto the $v_z$ points with the Lagrange weights of $2M$ points per
axis, scaled by the buoyancy at each point and by the cell area; a
receiver reads $v_x$ or $v_z$ with the same weights. Near an edge of
the grid, the free surface included, the stencil is moved to stay
inside it, so a vertical force or a vertical receiver **on** the
surface, half a cell above the first row of $v_z$, is an
extrapolation of degree $2M - 1$ from the rows under it. Sampling at
a point is the transpose of injection at that point, times the cell
area and without the buoyancy.

**A horizontal force on the surface row acts on half a cell.** The
row of $v_x$ that lies on the free surface owns the half cell under
it and nothing above, which is what stress imaging says when it
doubles $\sigma_{xz}$'s difference there. A force along $x$ spread
onto that row is therefore divided by half the cell area: its weight
on row 0 is doubled. The rows of $v_z$ start half a cell down and own
whole cells. *Added 2026-12-19 17:54 MST: without it E4 found reciprocity off by a
factor of two for a source on the surface, and with it E1 holds the
horizontal force to Lamb's solution.*

**Stress and pressure receivers** (*added 2026-12-21 11:24 MST*) read their own
points with the same weights: $p$, $\sigma_{xx}$ and $\sigma_{zz}$ the
nodes, $\sigma_{xz}$ the shear points, half a cell along both axes.
Under a free surface the nodes are read with the explosion's table
below: from the first row under the surface down, one-sided between
that row and the next, and a point above the first row is refused.
The surface row holds $\sigma_{zz} = 0$ and a $\sigma_{xx}$ that rule 3
of sect. 4 makes, neither of which the interior's stencil continues;
and $p$ is then read with the transpose of the explosion's table, as
reciprocity asks. $\sigma_{xz}$ is moved to stay inside the grid, as
$v_z$ is.

**An explosion is spread onto the nodes**, where the two normal
stresses are, with the same Lagrange weights and the cell area and
no modulus: the moment rate is a stress rate times an area already.
Under a free surface it is spread onto the nodes **below** row 0.
Row 0 has no $\sigma_{zz}$ to give, the surface holds it at zero, so
the table is made on the rows from the first one down and is
one-sided for a source between that row and the next. An explosion
above the first row is refused. The limit of an explosion rising to
the surface exists (it is a horizontal dipole of
$2\mu/(\lambda+2\mu)$ of the moment, because $\partial_z u_z =
-\lambda/(\lambda+2\mu)\,\partial_x u_x$ on a free surface) and is
not built in v1. *Added 2026-12-20 08:57 MST; E8 holds the first row itself, the
one-sided table and deeper sources to Garvin's solution.*

## 6. The absorbing boundary

The acoustic spec's sect. 5, on each of the eight spatial derivatives
of sect. 1, one memory variable per derivative and per point of the
layer; $c_{\max}$ is the largest $\alpha$. With `free=y` there is no
layer above the model: the layers are on the two sides and under it.

## 7. What the tool refuses, and what it warns of

The acoustic spec's sect. 6, with these differences.

**Stability: refused.** In a homogeneous medium the scheme is stable
for $\Delta t \le 1\big/\big(\alpha\,C\sqrt{\Delta x^{-2}+\Delta z^{-2}}\big)$,
the acoustic limit with the P velocity, whatever $\beta$ is (Virieux,
1986; Levander, 1988). The tool refuses past

$$
\Delta t_{\max} = \frac{1}{C\sqrt{\Delta x^{-2}+\Delta z^{-2}}\;\max_s \sqrt{b_s\,P_s}},
$$

the maximum over every velocity point $s$, with $P_s$ the largest
$\lambda+2\mu$ among the nodes that point's stencil reaches. In a
homogeneous medium this is the limit above, which is sharp. In a
heterogeneous one it pairs every buoyancy with the stiffest modulus
near it, which is cautious, but **it is not proved a bound**, unlike
the acoustic tool's: the elastic energy has a cross term the same
argument does not close. E5 runs just under it on the test models.

**Dispersion: warned of**, at the shortest S wavelength,
$\beta_{\min}/f_{\max}$. The line also says that a Rayleigh wave on a
free surface wants more: E1 states how many points this method needs.

**Also refused:** $\beta \ge \alpha$ anywhere, or $\beta$ not
positive; `source=` or `comp=` not one of its values, or `comp=`
naming one twice; an explosion, or a receiver of $p$, $\sigma_{xx}$ or
$\sigma_{zz}$ (*since 2026-12-21 11:24 MST*), above the first row of the grid under a
free surface (sect. 5).

**Wavefield snapshots.** *Added 2026-12-21 11:34 MST.* As the acoustic tool's
(its sect. 7): `snapout=`, `jsnap=` (by default `jt=`'s), and
`snapcomp=` one of `vx`, `vz` (the default), `p`, `sxx`, `szz` and
`sxz`, each on its own grid's points within the model: $v_x$ and
$\sigma_{xz}$ on the half points along $x$, $v_z$ and $\sigma_{xz}$
along $z$. A sample is what a receiver at that point records at that
time, to the bit: a velocity at its own level, a stress or $p$ as the
mean of its two half levels. Under a free surface the snapshots of
$p$, $\sigma_{xx}$ and $\sigma_{zz}$ start on the first row under it,
where their receivers start (sect. 5). The header key is
`elastic2d_snapcomp`; the memory is one snapshot, and the level
before $t_n$ in double for a stress or $p$; checkpoints are not
built, as the acoustic spec's sect. 7 says.

## 8. Verification: the gates

Each is a test in `tests/test_elastic2d.py`, run by `make test`, with
its reference computed in numpy inside the test. Tolerances are
stated here first; measured values are recorded when a gate first
passes.

- **E1, Lamb's problem.** A homogeneous half-space, a vertical line
  force on the free surface, receivers on the surface at several
  offsets, both components, against the exact solution (Lamb, 1904)
  written in the test by Cagniard's method as de Hoop (1960) has it:
  with $q = t/x$ the impulse responses are
  $u_z \propto \mathrm{Im}\,[\gamma_\alpha/R]$ and
  $u_x \propto q\,\mathrm{Im}\,[(\chi - 2\gamma_\alpha\gamma_\beta)/R]$,
  $R$ the Rayleigh function, with a pole (in $u_z$) and a delta (in
  $u_x$) at the Rayleigh slowness, each handled in closed form. Gate:
  at `order=4` with **36 points per shortest S wavelength**, the
  largest difference is below **2 percent** of the trace's largest
  value, on each component at each receiver, out to four S
  wavelengths of the wavelet's peak frequency; **the error falls as
  the square of the grid spacing** (an order between 1.5 and 2.5 from
  18 to 36 points); and a horizontal force on the surface read as
  $v_z$ is Lamb's $v_x$ with its sign turned, which is reciprocity,
  to the same 2 percent.
  *Measured 2026-12-19 17:54 MST, as $(v_x, v_z)$ at 200, 300 and 400 m of offset
  (2, 3 and 4 peak S wavelengths):*

  | points per shortest S wavelength | 200 m | 300 m | 400 m |
  |---|---|---|---|
  | 36 | 0.7, 0.6 percent | 1.0, 0.8 | 1.3, 1.0 |
  | 18 | 2.7, 2.2 percent | 3.9, 3.1 | 5.0, 4.0 |

  *The order in the spacing is 1.97, and `order=8` gives the same
  numbers as `order=4`: the surface rows set the error, as sect. 4
  says. The gate was first written as 3 percent at 18 points and
  restated the same day: the error grows with distance, and at 18
  points it passes 3 percent beyond two wavelengths. A user's rule
  from this table: the error is about 1.2 percent of the trace's
  largest value per S wavelength of offset (the wavelength at the
  wavelet's peak frequency) at 18 points, and a quarter of that at
  36.*
- **E2, a layer over a half-space.** A slower layer on a faster
  half-space, a vertical force on the free surface, receivers on the
  surface, both components, against a reflectivity reference written
  in the test (Fuchs and Müller, 1971; Kennett, 1983): the response
  of the layered half-space is solved exactly at each frequency and
  horizontal wavenumber from the boundary conditions, and the
  wavenumber integral is summed over a line of sources at complex
  frequency (Bouchon and Aki, 1977). Gate: at 36 points per shortest
  S wavelength the largest difference is below **5 percent** of the
  trace's largest value. *Measured 2026-12-19 17:54 MST: 1.2 to 2.4 percent at 200,
  300 and 400 m (at 18 points, 2.4 to 6.0 percent).*
- **E3, the references against each other.** The reflectivity
  reference of E2, given a half-space, reproduces the closed form of
  E1 to **0.5 percent**. Two derivations with nothing in common but
  the equations: this is what says the gates above compare with the
  right thing. *Measured 2026-12-19 before any code of the tool: 0.2
  percent on both components at two offsets.*
- **E4, reciprocity.** A heterogeneous model, a force along $x$ at
  one point read along $z$ at another, against the force along $z$ at
  the second read along $x$ at the first. Gate: with `free=n`, both
  points in the interior, **$10^{-4}$** of the trace's largest value;
  with the free surface and one point on it, **3 percent** (sect. 4
  says why it is not rounding). *Measured 2026-12-19 17:54 MST: $1\times10^{-6}$
  and 1.5 percent.*
- **E5, the stability limit:** bounded just under it, refused just
  over it with the limit named, in a homogeneous model and in the
  heterogeneous one of E4. *Measured 2026-12-19 17:54 MST: holds at orders 2, 4
  and 8, with the free surface, with it and no layer, and without
  it; the heterogeneous model's limit is 0.84 of the one its fastest
  velocity alone would give.*
- **E6, the loop is linear and time-invariant,** as the acoustic W7,
  and `comp=both` is `comp=vx` and `comp=vz` side by side.
- **E7, the refusals** of sect. 7, each leaving no output behind.
- **E8, the explosion.** Three parts. *In a whole space* (`free=n`),
  the source between nodes, against the closed form: the
  displacement potential obeys the scalar wave equation with the
  source $M/(\rho\alpha^2)$, so the radial velocity is
  $-\partial_r(\dot M * G)/(2\pi\rho\alpha^2)$ with $G$ the 2-D
  Green's function of the acoustic W1. Gate: **0.2 percent** of the
  trace's largest value at 18 points per shortest S wavelength; this
  fixes the source's size, sign and timing away from any surface.
  *Buried under the free surface*, both components at surface
  receivers 200 to 400 m away, against Garvin's (1956) solution, at
  the depths of the first row under the surface, of half a row more
  (where the table is one-sided), of three rows and of 100 m. The
  reference is written by reciprocity: the velocity along a
  direction at the receiver is the moment rate convolved with the
  dilatation, at the source, of a unit impulsive force along that
  direction at the receiver, and the dilatation at depth under a
  surface force is one Cagniard integral with the phase of a P ray
  alone, in closed form. Gate: **2 percent** at 36 points per
  shortest S wavelength, E1's gate, since a shallow explosion's
  record is mostly its Rayleigh wave; and the error falls as the
  square of the spacing. *The two references against each other*:
  the same dilatation from E2's boundary-condition solve summed over
  discrete wavenumbers. Gate: **0.5 percent**, E3's.
  *Measured 2026-12-20 08:57 MST: a whole space 0.06 percent; against Garvin's
  solution 1.3 percent at the first row, 1.3 percent half a row
  under it, 1.2 percent at three rows and 0.05 percent at 100 m;
  order 1.96 in the spacing; the references agree to 0.05 percent.
  Two faults were put in and taken out: a table that reached the
  surface row gave 2.3 percent half a row under the first, and the
  mean of two wavelet samples in place of sample $n$ gave 2 percent
  in the whole space. The discrete wavenumber sum needed twice the
  imaginary frequency E2's uses: a buried source sends P along the
  surface strongly enough that the nearest of the periodic sources
  wrapped into the record at 1 percent.*
- **E9, the agreement gate** of the CUDA backend: sect. 12.
- **E10, pressure and stress receivers.** *Added 2026-12-21 11:24 MST, before their
  code.* Four parts.
  - *An explosion in a whole space read as pressure and as the three
    stresses*, E8's fixture, against the closed form: with the
    moment $M(t)$, whose rate is the wavelet, the displacement
    potential is $\varphi = -[G * M]/(\rho\alpha^2)$ (E8's), the strains
    its second derivatives, and $\sigma_{xx} = (\lambda+2\mu)\varphi_{xx}
    + \lambda\varphi_{zz}$, $\sigma_{zz} = \lambda\varphi_{xx} +
    (\lambda+2\mu)\varphi_{zz}$, $\sigma_{xz} = 2\mu\varphi_{xz}$, $p$ from
    them. The test writes $[G * M]$ and its first two derivatives in
    $r$ by the substitution of the acoustic W1 and differentiates
    under the integral; the Ricker wavelet is the derivative of
    $(t - t_0)\,e^{-\pi^2 f^2 (t-t_0)^2}$, which is $M$ in closed form.
    Gate: **0.2 percent** of each trace's peak, E8's for a whole space.
  - *Reciprocity between an explosion and a force*, which E8 could
    not hold for want of this receiver. From the scheme alone (sect.
    4): an explosion at $A$ read as $v_z$ at $B$ gives $g_1$, a force
    `fz` at $B$ read as $p$ at $A$ gives $g_2$, each fired with the
    same wavelet, and
    $g_2[n] = -(\lambda+\mu)_A\,\tfrac14\big(g_1[n-1] + 2g_1[n] + g_1[n+1]\big)$
    for $n \le n_t - 2$, $g_1[-1] = 0$, $(\lambda+\mu)_A$ the modulus at
    $A$, whose stencil lies in a homogeneous patch; the same along $x$.
    Gate: with `free=n`, E4's heterogeneous model, both points between
    nodes: **$10^{-4}$** of the peak, E4's; with the free surface and $B$
    on it, **3 percent**, E4's for a point on the surface (sect. 4
    says why).
  - *The components side by side*: `comp=vx,vz,p,sxx,szz,sxz` is the
    six single runs bit for bit, `both` is `vx,vz`, and $p$ is
    $-\tfrac12(\sigma_{xx} + \sigma_{zz})$ of the same run to
    **$10^{-6}$** of its peak (the rounding of one sum in single).
  - *The card*: E9's agreement on the fixtures of the first two parts.

  *Measured 2026-12-21 11:29 MST on the cpu (an arm64 mac, clang 21): the whole space
  $8\times10^{-4}$ of the peak, the worst of $p$ and the three stresses;
  reciprocity between an explosion and a force $8\times10^{-7}$ to
  $2.2\times10^{-6}$ away from the free surface, at orders 4 and 8 and
  along both axes, and 2.4 percent with $B$ on the surface; $p$
  against $-\tfrac12(\sigma_{xx} + \sigma_{zz})$ $8\times10^{-8}$. Every
  call that existed before the list writes the bytes it wrote: a
  force on the surface read as `both`, `fx` read as `vz` at order 8,
  an explosion with `free=n` read as `vx` under `jt=3`, and one under
  the surface with the defaults.*

  *Measured on the card 2026-12-24 00:08 MST on agirard-gpu (Quadro RTX 4000,
  CUDA 12.9, gcc 13.3), from fresh clones of the branch and of the
  core at the pin, built with warnings as errors: E9 on E10's
  fixtures $2.4\times10^{-6}$ (the stresses), $1.7\times10^{-6}$ (an
  explosion and a force swapped) and $2.7\times10^{-5}$ (the same with
  $B$ on the free surface) of the peak, and the same bytes under
  `flush=n`.*

- **E11, wavefield snapshots**, the acoustic W12 for each of the six
  components, with and without the free surface. *Added 2026-12-21 11:34 MST,
  before their code.* Gate: each receiver's trace on a grid point is
  the snapshot's samples there, **to the bit**; the axes; the gather
  unchanged by `snapout=`; the refusals; and on the card, E9: the
  same snapshot bytes as the cpu with `flush=n`.
  *Measured 2026-12-21 11:42 MST on the cpu (an arm64 mac, clang 21): every receiver
  is its point's snapshots to the bit, for the six components, with
  and without the free surface.*
  *Measured on the card 2026-12-24 00:08 MST on agirard-gpu, as for E10: the card and
  the cpu write the same snapshot bytes under `flush=n`, for the six
  components, with and without the free surface. On the benchmark of
  the speed note in sect. 12, 100 snapshots of $v_z$ (`jsnap=20`, 400
  MB) cost the card 0.55 s (1.66 s against 1.10 s) and the cpu about
  0.3 s, and the gather is the bytes of the run without `snapout=`.*

- **E12, the double build.** *Added 2026-12-21 11:43 MST, before its code.* On E1's
  fixture (Lamb's problem, both components) and E8's whole space, the
  double gather agrees with the single one to **$10^{-4}$** of its peak,
  E4's gate; the header says `elastic2d_real="double"`.
  *Measured 2026-12-21 11:49 MST on the cpu (an arm64 mac, clang 21): E1's fixture
  $1.4\times10^{-6}$, E8's whole space $3.0\times10^{-6}$.*

## 9. The choices, and the rule that decided each

| choice | decided by |
|---|---|
| Stress imaging on the row of the normal stresses, velocity differences lowered toward the surface | correct computation: the surface lies exactly on a grid row and the method's cost is measured by E1; and documentation: four sentences state it completely |
| Velocities at the wavelet's time levels, stresses half a step off | correct computation: what is recorded is on the time axis the output states, with no averaging |
| The source is a force per unit length, or an explosion | each feature here has a gate: Lamb's problem is a force's and Garvin's an explosion's. *Until 2026-12-20 08:57 MST v1 had no explosion, for want of that gate.* |
| An explosion's wavelet is its moment rate | interoperability: the moment is what a seismic source is stated in, and it does not depend on the medium at the source. In a fluid it is `acoustic2d`'s volume rate $q$ times $\lambda = \rho\alpha^2$ |
| An explosion lies on the first row under a free surface or deeper | correct computation: the surface row has no $\sigma_{zz}$, and a table that reached it measured 2.3 percent against Garvin's solution where the one-sided table measures 1.3 |
| The stability limit is the cautious one and is said not to be proved | documentation: the spec says what is known. A refusal is still the right behaviour past it |
| A fluid is refused | correct computation: a fluid beside a solid on this grid is not verified here, and the acoustic tool exists |
| One reference per gate and a gate between the references | reproducibility of the tests themselves: a reference nobody checked is a second opinion, not a gate |
| $p = -\tfrac12(\sigma_{xx} + \sigma_{zz})$ | interoperability and correct computation: it is the acoustic tool's $p$ in a fluid, and the receiver whose source is the explosion (*2026-12-21 11:24 MST*) |
| A stress sample is the mean of its two half levels | documentation: every component of a file is on its time axis, as the acoustic tool's velocities are |
| $p$, $\sigma_{xx}$, $\sigma_{zz}$ under a free surface read with the explosion's table, refused above the first row | correct computation: the transpose of the explosion, which E8 measured better than a table reaching the surface row |
| Snapshots of $p$, $\sigma_{xx}$, $\sigma_{zz}$ start under a free surface's first row | documentation: a snapshot sample is defined as a receiver's, and no receiver of these is above that row (*2026-12-21 11:34 MST*) |
| `comp=` a list, `both` kept | interoperability with the acoustic tool's `comp=`; reproducibility, since every call written before the list writes the same bytes |

## 10. What v1 does not do

(*A CUDA backend was on this list until 2026-12-20 09:16 MST: sect. 12. Stress and
pressure receivers were on it until 2026-12-21 11:24 MST: sect. 1 and 5.*)
Moment-tensor sources other than the explosion, and an explosion on the free surface
itself; a fluid layer;
attenuation; anisotropy; checkpoints for long runs; 3-D (item 4);
topography (item 5). (*Snapshots were on this list until 2026-12-21 11:34 MST: sect. 7.*)

## 11. Sources

Each journal article was checked against its DOI (Crossref,
2026-12-19; Garvin's at doi.org, 2026-12-20) before it was cited; the
books have none.

- Aki, K., and Richards, P. G., 2002, Quantitative seismology, 2nd
  edition: University Science Books.
- Bouchon, M., and Aki, K., 1977, Discrete wave-number representation
  of seismic-source wave fields: Bulletin of the Seismological Society
  of America, 67, 259-277, doi:10.1785/BSSA0670020259.
- de Hoop, A. T., 1960, A modification of Cagniard's method for
  solving seismic pulse problems: Applied Scientific Research, Section
  B, 8, 349-356, doi:10.1007/BF02920068.
- Fuchs, K., and Müller, G., 1971, Computation of synthetic
  seismograms with the reflectivity method and comparison with
  observations: Geophysical Journal of the Royal Astronomical Society,
  23, 417-433, doi:10.1111/j.1365-246X.1971.tb01834.x.
- Garvin, W. W., 1956, Exact transient solution of the buried line
  source problem: Proceedings of the Royal Society of London A, 234,
  528-541, doi:10.1098/rspa.1956.0055.
- Graves, R. W., 1996, Simulating seismic wave propagation in 3D
  elastic media using staggered-grid finite differences: Bulletin of
  the Seismological Society of America, 86, 1091-1106,
  doi:10.1785/BSSA0860041091.
- Kennett, B. L. N., 1983, Seismic wave propagation in stratified
  media: Cambridge University Press.
- Kristek, J., Moczo, P., and Archuleta, R. J., 2002, Efficient
  methods to simulate planar free surface in the 3D 4th-order
  staggered-grid finite-difference schemes: Studia Geophysica et
  Geodaetica, 46, 355-381, doi:10.1023/A:1019866422821.
- Lamb, H., 1904, On the propagation of tremors over the surface of an
  elastic solid: Philosophical Transactions of the Royal Society of
  London A, 203, 1-42, doi:10.1098/rsta.1904.0013.
- Levander, A. R., 1988, Fourth-order finite-difference P-SV
  seismograms: Geophysics, 53, 1425-1436, doi:10.1190/1.1442422.
- Moczo, P., Kristek, J., Vavryčuk, V., Archuleta, R. J., and Halada,
  L., 2002, 3D heterogeneous staggered-grid finite-difference modeling
  of seismic motion with volume harmonic and arithmetic averaging of
  elastic moduli and densities: Bulletin of the Seismological Society
  of America, 92, 3042-3066, doi:10.1785/0120010167.
- Robertsson, J. O. A., 1996, A numerical free-surface condition for
  elastic/viscoelastic finite-difference modeling in the presence of
  topography: Geophysics, 61, 1921-1934, doi:10.1190/1.1444107.
- Virieux, J., 1986, P-SV wave propagation in heterogeneous media:
  Velocity-stress finite-difference method: Geophysics, 51, 889-901,
  doi:10.1190/1.1442147.
- Zahradník, J., Moczo, P., and Hron, F., 1993, Testing four elastic
  finite-difference schemes for behavior at discontinuities: Bulletin
  of the Seismological Society of America, 83, 107-129.

The absorbing layer, the difference weights, the Lagrange stencils and
the stability and dispersion measures cite the acoustic spec's
sources.

## 12. The CUDA backend

*Added and built 2026-12-20 09:16 MST* (`elastic2d_cuda.cu`). The acoustic spec's
sect. 10, applied to this tool: `device=auto|cpu|cuda` from the
`[device]` table, the plan built on the host by the shared
`elastic2d_plan.c`, the cpu backend the reference, no fused
multiply-add on either side, a card counted only when the build
holds a kernel image for it, and a run larger than the card's free
memory refused with both numbers. What is this tool's own:

- **Snapshots** (*added 2026-12-21 11:34 MST*): the acoustic tool's packing kernel,
  for one field, or two for $p$.
- **Stress and pressure receivers** (*added 2026-12-21 11:24 MST*): one sampling
  kernel reads one field, or two for $p$, in two passes around the
  stress half step, the first keeping the level before $t_n$ in double,
  the second writing the mean, as the cpu does.
- **One kernel per operator of the cpu loop**, in the loop's order:
  the stress half step; the layer's correction to it across $x$,
  then across $z$ (two kernels, because a corner of the layer takes
  both and the cpu adds them in that order); the explosion; the free
  surface's images; the velocity half step; the layer's correction
  to it across $x$, then $z$; the force; the sampling of each
  component. The lowered orders under the free surface (sect. 4)
  are the same sums with the same weights, chosen per row.
- **Every element is written by one thread.** A node's thread writes
  that node's two normal stresses and the shear stress of the point
  after it; the surface's images are written by one thread per
  column; both injections are laid out by node. The table by node
  is now `src/wave`'s, shared with `acoustic2d`.
- The host then holds five arrays on the padded grid, not ten, and
  `mem=` is checked against that.
- **What a kernel is handed.** *Added 2026-12-20 10:40 MST, with the acoustic
  spec's sect. 10.* This tool's kernels keep the stencil weights
  inside the struct they take by value. At its size, 360 bytes, the
  compiler reads them from the kernel's arguments; by pointer, the
  change that made `acoustic2d` three times faster, measured no gain
  here and 3 percent slower at order 8. A struct under about 160
  bytes would be copied to every thread's stack, as `acoustic2d`'s
  was: if this one is made smaller, measure again. The 32-bit
  thread numbers and the sleeping wait are taken here too.

**E9, the agreement gate.** On E1's fixture at 18 points (a vertical
force and a horizontal one on the surface), E8's (an explosion half
a row under the first, and one in a whole space), E2's layered
model, E4's heterogeneous model (orders 4 and 8, from the surface to
depth and back, `free=n`, and `npml=0`), and twelve sources that
share nodes, each with its own trace, under `jt=3`, as forces and as
explosions:

- the cuda gather agrees with the cpu gather to **$10^{-4}$** of the
  gather's largest value, the contract of ADR 0070. *Measured
  2026-12-20 09:16 MST on agirard-gpu (Quadro RTX 4000, CUDA 12.9):
  $1\times10^{-6}$ to $6\times10^{-6}$, all of it the cpu's
  `flush=y`.*
- under `flush=n` **the two gathers are the same bytes**. *Measured
  the same day: every sample of every fixture, and of a 1001 by
  1001 model over 2000 steps.*
- two runs on the card write the same bytes.

It runs wherever a card exists (`make agreement`, after W9) and says
out loud when it skips; `--require-cuda` makes a skip a failure. On
every build the suite also holds the three `device=` behaviours and
that `flush=` moves the cpu gather by rounding alone. *Measured
the same day: $2\times10^{-5}$ of the peak on a surface-wave
fixture at order 8, larger than the acoustic tool's and inside the
gate.*

Speed, not a gate, the same day and machine, a 1001 by 1001 model
over 2000 steps: the card 1.2 s at order 4 and at order 8; the cpu
17.0 s and 23.5 s with the flush, and 67.5 s at order 4 without it,
so the flush is worth a factor of four here. *Measured 2026-12-20 10:40 MST, same
machine, with the 32-bit thread numbers and the sleeping wait: the
card 1.07 s at order 4 and 1.08 s at order 8 against 1.06 s and
1.07 s before, the same bytes written, and the host's cpu time 0.14
s against 0.82 s.*
*Measured 2026-12-24 00:08 MST, same machine, with the stress receivers built, on the
acoustic spec's benchmark model of that date (P from 2000 to 3500 m/s
with depth, $\beta = \alpha/1.732$, density 2000, the free surface,
order 4, 2000 steps): the card 1.10 s against 1.09 s for the build
before them, the cpu 16.1 s against 15.7 s, and the defaults the same
bytes from both builds on both backends. Under `flush=n` the card and
the cpu write the same bytes.*
