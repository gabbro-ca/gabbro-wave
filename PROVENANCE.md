# Provenance log, gabbro-wave

Updated 2026-12-19 17:54 MST

Running record of every external source consulted, per module, for
this repository. Updated in the same PR as the code that consulted
it. See `CLEANROOM.md` here and the core's `CLEANROOM.md` sect. 2
for the permitted sources.

Format per entry, the core's:

```
### <module or file path>
- source:      <paper / spec / standard / repo (with license)>
- consulted:   <YYYY-MM-DD>
- by:          <contributor>
- what:        <what fact or method was extracted>
- copied?:     <no; or "yes, verbatim, under <license>, at path X">
```

The log starts 2026-11-09, the day the repository was scaffolded
(the core's ADR 0070).

---

## Phase 11

### docs/specs/acoustic2d-v1.md, src/wave/, tools/acoustic2d/, tests/test_acoustic2d.py
- source:    the literature of the spec's sect. 13, as published
             methods: Virieux (1984), Geophysics 49:1933-1942,
             doi:10.1190/1.1441605, and Virieux (1986), Geophysics
             51:889-901, doi:10.1190/1.1442147 (the staggered grid and
             the leapfrog); Levander (1988), Geophysics 53:1425-1436,
             doi:10.1190/1.1442422 (higher order in space); Fornberg
             (1988), Math. Comp. 51:699-706,
             doi:10.1090/S0025-5718-1988-0935077-0, and Kindelan,
             Kamel and Sguazzero (1990), Geophysics 55:107-110,
             doi:10.1190/1.1442763 (the staggered weights); Roden and
             Gedney (2000), Microw. Opt. Technol. Lett. 27:334-339,
             doi:10.1002/1098-2760(20001205)27:5<334::AID-MOP14>3.0.CO;2-A,
             and Komatitsch and Martin (2007), Geophysics
             72:SM155-SM167, doi:10.1190/1.2757586 (the convolutional
             layer); Collino and Tsogka (2001), Geophysics 66:294-307,
             doi:10.1190/1.1444908 (the layer's damping profile);
             Moczo and others (2002), BSSA 92:3042-3066,
             doi:10.1785/0120010167 (density averaged at the half
             points); Walden (1999), Numer. Methods Partial Differ.
             Equ. 15:503-520,
             doi:10.1002/(SICI)1098-2426(199907)15:4<503::AID-NUM6>3.0.CO;2-Q
             (the moment conditions of a discrete point source);
             Courant, Friedrichs and Lewy (1928), Math. Ann. 100:32-74,
             doi:10.1007/BF01448839 (stability); Alford, Kelly and
             Boore (1974), Geophysics 39:834-842, doi:10.1190/1.1440470
             (the points-per-wavelength rule the dispersion line is
             compared with); Hicks (2002), Geophysics 67:156-166,
             doi:10.1190/1.1451454 (the alternative to the Lagrange
             weights, named and not taken); Morse and Feshbach (1953),
             Methods of theoretical physics, McGraw-Hill (the 2-D
             Green's function of the test's reference). the core's
             ADR 0070, ADR 0079, docs/design/gpu-device-story.md and
             docs/specs/gabbro-tool-1.md; the passive sibling's
             Makefile, launcher and arraybeam tool, as the pattern of
             a sibling's build and of a tool's layout.
- consulted: 2026-12-19
- by:        aaronjgirard
- what:      the equations, the grid and the scheme of spec sect. 1
             and 3; the layer of sect. 5; the weights of sect. 4. the
             papers were not opened: the methods are the textbook ones
             the papers are cited for, written from them as known, and
             each journal citation was checked against Crossref for
             authors, title, volume and pages. the stability bound of
             sect. 6 (two Cauchy-Schwarz bounds on the largest
             eigenvalue, the smaller taken), the dispersion measure
             and the reference solution's quadrature are this
             repository's own derivations. step 0 of ADR 0070 was
             waived for items 1 to 3 by the maintainer's ruling of
             2026-12-19; nothing under ~/CWP_CTEAM or any Madagascar
             tree was opened, and no source of Deepwave, SPECFEM or
             Devito was read.
- copied?:   no. the wavelet's spectrum calls the core's vendored
             PocketFFT, compiled from the core checkout at the pin.

### tools/acoustic2d/acoustic2d_cuda.cu, src/cli/cuda_probe.cu, the Makefile's cuda build, tests/test_acoustic2d.py (W9)
- source:    the core's docs/design/gpu-device-story.md (the
             `[device]` table, `device=`, the probe seam, the
             agreement gate) and docs/design/cuda-toolchain-pin.md as
             the passive sibling's Makefile carries it; the passive
             sibling's src/cli/cuda_probe.cu, its Makefile's cuda
             rules, and the probe and the error handling of its
             tools/arraybeam/arraybeam_cuda.cu, as the family's
             pattern for a cuda backend. the NVIDIA CUDA runtime's
             documented interface (cudaMalloc, cudaMemcpy,
             cudaFuncGetAttributes, cudaMemGetInfo) and nvcc's
             documented `--fmad` switch.
- consulted: 2026-12-19
- by:        aaronjgirard
- what:      the layout of a second backend and its build; the
             kernels are the cpu backend's operators, written from
             docs/specs/acoustic2d-v1.md. src/cli/cuda_probe.cu is the
             passive sibling's file, this project's own work under the
             same licence, carried over with its month changed.
- copied?:   src/cli/cuda_probe.cu, from gabbro-passive at its
             origin/main, Apache-2.0, the gabbro authors' own. nothing
             else.

### docs/specs/elastic2d-v1.md, tools/elastic2d/, tests/test_elastic2d.py
- source:    the literature of the spec's sect. 11, as published
             methods: Virieux (1986), Geophysics 51:889-901,
             doi:10.1190/1.1442147, and Levander (1988), Geophysics
             53:1425-1436, doi:10.1190/1.1442422 (the P-SV staggered
             grid and its higher order); Levander (1988), Graves
             (1996), BSSA 86:1091-1106, doi:10.1785/BSSA0860041091,
             and Robertsson (1996), Geophysics 61:1921-1934,
             doi:10.1190/1.1444107 (the free surface by stress
             imaging); Zahradnik, Moczo and Hron (1993), BSSA
             83:107-129, and Kristek, Moczo and Archuleta (2002),
             Stud. Geophys. Geod. 46:355-381,
             doi:10.1023/A:1019866422821 (the vacuum formulation and
             the adjusted stencils, named and not taken); Moczo and
             others (2002), BSSA 92:3042-3066, doi:10.1785/0120010167
             (the harmonic mean of the shear modulus); Lamb (1904),
             Phil. Trans. R. Soc. A 203:1-42,
             doi:10.1098/rsta.1904.0013, and de Hoop (1960), Appl.
             Sci. Res. B 8:349-356, doi:10.1007/BF02920068 (Lamb's
             problem and Cagniard's method, for the reference of E1);
             Fuchs and Muller (1971), Geophys. J. R. Astron. Soc.
             23:417-433, doi:10.1111/j.1365-246X.1971.tb01834.x,
             Kennett (1983), Seismic wave propagation in stratified
             media, Cambridge University Press, and Bouchon and Aki
             (1977), BSSA 67:259-277, doi:10.1785/BSSA0670020259 (the
             layered response and the discrete wavenumber sum, for the
             reference of E2); Garvin (1956), Proc. R. Soc. Lond. A
             234:528-541, doi:10.1098/rspa.1956.0055 (the buried
             line source, for the reference of E8), and Aki and
             Richards (2002), Quantitative seismology, 2nd edition,
             University Science Books (the body force of a moment
             tensor). docs/specs/acoustic2d-v1.md and
             tools/acoustic2d/, this repository's own, as the layout.
- consulted: 2026-12-19
- by:        aaronjgirard
- what:      the equations and the grid of spec sect. 1 and 3; the
             free surface of sect. 4. the papers were not opened: the
             methods are the published ones the papers are cited for,
             written from them as known, and each journal citation
             was checked against Crossref. derived in this repository
             and checked by its own gates: the Cagniard closed form of
             Lamb's surface response as tests/test_elastic2d.py
             writes it (the pole taken out as a logarithm, the delta
             added in closed form), the boundary-condition system of
             the layered reference, the order lowered toward the
             surface, the doubled weight of a horizontal force on the
             surface row, and the stability limit, which the spec
             says is not proved a bound. the two references agree
             with each other to 0.2 percent on a half-space (E3).
             added 2026-12-20 with the explosive source, the papers
             again not opened and Garvin's citation checked at
             doi.org: the explosion taken from the two normal
             stresses at the wavelet's own sample, its table kept
             off the surface row, and Garvin's surface response
             written by reciprocity as the dilatation at depth
             under a surface force (one Cagniard integral), which
             agrees with the discrete wavenumber sum to 0.05
             percent (E8). the cuda backend, added the same day, is
             this repository's own, on the pattern of
             tools/acoustic2d/acoustic2d_cuda.cu.
             nothing under ~/CWP_CTEAM or any Madagascar tree was
             opened, and no source of Deepwave, SPECFEM or Devito was
             read.
- copied?:   no.

### scripts/gpu_nightly.sh
- source:    the passive sibling's scripts/gpu_nightly.sh, this
             project's own work under the same licence.
- consulted: 2026-12-20
- by:        aaronjgirard
- what:      the whole script, carried over with its month and its
             install paths changed. added here: the run gives way
             when another process is computing on the card.
- copied?:   scripts/gpu_nightly.sh, from gabbro-passive at its
             origin/main, Apache-2.0, the gabbro authors' own.

## Every tool, one line each

After the core's list of the same name. Each line quotes the tool's
own header, its `Provenance:` claim and its `Algorithm:` line word for
word, and names the references its tool.toml cites by first author
and year; the full citations are in the tool.toml, which the manual
prints. The core's `scripts/check_citations.py --root .` holds header,
tool.toml and this list to each other in ci.

- `tools/acoustic2d/`: its header reads `Provenance: original work` and `Algorithm: staggered velocity-pressure differences after Virieux (1984), Geophysics 49:1933-1942, and Levander (1988), Geophysics 53:1425-1436; the layer of Roden and Gedney (2000), Microw. Opt. Technol. Lett. 27:334-339, and Komatitsch and Martin (2007), Geophysics 72:SM155-SM167; docs/specs/acoustic2d-v1.md.`; its tool.toml cites Virieux (1984); Virieux (1986); Levander (1988); Fornberg (1988); Roden and Gedney (2000); Komatitsch and Martin (2007); Collino and Tsogka (2001); Moczo et al. (2002); Walden (1999).
- `tools/elastic2d/`: its header reads `Provenance: original work` and `Algorithm: staggered velocity-stress differences after Virieux (1986), Geophysics 51:889-901, and Levander (1988), Geophysics 53:1425-1436; the free surface by stress imaging after Levander (1988), Graves (1996), BSSA 86:1091-1106, and Robertsson (1996), Geophysics 61:1921-1934; the layer of Roden and Gedney (2000), Microw. Opt. Technol. Lett. 27:334-339, and Komatitsch and Martin (2007), Geophysics 72:SM155-SM167; docs/specs/elastic2d-v1.md.`; its tool.toml cites Virieux (1986); Levander (1988); Graves (1996); Robertsson (1996); Roden and Gedney (2000); Komatitsch and Martin (2007); Moczo et al. (2002); Garvin (1956); Kristek et al. (2002).
