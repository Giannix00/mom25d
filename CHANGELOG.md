# Changelog

## Unreleased

- **Fix: `mom25d.skeleton` found too much loss in wide conductors beside others**, such as the turns of a coil. A
  conductor of up to 1.5 `cell` between its edge cells got a single cell there, which cannot carry the eddy currents
  that the field of the neighbours drives. A coil of 12 um wide metal had 27 % too much resistance at 9 GHz with the
  default mesh. No cell between the edge cells is now wider than `cell`; ground planes keep 1.5 `cell`. Results change
  for conductors wider than about `cell`. Test: `test_cells_across`.
- `mom25d.skeleton` no longer needs the package `triangle`: it has its own constrained Delaunay triangulation
  (`skeleton/delaunay.py`). The extra `chip` is numba and shapely.
- The version is 0.2.0+skeleton.1. As long as it was 0.2.0, pip kept an installed 0.2.0 of erdarnel/mom25d, which has no
  `mom25d.skeleton`.
- **New: `mom25d.skeleton`** — fast direct solver for chip passives. `Structure` describes a chip (dielectrics with
  conductivity, metals of finite thickness as several sheets, via fields, ports between two metals or across a gap
  within one) and meshes it with quadrilaterals; `SkeletonSolver` solves it by recursive skeletonization with a
  third-order correction from the residual of the full matrix, and sweeps adaptively with an error estimate. It also
  takes a `Layout` with via ports. A 200-frequency sweep of coupled lines with 22,161 unknowns takes 26 s on 6 cores
  (Xeon 8360Y, 2.4 GHz); `Solver` needs 277 s for one frequency on 72 cores.
  Extra `chip` (numba, shapely). Docs `Engine/docs/skeleton.md`, benchmark `Engine/tools/skeleton_bench.py`,
  example `Models/onchip_inductor`; tests `test_skeleton.py`.

- **New: `Stackup(bottom="air")`** — no ground plane below the stack. The ground is then a meshed metal level like any
  other, as on a chip with a ground plane in a lower metal. Whatever needs the level "gnd" (feed-line ports, vias to
  "gnd", field maps) raises an error. Tests: `test_open_bottom.py`.
- `Layout.add_via_port`: the via may also end on a metal level (port between two metals), not only on the ground plane.

- **Fix: conductors built of several sheets joined by vias** (thick metal on a chip, sheets a few micrometres apart).
  Two errors in the via rows, both small for board vias and large here:
  (1) On triangle meshes the current of a via entered each sheet at the centre of the triangles that contain it, up to
  half a cell beside its axis and elsewhere on every sheet. The current jumped between these points without any
  inductance, so the joints short-circuited part of the conductor (up to 18 % of the inductance lost). It now
  spreads over neighbouring triangles with its centre on the axis (`Mesh.via_share`).
  (2) The sheet currents saw the average of both quadrature orders of the potential integrals, the vias only one of
  them. The charge terms of a current loop through two vias therefore did not cancel and read as an inductance that
  grows as 1/f^2 (a 60-um line: 124 pH at 1 GHz instead of 16 pH). Both now use the average, also in the H-matrix.
  **Results change for models with vias on `kind="tri"` meshes**, on boards by less than the mesh error.
  Tests: `test_stacked_sheets.py`.

- **Fix: `LayeredGreens` returned nan** for two metal levels far apart when the stack contains a thin layer (0.25-um
  layer, levels more than 11.8 um apart): exp(K dz) overflowed while reading off the closed-form coefficient.
- Leaner tables of thin stacks at low frequencies (14-um stack at 10 GHz: 13 000 instead of 540 000 wavenumbers, 3 GB
  less memory), same values to 1e-12.

- **Fix: vias with any dielectric loss** (in every version since 0.1.0). With tan d > 0 in the layer next to a via's
  copper end, the sum of the currents of all vias ending on that copper level was forced to zero: a single grounding via,
  signal via or via port became an open circuit (shunt via at 5 GHz: S21 -0.02 dB instead of -30.8 dB). Many vias that
  carry current both ways (a stitched GCPW line with feed ports) are unaffected; gap ports on stitched pads moved by up
  to 9 dB in S11. **Results change for lossy models with vias: rerun those with single vias or internal ports.** It also
  explains why internal ports depended on tan d being exactly 0 (decision 35); `tand_floor` is no longer needed for that.

- **New: `mom25d.sparcheck`** — checks of S-parameter data before a cascade or EM model: passivity, reciprocity,
  amplifier stability, sampling, bulk delay, per-term causality test, vector-fitted rational model (scikit-rf,
  optional extra `vf`) with model passivity, `--enforce` and `--spice`; JSON, Markdown and a dark-mode page.
  Docs `Engine/docs/sparcheck.md`; tests `test_sparcheck.py`.

- New: `add_aperture(..., size=)` graded opening meshes; graded meshes checked: max |dS| 0.003 vs uniform on a line section.

- **New: `mom25d.oscillation`** — oscillation risk screen for PCBs with RF gain stages: chains traced along the
  copper centre lines (ODB++) or given as points, signal level from line loss and part gains (tables, S2P,
  states, temperature coefficients), loop gain for line-line, via-radiation and plane-cavity couplings at every
  frequency / temperature corner; JSON, Markdown and a self-contained viewer (`templates/oscillation.html`).
  Docs `Engine/docs/oscillation.md`; tests `test_oscillation.py`.

- Fix: coincident vias in a closed plane-to-plane section (e.g. a DXF via on a GCPW feed's fence via) divided by
  zero in `via_impedance`'s TM_n sum; such pairs now count as one barrel (distance = drill radius).

## 0.2.0 — 2026-10-15

**Results change for existing `kind="tri"` models** (see the first item): re-mesh and expect more unknowns at the
same `max_cell` and slightly different S. Pin 0.1.0 to reproduce older numbers.

- **Fix: triangle meshes now honour `max_cell` in their interiors** (decision 37). The interior area bound was passed
  to Triangle in exponent notation, which it does not parse, so interiors were bounded only by the angle limit
  (pours and plane openings had 1-3 mm² triangles at max_cell 0.15-0.2 mm). Plane-opening fields under narrow lines
  were not resolved at all.
- **Fix: vias through a plane opening** (decision 36): a via that passes a plane inside one of its apertures is no
  longer treated as a via between solid plates (that added a fake radial-wave loss); one quasi-static piece over its
  span. `Mesh.via_open_crossings()`.
- **New: graded interior meshes** (decision 38): `layout.mesh(..., kind="tri", size=f)` with a cell-size field, e.g.
  `trimesh.graded_size(signal_copper, fine_cell, max_cell, slope)` — fine near the lines, coarse in the far pour.
  A 16-port board model: 59 836 -> 33 261 unknowns. Opt-in.
- **New: `leakage.py`** — power each via launches into closed plane pairs (per via, total, pattern, voltage map) and a
  self-contained map page; vias through openings are left out.
- **New: `mom25d.rfpcb`** — config-driven RF PCB cascade workflow (DXF -> circuit, de-embedded line sections, merged
  groups, complete H-matrix model, viewers, simulation-manager submission); docs `Engine/docs/rfpcb.md`.
- **New: `Solver(tand_floor=)`** opt-in floor for exactly lossless dielectrics with internal ports (decision 35);
  plane apertures drawn in `view3d`.
- **Docs: `LIMITATIONS.md` and `ASSUMPTIONS.md`** — what fails / what every result assumes; read before modelling.
- Tests: `test_regressions_mesh_planes.py` (area bound, graded mesh, gap ports over a plane opening; full-opening
  equivalence as an expected failure until fixed), `test_rfpcb.py`, cavity-leakage test in `test_planes.py`.

## 0.1.0 — 2026-10-13

First public version.
