"""FDTD (openEMS) cross-check of the boxed filter: fdtd.py filter|posts|wall [--view] [--post] [--cell 0.1] [--threads 6]

The closed box is the FDTD domain (PEC on all six sides), copper is PEC of zero thickness (1/3-2/3 rule at its edges), a
wall port is a 50 ohm lumped element across one cell between the wall and the strip.
  filter: no vias (Fig. 7); posts: three posts per joint, square, same cross-section as the 0.2 mm drills of
  geometry/boxed_filter.py; wall: one 0.3 x 1.0 mm block per joint, flush with the end of the C2 strip (Fig. 9).
Writes results/fdtd_<case>_<cell>.csv (S11, S21, port 1 driven). Run with the Python that has openEMS."""
import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results"
sys.modules["mom25d"] = types.SimpleNamespace(Dielectric=None, Layout=None, Stackup=None, mm=1e-3)  # strips only
spec = importlib.util.spec_from_file_location("bf", HERE.parent / "geometry" / "boxed_filter.py")
bf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bf)

ap = argparse.ArgumentParser()
ap.add_argument("case", choices=["filter", "posts", "wall"])
ap.add_argument("--cell", type=float, default=0.1, help="cell at copper edges, mm")
ap.add_argument("--max", type=float, default=0.6, help="largest cell, mm")
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--view", action="store_true", help="build only: write the boxes for the 3-D page")
ap.add_argument("--post", action="store_true", help="read a finished run again")
a = ap.parse_args()
A, B, W, c = bf.A, bf.B, bf.W, a.cell
Z = {"C2": 7.0, "C1": 7.51}

strips = [("C1", x0, x1, B - t - W, B - t) for x0, x1, t in bf.C1]
gap = c  # the port cell
strips += [("C2", max(x0, gap), min(x1, A - gap), B - t - W, B - t) for x0, x1, t in bf.C2]
joints = [(16.6, B - 4.8, 16.8), (13.4, B - 21.2, 13.2)]  # post axis, lower edge of the overlap, end of the C2 strip
vias = []
if a.case == "posts":
    s = 0.1 * np.sqrt(np.pi) / 2
    vias = [(x - s, x + s, y0 + 1 / 6 + k / 3 - s, y0 + 1 / 6 + k / 3 + s) for x, y0, _ in joints for k in range(3)]
elif a.case == "wall":
    vias = [(min(e, e + d), max(e, e + d), y0, y0 + 1.0) for (x, y0, e), d in zip(joints, (-0.3, 0.3))]
ports = [(0.0, gap, strips[4][3], strips[4][4]), (A, A - gap, strips[5][3], strips[5][4])]


def lines(edges, hard, hi, cell):
    """Mesh lines: hard positions exactly; metal edges (position, side of the metal) by the 1/3-2/3 rule."""
    L = list(hard)
    for e, s in edges:
        for q in (e + s * cell / 3, e - s * 2 * cell / 3):
            if min(abs(q - h) for h in L) > 0.45 * cell:
                L.append(q)
    return sorted(L)


xe, ye = [], []
for _, x0, x1, y0, y1 in strips:
    xe += [(e, s) for e, s in ((x0, 1), (x1, -1)) if gap < e < A - gap]
    ye += [(y0, 1), (y1, -1)]
X = lines(xe, [0, gap, A - gap, A] + [v[i] for v in vias for i in (0, 1)], A, c)
Y = lines(ye, [0, B] + [v[i] for v in vias for i in (2, 3)], B, c)
boxes = dict(strips=strips, vias=vias, ports=ports, Z=Z, A=A, B=B, H=14.51)

if a.view:
    OUT.mkdir(exist_ok=True)
    (OUT / f"fdtd_{a.case}.json").write_text(json.dumps(boxes))

from CSXCAD import ContinuousStructure, CSXCAD  # noqa: E402
from openEMS import openEMS  # noqa: E402

FDTD = openEMS(NrTS=3_000_000, EndCriteria=1e-6)
FDTD.SetGaussExcite(2.5e9, 1.6e9)
FDTD.SetBoundaryCond(["PEC"] * 6)
CSX = ContinuousStructure()
FDTD.SetCSX(CSX)
mesh = CSX.GetGrid()
mesh.SetDeltaUnit(1e-3)
mesh.AddLine("x", X)
mesh.AddLine("y", Y)
mesh.AddLine("z", [0, *np.round(np.linspace(7.0, 7.51, 5), 5), 14.51, 7 - 0.13, 7.51 + 0.13])
for d in "xyz":
    mesh.SmoothMeshLines(d, a.max if d != "z" else 0.9, 1.35)
q = {d: np.array(mesh.GetLines(d)) for d in "xyz"}
print("cells", *(len(q[d]) for d in "xyz"), "=", np.prod([len(q[d]) for d in "xyz"]),
      " smallest (mm)", *(round(float(np.diff(q[d]).min()), 4) for d in "xyz"), flush=True)
sub = CSX.AddMaterial("sub", epsilon=2.33)
sub.AddBox([0, 0, 7.0], [A, B, 7.51], priority=1)
pec = CSX.AddMetal("pec")
for lev, x0, x1, y0, y1 in strips:
    pec.AddBox([x0, y0, Z[lev]], [x1, y1, Z[lev]], priority=10)
for x0, x1, y0, y1 in vias:
    pec.AddBox([x0, y0, 7.0], [x1, y1, 7.51], priority=10)
port = [FDTD.AddLumpedPort(i + 1, 50, [x0, y0, 7.0], [x1, y1, 7.0], "x", 1.0 if i == 0 else 0, priority=20)
        for i, (x0, x1, y0, y1) in enumerate(ports)]
if a.view:
    sys.exit()
sim = OUT / f"sim_fdtd_{a.case}_{c}"
if not a.post:
    FDTD.Run(str(sim), cleanup=True, verbose=1, numThreads=a.threads)
f = np.arange(1.0, 4.0001, 0.005) * 1e9
for p in port:
    p.CalcPort(str(sim), f, ref_impedance=50)
s11, s21 = port[0].uf_ref / port[0].uf_inc, port[1].uf_ref / port[0].uf_inc
print("max | |S11|^2 + |S21|^2 - 1 |", np.abs(np.abs(s11) ** 2 + np.abs(s21) ** 2 - 1).max())
np.savetxt(OUT / f"fdtd_{a.case}_{c}.csv", np.c_[f / 1e9, s11.real, s11.imag, s21.real, s21.imag], delimiter=",",
           fmt="%.6g", comments="", header="Frequency (GHz),Re S11 (linear),Im S11 (linear),Re S21 (linear),Im S21 (linear)")
print("wrote", OUT / f"fdtd_{a.case}_{c}.csv")
