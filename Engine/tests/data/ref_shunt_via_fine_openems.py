"""openEMS reference for tests/test_viawave.py: microstrip with one square grounding via, fine mesh at the via.
args: cells across the via [--big (large domain, PML sides and top)] [--air (eps_r 1)] [--thirds (PEC edges a third
of a cell inside the wall)] [--post (evaluate a finished run)]. Used: 8 --big --thirds and 6 --big, with and without --air."""
import os, sys
import numpy as np
n = int(sys.argv[1]); here = os.path.dirname(os.path.abspath(__file__)); tag = f"n{n}"
BIG = "--big" in sys.argv; NOVIA = "--novia" in sys.argv; tag += "_big" * BIG + "_novia" * NOVIA
AIR = "--air" in sys.argv; tag += "_air" * AIR
W, H, ER, A = 556.1, 254.0, 1.0 if AIR else 3.66, 0.15 * np.sqrt(np.pi) * 1e3
if "--thirds" in sys.argv: A = A / (1 + 2 / (3 * n)); tag += "_thirds"   # PEC edges a third of a cell inside the real wall
# um; A = side of the square via
L, EXT, REF, fmax = 14000.0, 6000.0, 3000.0, 15e9
TOP = 4000.0
if BIG: L, EXT, TOP = 24000.0, 18000.0, 16000.0
from CSXCAD import ContinuousStructure
from openEMS import openEMS
F = openEMS(); F.SetGaussExcite(fmax / 2, fmax / 2); F.SetBoundaryCond(["PML_8", "PML_8", "PML_8", "PML_8", "PEC", "PML_8"] if BIG else ["PML_8", "PML_8", "MUR", "MUR", "PEC", "MUR"])
C = ContinuousStructure(); F.SetCSX(C); g = C.GetGrid(); g.SetDeltaUnit(1e-6)
d = A / n
def grade(start, stop, d, dmax, q=1.25):
    out = [start]; s = np.sign(stop - start)
    while abs(stop - out[-1]) > 0.7 * d:
        d = min(d * q, dmax); out.append(out[-1] + s * d)
    k = (stop - start) / (out[-1] - start)
    return [start + (v - start) * k for v in out]
core = np.linspace(-A / 2, A / 2, n + 1)
xr = grade(A / 2, L, d, 250.0); x = np.r_[-np.array(xr[1:])[::-1], core, xr[1:]]
e = max(d, 20.0); a, b = W / 2 - e / 3, W / 2 + 2 * e / 3       # thirds rule at the strip edge
m = max(2, int(np.ceil((a - A / 2) / (1.5 * d))))
yr = list(np.linspace(A / 2, a, m + 1)) + grade(b, EXT, e, 300.0); y = np.r_[-np.array(yr[1:])[::-1], core, yr[1:]]
z = np.r_[np.linspace(0, H, max(6, int(round(H / (1.5 * d)))) + 1), grade(H, TOP, 1.5 * d, 500.0 if BIG else 300.0)[1:]]
for ax, v in zip("xyz", (x, y, z)): g.AddLine(ax, v)
print("cells", len(x) * len(y) * len(z), "min cell um", np.diff(x).min(), np.diff(y).min(), np.diff(z).min(), flush=True)
s = C.AddMaterial("sub", epsilon=ER); s.AddBox([-L, -EXT, 0], [L, EXT, H]); p = C.AddMetal("PEC")
P = [F.AddMSLPort(1, p, [-L, -W / 2, H], [0, W / 2, 0], "x", "z", excite=-1, FeedShift=3500, MeasPlaneShift=L - 5000, priority=10),
     F.AddMSLPort(2, p, [L, -W / 2, H], [0, W / 2, 0], "x", "z", MeasPlaneShift=L - 5000, priority=10)]
if not NOVIA: p.AddBox([-A / 2, -A / 2, 0], [A / 2, A / 2, H], priority=20)
sim = f"{here}/sim_{tag}"; F.SetEndCriteria(1e-6 if BIG else 1e-5); "--post" in sys.argv or F.Run(sim, cleanup=True, verbose=0, numThreads=8)
if "--post" in sys.argv:   # |S21| on the line's own impedance: no reference plane, no reference impedance enters
    f = np.array([1., 2., 3.75, 6., 8.25, 10.5, 12.75, 15.]) * 1e9
    [q.CalcPort(sim, f) for q in P]
    Z = np.real(P[0].Z_ref) * np.ones(f.size); a = abs(P[1].uf_ref / P[0].uf_inc)
    print("Z0 [ohm]", Z.round(2)); print("L/mu0 = Z0 |S21| / 2 w mu0 [um]", (Z / 2 * a / np.sqrt(1 - a * a) / (2 * np.pi * f) / (4e-7 * np.pi) * 1e6).round(2)); sys.exit()
