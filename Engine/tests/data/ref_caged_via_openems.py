"""openEMS reference for tests/test_viawave.py: caged through via in a stack of solid planes, half model.
args: cells across the via (odd) [--short (via ends on the lowest plane)] [--thirds (via walls a third of a cell inside)]
[--np=N planes] [--thru (straight line: gate)] [--finez] [--post (evaluate a finished run)]. Used: 7 --short --np=5, with
and without --thirds. Gate: Z0 52.0 ohm, eps_eff 2.67 at 10 GHz (mom25d 53.9, 2.68). Mind the 1/3-2/3 pair at the strip
edge: a line 15 um outside it gave eps_eff 2.97."""
import os, sys
import numpy as np
n = int(sys.argv[1]); O = lambda k: "--" + k in sys.argv
here = os.path.dirname(os.path.abspath(__file__)); tag = f"n{n}" + "_thirds" * O("thirds") + "_thru" * O("thru") + "_short" * O("short") + "_finez" * O("finez") + "_v2"
A = 150 * np.sqrt(np.pi)
if O("thirds"): A /= 1 + 2 / (3 * n)
d = A / n; T, NP, ER, TD, W, AIRB, AIRT = 170.0, 10, 3.4, 0.004, 360.0, 3500.0, 3500.0
NP = int(next((q[5:] for q in sys.argv if q.startswith('--np=')), NP)); tag += f'_np{NP}' * (NP != 10)
L, EXT, MEAS, REF, fmax = 11000.0, 7000.0, 3500.0, 2000.0, 32e9
CAGE = [(900 * np.cos(a), 900 * np.sin(a)) for a in np.pi / 6 + np.arange(6) * np.pi / 3]
def smooth(fixed, dc, lo, hi, dmax, q=1.3):   # fixed lines kept, uniform dc between them, graded outwards
    v = np.unique(np.round(fixed, 4)); out = [v[0]]
    for a, b in zip(v[:-1], v[1:]):
        if b - a < 0.45 * dc and a != v[0]: raise ValueError(f"sliver {a} {b}")
        out += list(np.linspace(a, b, max(1, int(np.ceil((b - a) / dc - 1e-6))) + 1)[1:])
    def grade(s, e):
        o, h = [s], dc
        while abs(e - o[-1]) > 0.7 * h: h = min(h * q, dmax); o.append(o[-1] + np.sign(e - s) * h)
        k = (e - s) / (o[-1] - s); return [s + (x - s) * k for x in o][1:]
    return np.array(sorted(out + (grade(out[-1], hi) if hi > out[-1] else []) + (grade(out[0], lo) if lo < out[0] else [])))
cx = sorted({round(c[0], 3) for c in CAGE}); cy = sorted({round(c[1], 3) for c in CAGE if c[1] > 0})
x = smooth([-A/2, A/2] + [c + s*A/2 for c in cx if abs(c) > 1 for s in (-1, 1)], 1.35*d, -L, L, 160.0)
assert n % 2
c0 = 46.0   # strip edge: one line 1/3 of the local cell inside, one 2/3 outside, nothing between or beside them
yf = [d/2, A/2, W/2 - c0/3, W/2 + 2*c0/3] + [c + q*A/2 for c in cy for q in (-1, 1)]
y = smooth(yf, 1.35*d, d/2, EXT, 250.0); y = np.r_[-d/2, y]   # magnetic wall = middle of the first cell
Y0, G = -d/2, 0.2                                            # metal grown 0.2 um past its mesh lines
zb = AIRB; zt = AIRB + (NP + 1) * T
NZ = 5 if O('finez') else 3; z = np.r_[np.linspace(zb, zt, NZ * (NP + 1) + 1)]
def up(s, e, h, m):
    o = [s]
    while abs(e - o[-1]) > 0.7 * h: h = min(h * 1.35, m); o.append(o[-1] + np.sign(e - s) * h)
    k = (e - s) / (o[-1] - s); return [s + (q - s) * k for q in o][1:]
z = np.unique(np.r_[up(zb, 0, 57, 300), z, up(zt, zt + AIRT, 57, 300)])
from CSXCAD import ContinuousStructure
from openEMS import openEMS
F = openEMS(); F.SetGaussExcite(fmax/2, fmax/2); F.SetBoundaryCond(["PML_8", "PML_8", "PMC", "PML_8", "PML_8", "PML_8"])
C = ContinuousStructure(); F.SetCSX(C); g = C.GetGrid(); g.SetDeltaUnit(1e-6)
for ax, v in zip("xyz", (x, y, z)): g.AddLine(ax, v)
print("cells", len(x)*len(y)*len(z), [len(x), len(y), len(z)], "min cell um", np.diff(x).min().round(1), np.diff(y).min().round(1), np.diff(z).min().round(1), "PML starts um", x[8].round(), y[-9].round(), z[-9].round(), flush=True)
s = C.AddMaterial("sub", epsilon=ER, kappa=2*np.pi*16e9*8.8541878e-12*ER*TD); s.AddBox([-L, Y0, zb], [L, EXT, zt], priority=1)
p = C.AddMetal("PEC"); planes = [zb + (k + 1) * T for k in range(NP)]; hole = C.AddMaterial("hole", epsilon=ER, kappa=2*np.pi*16e9*8.8541878e-12*ER*TD)
from math import cos, pi, sin
for h in planes[1:] if O('short') else planes:   # plane with a 1.2 mm round opening: polygon with the hole cut (half disc at y = 0)
    if O("thru"): p.AddBox([-L, Y0-G, h], [L, EXT, h], priority=10); continue
    arc = [(600*cos(a), 600*sin(a)) for a in np.linspace(0, pi, 61)]
    pts = [(L+G, Y0-G), (600, Y0-G)] + arc + [(-600, Y0-G), (-L-G, Y0-G), (-L-G, EXT+G), (L+G, EXT+G)]
    p.AddPolygon(np.array(pts).T, "z", h, priority=10)
if O("thru"):
    P = [F.AddMSLPort(1, p, [-L, Y0, zt], [G, W/2, planes[-1]], "x", "z", excite=-1, FeedShift=2500, MeasPlaneShift=L-MEAS, priority=20),
         F.AddMSLPort(2, p, [L, Y0, zt], [-G, W/2, planes[-1]], "x", "z", MeasPlaneShift=L-MEAS, priority=20)]
else:
    P = [F.AddMSLPort(1, p, [-L, Y0, zt], [G, W/2, planes[-1]], "x", "z", excite=-1, FeedShift=2500, MeasPlaneShift=L-MEAS, priority=20),
         F.AddMSLPort(2, p, [L, Y0, zb], [-G, W/2, planes[0]], "x", "z", MeasPlaneShift=L-MEAS, priority=20)][:1 if O("short") else 2]
    if O("short"): p.AddBox([-L, Y0-G, planes[0]], [L, EXT, planes[0]], priority=10)
    for h in (zt,) if O("short") else (zb, zt): p.AddCylinder([0, 0, h], [0, 0, h], 250, priority=20)   # pads 0.5 mm
    p.AddBox([-A/2-G, Y0-G, planes[0]-G if O('short') else zb-G], [A/2+G, A/2+G, zt+G], priority=30)
    for a, b in CAGE:
        if b > 0: p.AddBox([a - A/2 - G, b - A/2 - G, planes[0] - G], [a + A/2 + G, b + A/2 + G, planes[-1] + G], priority=30)
print('y lines', y[:14].round(1)); eg=[W/2]+[c+q*A/2 for c in cy for q in (-1,1)]+[A/2]; print('nearest line to y edges um', [(round(e,1), round(float(np.abs(y-e).min()),1)) for e in eg]); print('PML in y starts', y[-9].round(), 'x', x[8].round())
sim = f"{here}/sim_{tag}"
if not O("post"):
    F.SetEndCriteria(1e-5); F.Run(sim, cleanup=True, verbose=0, numThreads=8)
f = np.array([2, 5, 10, 15, 20, 25, 30.]) * 1e9
[q.CalcPort(sim, f) for q in P]
Z = [np.real(q.Z_ref) * np.ones(f.size) for q in P]
b = [np.real(q.beta) * np.ones(f.size) for q in P]; sh = (MEAS - REF) * 1e-6
if O("short"):
    s11 = P[0].uf_ref/P[0].uf_inc * np.exp(2j*b[0]*sh); z = Z[0]*(1+s11)/(1-s11)
    np.savetxt(f"{here}/{tag}.txt", np.c_[f, s11.real, s11.imag, Z[0]], header="f (Hz), re S11, im S11 (linear, line impedance, plane at x = -2 mm), Z0 (ohm)")
    print("f GHz", f/1e9); print("|S11|", abs(s11).round(4)); print("S11 deg", np.angle(s11, deg=True).round(1)); print("Z0", Z[0].round(2), "eps_eff", ((b[0]/(2*np.pi*f/299792458))**2).round(3)); sys.exit()
s11 = P[0].uf_ref/P[0].uf_inc * np.exp(2j*b[0]*sh); s21 = P[1].uf_ref/P[0].uf_inc * np.sqrt(Z[0]/Z[1]) * np.exp(1j*(b[0]+b[1])*sh)
db = lambda v: (20*np.log10(abs(v))).round(2)
np.savetxt(f"{here}/{tag}.txt", np.c_[f, s11.real, s11.imag, s21.real, s21.imag, Z[0], Z[1]], header="f (Hz), re S11, im S11, re S21, im S21 (linear, own line impedances, planes at |x| = 2 mm), Z0 port 1, port 2 (ohm, half model: x 1)")
print("f GHz", f/1e9); print("S11 dB", db(s11)); print("S21 dB", db(s21)); print("S21 deg", np.angle(s21, deg=True).round(1)); print("sum|S|^2", (abs(s11)**2+abs(s21)**2).round(4)); print("Z0 ohm", Z[0].round(2), Z[1].round(2)); print("eps_eff", ((b[0]/(2*np.pi*f/299792458))**2).round(3), ((b[1]/(2*np.pi*f/299792458))**2).round(3))
