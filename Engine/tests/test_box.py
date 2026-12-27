"""Shielding box (box.py, Layout.add_box / add_box_port)."""

import numpy as np
import pytest

from mom25d import Dielectric, GHz, Layout, Solver, Stackup, _fast, make_greens, mm
from mom25d.box import SIGNS, BoxedGreens
from mom25d.constants import C0
from mom25d.integrals import potential_integrals

pytestmark = pytest.mark.skipif(not _fast.ENABLED, reason="the box needs numba")


def test_box_table_equals_image_sum():
    """The box table against the sum over all lateral images of the open kernel (lossy stack, so that sum converges): D(X, Y)
    itself for gA; for gV and gW, whose modes with m = 0 or n = 0 are arbitrary, the signed sum over the four mirror images."""
    st = Stackup([Dielectric(0.3 * mm, 3.66, 0.25), Dielectric(0.3 * mm, 3.3, 0.25), Dielectric(0.4 * mm, 3.0, 0.25)],
                 {"m1": 1, "m2": 2}, "pec")
    a, b = 12 * mm, 9 * mm
    g = make_greens(28.0 * GHz, st, 0.16)
    B = BoxedGreens(g, (0, 0, a, b))
    q = np.arange(-4, 5)
    for i, j in ((1, 0), (0, 0)):
        p = g.pair(i, j)
        T = B.table(i, j)
        for X, Y in ((0.4 * mm, 0.3 * mm), (5 * mm, 2 * mm), (11.5 * mm, 8.7 * mm)):
            R = np.hypot(*np.meshgrid(X + 2 * a * q, Y + 2 * b * q))
            ref = p.gA(R).sum() - p.gA(np.array([np.hypot(X, Y)]))[0]
            assert abs(T(X, Y)[0] - ref) < 2e-6 * abs(p.gA(np.array([0.5 * mm]))[0])
        for (x, y), (x1, y1) in (((3 * mm, 4 * mm), (3.4 * mm, 4.3 * mm)), ((10 * mm, 1 * mm), (11 * mm, 7 * mm))):
            for n, k in ((1, p.gV), (2, p.gW)):
                got = ref = 0.0
                for sx, sy in SIGNS:
                    X, Y = abs(x - sx * x1), abs(y - sy * y1)
                    ref += sx * sy * k(np.hypot(*np.meshgrid(X + 2 * a * q, Y + 2 * b * q))).sum()
                    X, Y = min(X, 2 * a - X), min(Y, 2 * b - Y)
                    got += sx * sy * (T(X, Y)[n] + k(np.array([np.hypot(X, Y)]))[0])
                assert abs(got - ref) < 2e-6 * abs(k(np.array([0.5 * mm]))[0])


def test_box_table_component_equals_full_table():
    """The compiled single component used for the port voltage is the numpy table, signs and shapes included."""
    st = Stackup([Dielectric(0.3 * mm, 3.66, 0.004), Dielectric(0.7 * mm, 1.0)], {"m1": 1}, "pec")
    T = BoxedGreens(make_greens(20 * GHz, st, 0.03), (0, 0, 12 * mm, 9 * mm)).table(0, 0)
    rng = np.random.default_rng(1)
    X, Y = rng.uniform(-13, 13, (5, 1, 40)) * mm, rng.uniform(-9.8, 9.8, (5, 7, 40)) * mm
    X[0, 0, :2] = 0.0
    full = T(X, Y)
    for c in range(3):
        one = T.component(X, Y, c)
        assert one.shape == (5, 7, 40)
        assert np.abs(one - full[..., c]).max() < 1e-13 * np.abs(full[..., c]).max()


def test_static_integrals_match_numpy():
    rng = np.random.default_rng(1)
    T = np.array([[0.0, 0.0], [1.0, 0.2], [0.3, 0.9]])
    r = rng.random((5, 2))
    for dz in (0.0, 0.3):
        I0, I1 = potential_integrals(T[None], r, dz)
        for k, p in enumerate(r):
            assert np.allclose(_fast._static(T, *p, dz), [I0[0, k], *I1[0, k]], rtol=1e-12, atol=1e-14)


def _abcd(S, z=50.0):
    Z = z * np.linalg.solve(np.eye(2) - S, np.eye(2) + S)
    return np.array([[Z[0, 0], np.linalg.det(Z)], [1, Z[1, 1]]]) / Z[1, 0]


def test_line_across_closed_box():
    """Strip from wall to wall in an air-filled box: a TEM line (rectangular coax). Two lengths remove the wall
    ports: phase constant k0; Z0 = 65.30 ohm from a 2-D finite-difference solution (6 x 2 mm shield, 2 mm strip)."""
    W, H, w = 6 * mm, 2 * mm, 2 * mm
    st = Stackup([Dielectric(H / 2, 1.0), Dielectric(H / 2, 1.0)], {"m": 1}, "pec")
    F = np.array([1.0, 6.0]) * GHz
    M = []
    for L in (10 * mm, 15 * mm):
        lay = Layout()
        lay.add_rect(0, W / 2 - w / 2, L, W / 2 + w / 2, layer="m")
        lay.add_box(0, 0, L, W)
        lay.add_box_port("1", (0, W / 2), w, "m")
        lay.add_box_port("2", (L, W / 2), w, "m")
        S = Solver(lay.mesh(0.5 * mm, 0.1 * mm), st, verbose=False).sweep(F).S
        assert np.allclose(np.sum(np.abs(S) ** 2, axis=1), 1, atol=1e-9)  # closed and lossless
        assert np.allclose(S, np.swapaxes(S, 1, 2), atol=1e-9)
        M.append([_abcd(s) for s in S])
    for f, A, B in zip(F, *M):
        k = 2 * np.pi * f / C0
        th = abs(np.angle(np.linalg.eigvals(B @ np.linalg.inv(A))[0]))
        assert th == pytest.approx(k * 5 * mm, rel=1e-3)
        assert (A[0, 1] / (1j * np.sin(k * 10 * mm))).real == pytest.approx(65.30, rel=0.01)
        assert np.sqrt(A[0, 1] / A[1, 0]).real == pytest.approx(65.30, rel=0.01)  # the wall ports add nothing


def test_box_port_deembedding():
    """Decision 77: a 50 ohm line from wall to wall is matched, whatever the cells; the gap left in reflects."""
    f = np.array([1.0, 10.0, 20.0]) * GHz
    st = Stackup([Dielectric(0.254 * mm, 3.66, 0.002), Dielectric(2.5 * mm, 1.0)], {"top": 1}, "pec")
    for along_x, kind, edge, on in ((True, "grid", 0.06, True), (False, "tri", 0.15, True), (True, "grid", 0.06, False)):
        lay, q = Layout(), (lambda x, y: (x * mm, y * mm)) if along_x else (lambda x, y: (y * mm, x * mm))
        lay.add_rect(*q(0, 2.6 - 0.275), *q(12, 2.6 + 0.275))
        lay.add_box(0, 0, *q(12, 8))
        for n, x in (("1", 0), ("2", 12)):
            lay.add_box_port(n, q(x, 2.6), 0.55 * mm, deembed=on)
        s11 = np.abs(Solver(lay.mesh(0.4 * mm, edge * mm, kind=kind), st, verbose=False).sweep(f, interp=None).S[:, 0, 0])
        assert s11.max() < 6e-3 if on else s11.max() > 0.2


def test_cavity_resonances_seen_by_a_via_probe():
    """X11 of a small via probe in a closed air box goes through its poles at the TM_mn0 cavity frequencies."""
    a, b = 31.7 * mm, 10 * mm
    st = Stackup([Dielectric(0.5 * mm, 1.0), Dielectric(0.5 * mm, 1.0)], {"m": 1}, "pec")
    x, y = 7.3 * mm, 3.1 * mm
    lay = Layout()
    lay.add_rect(x - 0.2 * mm, y - 0.2 * mm, x + 0.2 * mm, y + 0.2 * mm, layer="m")
    lay.add_box(0, 0, a, b)
    lay.add_via(x, y, 0.15 * mm, 0.3 * mm, top="m", bottom="gnd")
    lay.add_via_port("P", 0)
    s = Solver(lay.mesh(0.1 * mm), st, verbose=False)
    for m, n in ((1, 1), (3, 1)):
        f0 = C0 / 2 * np.hypot(m / a, n / b)
        d = np.array([-1e-3, -5e-4, 5e-4, 1e-3])
        S = s.sweep(f0 * (1 + d)).S[:, 0, 0]
        assert np.allclose(np.abs(S), 1, atol=1e-3)
        X = (50 * (1 + S) / (1 - S)).imag
        # X = A + R / (d - p) with a common A: solve from three points, check the fourth
        from scipy.optimize import brentq

        h = lambda p: ((X[0] - X[1]) * (1 / (d[2] - p) - 1 / (d[3] - p))  # noqa: E731
                       - (X[2] - X[3]) * (1 / (d[0] - p) - 1 / (d[1] - p)))
        assert abs(brentq(h, -4e-4, 4e-4)) < 1e-4


def test_errors():
    st = Stackup([Dielectric(1 * mm, 1.0), Dielectric(1 * mm, 1.0)], {"m": 1}, "pec")
    lay = Layout().add_rect(0, 2 * mm, 5 * mm, 3 * mm, layer="m")
    with pytest.raises(ValueError, match="needs a box"):
        lay.add_box_port("1", (0, 2.5 * mm), 1 * mm, "m")
    lay.add_box(0, 0, 4 * mm, 5 * mm)
    with pytest.raises(ValueError, match="outside the shielding box"):
        lay.mesh(0.5 * mm)
    lay.add_box(0, 0, 10 * mm, 5 * mm)
    lay.add_box_port("1", (0, 2.5 * mm), 1 * mm, "m")
    with pytest.raises(NotImplementedError):
        Solver(lay.mesh(0.5 * mm), st, verbose=False, method="hmatrix")
    lay.add_box_port("2", (10 * mm, 2.5 * mm), 1 * mm, "m")
    with pytest.raises(ValueError, match="reaches the wall"):
        Solver(lay.mesh(0.5 * mm), st, verbose=False)


@pytest.mark.parametrize("kind", ["grid", "tri"])
def test_feed_ports_inside_a_box(kind):
    """An ordinary de-embedded feed line in a box much larger than its fields equals the open solution."""
    if kind == "tri":
        pytest.importorskip("triangle")
    st = Stackup([Dielectric(0.254 * mm, 3.66, 0.004)], {"top": 1})
    W, F = 0.5561 * mm, [10 * GHz]
    out = []
    for box in (False, True):
        lay = Layout()
        lay.add_rect(-2 * mm, -W / 2, 2 * mm, W / 2)
        lay.add_port("1", (-2 * mm, 0), "-x", W, 8 * mm)
        lay.add_port("2", (2 * mm, 0), "+x", W, 8 * mm)
        if box:
            lay.add_box(-13 * mm, -5 * mm, 13 * mm, 5 * mm)
        out.append(Solver(lay.mesh(0.4 * mm, 0.08 * mm, kind=kind), st, verbose=False).sweep(F))
    a, b = out
    assert b.z0_line[0, 0].real == pytest.approx(a.z0_line[0, 0].real, rel=5e-3)
    assert b.gamma[0, 0].imag == pytest.approx(a.gamma[0, 0].imag, rel=2e-3)
    assert abs(b.S[0, 1, 0] - a.S[0, 1, 0]) < 5e-3


def _filter_in_box(tand=0.0, sigma=None, ground_loss=False, top="pec", second=False, via=False, uniform=False):
    e1, e2, e3 = (2.2, 2.2, 2.2) if uniform else (3.66, 2.2, 1.0)
    st = Stackup([Dielectric(0.3 * mm, e1, tand), Dielectric(0.3 * mm, e2, tand), Dielectric(3 * mm, e3, tand * uniform)],
                 {"m1": 1, "m2": 2}, top, sigma, 35e-6, ground_loss)
    lay = Layout()
    lay.add_rect(0, 4.6 * mm, 20 * mm, 5.4 * mm, layer="m1")
    lay.add_rect(6 * mm, 5.4 * mm, 6.8 * mm, 9.4 * mm, layer="m1")
    if second:
        lay.add_rect(5 * mm, 3.4 * mm, 13 * mm, 5 * mm, layer="m2")
    if via:
        lay.add_via(6.4 * mm, 9 * mm, 0.3 * mm, 0.5 * mm, top="m1", bottom="gnd")
    lay.add_box(0, 0, 20 * mm, 12 * mm)
    lay.add_box_port("1", (0, 5 * mm), 0.8 * mm, "m1")
    lay.add_box_port("2", (20 * mm, 5 * mm), 0.8 * mm, "m1")
    return lay.mesh(0.8 * mm), st


def test_box_modes():
    """Resonances of a homogeneous box (those with a horizontal field, the only ones flat copper sees), and of a layered one:
    poles of the kernels, complex with loss."""
    from mom25d.boxinterp import _light_greens, box_modes

    a, b, h = 20 * mm, 12 * mm, 9 * mm
    st = Stackup([Dielectric(0.4 * h, 2.0), Dielectric(0.6 * h, 2.0)], {"m": 1}, "pec")
    got = box_modes(st, a, b, 20 * GHz)
    ref = sorted((C0 / 2 / np.sqrt(2) * np.sqrt((m / a) ** 2 + (n / b) ** 2 + (p / h) ** 2), kind)
                 for m in range(5) for n in range(5) for p in range(4) for kind in ("TM", "TE")
                 if p and (m and n if kind == "TM" else m + n))
    ref = [q for q in ref if q[0] < 20 * GHz]
    assert len(got) == len(ref) == 8
    assert np.allclose([q[0] for q in got], [q[0] for q in ref], rtol=1e-9)
    _, st = _filter_in_box(tand=0.02)
    f, m, n, kind = box_modes(st, 20 * mm, 12 * mm, 20 * GHz)[0]
    assert (m, n, kind) == (1, 1, "TM") and 0 < f.imag < 0.01 * f.real
    kr = np.array([np.pi * np.hypot(m / (20 * mm), n / (12 * mm))])
    near, off = (np.abs(_light_greens(st, ["m1"], q).spectral(kr)[1]).max() for q in (f, 1.01 * f))
    assert near > 1e6 * off


@pytest.mark.parametrize("case", ["lossless", "lossy", "two levels", "vias", "vias, one dielectric"])
def test_box_sweep_between_fills(case):
    """Sweep across box resonances with the matrix from a few fills against a fill at every frequency."""
    from mom25d.boxinterp import box_modes

    loss = dict(tand=0.005, sigma=5.8e7, ground_loss=True)
    kw = {"lossless": {}, "lossy": loss, "two levels": dict(second=True, sigma=5.8e7), "vias": dict(via=True, **loss),
          "vias, one dielectric": dict(via=True, uniform=True)}[case]
    mesh, st = _filter_in_box(**kw)
    f1 = abs(box_modes(st, 20 * mm, 12 * mm, 20 * GHz)[0][0]) if "one" not in case else C0 / 2 / np.sqrt(2.2) * np.hypot(1 / (20 * mm), 1 / (12 * mm))
    F = np.sort(np.r_[np.linspace(1, 17, 15) * GHz, f1 * (1 + 2e-3), f1 * (1 - 2e-4)])
    assert F[0] < f1 < F[-1]
    s = Solver(mesh, st, verbose=False)
    bi = s._plan_box(F)
    covered = np.array([bi.covers(f) for f in F])
    assert len(bi.nodes) <= 10 and covered.mean() > 0.8
    fills = []
    greens = s._open_greens
    s._open_greens = lambda *a, **k: fills.append(a[0]) or greens(*a, **k)
    got = s.sweep(F).S
    assert len(fills) == len(bi.nodes) + (~covered).sum() + bool(kw.get("ground_loss"))
    fills.clear()
    ref = s.sweep(F, interp=None).S
    assert len(fills) == len(F)
    assert np.abs(got - ref).max() < 2e-4


def test_box_sweep_fills_when_it_must():
    from mom25d.boxinterp import BoxInterp

    F = np.linspace(1, 8, 20) * GHz
    for kw, vias in ((dict(top="air"), "auto"), (dict(via=True), "quasi-static")):
        mesh, st = _filter_in_box(**kw)
        s = Solver(mesh, st, verbose=False, vias=vias)
        assert BoxInterp.why_not(s) and s._plan_box(F) is None
    mesh, st = _filter_in_box()
    s = Solver(mesh, st, verbose=False)
    assert BoxInterp.why_not(s) is None and s._plan_box(F[:7]) is None  # too few frequencies to gain anything
    assert s._plan_box(F, adaptive=True) is not None


def test_box_adaptive_sweep_between_fills():
    mesh, st = _filter_in_box(tand=0.002)
    F = np.linspace(1, 8, 57) * GHz
    s = Solver(mesh, st, verbose=False)
    got = s.sweep(F, adaptive=1e-3)
    assert s._box_plan is None and not got.solved.all()
    ref = s.sweep(F[::8], interp=None)
    assert np.abs(got.S[::8] - ref.S).max() < 2e-3


def test_no_false_resonance():
    """The modes with m = 0 or n = 0 do not reach a charge: no trace of their poles in the matrix (TM20 at 14.15 GHz here; was
    |dS| 3e-3)."""
    from mom25d.boxinterp import _admittance

    mesh, st = _filter_in_box()
    eps, t = np.array([d.eps_r for d in st.layers]), np.array([d.t for d in st.layers])
    k0 = np.linspace(290, 300, 20001)
    d = _admittance(eps, t, 1, k0, 2 * np.pi / (20 * mm), True).real
    i = np.nonzero(d[1:] * d[:-1] < 0)[0]
    assert len(i) == 1
    f = C0 / (2 * np.pi) * k0[i[0]] * (1 + np.array([-2e-3, -1e-3, -2e-5, 1e-3, 2e-3]))
    S = Solver(mesh, st, verbose=False).sweep(f, interp=None).S[:, 0, 0]
    fit = np.polyval(np.polyfit(np.delete(f, 2) / f[2] - 1, np.delete(S, 2), 3), 0)
    assert abs(S[2] - fit) < 1e-5
