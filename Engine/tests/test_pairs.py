"""Differential and common-mode ports of coupled feeds (Solver(pairs=)) against a 2-D quasi-static solution of the
cross-section, and against single-ended ports where the lines hardly couple."""
import numpy as np
import pytest

from mom25d import GHz, Layout, Solver, Substrate, mm

W, H, ER = 0.5 * mm, 0.254 * mm, 3.66
SUB = Substrate(ER, H, 0.0, None)


def static_pair(w, s, h, er, n=60, images=60):
    """[(Z0, eps_eff)] of the differential and the common mode of two thin strips on a grounded slab: line charges on graded
    cells, potential by images."""
    e0, c0 = 8.8541878128e-12, 299792458.0
    e = -0.5 * w * np.cos(np.pi * np.arange(n + 1) / n)
    x, dx = 0.5 * (e[1:] + e[:-1]), np.diff(e)

    def logint(a, b, d):  # integral of ln(x^2 + d^2) / 2 over a..b
        def F(x):
            return 0.5 * x * np.log(x * x + d * d) - x + (d * np.arctan(x / d) if d else 0.0)
        return F(b) - F(a)

    def block(off, er):
        a, b = e[None, :-1] - x[:, None] + off, e[None, 1:] - x[:, None] + off
        k = (er - 1) / (er + 1)
        g = logint(a, b, 0.0)
        for m in range(1, images if er > 1 else 2):
            g = g - (1 + k) * (-k) ** (m - 1) * logint(a, b, 2 * m * h)
        return -g / (np.pi * e0 * (1 + er)) / dx

    def cap(er):  # charge on strip 1 for +-1/2 V (diff: C between the lines) and 1 V on both (comm: both charges)
        A = np.block([[block(0, er), block(w + s, er)], [block(-w - s, er), block(0, er)]])
        one = np.ones(n)
        return (np.linalg.solve(A, np.r_[one, -one] / 2)[:n].sum(), np.linalg.solve(A, np.r_[one, one]).sum())
    return [(1 / (c0 * np.sqrt(c * a)), c / a) for c, a in zip(cap(er), cap(1.0))]


def pair_line(s, length=8 * mm, feed=10 * mm, cell=0.5 * mm, edge=0.05 * mm, **kw):
    lay = Layout()
    for k, y in enumerate((-(W + s) / 2, (W + s) / 2)):
        lay.add_rect(-length / 2, y - W / 2, length / 2, y + W / 2)
        lay.add_port(f"{2 * k + 1}", (-length / 2, y), "-x", W, feed)
        lay.add_port(f"{2 * k + 2}", (length / 2, y), "+x", W, feed)
    return lay.mesh(cell, edge, **kw)


@pytest.fixture(scope="module")
def coupled():
    s = Solver(pair_line(0.15 * mm), SUB, verbose=False, method="dense", pairs=[("1", "3"), ("2", "4")])
    return s.sweep(np.array([3.0, 6.0, 9.0]) * GHz, interp=None, keep_currents=True)


def test_modes_against_2d(coupled):
    ref = static_pair(W, 0.15 * mm, H, ER)
    for port, (z, e) in zip((0, 2), ref):  # port 1: differential, port 3: common mode
        assert np.allclose(coupled.z0_line[:, port].real, z, rtol=0.03)  # +2 % with 0.05 mm edge cells
        assert np.allclose(coupled.eeff[:, port], e, rtol=0.02)


def test_uniform_pair(coupled):
    r = coupled
    assert r.mode_names == ["diff(1,3)", "diff(2,4)", "comm(1,3)", "comm(2,4)"]
    S = np.abs(r.S)
    k0 = 2 * np.pi * r.freqs / 299792458.0
    for a, b in ((0, 1), (2, 3)):  # each mode passes with its own delay, matched
        assert S[:, b, a].min() > 0.999 and S[:, a, a].max() < 0.01
        assert np.allclose(np.angle(r.S[:, b, a] * np.exp(1j * k0 * np.sqrt(r.eeff[:, a]) * 8 * mm)), 0, atol=0.02)
    assert S[:, [0, 0, 1, 1], [2, 3, 2, 3]].max() < 1e-3  # no conversion between the modes
    for X in (r.renormalize(50), r.mixed_mode(50)):  # lossless and reciprocal, crosstalk included
        assert np.linalg.norm(X, 2, axis=(1, 2)).max() < 1.002
        assert np.abs(X - X.transpose(0, 2, 1)).max() < 3e-3
    assert np.abs(r.renormalize(50)[:, 2, 0]).max() > 0.05
    x = r.wave_currents(0, [1, 0, -1, 0])  # differential drive of ports 1 and 3 carries no common mode
    a = np.linalg.lstsq(r.currents[0], x, rcond=None)[0]
    m = r.waves[0] @ a
    assert abs(m[2]) < 1e-3 * abs(m[0])


def test_far_apart_equals_single_ended():
    m = pair_line(6 * mm, cell=0.6 * mm, edge=0.08 * mm)
    f = np.array([4.0, 8.0]) * GHz
    a = Solver(m, SUB, verbose=False, method="dense").sweep(f, interp=None)
    b = Solver(m, SUB, verbose=False, method="dense", pairs=[(0, 2), (1, 3)]).sweep(f, interp=None)
    assert np.allclose(b.z0_line[:, 0], 2 * a.z0_line[:, 0], rtol=5e-3)
    assert np.allclose(b.z0_line[:, 2], 0.5 * a.z0_line[:, 0], rtol=5e-3)
    assert np.abs(a.renormalize(50) - b.renormalize(50)).max() < 0.01


def test_pair_checks():
    m = pair_line(0.3 * mm, cell=0.6 * mm, edge=0.1 * mm)
    for bad in ([("1", "2")], [("1", "3"), ("3", "4")]):
        with pytest.raises(ValueError, match="pair"):
            Solver(m, SUB, verbose=False, pairs=bad)


def test_adaptive_sweep_with_pairs(coupled):
    f = np.linspace(2, 14, 49) * GHz
    s = Solver(pair_line(0.15 * mm), SUB, verbose=False, method="dense", pairs=[("1", "3"), ("2", "4")])
    r, full = s.sweep(f, adaptive=True), s.sweep(f, interp=None, smooth_ports=True)
    assert r.solved.sum() < 25 and r.pairs == [(0, 2), (1, 3)]
    assert np.abs(r.renormalize(50) - full.renormalize(50)).max() < 0.01


def test_warns_of_feeds_side_by_side():
    """Coupled feeds without pairs= give a warning; paired or distant ones do not."""
    import warnings

    m = pair_line(0.15 * mm)
    with pytest.warns(UserWarning, match="feeds side by side: 1 / 3"):
        Solver(m, SUB, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Solver(m, SUB, verbose=False, pairs=[("1", "3"), ("2", "4")])
        Solver(pair_line(9 * H), SUB, verbose=False)
