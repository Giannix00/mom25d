"""Conductors built of several sheets joined by vias (thick metal on a chip), thin layers and low frequencies."""

import numpy as np
import pytest
from scipy.linalg import null_space

from mom25d import Dielectric, GHz, Layout, Solver, Stackup
from mom25d.layered import LayeredGreens
from mom25d.solver import AssemblyGeometry, assemble

um = 1e-6


def two_sheets(joints, kind="tri", length=60 * um, width=10 * um):
    """A strip of two sheets 1.5 um apart, 10 um above ground, with a via port at one end and a via to ground at the other."""
    lay = Layout()
    for name in ("low", "high"):
        lay.add_rect(0, 0, length, width, layer=name)
    hole = dict(drill=2 * um, pad=2.2 * um)
    feed = lay.add_via(3 * um, width / 2, top="low", **hole)
    lay.add_via(length - 3 * um, width / 2, top="low", **hole)
    for x in joints:
        lay.add_via(x, width / 2, top="high", bottom="low", **hole)
    lay.add_via_port("P1", feed)
    return lay.mesh(3 * um, edge_cell=1.5 * um, kind=kind)


def stackup():
    return Stackup([Dielectric(10 * um, 4.1), Dielectric(1.5 * um, 4.1)], {"low": 1, "high": 2})


def inductance(mesh, f=5 * GHz):
    s = Solver(mesh, stackup(), verbose=False).sweep([f]).S[0, 0, 0]
    return (50 * (1 + s) / (1 - s)).imag / (2 * np.pi * f)


def test_via_current_is_centred():
    """The shares of the triangles that take a via's current put its centre on the via axis."""
    pytest.importorskip("triangle")
    m = two_sheets([17 * um, 41.3 * um])
    for v, att, share in zip(m.vias, m.via_attach, m.via_share):
        for name, t in att.items():
            w = share[name]
            assert np.all(w > 0) and w.sum() == pytest.approx(1)
            assert np.hypot(*(w @ m.centroid[t] - v.xy)) < 5e-3 * np.sqrt(m.area[t].mean())


def test_joints_do_not_short_the_inductance():
    """Joining the two sheets in many places leaves the inductance of the strip as it is."""
    pytest.importorskip("triangle")
    single = inductance(two_sheets([]))
    joined = inductance(two_sheets(np.arange(6, 57, 4) * um))
    assert 0.95 * single < joined < 1.001 * single


@pytest.mark.parametrize("kind", ["tri", "grid"])
def test_current_loops_are_purely_inductive(kind):
    """Currents without divergence, also those down one via and up the next, carry no charge: L does not depend on frequency."""
    if kind == "tri":
        pytest.importorskip("triangle")
    m = two_sheets([12 * um, 30 * um, 48 * um], kind=kind)
    st = stackup()
    m.assign_levels(["low", "high"])
    ampere = np.r_[1 / m.edge_len, np.ones(m.n_vias)]  # unknowns per ampere: RWG coefficients are line densities
    L = []
    for f in (10e6, 1e9):
        greens = LayeredGreens(f, st, rho_max=70 * um, levels=m.layer_names)
        geom = AssemblyGeometry(m, 32, 3.0, 10.0)
        D = np.zeros((geom.nt, geom.nb + geom.nv))
        D[:, :geom.nb] = geom.Cdiv.toarray()
        D[geom.pad_tris, geom.nb:] = geom.Dvia
        N = ampere[:, None] * null_space(D * ampere, rcond=1e-10)
        assert np.abs(N[geom.nb:]).max() > 0.1  # the loops through the vias are among them
        L.append((N.T @ assemble(m, greens, geom=geom) @ N).imag / (2 * np.pi * f))
    assert np.allclose(L[0], L[1], atol=2e-3 * np.abs(L[1]).max())


def test_thin_layer_far_apart_levels():
    """A thin layer of the same material changes nothing. exp(K dz) used to overflow here (nan)."""
    rho = np.array([1.0, 5.0, 40.0, 200.0]) * um
    out = []
    for layers, top in (([5.0, 0.25, 14.75], 3), ([5.0, 15.0], 2)):
        st = Stackup([Dielectric(h * um, 4.1) for h in layers], {"low": 1, "high": top})
        pair = LayeredGreens(20 * GHz, st, rho_max=250 * um, levels=["low", "high"]).pair(0, 1)
        out.append([pair.gA(rho), pair.gV(rho)])
    assert np.allclose(out[0], out[1], rtol=1e-3)


def test_low_frequency_sampling():
    """The table of a thin stack at 1 GHz takes few wavenumbers and gives the kernel of an electrically small slab."""
    st = Stackup([Dielectric(14 * um, 4.1)])
    greens = LayeredGreens(1 * GHz, st, rho_max=600 * um)
    assert greens._kr_r.size < 50_000
    pair, rho = greens.pair(0, 0), np.array([5.0, 50.0, 500.0]) * um
    image = 1 / (4 * np.pi) * (1 / rho - 1 / np.hypot(rho, 28 * um))
    assert np.allclose(pair.gA(rho), image, rtol=2e-3)
