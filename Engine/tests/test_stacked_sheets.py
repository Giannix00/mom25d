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
