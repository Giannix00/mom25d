"""Stackup(bottom="air"): a chip without a ground plane below, the ground is a meshed metal level."""

import numpy as np
import pytest

from mom25d import Dielectric, GHz, Layout, Solver, Stackup
from mom25d.layered import LayeredGreens

um = 1e-6


def test_mirrored_stack():
    """With air on both sides the stack can be turned upside down."""
    layers = [Dielectric(5 * um, 4.1), Dielectric(3 * um, 11.9, 0.3), Dielectric(2 * um, 6.6)]
    up = Stackup(layers, {"a": 1, "b": 2}, bottom="air")
    down = Stackup(layers[::-1], {"a": 2, "b": 1}, bottom="air")
    rho = np.array([1.0, 7.0, 60.0, 400.0]) * um
    one, two = (LayeredGreens(100 * GHz, s, rho_max=500 * um, levels=["a", "b"]) for s in (up, down))
    for i in range(2):
        for j in range(2):
            p, q = one.pair(i, j), two.pair(i, j)
            assert np.allclose(p.gA(rho), q.gA(rho), rtol=1e-6)
            assert np.allclose(p.gV(rho), q.gV(rho), rtol=1e-6)


def test_distant_ground():
    """A ground plane far below makes no difference near the metal."""
    rho = np.array([1.0, 10.0, 50.0]) * um
    metal = Dielectric(12 * um, 4.1)
    free = LayeredGreens(30 * GHz, Stackup([metal], {"m": 1}, bottom="air"), rho_max=60 * um).pair(0, 0)
    far = LayeredGreens(30 * GHz, Stackup([Dielectric(5e-3, 1.0), metal], {"m": 2}), rho_max=60 * um).pair(0, 0)
    assert np.allclose(free.gA(rho), far.gA(rho), rtol=2e-2)
    assert np.allclose(free.gV(rho), far.gV(rho), rtol=2e-2)


def test_meshed_ground_plane():
    """A microstrip line above a wide meshed plane behaves like the one above the solid ground plane."""
    pytest.importorskip("triangle")
    length, height, f = 200 * um, 6 * um, 60 * GHz
    out = []
    for meshed in (False, True):
        lay = Layout()
        lay.add_rect(0, -4 * um, length, 4 * um, layer="sig")
        if meshed:
            lay.add_rect(-20 * um, -40 * um, length + 20 * um, 40 * um, layer="ref")
        for name, x in (("P1", 2 * um), ("P2", length - 2 * um)):
            via = lay.add_via(x, 0, drill=3 * um, pad=3.2 * um, top="sig", bottom="ref" if meshed else "gnd")
            lay.add_via_port(name, via)
        mesh = lay.mesh(12 * um, edge_cell=1.5 * um, kind="tri")
        if meshed:
            st = Stackup([Dielectric(5 * um, 4.1), Dielectric(height, 4.1)], {"ref": 1, "sig": 2}, bottom="air")
        else:
            st = Stackup([Dielectric(height, 4.1)], {"sig": 1})
        out.append(Solver(mesh, st, verbose=False).sweep([f]).S[0])
    assert np.abs(out[0] - out[1]).max() < 0.03
    assert np.linalg.svd(out[1], compute_uv=False).max() < 1 + 1e-6


def test_needs_no_ground():
    """What refers to the ground plane is refused instead of giving wrong numbers."""
    with pytest.raises(ValueError):
        Stackup([Dielectric(5 * um, 4.1)], bottom="air", top="pec")
    lay = Layout()
    lay.add_rect(0, 0, 50 * um, 10 * um, layer="sig")
    lay.add_via_port("P1", lay.add_via(5 * um, 5 * um, drill=3 * um, pad=3.2 * um, top="sig", bottom="gnd"))
    mesh = lay.mesh(5 * um)
    with pytest.raises(ValueError, match="no ground plane"):
        Solver(mesh, Stackup([Dielectric(5 * um, 4.1)], {"sig": 1}, bottom="air"), verbose=False)
