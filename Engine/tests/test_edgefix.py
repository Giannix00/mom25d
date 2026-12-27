"""Edge correction (edgefix.py, decision 68) and port voltage (decision 69): node moves, and line impedance against exact static solutions."""
import numpy as np
import pytest

from mom25d import Dielectric, Layout, Solver, Stackup, mm
from mom25d.edgefix import CONCAVE, EDGE_GROWTH

pytest.importorskip("shapely")
pytest.importorskip("triangle")


def _line(w, L=8.0, feed=20.0):
    lay = Layout()
    lay.add_rect(-L / 2 * mm, -w / 2 * mm, L / 2 * mm, w / 2 * mm)
    for q, x, d in (("1", -L / 2, "-x"), ("2", L / 2, "+x")):
        lay.add_port(q, (x * mm, 0), d, w * mm, feed * mm)
    return lay


@pytest.mark.parametrize("kind", ["grid", "tri"])
def test_edges_move_by_a_fraction_of_their_cell(kind):
    """The long edges move out by EDGE_GROWTH x edge cell, straight, over the feeds too; the cuts of the feeds stay where they are;
    same triangles as without."""
    lay, e = _line(1.0), 0.05
    m0, m = lay.mesh(0.25 * mm, e * mm, kind=kind, edge_growth=0), lay.mesh(0.25 * mm, e * mm, kind=kind)
    assert np.array_equal(m0.tris, m.tris) and m0.n_unknowns == m.n_unknowns
    y0, y = m0.nodes[:, 1], m.nodes[:, 1]
    rim = np.abs(np.abs(y0) - 0.5 * mm) < 1e-9
    assert np.abs(y[rim]) == pytest.approx((0.5 + EDGE_GROWTH * e) * mm, rel=1e-3)
    inner = np.abs(m0.nodes[:, 0]) < 23.9 * mm  # all but the open ends of the feeds
    np.testing.assert_allclose(m.nodes[inner, 0], m0.nodes[inner, 0], atol=1e-12)
    np.testing.assert_allclose(y[inner & ~rim], y0[inner & ~rim], atol=1e-12)
    for p, p0 in zip(m.layout.ports, m0.layout.ports):
        np.testing.assert_allclose(m.cut_positions(p)[:-1], m0.cut_positions(p0)[:-1], atol=1e-9)


def test_close_copper_and_box_walls_are_not_reached():
    """Copper 10 um apart with 0.1 mm edge cells: each side moves by at most a quarter of the gap. Copper on a box wall stays on it."""
    lay = Layout()
    lay.add_rect(0, 0, 2 * mm, 1 * mm)
    lay.add_rect(0, 1.01 * mm, 2 * mm, 2 * mm)
    m = lay.mesh(0.4 * mm, 0.1 * mm, kind="tri")
    y = m.nodes[:, 1]
    lo, hi = y[y < 1.005 * mm].max(), y[y > 1.005 * mm].min()
    assert 0.0049 * mm < hi - lo < 0.0099 * mm
    lay = Layout()
    lay.add_box(0, 0, 4 * mm, 3 * mm)
    lay.add_rect(0, 1 * mm, 4 * mm, 2 * mm)
    x = lay.mesh(0.4 * mm, 0.1 * mm, kind="tri").nodes
    assert x[:, 0].min() == 0 and x[:, 0].max() == pytest.approx(4 * mm, rel=1e-12)
    assert x[:, 1].max() > 2.005 * mm


@pytest.mark.parametrize("w, h, er, cell, edge, exact", [
    (0.6, 0.254, 3.66, 0.25, 0.05, 47.65), (0.1, 0.254, 3.66, 0.25, 0.05, 112.46), (0.1, 0.254, 3.66, 0.25, 0.025, 112.46),
    (0.3, 0.1, 3.5, 0.25, 0.05, 41.54), (0.25, 0.254, 9.8, 0.2, 0.04, 49.69)])
def test_line_impedance_vs_exact_static(w, h, er, cell, edge, exact):
    """Microstrip Z0 at 2 GHz against the static solution (images, 300 cosine-spaced cells, converged to 0.02 %):
    within 0.6 %, 1 to 4.1 % too high without the correction; eps_eff rises by less than 0.4 %. Lines from one cell (0.1 mm, edge cells
    of half the width) to 8 cells across; before decision 69 the 0.1 mm lines were 7.1 and 2.7 % too high."""
    z, ee = {}, {}
    for g in (0, EDGE_GROWTH):
        m = _line(w).mesh(cell * mm, edge * mm, kind="tri", edge_growth=g)
        r = Solver(m, Stackup([Dielectric(h * mm, er)], {"top": 1}), verbose=False).sweep(np.array([2e9]), interp=None)
        z[g], ee[g] = r.z0_line[0, 0].real, r.gamma[0, 0].imag ** 2
    assert z[0] > 1.009 * exact
    assert z[EDGE_GROWTH] == pytest.approx(exact, rel=6e-3)
    assert 0 < ee[EDGE_GROWTH] / ee[0] - 1 < 4e-3


def test_thick_line_vs_exact_bar():
    """0.36 x 0.035 mm bar 0.17 mm above ground in air, exact 80.64 ohm. Two sheets with side walls that carry no charge: 83.2 ohm;
    with the edge correction 81.8; with the thickness given 80.9 (edge cells 0.06 mm)."""
    z = []
    for g, t in ((0, None), (EDGE_GROWTH, None), (EDGE_GROWTH, 0.035)):
        lay = _line(0.36)
        lay.add_thickness("top", "top_t", t and t * mm)
        st = Stackup([Dielectric(0.17 * mm, 1.0), Dielectric(0.035 * mm, 1.0)], {"top": 1, "top_t": 2})
        z.append(Solver(lay.mesh(0.25 * mm, 0.06 * mm, kind="tri", edge_growth=g), st, verbose=False).sweep(
            np.array([2e9]), interp=None).z0_line[0, 0].real)
    np.testing.assert_allclose(z, [83.22, 81.77, 80.95], rtol=2e-3)
    assert z[2] == pytest.approx(80.64, rel=6e-3)


@pytest.mark.parametrize("kind", ["grid", "tri"])
def test_port_voltage_is_the_mean_over_the_cells(kind):
    """A uniform charge on a line two cells wide: the sampled voltage is the mean potential over the width (within 0.2 %, as the
    logarithm of the static strip gives it), not the 3 % higher one at 0.1 and 0.3 of the width from the middle."""
    from mom25d.solver import PortModel

    w, h = 0.1, 0.254
    pm = PortModel(_line(w).mesh(0.1 * mm, w / 4 * mm, kind=kind, edge_growth=0), _line(w).ports[0], h * mm)
    n = pm.vw.size
    y = pm.vpts[:n, 1] / (w * mm)
    assert pm.vw.sum() == pytest.approx(1) and np.abs(y).max() < 0.5 and (pm.vw @ y) == pytest.approx(0, abs=1e-9)
    phi = 1 - (0.5 + y) * np.log(0.5 + y) - (0.5 - y) * np.log(0.5 - y)  # - Int ln|y - y'| dy' over the strip, mean 1.5
    assert pm.vw @ phi == pytest.approx(1.5, abs=3e-3)
    # each point is used by the cut before it and the one after it
    assert len(pm.vpts) == n * (pm.at.max() + 1) and pm.at.max() + 1 < 1.5 * pm.s.size
    along = np.repeat(np.abs(pm.vpts[::n, 0]), n)[:, None]
    np.testing.assert_allclose(pm.voltages(along)[:, 0], pm.s + 4 * mm, rtol=1e-9)


def test_inner_corners_and_line_ends():
    """Inner corners move CONCAVE x the mitre of their edges (square bend, right angle), outer corners once. The end of a line one long
    cell wide moves by EDGE_GROWTH x its width, not x the length of the cell."""
    lay = Layout()
    lay.add_rect(-2 * mm, 0, 0.5 * mm, 0.5 * mm)
    lay.add_rect(0, 0, 0.5 * mm, 2 * mm)
    m0, m = (lay.mesh(0.3 * mm, 0.05 * mm, kind="grid", edge_growth=g) for g in (0, EDGE_GROWTH))
    d, g = m.nodes - m0.nodes, EDGE_GROWTH * 0.05 * mm
    at = lambda x, y: d[np.argmin(np.hypot(m0.nodes[:, 0] - x * mm, m0.nodes[:, 1] - y * mm))]
    np.testing.assert_allclose(at(0, 0.5), [-CONCAVE * g, CONCAVE * g], rtol=0.02)
    np.testing.assert_allclose(at(0.5, 0), [g, -g], rtol=0.02)
    lay = Layout()
    lay.add_rect(0, -0.075 * mm, 2 * mm, 0.075 * mm)
    x0, x = (lay.mesh(0.4 * mm, 0.075 * mm, kind="tri", edge_growth=g).nodes[:, 0].max() for g in (0, EDGE_GROWTH))
    assert 0 < x - x0 < 1.05 * EDGE_GROWTH * 0.15 * mm


@pytest.mark.parametrize("kind", ["grid", "tri"])
def test_bend_on_a_coarse_mesh(kind):
    """Square bend, 0.5 mm line on 0.254 mm eps_r 3.66, edge cells 0.1 mm: |S11| at 10 / 30 GHz within 0.006 of the converged 0.062 / 0.206
    (0.010 without the extra move of the inner corner, 0.016 without the correction)."""
    lay = Layout()
    lay.add_rect(-1.5 * mm, -0.25 * mm, 0.25 * mm, 0.25 * mm)
    lay.add_rect(-0.25 * mm, -0.25 * mm, 0.25 * mm, 1.5 * mm)
    lay.add_port("1", (-1.5 * mm, 0), "-x", 0.5 * mm, 5 * mm)
    lay.add_port("2", (0, 1.5 * mm), "+y", 0.5 * mm, 5 * mm)
    r = Solver(lay.mesh(0.4 * mm, 0.1 * mm, kind=kind), Stackup([Dielectric(0.254 * mm, 3.66)], {"top": 1}), verbose=False)
    assert np.abs(r.sweep([10e9, 30e9], interp=None).S[:, 0, 0]) == pytest.approx([0.0624, 0.2060], abs=0.006)
