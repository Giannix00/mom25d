"""Copper in a plane opening (decision 91): an outer-layer pour modelled as a plane, the line as a copper island of
the pour's void (a hole of the aperture region, not meshed), slot ports / slot lumped components across the
opening. Reference: the GCPW of test_gcpw.py (W 0.5561, G 0.2 mm on 0.254 mm eps 3.66) with an infinite
coplanar ground: 2-D quasi-static FD (tests/data/aperture_fd2d.py set to this cross-section, no L2) gives
Z0 46.55 ohm, eeff 2.693."""
import numpy as np
import pytest

from mom25d import Dielectric, GHz, Layout, Solver, Stackup, mm

shapely = pytest.importorskip("shapely")
from shapely.geometry import box  # noqa: E402

ER, H = 3.66, 0.254 * mm
W, G, YF = 0.5561 * mm, 0.2 * mm, 0.878 * mm


def _line(L, end="open", load=None, ports=2, width=0.3 * mm):
    """GCPW line of length L as an island of a void in the top plane L1, via fences to the ground; slot ports
    across the end gaps. end: 'open' (end gap), 'joined' (line runs into the plane), 'via' (end gap, via from
    the island to the ground), 'load' (end gap bridged by a slot lumped component `load`)."""
    st = Stackup([Dielectric(H, ER, 0.002), Dielectric(0.01 * mm, 1.0)], metals={}, top="air", planes={"L1": 1})
    lay = Layout()
    x1 = L / 2 if end == "joined" else L / 2 + G
    void = box(-L / 2 - G, -W / 2 - G, x1, W / 2 + G)
    lay.add_aperture("L1", void.difference(box(-L / 2, -W / 2, L / 2 + (G if end == "joined" else 0), W / 2)))
    X = L + 2 * mm
    for sy in (-1, 1):
        for x in np.arange(-X / 2, X / 2 + 1e-12, 1 * mm):
            lay.add_via(x, sy * YF, drill=0.3 * mm, pad=0.5 * mm, top="L1", bottom="gnd")
    if end == "via":
        lay.add_via(L / 2 - 0.2 * mm, 0, drill=0.2 * mm, pad=0.25 * mm, top="L1", bottom="gnd")
    pa = lambda s: (s * (L / 2 + G + 0.05 * mm), 0)  # noqa: E731  (on the plane)
    pb = lambda s: (s * (L / 2 - 0.05 * mm), 0)  # noqa: E731  (on the line)
    lay.add_slot_port("P1", pa(-1), pb(-1), "L1", width=width)
    if ports == 2:
        lay.add_slot_port("P2", pa(1), pb(1), "L1", width=width)
    if end == "load":
        lay.add_slot_lumped("RL", pa(1), pb(1), "L1", load, width=width)
    return lay, st


def _solve(lay, st, fs):
    m = lay.mesh(0.2 * mm, edge_cell=0.04 * mm, kind="tri")
    return Solver(m, st, verbose=False, method="dense").sweep(np.asarray(fs) * GHz).renormalize(50.0)


def _abcd(S, z=50.0):
    s11, s12, s21, s22 = S[0, 0], S[0, 1], S[1, 0], S[1, 1]
    return np.array([[((1 + s11) * (1 - s22) + s12 * s21) / (2 * s21), z * ((1 + s11) * (1 + s22) - s12 * s21) / (2 * s21)],
                     [((1 - s11) * (1 - s22) - s12 * s21) / (2 * s21) / z, ((1 - s11) * (1 + s22) + s12 * s21) / (2 * s21)]])


def test_island_line_two_lengths_vs_fd():
    """Slot-port lines of 4 and 8 mm: passive, reciprocal, symmetric; the port-independent eeff from the two
    lengths within 1.5 % of the 2-D FD 2.693 at 11 GHz (+0.7 % with longer lines and finer meshes)."""
    fs = [3.0, 11.0]
    S4 = _solve(*_line(4 * mm), fs)
    S8 = _solve(*_line(8 * mm), fs)
    for S in (S4, S8):
        assert np.all((np.abs(S) ** 2).sum(1) < 1.0 + 1e-6)
        assert np.abs(S[:, 0, 1] - S[:, 1, 0]).max() < 1e-9
        assert np.abs(S[:, 0, 0] - S[:, 1, 1]).max() < 5e-3  # mesh asymmetry only
    for k, f in enumerate(fs):
        ev = np.linalg.eigvals(_abcd(S8[k]) @ np.linalg.inv(_abcd(S4[k])))
        k0 = 2 * np.pi * f * GHz / 299792458.0
        ee = [((-np.log(e) / (4 * mm)).imag / k0) ** 2 for e in ev]
        ee = min(ee, key=lambda x: abs(x - 2.7))
        assert abs(ee / 2.693 - 1) < (0.025 if f < 5 else 0.015), (f, ee)  # 3 GHz: 4 mm is only 0.4 rad


def test_island_terminations():
    """Open vs short ~180 deg apart; a via from the island to the ground acts like the line joined to the plane
    (plus its inductance); slot lumped 1e6 ohm = open, 1 mohm close to the joined short."""
    fs = [3.0]
    L = 6 * mm
    s = {k: _solve(*_line(L, k, ports=1), fs)[0, 0, 0] for k in ("open", "joined", "via")}
    s["R0"] = _solve(*_line(L, "load", 1e-3, ports=1), fs)[0, 0, 0]
    s["Rinf"] = _solve(*_line(L, "load", 1e6, ports=1), fs)[0, 0, 0]
    ang = lambda a, b: abs(np.degrees(np.angle(a / b)))  # noqa: E731
    assert all(abs(abs(v) - 1) < 0.01 for v in s.values())
    assert abs(ang(s["open"], s["joined"]) - 180) < 10
    assert ang(s["via"], s["joined"]) < 8
    assert ang(s["R0"], s["joined"]) < 5
    assert abs(s["Rinf"] - s["open"]) < 1e-3


def test_matched_load_and_slot_lumped_value():
    """A 47 ohm slot lumped load at the end of a short line reflects little at 3 GHz (Z0 ~ 47 ohm)."""
    S = _solve(*_line(3 * mm, "load", 47.0, ports=1), [3.0])
    assert abs(S[0, 0, 0]) < 0.08


def test_no_rwg_copper_forces_dense():
    lay, st = _line(3 * mm)
    m = lay.mesh(0.3 * mm, edge_cell=0.06 * mm, kind="tri")
    assert m.n_basis == 0 and m.n_ap > 0
    assert Solver(m, st, verbose=False).method == "dense"
    with pytest.raises(ValueError):
        Solver(m, st, verbose=False, method="hmatrix")


def test_slot_port_sees_no_voltage_of_local_loops():
    """A loop of M round a node inside the opening is the E = -grad(phi) of a phi that is zero at every copper edge: no
    voltage along a path from copper to copper. A sampled path integral left one, i.e. a false capacitance in series
    with the port (eeff 2.88 instead of 2.71 at 1 GHz, 0.7 with half the cells)."""
    lay, st = _line(4 * mm)
    m = lay.mesh(0.2 * mm, edge_cell=0.04 * mm, kind="tri")
    g = m.ap_groups[0]
    am = g["mesh"]
    c = m.internal_port_vectors()[g["off"]:, 0]
    assert np.abs(c).max() > 0
    n, q = am.edge_nodes[:am.n_basis].T
    d = am.centroid[am.tm] - am.centroid[am.tp]  # from T+ to T-, the direction of positive M
    e = am.nodes[q] - am.nodes[n]
    s = np.sign(e[:, 0] * d[:, 1] - e[:, 1] * d[:, 0]) / am.edge_len  # +: counter-clockwise round n, clockwise round q
    v = np.bincount(n, s * c, len(am.nodes)) - np.bincount(q, s * c, len(am.nodes))
    on_rim = np.zeros(len(am.nodes), bool)
    ea = np.sort(np.concatenate([am.tris[:, [0, 1]], am.tris[:, [1, 2]], am.tris[:, [2, 0]]]), 1)
    u, cnt = np.unique(ea, axis=0, return_counts=True)
    on_rim[u[cnt == 1]] = True
    assert (~on_rim).sum() > 20
    assert np.abs(v[~on_rim]).max() < 1e-12 and np.abs(v[on_rim]).max() > 0.01


def test_low_frequency_and_impedance():
    """1 GHz, two lengths: eeff as at 11 GHz, Z0 from the inductance and capacitance per length within 1 % of 2-D."""
    f = 1.0
    A = [_abcd(_solve(*_line(L), [f])[0]) for L in (4 * mm, 8 * mm)]
    k0 = 2 * np.pi * f * GHz / 299792458.0
    ev = np.linalg.eigvals(A[1] @ np.linalg.inv(A[0]))
    ee = max(((-np.log(e) / (4 * mm)).imag / k0) ** 2 for e in ev)
    assert abs(ee / 2.693 - 1) < 0.015
    z = np.sqrt((A[1][0, 1] - A[0][0, 1]).imag / (A[1][1, 0] - A[0][1, 0]).imag)
    assert abs(z / 46.55 - 1) < 0.01


def test_same_line_in_meshed_copper():
    """The pour as meshed copper with gap ports: the same S up to 11 GHz with a quarter of the unknowns."""
    L, x, y, w = 4 * mm, 2 * mm + G, W / 2 + G, 2 * mm
    lay = Layout()
    lay.add_polygon(box(-L / 2, -W / 2, L / 2, W / 2), layer="L1")
    lay.add_polygon(box(-x - w, -y - w, x + w, y + w).difference(box(-x, -y, x, y)), layer="L1")
    void, st = _line(L)
    for v in void.vias:
        lay.add_via(*v.xy, drill=v.drill, pad=0.5 * mm, top="L1", bottom="gnd")
    for n, s in (("P1", -1), ("P2", 1)):
        lay.add_gap_port(n, (s * (L / 2 - 0.05 * mm), 0), (s * (x + 0.05 * mm), 0), 0.3 * mm, layer="L1")
    fs = np.array([1.0, 11.0])
    m = lay.mesh(0.2 * mm, edge_cell=0.04 * mm, kind="tri")
    a = Solver(m, Stackup([Dielectric(H, ER, 0.002)], metals={"L1": 1}, top="air"), verbose=False).sweep(fs * GHz).renormalize(50.0)
    b = _solve(void, st, fs)
    assert np.abs(a - b).max() < 0.015
    assert void.mesh(0.2 * mm, edge_cell=0.04 * mm, kind="tri").n_unknowns < 0.25 * m.n_unknowns


def _with_strip():
    """The 4 mm line with a strip on a level above it, joined to the pour by a via."""
    lay, _ = _line(4 * mm)
    st = Stackup([Dielectric(H, ER, 0.002), Dielectric(0.1 * mm, 3.0, 0.002)], metals={"T": 2}, top="air", planes={"L1": 1})
    lay.add_rect(-1 * mm, -2 * mm, 1 * mm, 2 * mm, layer="T")
    lay.add_via(0, 1.8 * mm, drill=0.2 * mm, pad=0.4 * mm, top="T", bottom="L1")
    return lay, st


def test_solver_methods_agree():
    pytest.importorskip("numba")
    lay, st = _with_strip()
    m = lay.mesh(0.25 * mm, edge_cell=0.06 * mm, kind="tri")
    S = [Solver(m, st, verbose=False, method=k).sweep([1 * GHz, 20 * GHz], interp=None).S for k in ("dense", "hmatrix", "pfft")]
    assert max(np.abs(s - S[0]).max() for s in S[1:]) < 1e-4
    assert (np.abs(S[0]) ** 2).sum(1).max() < 1.0


def test_values_viewer_and_errors(tmp_path):
    from mom25d.view3d import model_view

    lay, st = _line(3 * mm, "load", 47.0, ports=1)
    cells = dict(edge_cell=0.06 * mm, kind="tri")
    s = Solver(lay.mesh(0.3 * mm, **cells), st, verbose=False)
    a = s.sweep([3 * GHz], values={"RL": "R 100"}).S
    lay2, _ = _line(3 * mm, "load", 100.0, ports=1)
    b = Solver(lay2.mesh(0.3 * mm, **cells), st, verbose=False).sweep([3 * GHz]).S
    assert np.abs(a - b).max() < 1e-12
    page = open(model_view(s, str(tmp_path / "v.html"))).read()
    assert '"name":"P1"' in page and '"name":"RL"' in page
    with pytest.raises(ValueError, match="kind='tri'"):
        lay.mesh(0.3 * mm)  # no copper for a grid
    with pytest.raises(ValueError, match="already used"):
        lay.add_slot_port("RL", (0, 0), (0, 1 * mm), "L1")
    lay.add_slot_port("P9", (5 * mm, 5 * mm), (5 * mm, 6 * mm), "L1")
    with pytest.raises(ValueError, match="does not cross"):
        Solver(lay.mesh(0.3 * mm, **cells), st, verbose=False)
