"""Causal dielectric dispersion and foil roughness (decision 78)."""

import numpy as np
import pytest
import shapely

from mom25d import GHz, Dielectric, Layout, Solver, Stackup, mm
from mom25d.constants import C0

H = 0.254 * mm


def test_wideband_debye():
    """eps_r and tand at f_ref as given, tand nearly constant, and causal: d eps' / d ln f = -(2 / pi) eps''."""
    d = Dielectric(H, 3.66, 0.004, 10 * GHz)
    e = d.eps(10 * GHz)
    assert e.real == pytest.approx(3.66, rel=1e-12) and -e.imag / e.real == pytest.approx(0.004, rel=1e-12)
    for f in (0.1 * GHz, 1 * GHz, 40 * GHz):
        e, e2 = d.eps(f), d.eps(1.01 * f)
        assert -e.imag / e.real == pytest.approx(0.004, rel=0.05)
        assert (e2 - e).real / np.log(1.01) == pytest.approx(2 / np.pi * e.imag, rel=0.05)
    assert Dielectric(H, 3.66, 0.004).eps(1 * GHz) == 3.66 * (1 - 0.004j)
    assert not Stackup([Dielectric(H, 3.66, 0.004)]).dispersive


def test_rough_factor():
    """Real part of the surface impedance against the usual (real) Huray formula; smooth at DC; via walls stay smooth."""
    a, sr = 0.5e-6, 2.0
    st, st0 = (Stackup([Dielectric(H, 3.66)], sigma=5.8e7, t=1e-3, roughness=r) for r in ((a, sr), None))
    for f in (0.1 * GHz, 1 * GHz, 10 * GHz, 40 * GHz):
        delta = 1 / np.sqrt(np.pi * f * 4e-7 * np.pi * 5.8e7)
        want = 1 + 1.5 * sr / (1 + delta / a + delta ** 2 / (2 * a ** 2))
        assert st.surface_impedance(f).real / st0.surface_impedance(f).real == pytest.approx(want, rel=1e-3)
        assert st.surface_impedance(f, rough=False) == st0.surface_impedance(f)
        assert st.surface_impedance(f).imag > st0.surface_impedance(f).imag  # inductance of the rough surface
    assert abs(st.rough_factor(1e3) - 1) < 0.01
    foil = Stackup([Dielectric(H, 3.66)], sigma=5.8e7, roughness=5e-6)
    assert 2 < foil.rough_factor(30 * GHz).real < 8.4


def _gamma(f, box_top=2.5 * mm, d=None, **kw):
    """Propagation constant of a 0.55 mm line from wall to wall of a closed box (12 mm), from its chain matrix."""
    lay = Layout()
    lay.add_rect(0, 2.325 * mm, 12 * mm, 2.875 * mm)
    lay.add_box(0, 0, 12 * mm, 8 * mm)
    for n, x in (("1", 0), ("2", 12)):
        lay.add_box_port(n, (x * mm, 2.6 * mm), 0.55 * mm)
    st = Stackup([d or Dielectric(H, 3.66), Dielectric(box_top, 1.0)], {"top": 1}, "pec", **kw)
    S = Solver(lay.mesh(0.4 * mm, 0.06 * mm), st, verbose=False).sweep(f, interp=None).S
    a, b, c, e = S[:, 0, 0], S[:, 0, 1], S[:, 1, 0], S[:, 1, 1]
    ch = ((1 + a) * (1 - e) + (1 - a) * (1 + e) + 2 * b * c) / (4 * c)
    g = np.arccosh(ch)
    n = np.round((np.asarray(f) * 2 * np.pi * np.sqrt(2.8) / C0 * 12 * mm - np.where(g.real < 0, -g, g).imag) / (2 * np.pi))
    return (np.where(g.real < 0, -g, g) + 2j * np.pi * n) / (12 * mm)


def test_line_loss_and_speed():
    """Closed line: roughness multiplies the conductor loss; the dispersive permittivity sets speed and loss at each frequency."""
    f = np.array([4.0, 18.0]) * GHz
    rough, smooth = (_gamma(f, sigma=5.8e7, roughness=r) for r in (2e-6, None))
    Rs = [[Stackup([Dielectric(H, 3.66)], sigma=5.8e7, roughness=r).surface_impedance(q).real for q in f] for r in (2e-6, None)]
    assert np.allclose(rough.real / smooth.real, np.divide(*Rs), rtol=0.02)
    assert np.all(rough.imag > smooth.imag)
    d = Dielectric(H, 3.66, 0.02, 4 * GHz)
    disp, const = _gamma(f, d=d), _gamma(f, d=Dielectric(H, 3.66, 0.02))
    assert abs(disp[0] / const[0] - 1) < 1e-6
    e = d.eps(f[1])
    assert abs(disp[1] / _gamma(f, d=Dielectric(H, e.real, -e.imag / e.real))[1] - 1) < 1e-3  # the wall ports are calibrated with the eps_r given
    assert disp[1].imag < const[1].imag * (1 - 2e-3)


def test_dispersion_reaches_every_part():
    """Vias, antipads and plane openings at one frequency: the same as constant layers with the values of that frequency."""
    f, S = 20 * GHz, []
    lay = [Dielectric(0.2 * mm, 3.5, 0.03, 2 * GHz), Dielectric(0.17 * mm, 4.2, 0.02, 1 * GHz), Dielectric(0.17 * mm, 3.4, 0.04, 1 * GHz)]
    disp = Stackup(lay, {"LB": 1, "L1": 3}, planes={"P": 2})
    for st in (disp, disp.at(f), Stackup([Dielectric(d.t, d.eps_r, d.tand) for d in lay], {"LB": 1, "L1": 3}, planes={"P": 2})):
        q = Layout()
        q.add_plane("P")
        q.add_rect(-2 * mm, -0.18 * mm, 0, 0.18 * mm, layer="L1")
        q.add_rect(0, -0.15 * mm, 2 * mm, 0.15 * mm, layer="LB")
        q.add_port("1", (-2 * mm, 0), "-x", 0.36 * mm, 6 * mm, layer="L1")
        q.add_port("2", (2 * mm, 0), "+x", 0.3 * mm, 6 * mm, layer="LB")
        q.add_via(0, 0, drill=0.3 * mm, pad=0.5 * mm, top="L1", bottom="LB", antipad=1.0 * mm)
        for y in (-0.9, 0.9):
            q.add_via(0, y * mm, drill=0.3 * mm, pad=0.3 * mm, top="P", bottom="gnd")
        q.add_aperture("P", shapely.box(-1.5 * mm, -0.1 * mm, -1.0 * mm, 0.1 * mm), max_cell=0.15 * mm)
        S.append(Solver(q.mesh(0.3 * mm, 0.1 * mm), st, verbose=False).sweep([f], interp=None).S[0])
    assert np.abs(S[1] - S[0]).max() < 1e-9 and np.abs(S[2] - S[0]).max() > 1e-3
