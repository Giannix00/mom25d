"""Full-wave via currents (viawave.py, Solver(vias="full")) and split barrels (Mesh.split_barrels)."""
import numpy as np
import pytest
from scipy.special import hankel2

from mom25d import Dielectric, Layout, Solver, Stackup, mm
from mom25d.constants import C0, MU0
from mom25d.viawave import SectionKernels

GHz = 1e9
F = np.array([3.75, 8.25, 12.75]) * GHz
W, H = 0.5561 * mm, 0.254 * mm
# openEMS, tests/data/ref_shunt_via_fine_openems.py, L / mu0 [um]: 6 --big (PEC edges on mesh lines: via too large,
# inductance too low) and 8 --big --thirds (edge correction). The two bracket the answer.
OPENEMS = {1.0: ([21.68, 21.52, 21.48], [23.91, 24.04, 24.06]), 3.66: ([21.02, 20.11, 19.14], [23.56, 22.63, 21.62])}


def test_full_height_current_in_a_closed_section_is_the_tem_wave():
    f, h, er = 20 * GHz, 0.5 * mm, 3.5 * (1 - 0.004j)
    k0 = 2 * np.pi * f / C0
    sec = Stackup([Dielectric(0.2 * mm, 3.5, 0.004), Dielectric(0.3 * mm, 3.5, 0.004)], {"m": 1}, "pec")
    r = np.array([0.05, 0.3, 1, 5, 20]) * mm
    ref = -(k0**2) * h * hankel2(0, k0 * np.sqrt(er) * r) / 4j
    np.testing.assert_allclose(SectionKernels(f, sec, [(0, h)], 0.03).K(0, 0, r), ref, rtol=1e-6)


def test_kernels_in_air_vs_images():
    f = 40 * GHz
    k = 2 * np.pi * f / C0
    sec = Stackup([Dielectric(1 * mm, 1.0), Dielectric(0.7 * mm, 1.0), Dielectric(0.8 * mm, 1.0)], {"a": 1, "b": 2, "c": 3}, "air")
    sp, zl = [(1 * mm, 2.5 * mm), (0, 1 * mm)], [1 * mm, 1.7 * mm, 2.5 * mm]
    S = SectionKernels(f, sec, sp, 0.03)
    t, w = np.polynomial.legendre.leggauss(400)
    q = [(0.5 * (a + b) + 0.5 * (b - a) * t, 0.5 * (b - a) * w) for a, b in sp]

    def G(r, z, zz, s):
        R1, R2 = np.sqrt(r * r + (z - zz) ** 2), np.sqrt(r * r + (z + zz) ** 2)
        return (np.exp(-1j * k * R1) / R1 + s * np.exp(-1j * k * R2) / R2) / (4 * np.pi)

    cur = lambda n, fn: -np.ones(400) if fn == 0 else -(2 * (q[n][0] - sp[n][0]) / (sp[n][1] - sp[n][0]) - 1)
    rho = lambda n, fn: 0.0 if fn == 0 else -2 / (sp[n][1] - sp[n][0])  # barrel charge
    for r in (0.1 * mm, 0.5 * mm, 4 * mm):
        for n in (0, 1):
            for b in (0, 1):
                y, wy = q[n]
                for i in range(3):
                    ref = (wy * rho(n, b) * G(r, zl[i], y, -1)).sum()
                    assert abs(S.D(2 * n + b, i, np.array([r]))[0] - ref) < 1e-3
                for m in (0, 1):
                    for a in (0, 1):
                        z, wz = q[m]
                        ref = -k * k * (wz * cur(m, a)) @ G(r, z[:, None], y[None], 1) @ (wy * cur(n, b))
                        ref += rho(m, a) * rho(n, b) * (wz @ G(r, z[:, None], y[None], -1) @ wy)
                        assert abs(S.K(2 * m + a, 2 * n + b, np.array([r]))[0] - ref) < 1e-3


def shunt(er, vias, split, drill=2 * 0.59017 * 0.26587 * mm):
    """L / mu0 [um] of a via (drill: circle equivalent to the reference's square) under a through line, and sum |S|^2."""
    lay = Layout()
    lay.add_rect(-3 * mm, -W / 2, 3 * mm, W / 2)
    lay.add_port("P1", (-3 * mm, 0), "-x", W, 12 * mm)
    lay.add_port("P2", (3 * mm, 0), "+x", W, 12 * mm)
    lay.add_via(0, 0, drill=drill, pad=W)
    m = lay.mesh(0.25 * mm, 0.05 * mm, kind="tri", size=lambda p: np.maximum(0.05 * mm, 0.35 * (np.hypot(*p.T) - 0.2 * mm)))
    if split:
        m.split_barrels(split)
    res = Solver(m, Stackup([Dielectric(H, er)], {"top": 1}), verbose=False, vias=vias).sweep(F, interp=None)
    z = res.z0_line[:, 0].real
    S = np.array([res.renormalize(z[i])[i] for i in range(F.size)])
    a = np.abs(S[:, 1, 0])
    return z / 2 * a / np.sqrt(1 - a * a) / (2 * np.pi * F) / MU0 * 1e6, (np.abs(S[:, :, 0]) ** 2).sum(1)


@pytest.mark.parametrize("er", [1.0, 3.66])
def test_split_full_wave_via_vs_openems(er):
    pytest.importorskip("triangle")
    L, p = shunt(er, "full", 4)
    lo, hi = OPENEMS[er]
    assert np.all(L > np.array(lo)) and np.all(L < 1.02 * np.array(hi))  # 2 %: line fit in air at 3.75 GHz
    # power that leaves by the ports: in air the via radiates (openEMS 0.997 at 12.75 GHz; here 0.990-0.993, port fit)
    np.testing.assert_allclose(p, 1, atol=3e-3 if er > 1 else 1e-2)
    assert np.all(p < 1.002)


def test_split_barrels_refuses_what_it_cannot_do():
    lay = Layout()
    lay.add_rect(-1 * mm, -1 * mm, 1 * mm, 1 * mm)
    k = lay.add_via(0, 0, drill=0.3 * mm)
    lay.add_via_port("V", k)
    with pytest.raises(NotImplementedError):
        lay.mesh(0.25 * mm).split_barrels()
