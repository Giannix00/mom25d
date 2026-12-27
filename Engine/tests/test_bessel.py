"""Compiled Bessel functions (decision 72) against scipy."""

import numpy as np
import pytest
from scipy import integrate, special

from mom25d import bessel


@pytest.mark.parametrize("n", [0, 1, 2, 3, 5, 8, -1, -2])
@pytest.mark.parametrize("kind", ["real", "complex", "outside"])
def test_against_scipy(n, kind):
    r = np.random.default_rng(3)
    size = bessel.PARALLEL + 5000  # the threaded loop
    x = np.concatenate([10.0 ** r.uniform(-8, 3, size // 2), r.uniform(0, 40, size - size // 2)])
    if kind != "real":
        x = x + 1j * r.uniform(-1.4, 1.4, size) * np.minimum(1, x)
    if kind == "outside":  # these values are left to scipy
        x[::50] = -x[::50]
        x[7::50] += 3j
    ref = special.jv(n, x)
    for m in (size, 3000):  # threaded and plain loop
        assert np.abs(bessel.jv(n, x[:m]) / np.cosh(x[:m].imag) - ref[:m] / np.cosh(x[:m].imag)).max() < 2e-14
    small = np.abs(x) < 1e-3  # relative accuracy where J_n is tiny
    ok = small & (np.abs(ref) > 1e-200)
    assert np.abs(bessel.jv(n, x)[ok] / ref[ok] - 1).max() < 1e-12


def test_shapes_and_scalars():
    x = np.random.default_rng(1).uniform(0, 50, (300, 400))
    assert bessel.j0(x).shape == x.shape
    assert np.allclose(bessel.jv(2, x.T), special.jv(2, x).T, atol=1e-14)  # not contiguous
    assert bessel.jv(1, 2.0) == pytest.approx(special.j1(2.0), rel=1e-15)


@pytest.mark.skipif(not bessel.ENABLED, reason="numba")
def test_integral_of_j0():
    x = np.array([0.0, 1e-5, 0.7, 3.0, 7.999999, 8.0, 8.000001, 25.7653728, 60.0])
    ref = [integrate.quad(special.j0, 0, v, epsabs=1e-13, limit=400)[0] for v in x]
    assert np.abs(bessel.int_j0(x) - ref).max() < 1e-12
