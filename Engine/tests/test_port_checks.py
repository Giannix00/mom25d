"""Messages about unsuitable feed lines (decision 80)."""
import re
import warnings

import pytest

from mom25d import Dielectric, Layout, Solver, Stackup, mm


def _thru(length, w=0.74):
    lay = Layout()
    lay.add_rect(-1.5 * mm, -w / 2 * mm, 1.5 * mm, w / 2 * mm)
    lay.add_port("1", (-1.5 * mm, 0), "-x", w * mm, length * mm)
    lay.add_port("2", (1.5 * mm, 0), "+x", w * mm, length * mm)
    return lay


def test_short_feed_says_what_would_do():
    st = Stackup([Dielectric(0.254 * mm, 3.66)], {"top": 1})
    with pytest.raises(ValueError, match="too short or mesh too coarse") as err:
        Solver(_thru(4.0).mesh(0.6 * mm, 0.1 * mm), st, verbose=False)
    cell, length = (float(re.search(q + r" ([\d.]+) mm", str(err.value))[1]) for q in ("max_cell", "length"))
    assert cell < 0.6 and length > 4.0
    for lay, c in ((_thru(4.0), cell), (_thru(length), 0.6)):
        assert min(len(p.s) for p in Solver(lay.mesh(c * mm, 0.1 * mm), st, verbose=False).pm) >= 4


def test_feed_that_leaks_gives_a_warning():
    """A line between two unconnected planes in mixed dielectrics leaks into the parallel plates, more with frequency: one wave no longer
    describes the feed. Clean feeds give no warning (they turn into errors here)."""
    import warnings

    st = Stackup([Dielectric(0.45 * mm, 8.8), Dielectric(0.17 * mm, 3.9)], {"bot": 1}, "pec")
    lay = Layout()
    lay.add_rect(-1.5 * mm, -0.175 * mm, 1.5 * mm, 0.175 * mm, layer="bot")
    for q, x, d in (("1", -1.5, "-x"), ("2", 1.5, "+x")):
        lay.add_port(q, (x * mm, 0), d, 0.35 * mm, 5.4 * mm, layer="bot")
    s = Solver(lay.mesh(0.3 * mm, 0.08 * mm, kind="tri"), st, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s.sweep([3e9], interp=None)
    with pytest.warns(UserWarning, match="one line wave: port 1 .*GHz"):
        s.sweep([3e9, 28e9], interp=None)


@pytest.mark.parametrize("sigma", [None, 5.8e7])
def test_low_frequency(sigma):
    """Fit windows of a few degrees (decision 82). 50 ohm in series: |S11| 1/3 and |S21| 2/3 down to 50 MHz (before: 0.348 / 0.661 at
    50 MHz). A line with a shunt via: mutual inductance constant (before: 5 x too large at 0.3 GHz, no solution below)."""
    import numpy as np

    st = Stackup([Dielectric(0.254 * mm, 3.66, 0.003 if sigma else 0.0)], {"top": 1}, sigma=sigma)
    f, w = np.array([0.05e9, 0.3e9, 1e9, 3e9]), 0.55

    def solve(short):
        lay = Layout()
        for s in (-1, 1):
            lay.add_rect(min(s * 2, s * 0.1) * mm, -w / 2 * mm, max(s * 2, s * 0.1) * mm, w / 2 * mm)
            lay.add_port("1" if s < 0 else "2", (s * 2 * mm, 0), "-x" if s < 0 else "+x", w * mm, 6 * mm)
        if short:
            lay.add_rect(-0.1 * mm, -w / 2 * mm, 0.1 * mm, w / 2 * mm)
            lay.add_via(0, 0, 0.3 * mm, 0.5 * mm)
        else:
            lay.add_lumped("R", (-0.1 * mm, 0), (0.1 * mm, 0), w * mm, 50.0)
        r = Solver(lay.mesh(0.3 * mm, 0.06 * mm, kind="tri"), st, verbose=False, tand_floor=0).sweep(f, interp=None)
        return r.renormalize(50)
    S = np.abs(solve(False))
    assert S[:3, 0, 0] == pytest.approx(1 / 3, abs=1.5e-3) and S[:3, 1, 0] == pytest.approx(2 / 3, abs=2e-3)
    S = solve(True)
    Z = 50 * np.array([(np.eye(2) + x) @ np.linalg.inv(np.eye(2) - x) for x in S])
    L = Z.imag / (2 * np.pi * f[:, None, None]) * 1e9  # nH
    assert L[:3, 1, 0] == pytest.approx(L[3, 1, 0], rel=0.05) and L[1:3, 0, 0] == pytest.approx(L[3, 0, 0], rel=0.03)


def test_low_frequency_against_an_internal_port():
    """A lossy line with a port in a via: S between the feeds and the via port is reciprocal and passive down to 50 MHz (before: 0.007 off,
    S33 0.39 instead of 1/3). The feeds' waves are fitted, the via port's are not, so this checks Z0 of the feeds with its phase."""
    import numpy as np

    st = Stackup([Dielectric(0.3 * mm, 3.74, 0.004)], {"top": 1}, sigma=5.8e7)
    lay, w = Layout(), 0.37
    lay.add_rect(-1.8 * mm, -w / 2 * mm, 1.8 * mm, w / 2 * mm)
    lay.add_port("1", (-1.8 * mm, 0), "-x", w * mm, 5 * mm)
    lay.add_port("2", (1.8 * mm, 0), "+x", w * mm, 5 * mm)
    lay.add_via_port("V", lay.add_via(0, 0, 0.2 * mm, 0.3 * mm))
    S = Solver(lay.mesh(0.25 * mm, 0.08 * mm, kind="tri"), st, verbose=False).sweep([0.05e9, 0.2e9], interp=None).renormalize(50)
    assert np.abs(S - S.swapaxes(1, 2)).max() < 5e-4 and np.linalg.norm(S, 2, (1, 2)).max() < 1.0005
    assert np.abs(S[:, 2, 2]) == pytest.approx(1 / 3, abs=2e-3)


def test_interpolated_sweep_from_low_frequency():
    """Interpolated matrix (FreqInterp) at the low end of a sweep: was off by |dS| 1e-3 between the first two anchors."""
    import numpy as np

    st = Stackup([Dielectric(0.254 * mm, 3.66, 0.004)], {"top": 1}, sigma=5.8e7)
    lay = Layout()
    lay.add_rect(-3 * mm, -0.25 * mm, -0.15 * mm, 0.25 * mm)
    lay.add_rect(0.15 * mm, -0.25 * mm, 3 * mm, 0.25 * mm)
    lay.add_lumped("R", (-0.15 * mm, 0), (0.15 * mm, 0), 0.5 * mm, 100.0)
    lay.add_port("a", (-3 * mm, 0), "-x", 0.5 * mm, 5 * mm)
    lay.add_port("b", (3 * mm, 0), "+x", 0.5 * mm, 5 * mm)
    s = Solver(lay.mesh(0.4 * mm, 0.12 * mm), st, verbose=False, method="dense")
    f = np.r_[0.05, 0.1, 0.2, 0.5, np.linspace(1, 20, 39)] * 1e9
    got = s.sweep(f).renormalize(50)[:8]
    assert np.abs(got - s.sweep(f[:8], interp=None).renormalize(50)).max() < 1.5e-4


def test_amplifier_between_feeds_gives_no_feed_warning(tmp_path):
    """|Sij - Sji| warns only without S-parameter blocks: an amplifier is not reciprocal."""
    import numpy as np

    from mom25d.lumped import Touchstone

    p = tmp_path / "amp.s2p"
    p.write_text("# GHz S RI R 50\n1 0 0 3 0 0.01 0 0 0\n10 0 0 3 0 0.01 0 0 0\n")
    st, lay = Stackup([Dielectric(0.254 * mm, 3.66, 0.004)], {"top": 1}, sigma=5.8e7), Layout()
    lay.add_rect(-3 * mm, -0.25 * mm, -0.7 * mm, 0.25 * mm)
    lay.add_rect(0.7 * mm, -0.25 * mm, 3 * mm, 0.25 * mm)
    lay.add_port("a", (-3 * mm, 0), "-x", 0.5 * mm, 6 * mm)
    lay.add_port("b", (3 * mm, 0), "+x", 0.5 * mm, 6 * mm)
    lay.add_sparams("U", Touchstone(str(p)), [((-0.7 * mm, 0), (-0.25 * mm, 0)), ((0.7 * mm, 0), (0.25 * mm, 0))], 0.3 * mm, ground_pad=0.3 * mm)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="feed not described")
        S = Solver(lay.mesh(0.4 * mm, 0.12 * mm, kind="tri"), st, verbose=False).sweep([5e9], interp=None).renormalize(50)[0]
    assert abs(S[1, 0]) > 1.5 and abs(S[0, 1]) < 0.1
