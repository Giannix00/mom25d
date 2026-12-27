"""Messages about unsuitable feed lines (decision 80)."""
import re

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
