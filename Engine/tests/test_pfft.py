"""Pre-corrected FFT operator (pfft.py) and the charge-consistent preconditioner (hmatrix.py), decision 43."""

import numpy as np
import pytest
from test_fast import W, transition
from test_hmatrix import gcpw

from mom25d import Dielectric, Layout, Solver, Stackup, Substrate, _fast, mm
from mom25d.hmatrix import HOperator

pytestmark = pytest.mark.skipif(not _fast.ENABLED, reason="the FFT operator needs numba")
SUB = Substrate(3.66, 0.254 * mm, 0.0037, 5.8e7)


def test_loop_currents_carry_no_charge():
    """Z x of a loop current (no charge on any triangle) must scale with frequency, not blow up as 1 / f."""
    from scipy.linalg import null_space

    m = gcpw(2 * mm)
    s = Solver(m, SUB, verbose=False, method="pfft")
    s.solve_currents(1e9)
    op = s._hop
    N = null_space(op.div[:, :400].toarray())[:, 0]  # RWG only
    x = np.r_[N, np.zeros(op.N - 400)].astype(complex)
    assert np.abs(op.div @ x[:op.div.shape[1]]).max() < 1e-9 * np.abs(op.div).max()
    y = []
    for f in (1e8, 1e9):
        op.assemble(s.greens(f), 0.0)
        y.append(np.linalg.norm(op.matvec(x)))
    assert y[1] / y[0] == pytest.approx(10, rel=0.02)


@pytest.mark.parametrize("case", ["gcpw", "two levels"])
def test_s_matches_dense(case):
    m, st = (gcpw(), SUB) if case == "gcpw" else transition()
    f = np.array([1e9, 9e9, 30e9])
    a = Solver(m, st, verbose=False, method="dense").sweep(f, interp=None).S
    b = Solver(m, st, verbose=False, method="pfft").sweep(f).S
    assert np.abs(a - b).max() < 3e-4


def test_without_vias():
    """No via unknowns: a plain line, S of the H-matrix and FFT solvers against dense."""
    lay = Layout()
    lay.add_rect(-3 * mm, -W / 2, 3 * mm, W / 2)
    lay.add_port("1", (-3 * mm, 0), "-x", W, 6 * mm)
    lay.add_port("2", (3 * mm, 0), "+x", W, 6 * mm)
    m = lay.mesh(0.4 * mm, 0.08 * mm, kind="tri")
    a, b, c = (Solver(m, SUB, verbose=False, method=k).sweep([5e9], interp=None).S for k in ("dense", "hmatrix", "pfft"))
    assert np.abs(a - b).max() < 1e-4 and np.abs(a - c).max() < 1e-4


def test_antipad_and_planes():
    """Via through an antipad between two sections: frill rows and zero kernels between sections."""
    st = Stackup([Dielectric(0.254 * mm, 3.66, 0.004)] * 2, {"top": 2}, planes={"P": 1})
    lay = Layout()
    lay.add_plane("P")
    lay.add_rect(-3 * mm, -W / 2, 3 * mm, W / 2, layer="top")
    lay.add_via(0, 0, drill=0.3 * mm, pad=0.5 * mm, top="top", bottom="gnd", antipad=0.9 * mm)
    for n, x, d in (("1", -3 * mm, "-x"), ("2", 3 * mm, "+x")):
        lay.add_port(n, (x, 0), d, W, 5 * mm, layer="top")
    m = lay.mesh(0.4 * mm, 0.08 * mm, kind="tri")
    f = [10e9]
    a = Solver(m, st, verbose=False, method="dense").sweep(f, interp=None).S
    b = Solver(m, st, verbose=False, method="pfft").sweep(f).S
    assert np.abs(a - b).max() < 1e-3


def test_preconditioner_iterations_at_low_frequency():
    m = gcpw()
    s = Solver(m, SUB, verbose=False, method="hmatrix")
    s.solve_currents(0.5e9)
    assert HOperator.PREC_CHARGE and max(s._hop.stats["gmres_iterations"]) < 25
