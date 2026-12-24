"""Line data of the ports as smooth functions of frequency (sweep(smooth_ports=True), adaptive sweeps).

`fit_waves` finds gamma and Z0 of a feed line at each frequency on its own. Where the standing waves of all excitations look
alike (nearly total reflection behind the port) the fit is badly conditioned: a weakly coupled resonator gave eps_eff 3.16
instead of 2.90 and |S11| = 1.02 at one frequency, and the voltage's small systematic errors put ripple on Z0 everywhere. A
line's gamma / k0 and Z0 vary slowly, so here they are fitted over all frequencies together, each frequency weighted by how
sharply its own samples determine them (the Hessian of its residual). S then follows from the currents with these lines.
"""

import numpy as np

from .constants import C0

FLOOR = 1e-3  # of gamma / k0 and ln Z0


def _basis(f, lo, hi, n):
    x = f / hi
    t = (2 * f - hi - lo) / max(hi - lo, 1e-9 * hi)
    cols = [np.ones_like(t), t, x**-0.5, t**2, t**3, t**4]  # x^-1/2: skin effect
    return np.stack(cols[:n], 1)


def _hessian(fun, h=1e-3):
    """Second derivatives at 0 of fun(p), p in R^4."""
    e = h * np.eye(4)
    H = np.empty((4, 4))
    f0 = fun(np.zeros(4))
    d = [(fun(e[i]), fun(-e[i])) for i in range(4)]
    for i in range(4):
        H[i, i] = (d[i][0] + d[i][1] - 2 * f0) / h**2
        for j in range(i):
            H[i, j] = H[j, i] = (fun(e[i] + e[j]) - fun(e[i] - e[j]) - fun(e[j] - e[i]) + fun(-e[i] - e[j])) / (4 * h * h)
    return H, f0


def _residual(s_list, I_list, V_list, v_weight, g, z0):
    """Squared relative residual of one line's samples: s_list per port, I and V per port (Ns, Nexc)."""
    ri = rv = ni = nv = 0.0
    for s, I, V in zip(s_list, I_list, V_list):
        M = np.stack([np.exp(g * s), np.exp(-g * s)], 1)
        c = np.linalg.lstsq(M, I, rcond=None)[0]
        ri += np.sum(np.abs(M @ c - I) ** 2)
        rv += np.sum(np.abs(V - z0 * (M * [1, -1]) @ c) ** 2)
        ni += np.sum(np.abs(I) ** 2)
        nv += np.sum(np.abs(V) ** 2)
    return ri / ni + v_weight * rv / nv


def line_point(f, gamma, z0, s_list, I_list, V_list, v_weight=1.0):
    """One frequency's line data as a point p = (alpha / k0, beta / k0, ln |Z0|, arg Z0) and its weight matrix."""
    k0 = 2 * np.pi * f / C0

    def fun(p):
        return _residual(s_list, I_list, V_list, v_weight or 1e-3, gamma + k0 * (p[0] + 1j * p[1]),
                         z0 * np.exp(p[2] + 1j * p[3]))
    H, r0 = _hessian(fun)
    w, U = np.linalg.eigh(H)
    # covariance of the point: r0 H^-1, and FLOOR for what varies smoothly anyway (keeps sharply determined points equal)
    W = np.linalg.inv((U / np.maximum(w, 1e-9 * w.max())) @ U.T * max(r0, 1e-12) + FLOOR**2 * np.eye(4))
    return np.array([gamma.real / k0, gamma.imag / k0, np.log(abs(z0)), np.angle(z0)]), W


def smooth_lines(freqs, points, lossless=False, terms=6, at=None):
    """gamma, Z0 at the frequencies `at` (default freqs) from the points of line_point, one per frequency of freqs."""
    f = np.asarray(freqs, float)
    at = f if at is None else np.asarray(at, float)
    n = min(terms, max(1, len(f) // 3 + 1))
    B = _basis(f, f.min(), f.max(), n)
    P, W = (np.array(v) for v in zip(*points))
    free = [1, 2, 3] if lossless else [0, 1, 2, 3]
    m = len(free)
    huber = np.ones(len(f))
    for _ in range(30):
        N, b = np.zeros((m * n, m * n)), np.zeros(m * n)
        for i in range(len(f)):
            w = huber[i] * W[i][np.ix_(free, free)]
            N += np.kron(w, np.outer(B[i], B[i]))
            b += np.kron(w @ P[i, free], B[i])
        s = 1 / np.sqrt(np.diag(N))
        c = s * np.linalg.lstsq(N * s[:, None] * s, s * b, rcond=1e-12)[0]
        Q = P.copy()
        Q[:, free] = (c.reshape(m, n) @ B.T).T
        d = np.sqrt(np.maximum(np.einsum("ia,iab,ib->i", Q - P, W, Q - P), 0))
        new = np.minimum(1, 1.5 * np.median(d) / np.maximum(d, 1e-30)) if len(f) > n + 1 else huber
        if np.abs(new - huber).max() < 1e-3:
            break
        huber = new
    Q = np.tile(np.average(P, axis=0, weights=huber), (len(at), 1))
    Q[:, free] = (c.reshape(m, n) @ _basis(at, f.min(), f.max(), n).T).T
    if lossless:
        Q[:, 0] = 0
    return 2 * np.pi * at / C0 * (Q[:, 0] + 1j * Q[:, 1]), np.exp(Q[:, 2] + 1j * Q[:, 3])
