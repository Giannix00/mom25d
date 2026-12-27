"""Bessel functions J_n of integer order for large arrays, compiled and on several threads (decision 72).

scipy's jv takes 20 ns per value for real and 150-300 ns for complex arguments, on one thread; in models with several layers or
with vias through antipads that was half of the time per frequency. Same values to about 1e-15 (absolute, times cosh(Im x)):

- |x| < 8: Chebyshev series of J_0 and J_1 / x in (x / 8)^2;
- |x| >= 8: J_n = sqrt(2 / pi x) (P cos(chi) - Q sin(chi)), chi = x - (2 n + 1) pi / 4, Chebyshev series of P and x Q in (8 / x)^2;
- higher orders: recurrence upwards for |x| > 2 n, downwards (Miller) below.

scipy does small arrays, J_0 and J_1 of real arrays below PARALLEL values, arguments with Re x < 0 or |Im x| > 1.5, and everything when numba is missing. The coefficients come from
40-digit arithmetic."""

import numpy as np
from scipy import special

from ._fast import ENABLED

SMALL = 200  # values; smaller arrays are left to scipy
PARALLEL = 60000  # values; below, waking the threads costs more than they save
NMAX = 12  # orders above go to scipy

_P0 = np.array([
    0.999460349347518665, -0.000536522046813211742, 3.07518478751947462e-6, -5.1705945376060977e-8, 1.63064646351513831e-9,
    -7.86409137723707e-11, 5.16826238734919246e-12, -4.30457886992539122e-13, 4.32659574315494056e-14, -5.06903409593523608e-15,
    6.7480722157338737e-16, -1.00115137234677858e-16, 1.63059192337441847e-17, -2.8808661694828712e-18, 5.46808278325903837e-19])
_Q0 = np.array([
    -0.124446836842696073, 0.000547081595408931968, -5.93159872884851781e-6, 1.43779657983751934e-7, -5.81753274949305598e-9,
    3.37609752373499076e-10, -2.5653979367973078e-11, 2.40491610028136505e-12, -2.6690625482579416e-13, 3.4041800321963689e-14,
    -4.87994410531204001e-15, 7.72970317624260539e-16, -1.3348852171502517e-16, 2.48659523893905155e-17, -4.95289262988651594e-18,
    1.04731589737760972e-18])
_P1 = np.array([
    1.0009030408600137, 0.000898989833085940856, -3.98728430048890852e-6, 6.17763396064429853e-8, -1.87189074910630661e-9,
    8.8168986595823389e-11, -5.7048636403956447e-12, 4.69919551523054238e-13, -4.68422378399048922e-14, 5.45267489604471717e-15,
    -7.22118084227401792e-16, 1.06676891143354125e-16, -1.7312313216116335e-17, 3.04929911976658723e-18, -5.77242165498745366e-19])
_Q1 = np.array([
    0.374222296556282602, -0.000770217883932566346, 7.3108922063643633e-6, -1.6767825107266738e-7, 6.5833546621204433e-9,
    -3.74909095054155618e-10, 2.81217503597488647e-11, -2.61145253946231994e-12, 2.87742126633322335e-13, -3.64900191606183776e-14,
    5.20662636622670716e-15, -8.21531802545859429e-16, 1.41410843902118333e-16, -2.62676158983852917e-17, 5.21926491967140824e-18,
    -1.10126171878795904e-18])
_S0 = np.array([
    0.15772797147489012, -0.00872344235285222129, 0.26517861320333681, -0.370094993872649779, 0.158067102332097261,
    -0.0348937694114088852, 0.0048191800694676045, -0.000460626166206275048, 0.0000324603288210050808, -1.76194690776215075e-6,
    7.60816359241878187e-8, -2.6792535305576729e-9, 7.84869631447946442e-11, -1.94383468673701657e-12, 4.12532059563437393e-14,
    -7.58850812544754634e-16, 1.2218515873961411e-17, -1.73678960770023677e-19, 2.19579320331956035e-21])
_S1 = np.array([
    0.0810448463256581151, -0.148975145067652109, 0.160999262357209703, -0.0826804917668179066, 0.0222136396549660354,
    -0.00364694060076927596, 0.000405033772835482183, -0.0000325555486685725852, 1.98587740499151674e-6, -9.52198475675043618e-8,
    3.68713375909714824e-9, -1.17802662269588484e-10, 3.16015458034800332e-12, -7.22175523965177343e-14, 1.42321440035139423e-15,
    -2.44419729161904639e-17, 3.69126829979293326e-19, -4.94116826764182438e-21])

_SI = np.array([
    0.321739004994398857, -0.319298624686165255, 0.227997939500768911, -0.100943218085571593, 0.0254914900563220159,
    -0.00405139319593244404, 0.000441125061307308614, -0.0000349861201016255724, 2.11368709980689713e-6, -1.00612056938236454e-7,
    3.87371253369231879e-9, -1.23193988228247762e-10, 3.29222763248830327e-12, -7.4995719227036842e-14, 1.47394542357905279e-15,
    -2.52538108587598941e-17, 3.80606716220666887e-19])
_PI = np.array([
    0.992789900075415379, -0.0070122008332672949, 0.000185893925748354783, -0.0000108564668079669731, 1.00048457094093207e-6,
    -1.24556329065733266e-7, 1.92255087846111967e-8, -3.4907045059461259e-9, 7.20159069156376911e-10, -1.64799219890026678e-10,
    4.11045893797063034e-11, -1.10286125756803957e-11, 3.15088831736561277e-12, -9.50905107890697866e-13, 3.01176215447585405e-13,
    -9.95814818173658967e-14, 3.4221191448148441e-14, -1.21774995782704123e-14, 4.47297139046743039e-15, -1.691341112460241e-15,
    6.56814959476813207e-16, -2.61421308621094251e-16, 1.06449172550125494e-16, -4.42746053334193058e-17, 1.87828948371953215e-17,
    -8.11737030491218788e-18, 3.56959372270560547e-18, -1.59561014103759641e-18])
_QI = np.array([
    -0.607502771458295089, 0.0167068111897253349, -0.000726075347461441085, 0.0000568121293491693554, -6.4008678112922243e-6,
    9.26121058083098816e-7, -1.60990309815813191e-7, 3.2232098057022322e-8, -7.2233235296277686e-9, 1.77561571143213133e-9,
    -4.71669285373516569e-10, 1.33865279447757079e-10, -4.02335345057992624e-11, 1.27153073729195571e-11, -4.2013618802203534e-12,
    1.44451254663205794e-12, -5.14756399189830547e-13, 1.89486375441754434e-13, -7.18469437989201659e-14, 2.79912370608076018e-14,
    -1.118120919333537e-14, 4.57081351054645492e-15, -1.90905341780068441e-15, 8.13440308187009967e-16, -3.53141360896970003e-16,
    1.56019215362199735e-16, -7.00739085829454938e-17, 3.19646162018378585e-17, -1.47959207288679708e-17, 6.94435246405226804e-18,
    -3.30237101368329801e-18, 1.59014342607643573e-18])


if ENABLED:
    import numba as nb

    @nb.njit(cache=True, inline="always")
    def _cheb(c, t):
        b0 = b1 = 0.0 * t
        for k in range(c.size - 1, 0, -1):
            b0, b1 = 2 * t * b0 - b1 + c[k], b0
        return t * b0 - b1 + c[0]

    def _cos_sin(x):  # replaced below, by type
        raise NotImplementedError

    @nb.extending.overload(_cos_sin, inline="always")
    def _cos_sin_impl(x):
        if isinstance(x, nb.types.Complex):
            def impl(x):
                c, s, ch, sh = np.cos(x.real), np.sin(x.real), np.cosh(x.imag), np.sinh(x.imag)
                return complex(c * ch, -s * sh), complex(s * ch, c * sh)
        else:
            def impl(x):
                return np.cos(x), np.sin(x)
        return impl

    @nb.njit(cache=True)
    def _j01(n, x):
        """J_0 or J_1."""
        if abs(x) < 8.0:
            t = x * x / 32 - 1
            return _cheb(_S0, t) if n == 0 else x * _cheb(_S1, t)
        q = 1 / x
        t = 128 * q * q - 1
        c, s = _cos_sin(x)
        a = np.sqrt(q / np.pi)
        if n == 0:  # cos(x - pi/4) = (c + s) / sqrt 2, sin(x - pi/4) = (s - c) / sqrt 2
            return a * (_cheb(_P0, t) * (c + s) - q * _cheb(_Q0, t) * (s - c))
        return a * (_cheb(_P1, t) * (s - c) + q * _cheb(_Q1, t) * (s + c))

    @nb.njit(cache=True)
    def _jn(n, x):
        a = abs(x)
        if a > 2 * n:
            p, q = _j01(0, x), _j01(1, x)
            for i in range(1, n):
                p, q = q, 2 * i / x * q - p
            return q
        if a < 1e-3:  # two terms of the power series
            f = 1.0 + 0 * x
            for i in range(1, n + 1):
                f = f * x / (2 * i)
            return f * (1 - x * x / (4 * (n + 1)))
        m = 2 * ((max(n, int(a)) + int(0.5 * a) + 22) // 2)
        p, q, out, norm, r = 0 * x, 1e-280 + 0 * x, 0 * x, 0 * x, 1 / x
        for i in range(m, 0, -1):  # q = J_i, p = J_(i+1)
            if i == n:
                out = q
            if i % 2 == 0:
                norm = norm + 2 * q
            p, q = q, 2 * i * r * q - p
            if abs(q) > 1e200:
                p, q, out, norm = p * 1e-200, q * 1e-200, out * 1e-200, norm * 1e-200
        return out / (norm + q)

    @nb.njit(cache=True)
    def _ij0(x):
        """Integral of J_0 from 0 to x."""
        if x < 8.0:
            return x * _cheb(_SI, x * x / 32 - 1)
        q = 1 / x
        t = 128 * q * q - 1
        c, s = np.cos(x), np.sin(x)
        return 1 + np.sqrt(q / np.pi) * (_cheb(_PI, t) * (s - c) + q * _cheb(_QI, t) * (c + s))

    @nb.njit(parallel=True, cache=True)
    def _all_ij0(x, out):
        size = 4096
        for b in nb.prange((x.size + size - 1) // size):
            for i in range(b * size, min((b + 1) * size, x.size)):
                out[i] = _ij0(x[i])

    @nb.njit(cache=True)
    def _some_ij0(x, out):
        for i in range(x.size):
            out[i] = _ij0(x[i])

    @nb.njit(cache=True)
    def _some(n, x, out):
        """J_n of the flat array x; NaN where the argument is out of range. Number of those."""
        bad = 0
        for i in range(x.size):
            z = x[i]
            if not (z.real >= 0 and abs(z.imag) <= 1.5):
                out[i] = np.nan
                bad += 1
            else:
                out[i] = _j01(n, z) if n < 2 else _jn(n, z)
        return bad

    @nb.njit(parallel=True, cache=True)
    def _all(n, x, out):
        size, bad = 4096, 0
        for b in nb.prange((x.size + size - 1) // size):
            bad += _some(n, x[b * size:(b + 1) * size], out[b * size:(b + 1) * size])
        return bad


def jv(n, x):
    """J_n(x), n an integer, x a real or complex array."""
    x = np.asarray(x)
    fast = x.dtype.kind != "c" and n in (0, 1)  # scipy's j0, j1: as fast as one thread here
    if not ENABLED or x.size < (PARALLEL if fast else SMALL) or abs(n) > NMAX or int(n) != n:
        return (special.j1 if n else special.j0)(x) if fast else special.jv(n, x)
    x = np.ascontiguousarray(x, complex if x.dtype.kind == "c" else float)
    out = np.empty_like(x)
    if (_some if x.size < PARALLEL else _all)(abs(int(n)), x.reshape(-1), out.reshape(-1)):
        bad = np.isnan(out)
        out[bad] = special.jv(abs(n), x[bad])
    return -out if n < 0 and n % 2 else out


def j0(x):
    return jv(0, x)


def j1(x):
    return jv(1, x)


def int_j0(x):
    """Integral of J_0 from 0 to x, for an array of real x >= 0; None without numba (the caller then uses Struve functions)."""
    if not ENABLED:
        return None
    x = np.ascontiguousarray(x, float)
    out = np.empty_like(x)
    (_some_ij0 if x.size < PARALLEL else _all_ij0)(x.reshape(-1), out.reshape(-1))
    return out
