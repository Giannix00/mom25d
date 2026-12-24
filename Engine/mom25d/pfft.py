"""Pre-corrected FFT operator: far couplings on a regular grid, for large sparse layouts (prototype, decision 43).

In the plane of the board every layered kernel depends on the distance only, so between two metal levels the couplings of
sources on a regular grid are a convolution, done by FFT. Sources are put on ORDER x ORDER grid nodes round their centre by
polynomial interpolation of the kernel at their 3-point-rule points; pairs closer than NEAR grid cells hold (exact - grid) in
a sparse matrix.

Currents are projected per RWG basis, charges per TRIANGLE: Z = j omega mu A + div^T K div / (j omega eps0), with K the
triangle-triangle operator (sparse correction + grid) and div the charge of the RWG and via unknowns. A loop current then has
exactly no charge, whatever the error of K. With the charge corrected per RWG pair, errors of K were amplified by 1/omega
(two GCPW lines: |dS| 5e-4 at 3 GHz, 4e-2 at 0.3 GHz and 400+ iterations). Vias need no dense rows: they act through their
pad charges in div. Frills, apertures, preconditioner and GMRES are HOperator's.

Side walls of thick metal (decision 30) have their halves on two levels: each half is a grid source of its own. Their
vertical currents couple through a sparse matrix, added after the grid part is taken out of the near pairs (decision 45).

Not covered: triangles much larger than the grid stencil.
"""

import time

import numpy as np
import scipy.fft as sfft
import scipy.sparse as sp
from scipy.spatial import cKDTree

from . import _fast
from .constants import EPS0, MU0
from .hmatrix import HOperator, _dist

if _fast.ENABLED:
    import numba as nb

    @nb.njit(parallel=True, cache=True)
    def _subtract(indptr, indices, data, org, lev, W, T, scale):
        """data -= scale * grid value of every stored pair. W (n, C, S, S): node weights per component; T (nl, nl, nx, ny):
        kernel by absolute node offset."""
        C, S = W.shape[1], W.shape[2]
        for i in nb.prange(indptr.size - 1):
            p0, p1 = indptr[i], indptr[i + 1]
            li = lev[i]
            for lj in range(T.shape[0]):
                x0 = y0 = 1 << 30
                x1 = y1 = -(1 << 30)
                for p in range(p0, p1):
                    j = indices[p]
                    if lev[j] == lj:
                        x0, x1 = min(x0, org[j, 0]), max(x1, org[j, 0])
                        y0, y1 = min(y0, org[j, 1]), max(y1, org[j, 1])
                if x1 < x0:
                    continue
                nx, ny = x1 - x0 + S, y1 - y0 + S
                F = np.zeros((C, nx, ny), np.complex128)  # potential of source i on the window of its neighbours
                for c in range(C):
                    for u in range(nx):
                        for v in range(ny):
                            f = 0j
                            for a in range(S):
                                dx = abs(x0 + u - org[i, 0] - a)
                                for b in range(S):
                                    f += W[i, c, a, b] * T[li, lj, dx, abs(y0 + v - org[i, 1] - b)]
                            F[c, u, v] = scale * f
                for p in range(p0, p1):
                    j = indices[p]
                    if lev[j] != lj:
                        continue
                    ox, oy = org[j, 0] - x0, org[j, 1] - y0
                    z = 0j
                    for c in range(C):
                        for a in range(S):
                            for b in range(S):
                                z += W[j, c, a, b] * F[c, ox + a, oy + b]
                    data[p] -= z


def _lagrange(t, S):
    """Lagrange weights (..., S) at t for nodes 0 .. S-1."""
    out = np.ones(t.shape + (S,))
    for a in range(S):
        for b in range(S):
            if a != b:
                out[..., a] *= (t - b) / (a - b)
    return out


def _pitch(mesh):
    d = mesh.verts - np.roll(mesh.verts, 1, axis=1)
    return PFFTOperator.PITCH * float(np.sqrt((d**2).sum(-1)).max())


def near_share(mesh):
    """Share of all triangle pairs that PFFTOperator integrates exactly and stores: grows with the longest edge."""
    t = cKDTree(mesh.centroid)
    return t.count_neighbors(t, PFFTOperator.NEAR * _pitch(mesh)) / len(mesh.centroid) ** 2


class PFFTOperator(HOperator):
    """HOperator with the far couplings on a grid of `pitch` (m; default PITCH x the longest triangle edge)."""

    ORDER = 6   # nodes per axis and source (4: |dS| 4e-4 at 1 GHz, 4e-2 at 0.1 GHz; 6: 3e-5, 3e-3: as good as the H-matrix)
    NEAR = 7.0  # pairs closer than this many grid cells are integrated exactly
    PITCH = 0.4
    split_charge = True
    NAME = "FFT"

    def __init__(self, solver, pitch=None, order=None, near=None, leaf=24, workers=8, **kw):
        if not _fast.ENABLED:
            raise NotImplementedError("the pre-corrected FFT operator needs numba")
        if not self.PREC_CHARGE:
            raise ValueError("the pre-corrected FFT operator needs PREC_CHARGE")
        self.S, m = order or self.ORDER, solver.mesh
        self.h, self.workers = float(pitch or _pitch(m)), workers
        self.rnear = (near or self.NEAR) * self.h
        # every triangle pair within rnear must belong to a near leaf pair (which are found by edge midpoints)
        off = max(np.linalg.norm(m.edge_mid - m.centroid[t], axis=1).max() for t in (m.tp, m.tm))
        self.rleaf = self.rnear + 2 * off
        super().__init__(solver, leaf=leaf, **kw)
        # The walls' vertical part reaches farther than the near pairs (WALL_CUTOFF), so it must not enter `near`,
        # whose every entry gets the grid value subtracted.
        self.walls, self.geom.walls = self.geom.walls, None
        self._grid_setup()

    def _split(self, root, eta, far, near):
        """All leaf pairs closer than rleaf are near; nothing goes to low-rank blocks."""
        def walk(a, b):
            if _dist(a, b) > self.rleaf:
                return
            if not a.children and not b.children:
                near.append((a, b))
            elif a.children and (not b.children or (a.diam, a.id) > (b.diam, b.id)):
                for c in a.children:
                    walk(c, b)
            else:
                for c in b.children:
                    walk(a, c)
        walk(root, root)

    def _pad_setup(self, near_factor, far_factor, block):
        self.pad_chunks = []

    def _charge_setup(self):
        super()._charge_setup()  # pairs the preconditioner keeps
        ptr, ind = self._K
        nt = self.geom.nt
        keep = sp.csr_matrix((np.ones(ind.size), ind, ptr), shape=(nt, nt))
        m = self.solver.mesh
        t = cKDTree(np.c_[m.centroid, self.solver.zl[m.tri_layer]])  # with height, as the leaf pairs: levels far apart are not near
        ij = t.query_pairs(self.rnear, output_type="ndarray")
        i, j = np.r_[ij[:, 0], ij[:, 1], np.arange(nt)], np.r_[ij[:, 1], ij[:, 0], np.arange(nt)]
        K = (sp.csr_matrix((np.ones(i.size), (i, j)), shape=(nt, nt)) + keep).tocsr()
        K.sort_indices()
        self._set_pattern(K)
        idx = sp.csr_matrix((np.arange(1.0, K.nnz + 1), K.indices, K.indptr), shape=(nt, nt))
        sub = idx.multiply(keep > 0).tocsr()
        self._keep = np.zeros(K.nnz, bool)
        self._keep[sub.data.astype(np.int64) - 1] = True

    # ---------------------------------------------------------------- grid
    def _project(self, c, pts, w, lev):
        """Weights (n, C, S, S), first nodes (n, 2) and sparse projector of sources with centres c, points pts (n, P, 2)
        and point weights w (n, C, P)."""
        S, n, (nx, ny), nl = self.S, len(c), self.shape, self.nl
        t = (c - self.o) / self.h
        org = (np.floor(t) - (S // 2 - 1) if S % 2 == 0 else np.rint(t) - S // 2).astype(np.int64)
        p = (pts - self.o) / self.h - org[:, None, :]
        W = np.einsum("bck,bkx,bky->bcxy", w, _lagrange(p[..., 0], S), _lagrange(p[..., 1], S), optimize=True)
        a, b = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
        node = ((org[:, 0, None, None] + a) * ny + org[:, 1, None, None] + b + lev[:, None, None] * nx * ny).ravel()
        ind = np.repeat(np.arange(n), S * S)
        P = sp.vstack([sp.csr_matrix((W[:, k].ravel(), (node, ind)), shape=(nl * nx * ny, n)) for k in range(W.shape[1])])
        return W, org, P.tocsr()

    def _grid_setup(self):
        m, g, S = self.solver.mesh, self.geom, self.S
        self.nl = len(m.layer_names)
        c = np.r_[self.bpos[:, :2], m.centroid]
        self.o = c.min(0) - S * self.h
        self.shape = tuple(int(k) for k in np.floor((c.max(0) - self.o) / self.h) + S + 1)
        self.tlev = np.asarray(m.tri_layer, np.int64)
        # current sources: every basis; of a side wall the half on its first level, the other halves follow as extras
        w = np.nonzero(self.wall)[0]
        u, nb = self.u6.transpose(0, 2, 1).copy(), self.nb
        u2 = u[w]
        u[w, :, 3:], u2[:, :, :3] = 0, 0
        self.blev = np.r_[self.hlayer[:, 0], self.hlayer[w, 1]].astype(np.int64)
        self.WA, self.oA, self.PA = self._project(np.r_[self.bpos[:, :2], self.bpos[w, :2]], np.r_[self.pts, self.pts[w]],
                                                  np.r_[u, u2], self.blev)
        self.Rw = None
        if w.size:
            self.Rw = sp.csr_matrix((np.ones(nb + w.size), (np.arange(nb + w.size), np.r_[np.arange(nb), w])))
            self.PA = (self.PA @ self.Rw).tocsr()
        self.WV, self.oV, self.PV = self._project(m.centroid, g.mpts, g.mw[:, None, :], self.tlev)
        self.PAT, self.PVT, self.divT = self.PA.T.tocsr(), self.PV.T.tocsr(), self.div.T.tocsr()
        self.fshape = tuple(sfft.next_fast_len(2 * k - 1) for k in self.shape)

    def _charge_done(self, K, inv_jwe):
        self.Kc = K.tocsr()
        ptr, ind = self._K
        assert self.Kc.nnz == ind.size
        self.Kc.sort_indices()
        super()._charge_done(sp.csr_matrix((np.where(self._keep, self.Kc.data, 0), ind, ptr), shape=K.shape), inv_jwe)

    def _wall_matrix(self, omega, zs):
        """Vertical-current part of the side walls, as in HOperator.assemble."""
        W, n = self.walls, self.nb
        M = sp.csr_matrix((1j * omega * W["L"], (W["rows"], W["cols"])), shape=(n, n))
        if np.any(zs):
            z = (zs[W["idx"]] if np.ndim(zs) else zs) * W["hl"]
            M = M + sp.csr_matrix((z, (W["idx"], W["idx"])), shape=(n, n))
        return (0.5 * (M + M.T)).tocsr()

    def _wall_pairs(self, near):
        """Near pairs with an extra wall half on either side, as a zero matrix over the grid sources."""
        R, nb = self.Rw, self.nb
        P = sp.csr_matrix((np.ones(near.nnz, np.float32), near.indices, near.indptr), shape=near.shape)
        top = P @ R[nb:].T  # basis x extra half
        low = R[nb:] @ P
        E = sp.bmat([[None, top], [low, low @ R[nb:].T]], format="csr").astype(complex)
        E.data[:] = 0
        E.sort_indices()
        return E

    def assemble(self, greens, zs=0.0, zs_via=None):
        super().assemble(greens, zs, zs_via)  # near: exact magnetic part; Kc: exact charge part
        t0 = time.time()
        omega, (nx, ny), nl = greens.omega, self.shape, self.nl
        jwmu, self.inv_jwe = 1j * omega * MU0, 1 / (1j * omega * EPS0)
        r = self.h * np.hypot(np.arange(nx)[:, None], np.arange(ny)[None, :])
        r[0, 0] = 0.5 * self.h  # any finite value: these pairs are all corrected
        r = np.minimum(r, self.solver.rho_max)
        TA, TV = np.zeros((2, nl, nl, nx, ny), complex)
        for i in range(nl):
            for j in range(nl):
                pr = greens.pair(i, j)
                if not getattr(pr, "zero", False):
                    TA[i, j], TV[i, j] = pr.gA(r), pr.gV(r)
        fx, fy = self.fshape

        def spec(T):
            c = np.zeros((nl, nl, fx, fy), complex)
            ix, iy = np.r_[0:nx, fx - nx + 1:fx], np.r_[0:ny, fy - ny + 1:fy]
            jx, jy = np.r_[0:nx, nx - 1:0:-1], np.r_[0:ny, ny - 1:0:-1]
            c[:, :, ix[:, None], iy[None, :]] = T[:, :, jx[:, None], jy[None, :]]
            return sfft.fft2(c, workers=self.workers)
        self.GA, self.GV = jwmu * spec(TA), spec(TV)
        Zw = None if self.walls is None else self._wall_matrix(omega, zs)
        self.near_full = self.near.copy() if Zw is None else self.near + Zw  # for the preconditioner
        jobs = [(self.near, self.oA, self.blev, self.WA, TA, jwmu), (self.Kc, self.oV, self.tlev, self.WV, TV, 1 + 0j)]
        if Zw is not None:
            E = self._wall_pairs(self.near)
            jobs.append((E, self.oA, self.blev, self.WA, TA, jwmu))
        for M, org, lev, W, T, k in jobs:
            _subtract(M.indptr.astype(np.int64), M.indices.astype(np.int64), M.data, org, lev, W, T, k)
        if Zw is not None:
            self.near = (self.near + self.Rw.T @ E @ self.Rw + Zw).tocsr()
        self.Zxb = sp.csr_matrix(self.Zxb)
        self.stats.update(t_far=time.time() - t0, far_entries=self.GA.size + self.GV.size + self.Kc.nnz)
        return self

    def _preconditioner(self):
        if self._prec is None:
            (near, Zxb), (self.near, self.Zxb) = (self.near, self.Zxb), (self.near_full, self.Zxb.toarray())
            self._Qvv = 0.0
            try:
                super()._preconditioner()
            finally:
                self.near, self.Zxb, self.near_full = near, Zxb, None
        return self._prec

    def _grid(self, P, PT, G, x):
        """PT G P x, x (n,) or (n, k): the grid part of a product."""
        nl, (nx, ny) = self.nl, self.shape
        k = x.shape[1:]
        f = np.ascontiguousarray((P @ x).T).reshape(-1, nl, nx, ny)
        f = sfft.fft2(f, s=self.fshape, workers=self.workers)
        f = f * G[0, 0] if nl == 1 else np.einsum("ijxy,cjxy->cixy", G, f)
        f = sfft.ifft2(f, workers=self.workers, overwrite_x=True)[..., :nx, :ny]
        return PT @ f.reshape(k + (-1,)).T

    def matvec(self, x):
        y = super().matvec(x)  # magnetic correction, vias' own impedance, frills, apertures
        y[:self.nb] += self._grid(self.PA, self.PAT, self.GA, x[:self.nb])
        n = self.div.shape[1]
        q = self.div @ x[:n]
        y[:n] += self.inv_jwe * (self.divT @ (_fast.csr_dot(self.Kc, q) + self._grid(self.PV, self.PVT, self.GV, q)))
        return y
