"""Force-conserving flow lines: every line carries the same, fixed force.

Averaged stresses do not conserve force from element to element, so lines traced
through them leak, stop or loop. Here the element stresses are corrected as little
as possible (least squares) so that, for the force component along `direction`,
  * what enters each tetrahedron also leaves it,
  * nothing crosses a free surface,
  * loads, supports and contacts pass exactly their nodal forces.
Tracing that field is exact: a line can only end at a support (or a contact with
no counterpart), and N lines from a load P carry P/N each.
"""
from collections import defaultdict
import warnings
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu, cg
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

FACES = {"CTETRA": [(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)],
         "CPENTA": [(0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)],
         "CHEXA": [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]}
CORNERS = {"CTETRA": 4, "CPENTA": 6, "CHEXA": 8}
MIDS = {("CTETRA", 10): [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)],
        ("CPENTA", 15): [(0, 1), (1, 2), (2, 0), (0, 3), (1, 4), (2, 5), (3, 4), (4, 5), (5, 3)],
        ("CHEXA", 20): [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 5), (2, 6), (3, 7), (4, 5), (5, 6), (6, 7), (7, 4)]}
FREE, LOAD, SUPPORT, LINK = 0, 1, 2, 3


class FlowField:
    def __init__(self, ff, direction):
        d = np.asarray(direction, float); d = d / np.linalg.norm(d); self.ff, self.d = ff, d
        J = ff.element_vectors(direction)
        ix, X = {}, []
        def pt(n):
            if n not in ix: ix[n] = len(X); X.append(ff.xyz[n])
            return ix[n]
        tets, own, mids = [], [], {}
        for e, (typ, nn, _) in ff.elements.items():               # split into conforming tets
            if typ not in FACES: continue
            c = [pt(n) for n in nn[:CORNERS[typ]]]
            for (a, b), n in zip(MIDS.get((typ, len(nn)), []), nn[CORNERS[typ]:]):
                mids[n] = (min(c[a], c[b]), max(c[a], c[b]))
            if typ == "CTETRA": tets.append(c); own.append(e); continue
            X.append(np.mean([X[i] for i in c], axis=0)); m = len(X) - 1
            for f in FACES[typ]:
                f = [c[i] for i in f]
                if len(f) == 4:
                    k = f.index(min(f)); f = f[k:] + f[:k]; tri = [f[:3], [f[0], f[2], f[3]]]
                else: tri = [f]
                for t in tri: tets.append([*t, m]); own.append(e)
        self.X = X = np.array(X); T = np.array(tets); self.own = np.array(own); nt = len(T)
        vol6 = np.einsum("ij,ij->i", np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]), X[T[:, 3]] - X[T[:, 0]])
        flip = vol6 < 0; T[flip] = T[flip][:, [1, 0, 2, 3]]; self.T, self.V = T, np.abs(vol6) / 6
        # faces: face k of a tet lies opposite its vertex k
        opp = np.array(FACES["CTETRA"]); F = T[:, opp].reshape(-1, 3); S = np.sort(F, axis=1)
        order = np.lexsort(S.T[::-1]); s = S[order]; same = (s[1:] == s[:-1]).all(1)
        self.nbr = np.full(4 * nt, -1); i = np.flatnonzero(same)
        self.nbr[order[i]] = order[i + 1]; self.nbr[order[i + 1]] = order[i]
        P = X[F]; self.An = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) / 2
        area = np.linalg.norm(self.An, axis=1); cen = X[T].mean(1); self.fc = P.mean(1); self.F = F
        Je = np.array([J.get(e, np.zeros(3)) for e in own])
        evol = {}
        for e, v in zip(own, self.V): evol[e] = evol.get(e, 0.) + v
        Je /= np.array([evol[e] for e in own])[:, None]
        # boundary flow from nodal forces, spread over the best-matching outer faces
        q = np.zeros(4 * nt); outer = np.flatnonzero(self.nbr < 0); self.kind = np.zeros(4 * nt, int)
        self.group = np.full(4 * nt, -1); names = []
        at, onface = defaultdict(list), {}
        edge = defaultdict(list)
        for n, k in mids.items(): edge[k].append(n)
        inv = {v: k for k, v in ix.items()}
        for f in outer:
            a, b, c = F[f]; nodes = [inv.get(a), inv.get(b), inv.get(c)]
            for k in ((a, b), (b, c), (c, a)): nodes += edge.get((min(k), max(k)), [])
            onface[f] = nodes
            for n in nodes: at[n].append(f)
        lost = 0.
        def spread(forces, kind, g=-1):
            nonlocal lost
            act = {n for n, f in forces.items() if np.linalg.norm(f) > 0}
            hits = {}
            for n in act:
                for f in at.get(n, []): hits[f] = hits.get(f, 0) + 1
            for n in act:
                fs = at.get(n, []); v = forces[n] @ d
                if not fs: lost += abs(v); continue
                h = np.array([hits[f] / len(onface[f]) for f in fs]); w = np.where(h > h.max() - 1e-9, area[fs], 0)
                for f, a in zip(fs, w / w.sum()):
                    if a: q[f] -= a * v; self.kind[f] = kind; self.group[f] = g
        spread(ff.app, LOAD); spread(ff.spc, SUPPORT)
        by = defaultdict(dict)
        for (g, n), f in ff.link.items(): by[g][n] = f
        for g, fs in by.items(): names.append(g); spread(fs, LINK, len(names) - 1)
        ref = np.abs(q).sum() / 2
        if lost > 1e-6 * ref: warnings.warn(f"{lost:.3g} N acts on nodes inside the mesh (body load or preload plane): "
                                            "it is not in the flow lines")
        # least-squares correction: one unknown per tet
        a = np.flatnonzero((self.nbr >= 0) & (np.arange(4 * nt) < self.nbr)); b = self.nbr[a]; ta, tb = a // 4, b // 4
        q0 = np.einsum("ij,ij->i", (Je[ta] + Je[tb]) / 2, self.An[a])
        w = area[a] / np.maximum(np.linalg.norm(cen[ta] - cen[tb], axis=1), 1e-12)
        q[a], q[b] = q0, -q0; r = -q.reshape(-1, 4).sum(1)
        n_body, self.body = connected_components(sp.csr_matrix((np.ones(len(a)), (ta, tb)), (nt, nt)), False)
        bal = np.bincount(self.body, r); size = np.bincount(self.body); self.body_error = np.abs(bal).max() / max(ref, 1e-300)
        r = r - (bal / size)[self.body]
        L = sp.csr_matrix((np.r_[w, w, -w, -w], (np.r_[ta, tb, ta, tb], np.r_[ta, tb, tb, ta])), (nt, nt))
        _, first = np.unique(self.body, return_index=True)
        L = L + sp.csr_matrix((np.full(n_body, w.mean()), (first, first)), (nt, nt))
        lam = _solve(L, r); dq = w * (lam[ta] - lam[tb]); q[a] += dq; q[b] -= dq
        self.correction = float(np.sqrt((dq ** 2 / w).sum() / (q0 ** 2 / w).sum()))
        self.q = q; self.imbalance = float(np.abs(q.reshape(-1, 4).sum(1)).max() / max(ref, 1e-300))
        self.v = -np.einsum("ij,ijk->ik", q.reshape(-1, 4), X[T]) / (3 * self.V[:, None])
        self._entry()

    def _entry(self):
        self.tree = {}
        for s in (1, -1):
            for g in np.unique(self.group[self.kind == LINK]):
                f = np.flatnonzero((self.kind == LINK) & (self.group == g) & (s * self.q < -1e-12 * np.abs(self.q).max()))
                if len(f): self.tree[s, g] = (f, cKDTree(self.fc[f]))

    # ---------- seeds ----------
    def seeds_load(self, n, rng=0):
        """n points on the loaded surface, one per equal share of the force."""
        f = np.flatnonzero((self.kind == LOAD) & (self.q < 0))
        if not len(f): raise ValueError("No load enters along this direction: seed from elements instead")
        r = np.random.default_rng(rng); f = f[np.lexsort(np.round(self.fc[f], 6).T)]
        c = np.cumsum(-self.q[f]); f = f[np.searchsorted(c, (np.arange(n) + r.random(n)) / n * c[-1]).clip(0, len(f) - 1)]
        b = r.dirichlet(np.ones(3), n); lam = np.zeros((n, 4)); k = f % 4
        opp = np.array(FACES["CTETRA"]); lam[:] = 0; np.put_along_axis(lam, opp[k], b, 1)
        return f // 4, lam, c[-1] / n

    def seeds_support(self, force_per_line, rng=0):
        """Points where a support PULLS force into the model (uplift, local bending)."""
        f = np.flatnonzero((self.kind == SUPPORT) & (self.q < 0)); r = np.random.default_rng(rng)
        c = np.cumsum(-self.q[f]); n = int(round(c[-1] / force_per_line)) if len(f) else 0
        if not n: return np.zeros(0, int), np.zeros((0, 4)), force_per_line
        f = f[np.searchsorted(c, (np.arange(n) + .5) / n * c[-1])]; lam = np.zeros((n, 4))
        np.put_along_axis(lam, np.array(FACES["CTETRA"])[f % 4], r.dirichlet(np.ones(3), n), 1)
        return f // 4, lam, c[-1] / n

    def seeds_section(self, point, normal, elements, n, rng=0):
        """n points on a cut through `elements`, by force passing the cut (e.g. a bolt)."""
        m = np.asarray(normal, float); m = m / np.linalg.norm(m); s = (self.X[self.T] - point) @ m
        t = np.flatnonzero(np.isin(self.own, list(elements)) & (s.min(1) < 0) & (s.max(1) > 0))
        w = np.abs(self.v[t] @ m) * self.V[t] / np.ptp(s[t], axis=1); r = np.random.default_rng(rng); c = np.cumsum(w)
        t = t[np.searchsorted(c, (np.arange(n) + .5) / n * c[-1])]; lam = np.zeros((n, 4))
        for i, k in enumerate(t):
            lo, hi = s[k] < 0, s[k] >= 0; a, b = np.zeros(4), np.zeros(4)
            a[lo] = r.dirichlet(np.ones(lo.sum())); b[hi] = r.dirichlet(np.ones(hi.sum()))
            x, y = a @ s[k], b @ s[k]; lam[i] = (a * y - b * x) / (y - x)
        return t, lam, np.nan

    # ---------- tracing ----------
    def trace(self, tet, lam, sign=1, max_steps=100000, max_length=None):
        """Exact walk from tet to tet. Returns [(points, flux, end kind, last tet, tet of each segment)].
        End kind: LOAD, SUPPORT, LINK (contact without counterpart) or 9 (length limit:
        a loop; by default 15 model diagonals)."""
        max_length = max_length or 15 * np.linalg.norm(np.ptp(self.X, axis=0))
        q = sign * self.q.reshape(-1, 4); V3 = 3 * self.V; tet, lam = tet.copy(), lam.copy(); n = len(tet)
        path = [[l @ self.X[self.T[t]]] for t, l in zip(tet, lam)]; mag = [[np.linalg.norm(self.v[t])] for t in tet]; seen = [[] for _ in tet]
        end = np.full(n, -1); run = np.zeros(n); tiny = 1e-12 * np.abs(q).max()
        for _ in range(max_steps):
            A = np.flatnonzero(end < 0)
            if not len(A): break
            t = tet[A]; Q = q[t]
            with np.errstate(divide="ignore", invalid="ignore"): dt = np.where(Q > tiny, np.maximum(lam[A], 0) * V3[t][:, None] / Q, np.inf)
            k = dt.argmin(1); step = dt[np.arange(len(A)), k]; dead = ~np.isfinite(step); end[A[dead]] = FREE
            A, t, Q, k, step = A[~dead], t[~dead], Q[~dead], k[~dead], step[~dead]
            l = np.maximum(lam[A] - step[:, None] * Q / V3[t][:, None], 0); l[np.arange(len(A)), k] = 0; l /= l.sum(1)[:, None]
            x = np.einsum("ij,ijk->ik", l, self.X[self.T[t]]); f = 4 * t + k; o = self.nbr[f]
            for i, a in enumerate(A):
                run[a] += np.linalg.norm(x[i] - path[a][-1]); path[a].append(x[i]); mag[a].append(np.linalg.norm(self.v[t[i]])); seen[a].append(t[i])
                if o[i] >= 0:
                    tn = o[i] // 4; new = np.zeros(4)
                    for j in range(4):
                        if l[i, j] > 0 or j != k[i]:
                            new[np.flatnonzero(self.T[tn] == self.T[t[i], j])] = l[i, j]
                    tet[a], lam[a] = tn, new
                elif self.kind[f[i]] == LINK:
                    hit = self._cross(f[i], x[i], sign)
                    if hit is None: end[a] = LINK
                    else: tet[a], lam[a] = hit
                else: end[a] = self.kind[f[i]]
                if run[a] > max_length and end[a] < 0: end[a] = 9
        return [(np.array(p), np.array(m), int(e), int(t), np.array(v)) for p, m, e, t, v in zip(path, mag, end, tet, seen)]

    def _cross(self, f, x, sign):
        """Enter the facing part at the closest contact face that takes force in."""
        got = self.tree.get((sign, self.group[f]))
        if got is None: return None
        faces, tree = got; _, j = tree.query(x, k=min(24, len(faces))); n = self.An[f] / np.linalg.norm(self.An[f]); best = None
        for g in faces[np.atleast_1d(j)]:
            if self.An[g] @ n > 0: continue
            P = self.X[self.F[g]]; b = _closest(P, x); r = np.linalg.norm(b @ P - x)
            if best is None or r < best[0]: best = (r, g, b)
        if best is None: return None
        _, g, b = best; lam = np.zeros(4); lam[list(FACES["CTETRA"][g % 4])] = b
        return g // 4, lam

    def section_flow(self, point, normal, elements=None):
        """Force through a flat cut according to this field (to compare with section())."""
        m = np.asarray(normal, float); m = m / np.linalg.norm(m); s = (self.X[self.T] - point) @ m; tot = 0.
        ok = (s.min(1) < 0) & (s.max(1) > 0)
        if elements is not None: ok &= np.isin(self.own, list(elements))
        for k in np.flatnonzero(ok):
            P, S = self.X[self.T[k]], s[k]
            c = np.array([P[i] + S[i] / (S[i] - S[j]) * (P[j] - P[i]) for i in range(4) for j in range(4) if S[i] < 0 <= S[j]])
            if len(c) < 3: continue
            u = np.cross(m, [1, 0, 0]) if abs(m[0]) < .9 else np.cross(m, [0, 1, 0]); u /= np.linalg.norm(u); w = np.cross(m, u)
            z = np.c_[(c - c.mean(0)) @ u, (c - c.mean(0)) @ w]; z = z[np.argsort(np.arctan2(z[:, 1], z[:, 0]))]
            tot += abs(np.sum(z[:, 0] * np.roll(z[:, 1], -1) - z[:, 1] * np.roll(z[:, 0], -1))) / 2 * (self.v[k] @ m)
        return tot


def _solve(L, r):
    if L.shape[0] < 120000: return splu(L.tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True)).solve(r)
    try:
        import pyamg
        return pyamg.smoothed_aggregation_solver(L.tocsr()).solve(r, tol=1e-10, accel="cg")
    except ImportError:
        D = sp.diags(1 / L.diagonal()); x, info = cg(L, r, rtol=1e-9, M=D, maxiter=20000)
        if info: warnings.warn("The balance solve did not fully converge; try pip install pyamg")
        return x


def _closest(P, x):
    """Barycentric coordinates of the point of triangle P closest to x."""
    E = np.c_[P[1] - P[0], P[2] - P[0]]; b = np.linalg.lstsq(E, x - P[0], rcond=None)[0]; b = np.r_[1 - b.sum(), b]
    if (b >= 0).all(): return b
    best = None
    for i, j in ((0, 1), (1, 2), (2, 0)):
        e = P[j] - P[i]; t = np.clip((x - P[i]) @ e / (e @ e), 0, 1); c = np.zeros(3); c[i], c[j] = 1 - t, t
        r = np.linalg.norm(c @ P - x)
        if best is None or r < best[0]: best = (r, c)
    return best[1]


def smooth(p, m, width):
    """Evenly spaced points with element-scale kinks averaged out, ends kept (drawing only)."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; keep = np.r_[True, np.diff(s) > 1e-9]
    p, m, s = p[keep], m[keep], s[keep]
    if len(s) < 3: return p, m
    n = max(4, int(s[-1] / (width / 5))); t = np.linspace(0, s[-1], n)
    y = np.c_[np.array([np.interp(t, s, p[:, k]) for k in range(3)]).T, np.interp(t, s, m)]
    for _ in range(2):
        c = np.vstack([np.zeros(4), np.cumsum(y, axis=0)]); i = np.arange(n); h = np.minimum(3, np.minimum(i, n - 1 - i))
        y = (c[i + h + 1] - c[i - h]) / (2 * h + 1)[:, None]
    return y[:, :3], y[:, 3]
