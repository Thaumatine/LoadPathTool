"""Finds the branches of a load path by itself, from the finished result only.

    b = branches(ff)          # with bolt preload: branches(ff.minus(preload))
    print(b)                  # force, share and moment of every branch
    print(b.at(35.))          # the same, cut 35 mm from the supports
    view(ff, d, branches=b)   # flow lines coloured by branch

The model is cut at many distances from its supports, measured through the material and
across contacts. Where a cut falls apart into separate pieces, each piece is a branch, for
example each of the brackets on one fixed base plate. Nothing has to be named or selected.

The force and moment in a branch are sums of GPFORCE on the cut nodes: exact, and together
equal to the load. No support is changed and no system of equations is solved.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from forceflow import CORNERS, add_up


def branches(ff, direction=None, levels=60, min_share=.005):
    """direction: the shares are for the force along it (default: along the total load).
    Pieces with less than min_share of the load in both force and moment are left out: they
    are dead ends such as bosses and lugs."""
    return Branches(ff, direction, levels, min_share)


class Branches:
    """rows    [dict(force, moment, share, along, centre, nodes, elements)] at `level`, largest first
    stages  [(from, to, number of branches)] distances from the supports
    covered share of the load that acts beyond the cut (the rest never passes it)
    distance of each element (in mesh order) from the supports"""
    def __init__(self, ff, direction, levels, min_share):
        m = ff.mesh; self.ff, self.min_share = ff, min_share; load = ff.load(); P = np.linalg.norm(load)
        inner = np.linalg.norm(ff.rows("spc")[-1], axis=1).sum(); self.free = P < 1e-6 * inner     # thermal, preload: no load to share out
        self.d = None if self.free and direction is None else np.asarray(load if direction is None else direction, float)
        if self.d is not None: self.d = self.d / np.linalg.norm(self.d)
        a, b, partner = self._links(); node = self._node_distance(a, b); de = np.zeros(len(m.eid))
        for typ, i, c in m.groups: k = CORNERS.get(typ, c.shape[1]); de[i] = sum(node[c[:, j]] for j in range(k)) / k
        far = np.isfinite(de); self.loose = int((~far).sum()); de[~far] = 2 * de[far].max(); self.distance = de
        lo = np.full(len(m.nid), np.inf)                          # nearest element at each node, seen across contacts too
        for _, i, c in m.groups:
            for j in range(c.shape[1]): np.minimum.at(lo, c[:, j], de[i])
        n, f = ff.nodal("spc"); lo[n[np.any(f != 0, axis=1)]] = -1; other = lo[partner]; lo[a[:len(partner)]] = np.minimum(lo[a[:len(partner)]], other)
        n, f = (np.concatenate(x) for x in zip(ff.nodal("app"), ff.nodal("body"))); o = np.argsort(lo[n]); beyond = np.vstack([np.cumsum(f[o][::-1], 0)[::-1], np.zeros(3)]); at = lo[n][o]
        top = at[np.flatnonzero(beyond[:-1] @ load >= .5 * P ** 2)[-1]] if not self.free and P > 0 else de[far].max()
        self.levels = c = np.linspace(0, min(top, de[far].max()), levels, endpoint=False); self.load, self.beyond = load, beyond[np.searchsorted(at, c, "right")]
        # a cut at c passes the nodes between an element beyond c and one nearer than c
        I, J = np.searchsorted(c, lo).astype(np.int16), np.searchsorted(c, de).astype(np.int16); got = []
        for n, e, F in ff.gpf_blocks():
            k = np.flatnonzero(J[e] > I[n]); times = J[e[k]] - I[n[k]]; r = np.repeat(k, times); first = np.r_[0, np.cumsum(times)[:-1]]
            got.append(((np.arange(len(r)) - np.repeat(first, times) + I[n[r]]).astype(np.int16), n[r], e[r], F[r].astype(np.float32 if ff.rows("gpf")[-1].dtype == np.float32 else float)))
        L, n, e, F = (np.concatenate(x) for x in zip(*got)); o = np.argsort(L, kind="stable"); cut = np.searchsorted(L[o], np.arange(levels + 1))
        self.tables = [self._pieces(i, n[o[s:t]], e[o[s:t]], F[o[s:t]].astype(float)) for i, (s, t) in enumerate(zip(cut, cut[1:]))]
        self._stages(); self._use(self.main)

    # ---------- distance from the supports ----------
    def _links(self):
        """Pairs of facing contact nodes: the nearest node of the group that is pushed the other way."""
        g, n, F = self.ff.rows("link"); n = self.ff.mesh.node(n); X = self.ff.mesh.X; A, B = [np.zeros(0, int)], [np.zeros(0, int)]
        for i in np.unique(g):
            k = np.flatnonzero((g == i) & np.any(F != 0, axis=1))
            if len(k) < 2: continue
            q, f = n[k], F[k]; tree = cKDTree(X[q]); todo = np.arange(len(q)); near = 16
            while len(todo):
                near = min(near, len(q)); _, j = tree.query(X[q[todo]], k=near); ok = np.einsum("ij,ikj->ik", f[todo], f[j]) < 0; hit = ok.any(1)
                A.append(q[todo[hit]]); B.append(q[j[hit, ok[hit].argmax(1)]]); todo = todo[~hit]
                if near == len(q) or near > 2000: break
                near *= 8
        a, b = np.concatenate(A), np.concatenate(B); return a, b, b

    def _node_distance(self, a, b):
        m = self.ff.mesh; n = len(m.nid); use = np.zeros(n, bool); extra = np.zeros(n, bool); extra[a] = extra[b] = True; I, J = [a], [b]
        s = self.ff.mesh.node(self.ff.rows("spc")[0]); s = s[np.any(self.ff.rows("spc")[1] != 0, axis=1)]; extra[s] = True
        if not len(s): raise ValueError("Branches are measured from the supports: no reaction forces were given")
        for typ, _, c in m.groups:                                # corner nodes are enough, plus midside nodes in contact
            k = CORNERS.get(typ, c.shape[1]); use[c[:, :k]] = True
            for j in range(k):
                for i in range(j): I.append(c[:, i]); J.append(c[:, j])
            for j in range(k, c.shape[1]):
                h = c[extra[c[:, j]]]
                for i in range(k): I.append(h[:, i]); J.append(h[:, j])
        idx = np.flatnonzero(use | extra); num = np.full(n, -1, np.int32); num[idx] = np.arange(len(idx), dtype=np.int32); I, J = num[np.concatenate(I)], num[np.concatenate(J)]; X = m.X[idx]; k = len(idx)
        G = sp.csr_matrix((np.ones(len(I), np.int8), (np.minimum(I, J), np.maximum(I, J))), (k, k)); del I, J; row = np.repeat(np.arange(k, dtype=np.int32), np.diff(G.indptr))
        w = np.linalg.norm(X[row] - X[G.indices], axis=1); G = sp.csr_matrix((w + 1e-9 * w.max(), G.indices, G.indptr), (k, k)); out = np.full(n, np.inf)
        out[idx] = dijkstra(G, directed=False, indices=num[np.unique(s)], min_only=True); return out

    # ---------- pieces of each cut ----------
    def _pieces(self, i, n, e, F):
        if not len(n): return dict(rows=[], error=1., cut=(e, e))
        un, a = np.unique(n, return_inverse=True); ue, b = np.unique(e, return_inverse=True); a, b = a.ravel(), b.ravel(); k = len(un) + len(ue)
        nc, lab = connected_components(sp.csr_matrix((np.ones(len(a), np.int8), (a, b + len(un))), (k, k)), False); ln, le = lab[:len(un)], lab[len(un):]
        X = self.ff.mesh.X; count = np.bincount(ln, minlength=nc); cen = add_up(ln, X[un], nc) / count[:, None]; f = add_up(ln[a], F, nc); M = add_up(ln[a], np.cross(X[n] - cen[ln[a]], F), nc)
        ref = np.linalg.norm(f, axis=1).sum() / 2 if self.free else np.linalg.norm(self.load); size = self.levels[-1] or 1.
        keep = np.flatnonzero((np.linalg.norm(f, axis=1) > self.min_share * ref) | (np.linalg.norm(M, axis=1) > self.min_share * ref * size)); along = f @ self.d if self.d is not None else np.full(nc, np.nan)
        keep = keep[np.argsort(-(np.linalg.norm(f, axis=1) if self.d is None else np.abs(along))[keep])]; new = np.full(nc, -1); new[keep] = np.arange(len(keep)); total = np.nan if self.free or self.d is None else self.load @ self.d
        return dict(rows=[dict(force=f[j], moment=M[j], along=along[j], share=along[j] / total if total else np.nan, centre=cen[j], nodes=int(count[j])) for j in keep], cut=(ue, new[le]),
                    error=float(np.linalg.norm(f.sum(0) - self.beyond[i]) / max(ref, 1e-300)))

    def _stages(self):
        ok = np.array([t["error"] < .01 for t in self.tables]); c = np.array([len(t["rows"]) for t in self.tables]); c[~ok] = -1; k = len(c)
        c = np.array([c[i] if i in (0, k - 1) or c[i - 1] != c[i + 1] else c[i - 1] for i in range(k)])       # one odd level does not split a stage
        s = np.r_[0, np.flatnonzero(np.diff(c)) + 1, k]; runs = [(i, j - 1, int(c[i])) for i, j in zip(s, s[1:]) if c[i] > 0]
        if not runs: raise ValueError("No clean cut between load and supports: check the contact forces (check()) and that both sides of every contact are given")
        self.stages = [(float(self.levels[i]), float(self.levels[j]), n) for i, j, n in runs]
        steady = [r for r in runs if r[1] - r[0] + 1 >= max(3, k // 20)] or [max(runs, key=lambda r: r[1] - r[0])]
        i, j, n = max(steady, key=lambda r: ((r[2] - 1) * (r[1] - r[0] + 1), r[1] - r[0]))                    # many branches, over a long way
        self.main = min((l for l in range(i, j + 1) if len(self.tables[l]["rows"]) == n and ok[l]), key=lambda l: abs(l - (i + j) / 2))

    def _use(self, i):
        t = self.tables[i]; self.index, self.level, self.rows, self.error = i, float(self.levels[i]), t["rows"], t["error"]; e, lab = t["cut"]
        self.covered = np.nan if self.free else float(self.beyond[i] @ self.load / (self.load @ self.load)); self._label = np.full(len(self.distance), -1, np.int32); self._label[e] = lab
        for j, r in enumerate(self.rows): r["elements"] = self.ff.mesh.eid[e[lab == j]]

    def at(self, distance):
        """The branches at another distance from the supports."""
        import copy
        b = copy.copy(self); b._use(int(np.abs(self.levels - distance).argmin())); return b

    def of_line(self, own, up=False):
        """Branch of a flow line, from the elements it runs through: the last cut it passes on its way
        to a support or, with up=True, the first cut it passes on its way from one (-1: none)."""
        r = self.ff.mesh.elem(own); s = self.distance[r] > self.level
        k = np.flatnonzero(~s[:-1] & s[1:])[:1] + 1 if up else np.flatnonzero(s[:-1] & ~s[1:])[-1:]; return int(self._label[r[k[0]]]) if len(k) else -1

    def __str__(self):
        head = f"{len(self.rows)} branches, cut {self.level:.4g} from the supports"; at = lambda r: "(" + ", ".join(f"{x:.4g}" for x in r["centre"]) + ")"; size = lambda v: f"{np.linalg.norm(v):10.4g}"
        if self.d is None: out = [head + "; no net load to share out", "         force     moment   at (x, y, z)"] + [f"{i:3d} {size(r['force'])} {size(r['moment'])}   {at(r)}" for i, r in enumerate(self.rows, 1)]
        else:
            share = (lambda r: "") if self.free else (lambda r: f"{100 * r['share']:6.1f} % ")
            out = [head + ("; no net load to share out" if self.free else f", {100 * self.covered:.0f} % of the load acts beyond the cut"), ("   " if self.free else "      share ") + "     along     across     moment   at (x, y, z)"]
            out += [f"{i:3d} {share(r)}{r['along']:10.4g} {size(r['force'] - r['along'] * self.d)} {size(r['moment'])}   {at(r)}" for i, r in enumerate(self.rows, 1)]
        return "\n".join(out + ["branches on the way from the supports: " + ", ".join(f"{n} ({a:.3g} to {b:.3g})" for a, b, n in self.stages)])
