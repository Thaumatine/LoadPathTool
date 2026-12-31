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
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from forceflow import CORNERS, add_up, blocks

FACES = {"CTETRA": [(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)],
         "CPENTA": [(0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)],
         "CHEXA": [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]}
MIDS = {("CTETRA", 10): [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)],
        ("CPENTA", 15): [(0, 1), (1, 2), (2, 0), (0, 3), (1, 4), (2, 5), (3, 4), (4, 5), (5, 3)],
        ("CHEXA", 20): [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 5), (2, 6), (3, 7), (4, 5), (5, 6), (6, 7), (7, 4)]}
OPP = np.array(FACES["CTETRA"])                           # face k of a tet lies opposite its vertex k
FREE, LOAD, SUPPORT, LINK, INSIDE, LOOP = 0, 1, 2, 3, 7, 9


class Tets:
    """Conforming tetrahedra of the solid elements (hexa and penta elements are split).

    X, T  points and corner rows;  row = element row of each tet;  V = volume
    nbr   face k of tet t is number 4 t + k; nbr is the same face seen from the other side, or -1"""
    def __init__(self, m):
        X, T, row = [m.X], [], []; nx = len(m.X)
        for typ, i, c in m.groups:
            if typ not in FACES: continue
            if typ == "CTETRA": T.append(c[:, :4].astype(np.int32)); row.append(i.astype(np.int32)); continue
            X.append(m.X[c[:, :CORNERS[typ]]].mean(1)); mid = np.arange(nx, nx + len(i)); nx += len(i)
            for f in FACES[typ]:
                f = c[:, f]
                if f.shape[1] == 4: f = np.take_along_axis(f, (f.argmin(1)[:, None] + np.arange(4)) % 4, 1)      # split from the lowest node: neighbours agree
                for t in ((0, 1, 2), (0, 2, 3))[:f.shape[1] - 2]: T.append(np.c_[f[:, t], mid].astype(np.int32)); row.append(i.astype(np.int32))
        if not T: raise ValueError("Flow lines need solid elements (CTETRA, CHEXA, CPENTA)")
        self.X = X = np.concatenate(X) if len(X) > 1 else X[0]; self.T = T = np.concatenate(T); self.row = np.concatenate(row); nt = len(T); self.V = np.empty(nt); lo, hi = [], []
        for s in blocks(nt, 500_000):
            P = X[T[s]]; v = np.einsum("ij,ij->i", np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), P[:, 3] - P[:, 0]); self.V[s] = np.abs(v) / 6
            k = np.flatnonzero(v < 0) + s.start; T[k[:, None], [[0, 1]]] = T[k[:, None], [[1, 0]]]; lo.append(P.min((0, 1))); hi.append(P.max((0, 1)))
        self.size = float(np.linalg.norm(np.max(hi, 0) - np.min(lo, 0)))
        # two tets share a face when the random numbers of its three nodes add up to the same value
        R = np.random.default_rng(1).integers(0, 2 ** 63, len(X), np.uint64); key = np.empty((nt, 4), np.uint64)
        for s in blocks(nt): r = R[T[s]]; key[s] = r.sum(1, keepdims=True) - r
        key = key.ravel(); o = np.argsort(key); key = key[o]; i = np.flatnonzero(key[1:] == key[:-1]); del key
        self.nbr = np.full(4 * nt, -1, np.int64 if 4 * nt > 2 ** 31 else np.int32); self.nbr[o[i]] = o[i + 1]; self.nbr[o[i + 1]] = o[i]

    def nodes_of(self, f): f = np.asarray(f); return self.T[(f // 4)[..., None], OPP[f % 4]]
    def area(self, f): P = self.X[self.nodes_of(f)]; return np.cross(P[..., 1, :] - P[..., 0, :], P[..., 2, :] - P[..., 0, :]) / 2


def tets(ff):
    """The tetrahedra of a model, built once and shared by all directions and load steps."""
    if ff.mesh.tets is None: ff.mesh.tets = Tets(ff.mesh)
    return ff.mesh.tets


class Torque:
    """Use as `direction` to follow the torque about an axis instead of a force."""
    def __init__(self, point, axis): self.point, self.axis = np.asarray(point, float), np.asarray(axis, float) / np.linalg.norm(axis)


class FlowField:
    """The flow of the force along `direction`, or of the torque if direction = Torque(point, axis).
    Both are conserved in every element and at every node.

    shafts = property ids of shafts and gears. A force line in a twisted shaft runs like a
    corkscrew: true, but it says nothing about the way to the bearings. In these parts the lines
    take the shortest way instead. The force through every cross-section and into every
    bearing stays exact; only the route inside the shaft is simplified. Use Torque to see the torque.

    sheet = thickness of sheet metal or thin walls. Where a sheet bends, force runs out along one face
    and back along the other, so lines turn round inside the thickness and near bolts. With sheet=
    the model is divided into patches about four thicknesses wide. The net force from patch to patch
    and into every bolt stays exact; only the loops inside a patch are left out.

    X, T, V, nbr, row   see Tets
    q      force leaving through each face
    src    force that starts inside each tet (gravity, g-load)
    """
    def __init__(self, ff, direction, shafts=(), sheet=0.):
        m = ff.mesh; g = tets(ff); self.ff = ff; self.torque = isinstance(direction, Torque); self.calm = np.isin(m.part, list(shafts))
        if self.torque: t = direction; self.d = t.axis; self.along = lambda n, F: np.einsum("ij,ij->i", F, np.cross(t.axis, m.X[n] - t.point))
        else: d = np.asarray(direction, float); self.d = d = d / np.linalg.norm(d); self.along = lambda n, F: np.asarray(F, float) @ d
        self.X, self.T, self.V, self.nbr, self.row, self.size, self.nodes_of, self._area = g.X, g.T, g.V, g.nbr, g.row, g.size, g.nodes_of, g.area; X, T, nt = g.X, g.T, len(g.T)
        # start: mean stress of the two elements at each face
        Je = ff._element_vectors(self.along); Je[self.calm] = 0; evol = np.bincount(self.row, self.V, len(m.eid)); Je /= np.where(evol > 0, evol, 1)[:, None]
        q = self.q = np.zeros(4 * nt); W = np.zeros(4 * nt)
        for s in blocks(nt, 500_000):
            f = np.arange(4 * s.start, 4 * s.stop); b = self.nbr[f]; f = f[b > f]; b = self.nbr[f]; ta, tb = f // 4, b // 4; A = self._area(f)
            q0 = np.einsum("ij,ij->i", Je[self.row[ta]] + Je[self.row[tb]], A) / 2; q[f], q[b] = q0, -q0
            W[f] = W[b] = np.linalg.norm(A, axis=1) / np.maximum(np.linalg.norm(X[T[ta]].mean(1) - X[T[tb]].mean(1), axis=1), 1e-12)
        del Je
        self._boundary(evol)
        n_in = np.zeros(len(m.eid))                               # self-balancing states have no load to compare with
        for n, e, F in ff.gpf_blocks(): n_in += np.bincount(e, np.abs(self.along(n, F)) / 2, len(n_in))
        out = self.nbr < 0; self.ref = ref = max(np.abs(q[out]).sum() / 2, np.abs(self.src).sum(), n_in.max(initial=0), 1e-300)
        if self.lost > 1e-6 * ref: warnings.warn(f"{self.lost:.3g} N acts on nodes inside the mesh and is not in the flow lines. "
                                                 "Gravity or a g-load: call mass_load() first. Bolt preload: subtract the preload step with minus()")
        # smallest correction that balances every tet: one unknown per tet
        r = self.src - q.reshape(-1, 4).sum(1); start = np.r_[0, np.cumsum((~out).reshape(-1, 4).sum(1))]
        L = sp.csr_matrix((W[~out], self.nbr[~out] // 4, start), (nt, nt)); n_body, self.body = connected_components(L, False)
        bal = np.bincount(self.body, r); self.body_error = float(np.abs(bal).max() / ref); r -= (bal / np.bincount(self.body, self.V))[self.body] * self.V
        lam, self.iterations = self._balance(L, W.reshape(-1, 4).sum(1), r); num = den = 0.
        for s in blocks(4 * nt):
            f = np.arange(s.start, s.stop); f = f[~out[s]]; dq = W[f] * (lam[f // 4] - lam[self.nbr[f] // 4]); num += (dq ** 2 / W[f]).sum(); den += (q[f] ** 2 / W[f]).sum(); q[f] += dq
        self.correction = float(np.sqrt(num / max(den, 1e-300))); self.imbalance = float(np.abs(q.reshape(-1, 4).sum(1) - self.src).max() / ref)
        if sheet: self._patches(4 * sheet, W, out)
        self._entry()

    def flux(self, t):
        """Flux vector |force/area| at the centre of tets t."""
        P = self.X[self.T[t]]; Q = self.q.reshape(-1, 4)[t]
        return (Q.sum(1)[:, None] * P.mean(1) - np.einsum("ij,ijk->ik", Q, P)) / (3 * self.V[t][:, None])
    def element(self, t): return self.ff.mesh.eid[self.row[t]]
    def part(self, t): return self.ff.mesh.part[self.row[t]]

    def _balance(self, L, diag, r, tol=1e-8, max_steps=5000):
        """Conjugate gradients for (diag - L) x = r. Each step also balances whole clusters of tets
        exactly, so about 100 steps are enough whatever the size of the model."""
        n = len(r); c = np.zeros((n, 3), np.float32); x = np.zeros(n); stop = tol * np.sqrt(np.mean(self.q ** 2))
        for k in range(4): c += self.X[self.T[:, k]] / 4
        c = ((c - c.min(0)) / (self.V.sum() / min(n // 40 + 1, 40_000)) ** (1 / 3)).astype(np.int64)
        c = ((c[:, 0] << 20 | c[:, 1]) << 20 | c[:, 2]) * (self.body.max() + 1) + self.body; g = np.unique(c, return_inverse=True)[1].ravel().astype(np.int32); del c
        P = sp.csr_matrix((np.ones(n), g, np.arange(n + 1)), (n, g.max() + 1)); m = P.shape[1]; own = np.bincount(g, diag, m)
        lu = splu((sp.diags((1 + 1e-10) * own) - P.T @ (L @ P)).tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True)); del P
        inv = 1 / np.where(diag > 0, diag, 1); pre = lambda r: inv * r + lu.solve(np.bincount(g, r, m))[g]; p = 0; rz = 1
        for i in range(max_steps):
            if max(r.max(), -r.min()) <= stop: return x, i
            z = pre(r); new = r @ z; p = z + new / rz * p; rz = new; Ap = diag * p - L @ p; a = rz / (p @ Ap); x += a * p; r -= a * Ap
        warnings.warn("The balance did not fully converge"); return x, max_steps

    def _patches(self, h, W, out):
        """Keeps the net flow between patches of width h, and takes the shortest way inside each patch."""
        nt = len(self.T); q = self.q; n4 = np.arange(4 * nt); C = self.X[self.T].mean(1); i = n4[~out]; j = self.nbr[i] // 4; i4 = i // 4
        # one label for every clamped or loaded spot, such as a bolt; the rest is filled with evenly spread seeds
        f = np.flatnonzero(out & (self.kind != FREE) & (self.kind != INSIDE)); label = np.full(nt, -1); P = self.nodes_of(f)
        if len(f):
            code = np.unique(np.c_[self.kind[f], self.group[f]], axis=0, return_inverse=True)[1].ravel(); node = np.unique(P + len(self.X) * code[:, None], return_inverse=True)[1].reshape(P.shape)
            spot = connected_components(sp.csr_matrix((np.ones(3 * len(f)), (np.repeat(np.arange(len(f)), 3), len(f) + node.ravel())), (len(f) + node.max() + 1,) * 2), False)[1][:len(f)]; spot = np.unique(spot, return_inverse=True)[1].ravel()
            X = self.X[P].mean(1); lo, hi = np.full((spot.max() + 1, 3), np.inf), np.full((spot.max() + 1, 3), -np.inf); np.minimum.at(lo, spot, X); np.maximum.at(hi, spot, X); small = np.linalg.norm(hi - lo, axis=1) < 4 * h; k = small[spot]; label[f[k] // 4] = spot[k]
        tree = cKDTree(C); seen = np.zeros(nt, bool); s = np.flatnonzero(label >= 0); new = label.max() + 1
        if len(s): seen[np.unique(np.concatenate(tree.query_ball_point(C[s], .6 * h)).astype(int))] = True
        for t in np.random.default_rng(0).permutation(nt):
            if not seen[t]: seen[tree.query_ball_point(C[t], .8 * h)] = True; label[t] = new; new += 1
        for b in np.setdiff1d(self.body, self.body[label >= 0]): label[np.flatnonzero(self.body == b)[0]] = new; new += 1
        G = sp.csr_matrix((np.linalg.norm(C[i4] - C[j], axis=1) + 1e-9, (i4, j)), (nt, nt)); s = np.flatnonzero(label >= 0); g = label[dijkstra(G, indices=s, min_only=True, return_predecessors=True)[2]]
        inner = np.zeros(4 * nt, bool); inner[i] = g[i4] == g[j]; A = np.concatenate([np.linalg.norm(self._area(np.arange(b.start, b.stop)), axis=1) for b in blocks(4 * nt)])
        k = np.flatnonzero(~inner & ~(out & (self.kind == FREE))); key = np.c_[g[k // 4], np.where(out[k], -1 - self.kind[k].astype(int), 0), np.where(out[k], self.group[k], 0)]; key[~out[k], 2] = g[self.nbr[k[~out[k]]] // 4]
        u = np.unique(key, axis=0, return_inverse=True)[1].ravel(); q[k] = (np.bincount(u, q[k]) / np.bincount(u, A[k]))[u] * A[k]; q[inner] = 0; q[out & (self.kind == FREE)] = 0
        L = sp.csr_matrix((W[inner], (np.flatnonzero(inner) // 4, self.nbr[inner] // 4)), (nt, nt)); self.body = connected_components(L, False)[1]; r = self.src - q.reshape(-1, 4).sum(1)
        bal = np.bincount(self.body, r); r -= (bal / np.bincount(self.body, self.V))[self.body] * self.V; self.patch, self.patch_error = g, float(np.abs(bal).max() / self.ref)
        lam, _ = self._balance(L, np.asarray(L.sum(1)).ravel(), r); k = np.flatnonzero(inner); q[k] = W[k] * (lam[k // 4] - lam[self.nbr[k] // 4])

    def _boundary(self, evol):
        """Nodal loads, reactions and contact forces as flow through the outer faces; mass loads as flow from inside."""
        ff, m = self.ff, self.ff.mesh; nn = len(m.nid); fo = np.flatnonzero(self.nbr < 0); F = self.nodes_of(fo); row = self.row[fo // 4]
        self.kind, self.group = np.zeros(4 * len(self.T), np.int8), np.full(4 * len(self.T), -1, np.int32); self.first_joint = 2 ** 31; area = np.linalg.norm(self._area(fo), axis=1)
        face, node = [np.repeat(np.arange(len(fo)), 3)], [F.ravel()]; at = np.full(len(m.eid), -1)
        for typ, i, c in m.groups:                                # midside nodes on the outer faces
            if (typ, c.shape[1]) not in MIDS: continue
            at[:] = -1; at[i] = np.arange(len(i)); k = np.flatnonzero(at[row] >= 0); C = c[at[row[k]]]; has = lambda j: (F[k] == C[:, [j]]).any(1)
            for n, (a, b) in enumerate(MIDS[typ, c.shape[1]]): h = np.flatnonzero(has(a) & has(b)); face.append(k[h]); node.append(C[h, CORNERS[typ] + n])
        face, node = np.concatenate(face), np.concatenate(node); count = np.bincount(face, minlength=len(fo)); self.lost = 0.
        def spread(n, v, kind, g=-1):                             # each node: to the faces that carry most of this load
            act = np.zeros(nn, bool); act[n] = True; val, kn, gn = np.zeros(nn), np.zeros(nn, np.int8), np.zeros(nn, np.int32); np.add.at(val, n, v); kn[n] = kind; gn[n] = g; k = np.flatnonzero(act[node]); f, p = face[k], node[k]
            h = np.bincount(f, minlength=len(fo))[f] / count[f]; top = np.zeros(nn); np.maximum.at(top, p, h); k = h > top[p] - 1e-9; f, p = f[k], p[k]
            tot = np.bincount(p, area[f], nn); self.q[fo] -= np.bincount(f, area[f] / tot[p] * val[p], len(fo)); self.kind[fo[f]] = kn[p]; self.group[fo[f]] = gn[p]
            self.lost += np.abs(val[act & (tot == 0)]).sum()
        solid, calm = np.zeros(nn, bool), np.zeros(nn, bool)
        for typ, i, c in m.groups:
            if typ in FACES: solid[c] = True; calm[c[self.calm[i]]] = True
        g, rn, rf = ff.rows("link"); rn = m.node(rn); names, g = np.unique(g, return_inverse=True); g = g.ravel(); f = self.along(rn, rf); rigid = np.zeros(len(names), bool); rigid[g[~solid[rn]]] = True
        known = np.zeros(nn, bool); known[rn] = True
        for name, kind in (("app", LOAD), ("spc", SUPPORT), ("body", INSIDE)):
            n, F_ = ff.nodal(name); k = np.any(F_ != 0, axis=1); n, v = n[k], self.along(n[k], F_[k]); k = solid[n]
            if kind != INSIDE: spread(n[k], v[k], kind)
            self.lost += np.abs(v[~k & ~known[n]]).sum()
        k = np.any(rf != 0, axis=1)
        for i in np.flatnonzero(~rigid): h = (g == i) & k; spread(rn[h], self._net(f[h]), LINK, i)      # contact
        self._joints(spread, solid, calm, g, rn, f, rigid)
        self.src = np.zeros(len(self.T)); n, f = ff.nodal("body")
        if len(n):                                                # to the elements around the node, by volume
            val, w, e = np.zeros(nn), np.zeros(nn), np.zeros(len(m.eid)); val[n] = self.along(n, f); G = [g for g in m.groups if g[0] in FACES]
            for _, i, c in G:
                for j in range(c.shape[1]): w += np.bincount(c[:, j], evol[i], nn)
            for _, i, c in G:
                for j in range(c.shape[1]): e[i] += evol[i] * val[c[:, j]] / w[c[:, j]]
            self.src = e[self.row] * self.V / evol[self.row]

    def _net(self, v):
        """In a torque field a bearing passes next to nothing on, although its single nodes push both ways."""
        return np.full(len(v), v.mean()) if self.torque and len(v) and abs(v.sum()) < .2 * np.abs(v).sum() else v

    def _joints(self, spread, solid, calm, g, rn, f, rigid):
        """RBEs, springs, beams and shells between or on the solids. What hangs together without solids is one
        joint. A joint with a support or a load on it is where lines end or start; through any other
        joint, such as a bearing made of RBE - spring - RBE, they pass on to the next solid."""
        ff, m = self.ff, self.ff.mesh; ne, ng = len(m.eid), len(rigid); soft = np.zeros(ne, bool); I, J = [], []; k = ~solid[rn]; I.append(ne + g[k]); J.append(rn[k])
        for typ, i, c in m.groups:
            if typ not in FACES:
                soft[i] = True
                for j in range(c.shape[1]): h = ~solid[c[:, j]]; I.append(i[h]); J.append(c[h, j])
        if not soft.any() and not rigid.any(): return
        I, J = np.concatenate(I), np.concatenate(J); node, J = np.unique(J, return_inverse=True); n = ne + ng + len(node); _, comp = connected_components(sp.csr_matrix((np.ones(len(I), np.int8), (I, ne + ng + J.ravel())), (n, n)), False)
        flag = lambda marked: np.isin(np.arange(comp.max() + 1), comp[ne + ng:][marked[node]]); listed = np.zeros(len(m.nid), bool); listed[m.node(ff.rows("spc")[0])] = True
        total = lambda x: np.bincount(comp[ne + ng:], x[node], comp.max() + 1); (hf, hm), (pf, pm), (bf, _) = (map(total, self._free_nodes(t)) for t in ("spc", "app", "body")); pf = pf + bf
        by_force = hf + pf > 1e-9 * max(hf.max(initial=0), pf.max(initial=0), 1e-300)      # thrust on a node whose rotation is held is a load for the force, a support for the torque
        held, pushed = (np.where(by_force, hf, hm) > np.where(by_force, pf, pm)), (np.where(by_force, pf, pm) > 0); held |= flag(listed) & ~pushed; pushed &= ~held; N, V, G = [], [], []
        size = np.bincount(comp[np.r_[np.flatnonzero(soft), ne + np.flatnonzero(rigid)]], minlength=len(held)); kind = np.where(held, SUPPORT, np.where(pushed | (size < 2), LOAD, LINK))
        for i in np.flatnonzero(rigid):
            k = np.flatnonzero((g == i) & solid[rn]); v = self._net(f[k]); c = comp[ne + i]
            if len(k) and (kind[c] == LINK or self.calm.any() and calm[rn[k]].all()): v = np.full(len(k), v.mean())      # the couple belongs to the moment or torque, not to the force
            k = k[v != 0]; N.append(rn[k]); V.append(v[v != 0]); G.append(np.full(len(k), c))
        if soft.any():
            for n, e, F in ff.gpf_blocks(): k = np.flatnonzero(soft[e] & solid[n]); k = k[np.any(F[k] != 0, axis=1)]; N.append(n[k]); V.append(self.along(n[k], F[k])); G.append(comp[e[k]])
        N, V, G = np.concatenate(N), np.concatenate(V), np.concatenate(G); self.first_joint = ng; spread(N, V, kind[G], ng + G)

    def _free_nodes(self, name):
        """Size of force and moment per node in this table (in a torque field: torque and nothing)."""
        m = self.ff.mesh; f, t = np.zeros(len(m.nid)), np.zeros(len(m.nid)); n, F = self.ff.nodal(name); f[n] = np.abs(self.along(n, F)) if self.torque else np.linalg.norm(F, axis=1)
        for k, M in self.ff.turn[name].items(): (f if self.torque else t)[m.node(np.array([k]))[0]] += abs(M @ self.d) if self.torque else np.linalg.norm(M)
        return f, t

    def _entry(self):
        self.tree = {}; f = np.flatnonzero(self.kind == LINK); tiny = 1e-12 * np.abs(self.q).max()
        for s in (1, -1):
            for g in np.unique(self.group[f]):
                k = f[(self.group[f] == g) & (s * self.q[f] < -tiny)]
                if len(k): self.tree[s, g] = (k, cKDTree(self.X[self.nodes_of(k)].mean(1)))

    # ---------- seeds: (tets, barycentric coordinates, force per line) ----------
    def entering(self, kind):
        """Total force entering through LOAD or SUPPORT faces, or starting INSIDE (mass loads)."""
        return float(np.maximum(self.src, 0).sum() if kind == INSIDE else -self.q[(self.kind == kind) & (self.q < 0)].sum())

    def inflow(self):
        """All that enters through outer faces, whatever the source."""
        return float(-self.q[(self.nbr < 0) & (self.q < 0)].sum())

    def seeds_loops(self, n, rng=0):
        """n points spread by flux x volume, for force that only circulates inside."""
        c = np.cumsum(np.concatenate([np.linalg.norm(self.flux(s), axis=1) * self.V[s] for s in blocks(len(self.T), 500_000)])); r = np.random.default_rng(rng)
        return np.searchsorted(c, (np.arange(n) + .5) / n * c[-1]), r.dirichlet(np.ones(4), n), np.nan

    def _on_faces(self, f, n, r, jitter):
        c = np.cumsum(-self.q[f]); f = f[np.searchsorted(c, (np.arange(n) + jitter) / n * c[-1]).clip(0, len(f) - 1)]; lam = np.zeros((n, 4))
        np.put_along_axis(lam, OPP[f % 4], r.dirichlet(np.ones(3), n), 1); return f // 4, lam, c[-1] / n

    def seeds_load(self, n, rng=0):
        """n points on the loaded surface, one per equal share of the force."""
        f = np.flatnonzero((self.kind == LOAD) & (self.q < 0)); r = np.random.default_rng(rng)
        if not len(f): raise ValueError("No load enters along this direction: seed from elements instead")
        return self._on_faces(f[np.lexsort(np.round(self.X[self.nodes_of(f)].mean(1), 6).T)], n, r, r.random(n))

    def seeds_all(self, n, rng=0):
        """n points on all outer faces where something enters: loads, supports and one-sided contact."""
        f = np.flatnonzero((self.nbr < 0) & (self.q < -1e-9 * np.abs(self.q).max())); r = np.random.default_rng(rng)
        return self._on_faces(f[np.lexsort(np.round(self.X[self.nodes_of(f)].mean(1), 6).T)], n, r, r.random(n))

    def seeds_nodes(self, rows, n, rng=0):
        """n points where the load on these nodes (rows in the mesh) enters, and the force that enters."""
        f = np.flatnonzero((self.kind == LOAD) & (self.q < 0)); f = f[np.isin(self.nodes_of(f), rows).any(1)]; r = np.random.default_rng(rng)
        if not len(f): return np.zeros(0, int), np.zeros((0, 4)), 0.
        t, l, w = self._on_faces(f[np.lexsort(np.round(self.X[self.nodes_of(f)].mean(1), 6).T)], n, r, r.random(n)); return t, l, w * n

    def seeds_support(self, force_per_line, rng=0):
        """Points where a support PULLS force into the model (uplift, local bending)."""
        f = np.flatnonzero((self.kind == SUPPORT) & (self.q < 0)); n = int(round(-self.q[f].sum() / force_per_line))
        return self._on_faces(f, n, np.random.default_rng(rng), .5) if n else (np.zeros(0, int), np.zeros((0, 4)), force_per_line)

    def seeds_inside(self, force_per_line, rng=0):
        """Points inside the material where a mass load starts."""
        c = np.cumsum(np.maximum(self.src, 0)); n = int(round(c[-1] / force_per_line)); r = np.random.default_rng(rng)
        return np.searchsorted(c, (np.arange(n) + .5) / max(n, 1) * c[-1]), r.dirichlet(np.ones(4), n), c[-1] / max(n, 1)

    def seeds_section(self, point, normal, elements, n, rng=0):
        """n points on a cut through `elements`, by force passing the cut (e.g. a bolt)."""
        m = np.asarray(normal, float); m = m / np.linalg.norm(m); s = ((self.X - point) @ m)[self.T]
        t = np.flatnonzero(np.isin(self.row, self.ff.mesh.elem(np.array(list(elements)))) & (s.min(1) < 0) & (s.max(1) > 0))
        w = np.abs(self.flux(t) @ m) * self.V[t] / np.ptp(s[t], axis=1); r = np.random.default_rng(rng); c = np.cumsum(w)
        t = t[np.searchsorted(c, (np.arange(n) + .5) / n * c[-1])]; lam = np.zeros((n, 4))
        for i, k in enumerate(t):
            lo, hi = s[k] < 0, s[k] >= 0; a, b = np.zeros(4), np.zeros(4)
            a[lo] = r.dirichlet(np.ones(lo.sum())); b[hi] = r.dirichlet(np.ones(hi.sum()))
            x, y = a @ s[k], b @ s[k]; lam[i] = (a * y - b * x) / (y - x)
        return t, lam, np.nan

    # ---------- tracing ----------
    def trace(self, tet, lam, sign=1, max_steps=100000, max_length=None, rng=0):
        """Exact walk from tet to tet. Returns [(points, flux, end kind, last tet, tet of each segment)].
        End kind: LOAD, SUPPORT, LINK (contact without counterpart), INSIDE (mass load acting
        against the direction, or, backwards, where the line started) or LOOP (length limit,
        by default 15 model diagonals)."""
        max_length = max_length or 15 * self.size; n = len(tet); tet, lam = np.array(tet, np.int64), np.array(lam, float); q4 = self.q.reshape(-1, 4)
        end = np.full(n, -1); run = np.zeros(n); tiny = 1e-12 * np.abs(self.q).max(); r = np.random.default_rng(rng); x0 = np.einsum("ij,ijk->ik", lam, self.X[self.T[tet]])
        size = lambda t: np.linalg.norm(self.flux(t), axis=1); log = [(np.arange(n), x0.copy(), size(tet), np.full(n, -1))]
        before = np.full(n, -1.)
        for n_step in range(max_steps):
            A = np.flatnonzero(end < 0)
            if not len(A): break
            t, Q, l = tet[A], sign * q4[tet[A]], lam[A]; src = Q.sum(1)[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):              # time to each face; src bends the path
                z = src * l / Q; dt = np.where(Q > tiny, np.where(np.abs(z) > 1e-9, -np.log1p(-z) / z, 1) * l / Q, np.inf); dt[~(z < 1) & (Q > tiny)] = np.inf
            k = dt.argmin(1); step = dt[np.arange(len(A)), k]; dead = ~np.isfinite(step)
            into = np.maximum(-Q, 0).sum(1); dead_in = (src[:, 0] < 0) & (r.random(len(A)) * into < -src[:, 0]); end[A[dead]] = FREE; end[A[dead_in]] = INSIDE
            go = ~(dead | dead_in); A, t, Q, l, k, step, src = A[go], t[go], Q[go], l[go], k[go], step[go][:, None], src[go]
            if not len(A): continue
            with np.errstate(divide="ignore", invalid="ignore"): phi = np.where(np.abs(src * step) > 1e-9, np.expm1(src * step) / src, step)
            l = np.maximum(l + (src * l - Q) * phi, 0); l[np.arange(len(A)), k] = 0; l /= l.sum(1)[:, None]
            x = np.einsum("ij,ijk->ik", l, self.X[self.T[t]]); run[A] += np.linalg.norm(x - x0[A], axis=1); x0[A] = x; log.append((A, x, size(t), t))
            f = 4 * t + k; o = self.nbr[f]; i = np.flatnonzero(o >= 0); tn = o[i] // 4; tet[A[i]] = tn
            lam[A[i]] = ((self.T[tn][:, :, None] == self.T[t[i]][:, None, :]) * l[i][:, None, :]).sum(2)
            i = np.flatnonzero(o < 0); end[A[i]] = self.kind[f[i]]; i = i[self.kind[f[i]] == LINK]
            for g in np.unique(self.group[f[i]]): j = i[self.group[f[i]] == g]; self._cross(A[j], f[j], x[j], sign, g, tet, lam, end, r)
            end[(run > max_length) & (end < 0)] = LOOP
            if n_step % 200 == 199: end[(run <= before) & (end < 0)] = LOOP; before = run.copy()       # caught between two contact faces
        who, P, M, S = (np.concatenate(a) for a in zip(*log)); o = np.argsort(who, kind="stable"); cut = np.cumsum(np.bincount(who, minlength=n))[:-1]
        return [(p, m, int(e), int(t), v[1:]) for p, m, v, e, t in zip(np.split(P[o], cut), np.split(M[o], cut), np.split(S[o], cut), end, tet)] if n else []

    def _cross(self, a, f, x, sign, g, tet, lam, end, r):
        """Lines a, at points x on contact faces f, enter the facing part at the closest contact face that takes force in."""
        if (sign, g) not in self.tree: return
        faces, tree = self.tree[sign, g]; k = min(24, len(faces)); _, j = tree.query(x, k=k); c = faces[j.reshape(len(a), k)]
        b = _closest(self.X[self.nodes_of(c)], x[:, None]); gap = np.linalg.norm(np.einsum("nkj,nkji->nki", b, self.X[self.nodes_of(c)]) - x[:, None], axis=2)
        gap[(np.einsum("nki,ni->nk", self._area(c), self._area(f)) > 0) & (g < self.first_joint)] = np.inf; j = gap.argmin(1); m = np.arange(len(a)); ok = np.isfinite(gap[m, j]); a, c, b = a[ok], c[m, j][ok], b[m, j][ok]
        end[a] = -1; tet[a] = c // 4; lam[a] = 0; lam[a[:, None], OPP[c % 4]] = .95 * b + .05 * r.dirichlet(np.ones(3), len(a))      # just off the face edge

    def section_flow(self, point, normal, elements=None):
        """Force through a flat cut according to this field (to compare with section())."""
        m = np.asarray(normal, float); m = m / np.linalg.norm(m); s = ((self.X - point) @ m)[self.T]; tot = 0.
        ok = (s.min(1) < 0) & (s.max(1) > 0)
        if elements is not None: ok &= np.isin(self.row, self.ff.mesh.elem(np.array(list(elements))))
        for k in np.flatnonzero(ok):
            P, S = self.X[self.T[k]], s[k]
            c = np.array([P[i] + S[i] / (S[i] - S[j]) * (P[j] - P[i]) for i in range(4) for j in range(4) if S[i] < 0 <= S[j]])
            if len(c) < 3: continue
            u = np.cross(m, [1, 0, 0]) if abs(m[0]) < .9 else np.cross(m, [0, 1, 0]); u /= np.linalg.norm(u); w = np.cross(m, u)
            z = np.c_[(c - c.mean(0)) @ u, (c - c.mean(0)) @ w]; z = z[np.argsort(np.arctan2(z[:, 1], z[:, 0]))]
            tot += abs(np.sum(z[:, 0] * np.roll(z[:, 1], -1) - z[:, 1] * np.roll(z[:, 0], -1))) / 2 * (self.flux([k])[0] @ m)
        return tot


def _closest(P, x):
    """Barycentric coordinates of the points of triangles P (..., 3, 3) closest to x (..., 3)."""
    u, v, w = P[..., 1, :] - P[..., 0, :], P[..., 2, :] - P[..., 0, :], x - P[..., 0, :]; dot = lambda a, b: (a * b).sum(-1); uu, uv, vv, wu, wv = dot(u, u), dot(u, v), dot(v, v), dot(w, u), dot(w, v)
    D = np.maximum(uu * vv - uv ** 2, 1e-300); s, t = (vv * wu - uv * wv) / D, (uu * wv - uv * wu) / D; best = np.stack([1 - s - t, s, t], -1); out = best.min(-1) < 0; near = np.where(out, np.inf, 0)
    for i, j in ((0, 1), (1, 2), (2, 0)):                         # outside: the closest point of the three edges
        e = P[..., j, :] - P[..., i, :]; h = np.clip(dot(x - P[..., i, :], e) / np.maximum(dot(e, e), 1e-300), 0, 1); r = np.linalg.norm(P[..., i, :] + h[..., None] * e - x, axis=-1)
        c = np.zeros_like(best); c[..., i], c[..., j] = 1 - h, h; better = out & (r < near); best = np.where(better[..., None], c, best); near = np.where(better, r, near)
    return best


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
