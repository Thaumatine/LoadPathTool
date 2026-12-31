"""Force-flow load paths from nodal forces (e.g. SOL 601 GPFORCE + contact forces).

Valid for any converged STATIC state (contact, friction, plasticity, large
displacement): it uses only equilibrium. All forces must be the force acting ON
the node, in the BASIC coordinate system, all at the same load step. In large
displacement, pass deformed coordinates.

For a unit direction d, q = f.d is treated as a flow. It is conserved at every
node, element and connector, so it can be followed from load to support.
Moments (shell/beam rotations) are not traced.

Everything here is post-processing of a finished solution: no stiffness matrix and
no further solver run. Large tables are read in blocks, so they may be numpy
memmaps that never fit in memory at once.
"""
from collections import defaultdict
import heapq
import warnings
import numpy as np

KEYS = dict(gpf=2, app=1, spc=1, link=2, body=1)          # number of id columns per table
BLOCK = 4_000_000                                         # rows handled at a time
CORNERS = {"CTETRA": 4, "CPENTA": 6, "CHEXA": 8}


def blocks(n, size=BLOCK): return (slice(i, min(i + size, n)) for i in range(0, n, size))


def add_up(k, F, n):
    """Sum the rows of F that share an index k: (n, columns)."""
    out = np.zeros((n, F.shape[1]))
    for s in blocks(len(k)):
        for i in range(F.shape[1]): out[:, i] += np.bincount(k[s], F[s, i], n)
    return out


def _is_arrays(t, n): return isinstance(t, tuple) and len(t) == n and all(isinstance(a, np.ndarray) for a in t)


def _table(rows, nk):
    """Id columns, an (n, 3) force array and {node: moment}, from rows or from a tuple of arrays."""
    if _is_arrays(rows, nk + 1): ids, F = rows[:nk], rows[nk]; M = F[:, 3:]
    else: rows = list(rows); ids = [np.array([r[i] for r in rows]) for i in range(nk)]; F = np.array([(*r[nk:], 0, 0, 0)[:6] for r in rows], float).reshape(-1, 6); M = F[:, 3:]
    turn = {}
    if nk == 1 and M.shape[1]:
        for i in np.flatnonzero(np.any(M != 0, axis=1)): turn[ids[0][i].item()] = turn.get(ids[0][i].item(), 0) + np.asarray(M[i], float)
    return (*ids, F[:, :3] if F.shape[1] > 3 else F), turn


def _merge(ids, F):
    """Add up rows with the same ids."""
    code = np.zeros(len(F), np.int64)
    for a in ids: u, k = np.unique(a, return_inverse=True); code = code * len(u) + k.ravel()
    _, first, k = np.unique(code, return_index=True, return_inverse=True)
    return (*(a[first] for a in ids), add_up(k.ravel(), F, len(first)))


class Ids:
    """Turns node or element numbers into row numbers."""
    def __init__(self, ids, name):
        self.ids, self.name = ids, name; self.table = self.order = None
        if ids.dtype.kind in "iu" and len(ids) and ids.min() >= 0 and ids.max() < 4 * len(ids) + 10_000_000:
            self.table = np.full(int(ids.max()) + 1, -1, np.int32); self.table[ids] = np.arange(len(ids), dtype=np.int32)
        else: self.order = np.argsort(ids)

    def __call__(self, x):
        x = np.asarray(x)
        if not len(x): return np.zeros(0, np.int32)
        if self.table is not None: ok = (x >= 0) & (x < len(self.table)); k = self.table[np.where(ok, x, 0)]; ok &= k >= 0
        else: k = self.order[np.searchsorted(self.ids, x, sorter=self.order).clip(0, len(self.ids) - 1)].astype(np.int32); ok = self.ids[k] == x
        if not ok.all(): raise KeyError(f"{self.name} {x[~ok][0]} has forces but is not in the mesh ({(~ok).sum()} such rows). "
                                        "GPFORCE rows without an element (APP-LOAD, F-OF-SPC, F-OF-MPC, TOTALS) must be left out")
        return k


class Mesh:
    """nid, X (nodes); eid, part (elements); groups = [(type, element rows, node rows)]."""
    def __init__(self, xyz, elements):
        if _is_arrays(xyz, 2): self.nid, self.X = xyz[0], np.asarray(xyz[1], float)
        else: self.nid, self.X = np.array(list(xyz)), np.array(list(xyz.values()), float).reshape(-1, 3)
        self.node = Ids(self.nid, "Node")
        if isinstance(elements, dict):
            by = defaultdict(lambda: ([], []))
            for i, (typ, nn, _) in enumerate(elements.values()): a, b = by[typ, len(nn)]; a.append(i); b.append(nn)
            self.eid, self.part = np.array(list(elements)), np.array([v[2] for v in elements.values()])
            self.groups = [(typ, np.array(a), self.node(np.array(b).ravel()).reshape(len(a), -1)) for (typ, _), (a, b) in by.items()]
        else:
            n = np.cumsum([0] + [len(b[1]) for b in elements]); self.eid = np.concatenate([b[1] for b in elements])
            self.part = np.concatenate([np.broadcast_to(b[3], len(b[1])) for b in elements])
            self.groups = [(b[0], np.arange(i, j, dtype=np.int32), self.node(b[2].ravel()).reshape(j - i, -1)) for b, i, j in zip(elements, n, n[1:])]
        self.elem = Ids(self.eid, "Element"); self._cen = self._V = self.tets = None

    @property
    def cen(self):
        if self._cen is None:
            self._cen = np.zeros((len(self.eid), 3))
            for _, i, c in self.groups:
                for s in blocks(len(i), BLOCK // 8): self._cen[i[s]] = self.X[c[s]].mean(1)
        return self._cen

    @property
    def V(self):
        """Volumes of solid elements from corner nodes (curved edges ignored), else 0."""
        if self._V is None:
            tets = {"CTETRA": [(0, 1, 2, 3)], "CPENTA": [(0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)],
                    "CHEXA": [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]}
            self._V = np.zeros(len(self.eid))
            for typ, i, c in self.groups:
                for t in tets.get(typ, ()):
                    for s in blocks(len(i), BLOCK // 8):
                        P = self.X[c[s][:, t]]; self._V[i[s]] += np.abs(np.einsum("ij,ij->i", P[:, 1] - P[:, 0], np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]))) / 6
        return self._V


def _lazy(name):
    """A table as a {ids: force} dict, built when first asked for; from then on the dict counts."""
    def get(self):
        if name not in self._dict:
            *ids, F = self._rows.pop(name); d = defaultdict(lambda: np.zeros(3)); ids = [a.tolist() for a in ids]
            for k, f in zip(ids[0] if len(ids) == 1 else zip(*ids), np.asarray(F, float)): d[k] = d[k] + f if k in d else f.copy()
            self._dict[name] = d
        return self._dict[name]
    return property(get)


class ForceFlow:
    gpf, app, spc, link, body = (_lazy(k) for k in KEYS)

    def __init__(self, xyz, elements, gpf, applied=(), reactions=(), links=(), body=()):
        """
        xyz       {node: (x, y, z)}
        elements  {eid: (type, [nodes], property_id)}
        gpf       iterable of (node, eid, fx, fy, fz)    element forces on nodes
        applied   iterable of (node, fx, fy, fz)         OLOAD
        reactions iterable of (node, fx, fy, fz)         SPCFORCES
        links     iterable of (group, node, fx, fy, fz)  contact pair or MPC/RBE;
                  a group must hold BOTH sides, so that it sums to zero
        body      iterable of (node, fx, fy, fz)         gravity or g-load, if you have it apart
                  from OLOAD; otherwise leave it in `applied` and call mass_load()

        Large models: pass numpy arrays instead, which are used as they are:
        xyz = (ids, coordinates), elements = [(type, eids, connectivity, property ids), ...],
        every force table = (ids..., forces), e.g. gpf = (nodes, eids, forces).

        applied and reactions may have three more columns, mx, my, mz. They tell a rotational
        SPC or an applied torque on the free node of an RBE apart (`turn`).
        """
        self._xyz, self._elements, self._mesh = xyz, elements, None; self._dict = {}
        self._rows, self.turn = {}, {}                            # force tables; {"app" | "spc": {node: moment}}
        for k, r in zip(KEYS, (gpf, applied, reactions, links, body)): self._rows[k], self.turn[k] = _table(r, KEYS[k])

    # ---------- data ----------
    @property
    def xyz(self):
        if not isinstance(self._xyz, dict): self._xyz = dict(zip(self._xyz[0].tolist(), np.asarray(self._xyz[1], float)))
        return self._xyz

    @property
    def elements(self):
        if not isinstance(self._elements, dict):
            self._elements = {e: (t, c, p) for t, E, C, P in self._elements for e, c, p in zip(E.tolist(), C.tolist(), np.broadcast_to(P, len(E)).tolist())}
        return self._elements

    @property
    def mesh(self):
        if self._mesh is None: self._mesh = Mesh(self._xyz, self._elements)
        return self._mesh

    def rows(self, name):
        """A force table as arrays: (ids..., forces)."""
        if name not in self._dict: return self._rows[name]
        d = self._dict[name]; nk = KEYS[name]; k = list(d)
        return (*((np.array(k),) if nk == 1 else (np.array([x[i] for x in k]) for i in range(nk))), np.array(list(d.values()), float).reshape(-1, 3))

    def gpf_blocks(self):
        """GPFORCE in blocks: (node rows, element rows, forces)."""
        n, e, F = self.rows("gpf"); m = self.mesh
        for s in blocks(len(F)): yield m.node(n[s]), m.elem(e[s]), np.asarray(F[s], float)

    def nodal(self, name):
        """app, spc or body summed per node: (node rows, forces)."""
        n, F = self.rows(name); k, i = np.unique(self.mesh.node(n), return_inverse=True)
        return k, add_up(i.ravel(), F, len(k))

    def load(self):
        """Resultant of the applied and mass loads."""
        return sum((np.asarray(self.rows(k)[-1], float).sum(0) for k in ("app", "body")), np.zeros(3))

    # ---------- checks ----------
    def _residual(self):
        r = np.zeros((len(self.mesh.nid), 3))
        for n, _, F in self.gpf_blocks(): r += add_up(n, F, len(r))
        for name in ("app", "spc", "link", "body"): t = self.rows(name); r += add_up(self.mesh.node(t[-2]), t[-1], len(r))
        return r

    def node_residual(self): return dict(zip(self.mesh.nid.tolist(), self._residual()))

    def check(self):
        """Largest imbalance of nodes, elements and links, relative to the load or, if that
        is larger, to the force through the most loaded element. The latter matters for
        self-balancing states (thermal, preload), where load and reactions can be zero."""
        m = self.mesh; norm = lambda a: np.linalg.norm(np.asarray(a, float), axis=1); el = np.zeros((len(m.eid), 3)); inner = np.zeros(len(m.eid))
        for _, e, F in self.gpf_blocks(): el += add_up(e, F, len(el)); inner += np.bincount(e, norm(F) / 2, len(el))
        g, _, L = self.rows("link"); names, g = np.unique(g, return_inverse=True)
        ref = max(*(norm(self.rows(k)[-1]).sum() for k in ("app", "spc", "body")), inner.max(initial=0), 1e-300); out = {}
        for name, ids, d in (("node", m.nid, self._residual()), ("element", m.eid, el), ("link", names, add_up(g.ravel(), L, len(names)))):
            k = int(np.argmax(norm(d))) if len(d) else None; out[name] = (ids[k].item(), float(norm(d[k:k + 1])[0] / ref)) if k is not None else (None, 0.)
        return out

    def links_from_residual(self, node_group):
        """Infer missing contact forces as minus the nodal imbalance.
        node_group: {node: group} for nodes on contact surfaces (one pair each)."""
        r = self.node_residual()
        for n, g in node_group.items():
            if n in r: self.link[g, n] -= r[n]

    def link_resultants(self, side_nodes):
        """Total force on one side of each group. side_nodes: {group: node set}."""
        return {g: sum((f for (h, n), f in self.link.items() if h == g and n in s),
                       np.zeros(3)) for g, s in side_nodes.items()}

    # ---------- mass loads ----------
    def mass_load(self, density, acceleration):
        """Move gravity or a g-load from the applied loads to `body`; returns its resultant.

        OLOAD lists mass loads and surface loads together, but a mass load starts inside the
        material, and so must its flow lines. density = {property_id: mass per volume} or one
        number, in units consistent with the forces (t/mm3 with N and mm/s2); acceleration =
        the way the mass is pushed, e.g. (0, 0, -9810)."""
        m = self.mesh; V = m.V; a = np.asarray(acceleration, float); n = len(m.nid); best = None
        if isinstance(density, dict): u, k = np.unique(m.part, return_inverse=True); mass = np.array([density.get(p, 0.) for p in u.tolist()])[k.ravel()] * V
        else: mass = float(density) * V
        i, F = self.nodal("app"); A = np.zeros((n, 3)); A[i] = F
        for corner in (-1 / 20, 1 / 10, 1 / 36):                      # CTETRA10: consistent, equal and lumped mass
            w = np.zeros(n)
            for typ, e, c in m.groups:
                nc, k = CORNERS.get(typ), c.shape[1]
                if nc is None: continue
                s = np.full(k, 1 / k)
                if (typ, k) == ("CTETRA", 10): s[:4], s[4:] = corner, (1 - 4 * corner) / 6
                for j in range(k): w += np.bincount(c[:, j], mass[e] * s[j], n)
            B = w[:, None] * a; size = np.linalg.norm(B, axis=1); fit = (size > 0) & (np.linalg.norm(A - B, axis=1) < .02 * size)
            if best is None or fit.sum() > best[0].sum(): best = fit, B, size > 0
        fit, B, has = best
        if fit.sum() < .5 * has.sum():
            warnings.warn(f"Only {100 * fit.sum() / max(has.sum(), 1):.0f} % of the nodes carry a load equal to density x acceleration: check units, "
                          "density and sign, or pass the mass load as body=")
        B[fit] = A[fit]; A -= B                                       # exact balance where only mass acts
        for name, x in (("app", A), ("body", B)):
            i = np.flatnonzero(np.any(x != 0, axis=1)); self._dict.pop(name, None); self._rows[name] = (m.nid[i], x[i])
        return B.sum(0)

    def inertia_load(self):
        """For a vibration mode: take what is missing in the balance of each node as its inertia
        force and put it in `body`. Returns the resultant, equal and opposite to the reactions.

        Give the element forces of ONE mode as gpf, its SPC forces as reactions, and its contact
        and MPC/RBE forces as links. Anything left out would be taken for inertia as well. A
        mode has no real amplitude: ff.scaled(100 / np.linalg.norm(resultant)) gives percent."""
        r = self._residual(); size = np.linalg.norm(r, axis=1); i = np.flatnonzero(size > 1e-9 * size.max(initial=0)); n, F = self.rows("body")
        self._dict.pop("body", None); self._rows["body"] = _merge([np.concatenate([n, self.mesh.nid[i]]) if len(F) else self.mesh.nid[i]], np.vstack([F, -r[i]]))
        return self.rows("body")[1].sum(0)

    # ---------- load steps and sections ----------
    def _new(self, xyz=None, elements=None):
        out = ForceFlow(self._xyz if xyz is None else xyz, self._elements if elements is None else elements, ())
        if xyz is None and elements is None: out._mesh = self.mesh
        return out

    def scaled(self, a):
        """The same force pattern with every force multiplied by a."""
        out = self._new()
        for name in KEYS: *ids, F = self.rows(name); out._rows[name] = (*ids, a * F); out.turn[name] = {n: a * M for n, M in self.turn[name].items()}
        return out

    def only(self, parts):
        """The model cut down to some property ids. What the rest does to them stays as one-sided
        links: contact and RBE groups under their own name, a shared mesh as "part <property_id>"."""
        m = self.mesh; keep = np.isin(m.part, list(parts)); inside, solid = np.zeros(len(m.nid), bool), np.zeros(len(m.nid), bool)
        if not keep.any(): raise ValueError(f"No elements with property id {list(parts)}")
        for _, i, c in m.groups: solid[c] = True; inside[c[keep[i]]] = True
        out = ForceFlow((m.nid, m.X), [(t, m.eid[i[keep[i]]], m.nid[c[keep[i]]], m.part[i[keep[i]]]) for t, i, c in m.groups if keep[i].any()], ()); got, cut = [], []
        for n, e, F in self.gpf_blocks():
            k = keep[e]; got.append((m.nid[n[k]], m.eid[e[k]], F[k])); k = ~k & inside[n]; cut.append((m.part[e[k]], m.nid[n[k]], F[k]))
        out._rows["gpf"] = tuple(np.concatenate(x) for x in zip(*got)); g, n, F = self.rows("link"); r = m.node(n)
        k = np.isin(g, np.unique(g[inside[r]])) & (inside[r] | ~solid[r]); links = [(str(a), b, f) for a, b, f in zip(g[k], n[k], F[k])]; free = np.zeros(len(m.nid), bool); free[r[k]] = True
        p, q, G = (np.concatenate(x) for x in zip(*cut)); links += [(f"part {a}", b, f) for a, b, f in zip(p, q, G)]; out._rows["link"] = _table([(a, b, *f) for a, b, f in links], 2)[0]
        for name in ("app", "spc", "body"):
            n, F = self.rows(name); r = m.node(n); k = inside[r] | free[r]; out._rows[name] = (n[k], F[k]); use = set(m.nid[inside | free].tolist()); out.turn[name] = {a: M for a, M in self.turn[name].items() if a in use}
        return out

    def minus(self, base):
        """Force CHANGE from an earlier state (e.g. preload only) to this one.
        Node force balance stays exact; geometry is taken from this state, so
        displacements between the two states should be small. Elements that exist in
        only one of the two (a rib added or removed) are allowed, provided the rest
        of the mesh keeps its node and element numbers."""
        if self.mesh is base.mesh or self._elements is base._elements or (np.array_equal(self.mesh.nid, base.mesh.nid) and np.array_equal(self.mesh.eid, base.mesh.eid) and len(self.mesh.groups) == len(base.mesh.groups)
                and all(np.array_equal(a[2], b[2]) for a, b in zip(self.mesh.groups, base.mesh.groups))): out = self._new()
        else:
            for e in self.elements.keys() & base.elements.keys():
                if list(self.elements[e][1]) != list(base.elements[e][1]):
                    raise ValueError(f"Element {e} has different nodes in the two models: remeshed designs cannot be subtracted")
            out = self._new({**base.xyz, **self.xyz}, {**base.elements, **self.elements})
        for name in KEYS:
            (*i, F), (*j, G) = self.rows(name), base.rows(name)
            if not len(G): out._rows[name] = (*i, F)
            elif len(F) == len(G) and all(np.array_equal(a, b) for a, b in zip(i, j)): out._rows[name] = (*i, F - G)      # same table layout in both steps
            else: out._rows[name] = _merge([np.concatenate(x) if len(F) else x[1] for x in zip(i, j)], np.vstack([F, -G]))
            t, u = self.turn[name], base.turn[name]; out.turn[name] = {n: t.get(n, 0) - u.get(n, np.zeros(3)) for n in t.keys() | u.keys()}
        return out

    def section(self, point, normal, elements=None):
        """Force and moment through a cut: {force, moment, axial, shear, nodes}.
        elements limits the cut to one rib, wall or bolt (default: all). The cut
        follows element faces nearest the plane, so no stress is interpolated.
        force = what the +normal side exerts on the other side; axial > 0 is
        tension. moment is about `point`. Parts that only touch at the plane share
        no nodes, so use link_resultants there. Put cuts away from applied loads,
        supports and contact, which must not act on the cut nodes."""
        p = np.asarray(point, float); d = np.asarray(normal, float); d = d / np.linalg.norm(d); m = self.mesh
        use = np.ones(len(m.eid), bool)
        if elements is not None: use[:] = False; use[m.elem(np.array(list(elements)))] = True
        plus = (m.cen - p) @ d > 0; hi, lo = np.zeros(len(m.nid), bool), np.zeros(len(m.nid), bool)
        for _, i, c in m.groups: hi[c[use[i] & plus[i]]] = True; lo[c[use[i] & ~plus[i]]] = True
        cut = hi & lo; F, M = np.zeros(3), np.zeros(3)
        if not cut.any(): raise ValueError("The plane does not cut the selected elements")
        for n, e, f in self.gpf_blocks():
            k = np.flatnonzero(cut[n]); k = k[use[e[k]] & plus[e[k]]]; F += f[k].sum(0); M += np.cross(m.X[n[k]] - p, f[k]).sum(0)
        ax = float(F @ d)
        return dict(force=F, moment=M, axial=ax, shear=float(np.linalg.norm(F - ax * d)), nodes=int(cut.sum()))

    # ---------- flow graph ----------
    def flow(self, direction, tol=1e-9):
        """Directed edges {(u, v): force}. Vertices: ('n',id) ('e',id) 'LOAD' 'SUPPORT'."""
        d = np.asarray(direction, float); d = d / np.linalg.norm(d)
        E = defaultdict(float)
        def add(u, v, q):
            if q > 0: E[u, v] += q
            elif q < 0: E[v, u] -= q
        for (n, e), f in self.gpf.items(): add(("e", e), ("n", n), f @ d)
        for src in (self.app, self.body):
            for n, f in src.items(): add("LOAD", ("n", n), f @ d)
        for n, f in self.spc.items(): add("SUPPORT", ("n", n), f @ d)
        groups = defaultdict(list)
        for (g, n), f in self.link.items(): groups[g].append((n, f @ d))
        for items in groups.values():
            for a, b, q in self._match(items): add(("n", a), ("n", b), q)
        top = max(E.values(), default=0)
        return {k: q for k, q in E.items() if q > tol * top}

    def _match(self, items, iters=200):
        """Pair force givers with receivers in a link, favouring close nodes.
        Totals per node are kept; the split between neighbours is an estimate."""
        give = [(n, -q) for n, q in items if q < 0]
        take = [(n, q) for n, q in items if q > 0]
        if not give or not take: return
        a, b = np.array([q for _, q in give]), np.array([q for _, q in take])
        b = b * a.sum() / b.sum()
        X = np.array([self.xyz[n] for n, _ in give])
        Y = np.array([self.xyz[n] for n, _ in take])
        D2 = ((X[:, None] - Y[None]) ** 2).sum(-1)
        h2 = max(np.median(D2.min(1)), np.median(D2.min(0)), 1e-6 * D2.max(), 1e-30)
        W = 1.0 / (D2 / h2 + 0.05) ** 3
        for _ in range(iters):
            W *= (a / W.sum(1))[:, None]
            W *= b / W.sum(0)
        for i, j in zip(*np.nonzero(W > 1e-6 * a.max())):
            yield give[i][0], take[j][0], W[i, j]

    @staticmethod
    def throughput(E):
        """Force passing through each vertex."""
        i, o = defaultdict(float), defaultdict(float)
        for (u, v), q in E.items(): o[u] += q; i[v] += q
        return {k: max(i[k], o[k]) for k in set(i) | set(o)}

    @staticmethod
    def paths(E, count=10, source="LOAD", sink="SUPPORT"):
        """Strongest paths, by repeatedly removing the widest one: [(force, [vertices])]."""
        nbr = defaultdict(dict)
        for (u, v), q in E.items(): nbr[u][v] = q
        found = []
        for _ in range(count):
            best, prev, heap, k = {source: np.inf}, {}, [(-np.inf, 0, source)], 0
            while heap:
                w, _, u = heapq.heappop(heap); w = -w
                if u == sink: break
                if w < best[u]: continue
                for v, q in nbr[u].items():
                    c = min(w, q)
                    if c > best.get(v, 0):
                        best[v], prev[v] = c, u
                        k += 1; heapq.heappush(heap, (-c, k, v))
            if sink not in prev: break
            path = [sink]
            while path[-1] != source: path.append(prev[path[-1]])
            path.reverse(); w = best[sink]
            for u, v in zip(path, path[1:]):
                nbr[u][v] -= w
                if nbr[u][v] <= 1e-12 * w: del nbr[u][v]
            found.append((w, path))
        return found

    def element_vectors(self, direction):
        """Volume-integrated flow vector per element (force x length).
        Divide by element volume for a flux in stress units."""
        return dict(zip(self.mesh.eid.tolist(), self._element_vectors(direction)))

    def _element_vectors(self, direction, each=None):
        """direction: a vector, or a function (node rows, forces) -> what flows. each: the same with element rows."""
        m = self.mesh; J = np.zeros((len(m.eid), 3))
        if each is None and not callable(direction): d = np.asarray(direction, float); d = d / np.linalg.norm(d); direction = lambda n, f: f @ d
        for n, e, f in self.gpf_blocks(): J += add_up(e, (m.X[n] - m.cen[e]) * (each(n, e, f) if each else direction(n, f))[:, None], len(J))
        return J

    def volumes(self):
        """{element: volume} of the solid elements."""
        m = self.mesh; solid = np.concatenate([i for t, i, _ in m.groups if t in CORNERS] or [np.zeros(0, int)])
        return dict(zip(m.eid[solid].tolist(), m.V[solid].tolist()))

    def flux(self, direction, volumes=None):
        """Flux J/V in stress units: ({element: vector}, {node: volume-weighted mean}).
        Pass volumes {eid: V} for shells/beams (area x thickness, length x area);
        only their membrane/axial part is represented."""
        V = {**self.volumes(), **(volumes or {})}
        J = {e: j for e, j in self.element_vectors(direction).items() if V.get(e, 0) > 0}
        num, den = defaultdict(lambda: np.zeros(3)), defaultdict(float)
        for e, j in J.items():
            for n in self.elements[e][1]: num[n] += j; den[n] += V[e]
        return {e: j / V[e] for e, j in J.items()}, {n: num[n] / den[n] for n in num}

    # ---------- ParaView ----------
    def write_vtk(self, stem, direction, n_paths=20, volumes=None):
        """Writes <stem>_mesh.vtk (cell and point vectors "flux") and
        <stem>_paths.vtk; returns the paths."""
        E = self.flow(direction); T = self.throughput(E)
        Fe, Fn = self.flux(direction, volumes)
        ids = list(self.xyz); ix = {n: i for i, n in enumerate(ids)}
        kinds = {("CTETRA", 4): 10, ("CTETRA", 10): 24, ("CHEXA", 8): 12, ("CHEXA", 20): 25,
                 ("CPENTA", 6): 13, ("CQUAD4", 4): 9, ("CTRIA3", 3): 5,
                 ("CBAR", 2): 3, ("CBEAM", 2): 3}
        cells, types = [], []
        for typ, nn, _ in self.elements.values():
            if (typ, len(nn)) == ("CHEXA", 20):      # Nastran -> VTK midside order
                nn = list(nn[:12]) + list(nn[16:]) + list(nn[12:16])
            cells.append([ix[n] for n in nn]); types.append(kinds.get((typ, len(nn)), 2))
        def head(f, pts):
            f.write("# vtk DataFile Version 3.0\nforce flow\nASCII\nDATASET UNSTRUCTURED_GRID\n")
            f.write(f"POINTS {len(pts)} double\n")
            for p in pts: f.write("%.9g %.9g %.9g\n" % tuple(p))
        def topo(f, cells, types):
            f.write(f"CELLS {len(cells)} {sum(len(c)+1 for c in cells)}\n")
            for c in cells: f.write(f"{len(c)} {' '.join(map(str, c))}\n")
            f.write(f"CELL_TYPES {len(types)}\n" + "\n".join(map(str, types)) + "\n")
            f.write(f"CELL_DATA {len(cells)}\n")
        with open(f"{stem}_mesh.vtk", "w") as f:
            head(f, [self.xyz[n] for n in ids]); topo(f, cells, types)
            f.write("SCALARS throughput double 1\nLOOKUP_TABLE default\n")
            for e in self.elements: f.write("%.9g\n" % T.get(("e", e), 0))
            f.write("VECTORS flux double\n")
            for e in self.elements: f.write("%.9g %.9g %.9g\n" % tuple(Fe.get(e, np.zeros(3))))
            f.write(f"POINT_DATA {len(ids)}\nVECTORS flux double\n")
            for n in ids: f.write("%.9g %.9g %.9g\n" % tuple(Fn.get(n, np.zeros(3))))
        P = self.paths(E, n_paths); pts, lines = [], []
        for _, p in P:
            s = len(pts)
            for v in p[1:-1]:
                pts.append(self.xyz[v[1]] if v[0] == "n" else
                           np.mean([self.xyz[m] for m in self.elements[v[1]][1]], axis=0))
            lines.append(list(range(s, len(pts))))
        with open(f"{stem}_paths.vtk", "w") as f:
            head(f, pts); topo(f, lines, [4] * len(lines))
            f.write("SCALARS force double 1\nLOOKUP_TABLE default\n")
            for w, _ in P: f.write("%.9g\n" % w)
        return P
