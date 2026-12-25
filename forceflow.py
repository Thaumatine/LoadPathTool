"""Force-flow load paths from nodal forces (e.g. SOL 601 GPFORCE + contact forces).

Valid for any converged STATIC state (contact, friction, plasticity, large
displacement): it uses only equilibrium. All forces must be the force acting ON
the node, in the BASIC coordinate system, all at the same load step. In large
displacement, pass deformed coordinates.

For a unit direction d, q = f.d is treated as a flow. It is conserved at every
node, element and connector, so it can be followed from load to support.
Moments (shell/beam rotations) are not traced.
"""
from collections import defaultdict
import heapq
import numpy as np


class ForceFlow:
    def __init__(self, xyz, elements, gpf, applied=(), reactions=(), links=()):
        """
        xyz       {node: (x, y, z)}
        elements  {eid: (type, [nodes], property_id)}
        gpf       iterable of (node, eid, fx, fy, fz)    element forces on nodes
        applied   iterable of (node, fx, fy, fz)         OLOAD
        reactions iterable of (node, fx, fy, fz)         SPCFORCES
        links     iterable of (group, node, fx, fy, fz)  contact pair or MPC/RBE;
                  a group must hold BOTH sides, so that it sums to zero
        """
        self.xyz = {n: np.asarray(x, float) for n, x in xyz.items()}
        self.elements = elements
        zero = lambda: np.zeros(3)
        self.gpf, self.app = defaultdict(zero), defaultdict(zero)
        self.spc, self.link = defaultdict(zero), defaultdict(zero)
        for n, e, *f in gpf: self.gpf[n, e] += f
        for n, *f in applied: self.app[n] += f
        for n, *f in reactions: self.spc[n] += f
        for g, n, *f in links: self.link[g, n] += f

    # ---------- checks ----------
    def node_residual(self):
        r = defaultdict(lambda: np.zeros(3))
        for (n, _), f in self.gpf.items(): r[n] += f
        for (_, n), f in self.link.items(): r[n] += f
        for src in (self.app, self.spc):
            for n, f in src.items(): r[n] += f
        return dict(r)

    def check(self):
        """Largest imbalance of nodes, elements and links, relative to the load."""
        el, gr = defaultdict(lambda: np.zeros(3)), defaultdict(lambda: np.zeros(3))
        for (_, e), f in self.gpf.items(): el[e] += f
        for (g, _), f in self.link.items(): gr[g] += f
        ref = max(sum(np.linalg.norm(f) for f in self.app.values()),
                  sum(np.linalg.norm(f) for f in self.spc.values()), 1e-300)
        out = {}
        for name, d in (("node", self.node_residual()), ("element", el), ("link", gr)):
            k = max(d, key=lambda i: np.linalg.norm(d[i]), default=None)
            out[name] = (k, float(np.linalg.norm(d[k]) / ref) if k is not None else 0.0)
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

    # ---------- load steps and sections ----------
    def scaled(self, a):
        """The same force pattern with every force multiplied by a."""
        out = ForceFlow(self.xyz, self.elements, ())
        for name in ("gpf", "app", "spc", "link"):
            getattr(out, name).update({k: a * f for k, f in getattr(self, name).items()})
        return out

    def minus(self, base):
        """Force CHANGE from an earlier state (e.g. preload only) to this one.
        Node force balance stays exact; geometry is taken from this state, so
        displacements between the two states should be small. Elements that exist in
        only one of the two (a rib added or removed) are allowed, provided the rest
        of the mesh keeps its node and element numbers."""
        for e in set(self.elements) & set(base.elements):
            if list(self.elements[e][1]) != list(base.elements[e][1]):
                raise ValueError(f"Element {e} has different nodes in the two models: remeshed designs cannot be subtracted")
        out = ForceFlow({**base.xyz, **self.xyz}, {**base.elements, **self.elements}, ())
        for name in ("gpf", "app", "spc", "link"):
            a, b, c = getattr(self, name), getattr(base, name), getattr(out, name)
            for k in set(a) | set(b):
                c[k] = a.get(k, np.zeros(3)) - b.get(k, np.zeros(3))
        return out

    def section(self, point, normal, elements=None):
        """Force and moment through a cut: {force, moment, axial, shear, nodes}.
        elements limits the cut to one rib, wall or bolt (default: all). The cut
        follows element faces nearest the plane, so no stress is interpolated.
        force = what the +normal side exerts on the other side; axial > 0 is
        tension. moment is about `point`. Parts that only touch at the plane share
        no nodes, so use link_resultants there. Put cuts away from applied loads,
        supports and contact, which must not act on the cut nodes."""
        p = np.asarray(point, float); m = np.asarray(normal, float); m = m / np.linalg.norm(m)
        side = {}
        for e in (self.elements if elements is None else elements):
            c = np.mean([self.xyz[n] for n in self.elements[e][1]], axis=0)
            side[e] = (c - p) @ m > 0
        plus = {n for e, s in side.items() if s for n in self.elements[e][1]}
        cut = plus & {n for e, s in side.items() if not s for n in self.elements[e][1]}
        if not cut: raise ValueError("The plane does not cut the selected elements")
        F, M = np.zeros(3), np.zeros(3)
        for (n, e), f in self.gpf.items():
            if n in cut and side.get(e):
                F += f; M += np.cross(self.xyz[n] - p, f)
        ax = float(F @ m)
        return dict(force=F, moment=M, axial=ax,
                    shear=float(np.linalg.norm(F - ax * m)), nodes=len(cut))

    # ---------- flow graph ----------
    def flow(self, direction, tol=1e-9):
        """Directed edges {(u, v): force}. Vertices: ('n',id) ('e',id) 'LOAD' 'SUPPORT'."""
        d = np.asarray(direction, float); d = d / np.linalg.norm(d)
        E = defaultdict(float)
        def add(u, v, q):
            if q > 0: E[u, v] += q
            elif q < 0: E[v, u] -= q
        for (n, e), f in self.gpf.items(): add(("e", e), ("n", n), f @ d)
        for n, f in self.app.items(): add("LOAD", ("n", n), f @ d)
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
        d = np.asarray(direction, float); d = d / np.linalg.norm(d)
        J = defaultdict(lambda: np.zeros(3))
        for (n, e), f in self.gpf.items():
            c = np.mean([self.xyz[m] for m in self.elements[e][1]], axis=0)
            J[e] += (self.xyz[n] - c) * (f @ d)
        return dict(J)

    def volumes(self):
        """Volumes of solid elements from corner nodes (curved edges ignored)."""
        tets = {"CTETRA": [(0, 1, 2, 3)], "CPENTA": [(0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)],
                "CHEXA": [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6),
                          (0, 4, 5, 6), (0, 5, 1, 6)]}
        out = {}
        for e, (typ, nn, _) in self.elements.items():
            if typ in tets:
                X = [self.xyz[n] for n in nn]
                out[e] = sum(abs(np.dot(X[b] - X[a], np.cross(X[c] - X[a], X[d] - X[a]))) / 6
                             for a, b, c, d in tets[typ])
        return out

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
