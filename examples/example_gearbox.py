"""Gearbox example: horizontal shaft - bevel gears - vertical shaft - bevel gears - horizontal shaft.

Set up the way such drives are often modelled: equal and opposite tooth forces on the two gears of
each mesh, bearings that hold radially (one of each pair also axially), and rotation held at the far
end of both horizontal shafts through an RBE2 with a rotational SPC. CHEXA, linear, mm, N.

    python example_gearbox.py        torque and force flow in one picture (gearbox.png)
"""
import numpy as np
import scipy.sparse as sp
try: from pypardiso import spsolve
except ImportError: from scipy.sparse.linalg import spsolve
from forceflow import ForceFlow
from example_indeterminate import S, C_, hex8i

T1, H, ALPHA, KB = 50e3, 170., np.radians(20), 1e6               # input torque (Nmm), height, pressure angle, bearing stiffness per node (N/mm)
A1, R1, A3, R3 = 40., 24., 26., 48.                              # cone distances and mean radii of the two bevel pairs
SHAFTS = {1: "input shaft", 2: "vertical shaft", 3: "output shaft"}; HOUSING = 4
AXIS = {1: ((0., 0, 0), (-1., 0, 0), (0., 0, 1)), 2: ((0., 0, 0), (0., 0, 1), (-1., 0, 0)), 3: ((0., 0, H), (1., 0, 0), (0., 0, -1))}      # origin, axis, towards the mating gear
# length from .. to, radius, gears (from, to, slope of the pitch cone, apex), bearings (from, to, holds axially)
F1, F3 = 7., 4.; G2, G4 = F1 * R1 / A1, F3 * R3 / A3
SPEC = {1: ((A1 - F1, 150.), 10., [(A1 - F1, A1 + F1, lambda s: s * R1 / A1)], [(62., 74., False), (112., 124., True)]),
        2: ((R1 - G2, H - R3 + G4), 12., [(R1 - G2, R1 + G2, lambda s: s * A1 / R1), (H - R3 - G4, H - R3 + G4, lambda s: (H - s) * A3 / R3)], [(46., 56., False), (84., 94., True)]),
        3: ((A3 - F3, 160.), 14., [(A3 - F3, A3 + F3, lambda s: s * R3 / A3)], [(50., 62., False), (108., 120., True)])}


class Gearbox:
    def __init__(self, m=2, rings=1, step=6., springs=False, block=None):
        """m = elements along half a core side, rings = element layers from core to shaft surface, step = length of an element.
        springs: bearings as RBE3 - CBUSH - RBE3 instead of contact between shaft and housing."""
        self.springs = springs; self.ties, self.extra = [], {}    # see example_drive.py
        self.xyz, self.els, self.key, self.pairs, self.fix = {}, {}, {}, [], set(); nt = 8 * m; self.nt = nt; self.loads = {}
        side = [(m, j) for j in range(-m, m)] + [(-j, m) for j in range(-m, m)] + [(-m, -j) for j in range(-m, m)] + [(j, -m) for j in range(-m, m)]      # core boundary, counter-clockwise
        shift = side.index((m, 0)); side = side[shift:] + side[:shift]
        for part, ((s0, s1), rs, gears, bearings) in SPEC.items():
            o, a, b = (np.array(x) for x in AXIS[part]); c = np.cross(a, b); cuts = sorted({s0, s1, *(x for g in gears for x in g[:2]), *(x for g in bearings for x in g[:2])})
            st = np.unique(np.concatenate([np.linspace(p, q, max(1, round((q - p) / step)) + 1) for p, q in zip(cuts, cuts[1:])]))
            def node(tag, p):
                if tag not in self.key: self.key[tag] = len(self.key) + 1; self.xyz[self.key[tag]] = o + p[0] * a + p[1] * b + p[2] * c
                return self.key[tag]
            def core(k, i, j):
                u, v = i / m, j / m; h = .52 * rs; return node((part, k, "c", i, j), (st[k], h * u * (1 - .15 * v * v), h * v * (1 - .15 * u * u)))
            def ring(k, r, t, own=part):                          # r = 0 core boundary .. rings: shaft surface; then gear or bearing block
                t %= nt; i, j = side[t]
                if r == 0: return core(k, i, j)
                th = 2 * np.pi * t / nt; e = np.array([np.cos(th), np.sin(th)]); h = .52 * rs * np.array([i / m * (1 - .15 * (j / m) ** 2), j / m * (1 - .15 * (i / m) ** 2)])
                if r <= rings: p = h + (rs * e - h) * r / rings
                elif own == part: g = next(g for g in gears if g[0] - 1e-9 <= st[k] <= g[1] + 1e-9); q = (r - rings) / (rings + 1); p = e * (rs + (g[2](st[k]) - rs) * q)
                else: q = (r - rings) / (rings + 1); p = e * rs * (1 - q) + q * (block or 2.1 * rs) * e / max(abs(e))
                return node((own, part, k, r if own == part or r > rings else rings, t), (st[k], *p))
            add = lambda pid, q: self.els.__setitem__(len(self.els) + 1, ("CHEXA", q, pid))
            for k in range(len(st) - 1):
                mid = (st[k] + st[k + 1]) / 2
                for i in range(-m, m):
                    for j in range(-m, m): add(part, [core(k, *x) for x in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))] + [core(k + 1, *x) for x in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))])
                n = rings + (rings + 1) * any(g[0] < mid < g[1] for g in gears); quad = lambda r, t: ((r, t), (r + 1, t), (r + 1, t + 1), (r, t + 1))
                for r in range(n):
                    for t in range(nt): add(part, [ring(k, *x) for x in quad(r, t)] + [ring(k + 1, *x) for x in quad(r, t)])
                if any(g[0] < mid < g[1] for g in bearings):
                    for r in range(rings, 2 * rings + 1):
                        for t in range(nt): add(HOUSING, [ring(k, *x, own=HOUSING) for x in quad(r, t)] + [ring(k + 1, *x, own=HOUSING) for x in quad(r, t)])
            for i, (p, q, axial) in enumerate(bearings):
                for k in np.flatnonzero((st > p - 1e-9) & (st < q + 1e-9)):
                    for t in range(nt):
                        th = 2 * np.pi * t / nt; self.pairs.append((f"{SHAFTS[part]}, bearing {i + 1}", ring(k, rings, t), ring(k, rings, t, own=HOUSING), np.cos(th) * b + np.sin(th) * c, a if axial else None))
                        self.fix.add(ring(k, 2 * rings + 1, t, own=HOUSING))
            rim = lambda g, t: [ring(k, 2 * rings + 1, t) for k in np.flatnonzero((st > g[0] - 1e-9) & (st < g[1] + 1e-9))]
            self.loads[part] = [rim(g, nt // 2 if part == 2 and i == 1 else 0) for i, g in enumerate(gears)]
            if part != 2:                                         # free node of the RBE2 at the far end
                end = len(st) - 1; self.key[part, "rbe"] = len(self.key) + 1; self.xyz[self.key[part, "rbe"]] = o + (st[-1] + 8) * a
                self.rbe = getattr(self, "rbe", {}); self.rbe[part] = (self.key[part, "rbe"], [core(end, i, j) for i in range(-m, m + 1) for j in range(-m, m + 1)] + [ring(end, r, t) for r in range(1, rings + 1) for t in range(nt)])

    def many_parts(self):
        """Give gears, bearing races and bearing blocks their own property ids, and add bolts and a cover that
        carry nothing: about 40 parts, as in a real gearbox. Call before solve(). Returns {id: name}."""
        name = {}; ids = {}
        def pid(text): return ids.setdefault(text, 100 + len(ids))
        for e, (typ, nn, p) in list(self.els.items()):
            x = np.mean([self.xyz[n] for n in nn], 0); own = p if p != HOUSING else min(SHAFTS, key=lambda q: (np.linalg.norm(np.cross(x - AXIS[q][0], AXIS[q][1])) > 2.2 * SPEC[q][1] * 1.42, not any(b[0] < (x - AXIS[q][0]) @ np.array(AXIS[q][1]) < b[1] for b in SPEC[q][3])))
            o, a, _ = (np.array(v) for v in AXIS[own]); s = (x - o) @ a; rel = max(np.linalg.norm(np.cross(np.array(self.xyz[n]) - o, a)) for n in nn) / SPEC[own][1]
            if p != HOUSING: text = SHAFTS[p] if rel < 1.01 else f"{SHAFTS[p]}, gear {1 + next(i for i, g in enumerate(SPEC[p][2]) if g[0] < s < g[1])}"
            else: b = 1 + next(i for i, g in enumerate(SPEC[own][3]) if g[0] < s < g[1]); q = [n for n in nn]; r = min(np.linalg.norm(np.cross(np.array(self.xyz[n]) - o, a)) for n in q) / SPEC[own][1]; text = f"{SHAFTS[own]}, bearing {b}, " + ("inner race" if r < 1.01 else "outer race" if r < 1.6 else "block")
            self.els[e] = (typ, nn, pid(text))
        def box(lo, hi, text):
            q = [np.where((S[i] + 1) / 2 > .5, hi, lo) for i in range(8)]; n = []
            for x in q: self.key[text, len(self.key)] = len(self.key) + 1; k = len(self.key); self.xyz[k] = np.array(x, float); self.fix.add(k); n.append(k)
            self.els[len(self.els) + 1] = ("CHEXA", n, pid(text))
        for i in range(14): c = np.array([-150 + 24. * i, 62, 0 if i % 2 else 170]); box(c - [3, 12, 3], c + [3, 12, 3], f"bolt {i + 1}")
        lo, hi, t = np.array([-175., -75, -45]), np.array([190., 75, 240]), 5.
        for k in range(3):
            for side in (0, 1): a, b = lo.copy(), hi.copy(); (b if side == 0 else a)[k] = lo[k] + t if side == 0 else hi[k] - t; box(a, b, "cover")
        return {v: k for k, v in ids.items()}

    def forces(self):
        """{node: force}: tooth forces, equal and opposite in each mesh, in equilibrium on the vertical shaft."""
        F = {}; ft = T1 / R1
        for (p, i), (q, j), ft, delta, out in (((1, 0), (2, 0), ft, np.arctan2(R1, A1), -1), ((3, 0), (2, 1), ft * A1 / A3, np.arctan2(R3, A3), 1)):
            n = np.array([out * np.sin(delta), 0, -np.cos(delta) if p == 1 else np.cos(delta)]); f = ft * (np.array([0, 1., 0]) + np.tan(ALPHA) * n)
            for part, k, v in ((p, i, f), (q, j, -f)):
                for x in self.loads[part][k]: F[x] = F.get(x, 0) + v / len(self.loads[part][k])
        for n, f in self.extra.items(): F[n] = F.get(n, 0) + np.array(f, float)
        return F

    def solve(self):
        n = len(self.xyz); X = np.array([self.xyz[i + 1] for i in range(n)]); C = C_("steel"); conn = np.array([e[1] for e in self.els.values()]) - 1; dof = (3 * conn[:, :, None] + np.arange(3)).reshape(len(conn), 24)
        KE = np.array([hex8i(X[c], C) for c in conn]); K = sp.csr_matrix((KE.ravel(), (np.repeat(dof, 24, 1).ravel(), np.tile(dof, (1, 24)).ravel())), (3 * n, 3 * n)); r, c, v = [], [], []
        def spring(a, b, d, k):
            D = k * np.outer(d, d).ravel(); I, J = np.repeat(np.arange(3), 3), np.tile(np.arange(3), 3)
            for p, q, s in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)): r.append(3 * p + I); c.append(3 * q + J); v.append(s * D)
        rows_ = {}
        for x in self.pairs: rows_.setdefault(x[0], []).append(x)
        if self.springs:                                          # mean displacement of the shaft seat against that of the bore
            for x in rows_.values():
                W = np.zeros((3 * n, 3)); ax = next((np.array(r_[4]) for r_ in x if r_[4] is not None), np.zeros(3)); axis = np.cross(x[0][3], x[2][3]); axis /= np.linalg.norm(axis)
                for r_ in x:
                    for j in range(3): W[3 * r_[1] - 3 + j, j] += 1 / len(x); W[3 * r_[2] - 3 + j, j] -= 1 / len(x)
                D = 20 * KB * (np.eye(3) - np.outer(axis, axis) + np.outer(ax, ax)); k = np.flatnonzero(W.any(1)); B = W[k] @ D @ W[k].T; r.append(np.repeat(k, len(k))); c.append(np.tile(k, len(k))); v.append(B.ravel()); x.append((W, D))
        for _, a, b, rad, ax in [] if self.springs else self.pairs:
            spring(a - 1, b - 1, rad, KB)
            if ax is not None: spring(a - 1, b - 1, np.array(ax), KB / 4)
        for _, a, nodes, w in self.ties:                          # node a held to a point between other nodes
            k, z = np.array([a, *nodes]) - 1, np.array([1., *-w]); B = KB * np.outer(z, z)
            for j in range(3): d = 3 * k + j; r.append(np.repeat(d, len(d))); c.append(np.tile(d, len(d))); v.append(B.ravel())
        K = K + sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), K.shape); F = np.zeros((n, 3))
        for i, f in self.forces().items(): F[i - 1] += f
        slave = {}                                                # RBE2: end face follows the free node; its rotation about the shaft is held
        for ref, nodes in self.rbe.values():
            for x in nodes: slave[x - 1] = ref - 1
        rot = {ref - 1: n + i for i, (ref, _) in enumerate(self.rbe.values())}; fixed = [3 * (i - 1) + j for i in self.fix for j in range(3)]; big = 3 * (n + len(rot)); rows, cols, vals = [], [], []
        for i in range(n):
            if i not in slave: rows += [3 * i, 3 * i + 1, 3 * i + 2]; cols += [3 * i, 3 * i + 1, 3 * i + 2]; vals += [1.] * 3; continue
            q = slave[i]; d = X[i] - X[q]; B = np.array([[0, d[2], -d[1]], [-d[2], 0, d[0]], [d[1], -d[0], 0]])
            for j in range(3): rows += [3 * i + j] * 4; cols += [3 * q + j, *(3 * rot[q] + np.arange(3))]; vals += [1., *B[j]]
        A = sp.csr_matrix((vals, (rows, cols)), (3 * n, big)); fixed += [3 * i + j for i in slave for j in range(3)] + [3 * x for x in rot.values()]      # RotX of both free nodes
        free = np.setdiff1d(np.arange(big), fixed); Kr = (A.T @ K @ A).tocsr(); near = np.argmin(np.linalg.norm(X - [12, 0, 70], axis=1)); Kr[3 * near + 1, 3 * near + 1] += 1.      # 1 N/mm: the vertical shaft would turn freely
        z = np.zeros(big); z[free] = spsolve(Kr[free][:, free].tocsr(), (A.T @ F.ravel())[free]); u = A @ z; self.u = u.reshape(-1, 3)
        f = -np.einsum("eij,ej->ei", KE, u[dof]).reshape(-1, 8, 3); gpf = [(int(conn[e, j]) + 1, e + 1, *f[e, j]) for e in range(len(conn)) for j in range(8)]; el = np.zeros((n, 3)); np.add.at(el, conn, f); links = []
        for g, x in rows_.items() if self.springs else ():
            W, D = x.pop(); q = D @ (W.T @ u); s, h = len(self.xyz) + 1, len(self.xyz) + 2; self.xyz[s] = self.xyz[h] = np.mean([X[r_[1] - 1] for r_ in x], 0)      # force on the housing
            for r_ in x: links += [(g + ", shaft RBE", r_[1], *-q / len(x)), (g + ", housing RBE", r_[2], *q / len(x))]; el[r_[1] - 1] -= q / len(x); el[r_[2] - 1] += q / len(x)
            links += [(g + ", shaft RBE", s, *q), (g + ", housing RBE", h, *-q)]; self.els[len(self.els) + 1] = ("CBUSH", [s, h], 5); gpf += [(s, len(self.els), *-q), (h, len(self.els), *q)]
        for g, a, b, rad, ax in [] if self.springs else self.pairs:
            w = self.u[b - 1] - self.u[a - 1]; q = KB * rad * (rad @ w) + (KB / 4 * np.array(ax) * (np.array(ax) @ w) if ax is not None else 0); links += [(g, a, *q), (g, b, *-q)]; el[a - 1] += q; el[b - 1] -= q
        for g, a, nodes, w in self.ties:
            q = KB * (w @ self.u[np.array(nodes) - 1] - self.u[a - 1]); links += [(g, a, *q)] + [(g, b, *(-x * q)) for b, x in zip(nodes, w) if x > 0]; el[a - 1] += q; el[np.array(nodes) - 1] -= np.outer(w, q)
        spc = [(i, *-el[i - 1]) for i in self.fix]
        for p, (ref, nodes) in self.rbe.items():
            q = -el[np.array(nodes) - 1]; M = np.cross(X[np.array(nodes) - 1] - X[ref - 1], q).sum(0); links += [(f"{SHAFTS[p]}, RBE", x, *y) for x, y in zip(nodes, q)] + [(f"{SHAFTS[p]}, RBE", ref, *-q.sum(0))]
            spc.append((ref, 0., 0., 0., *M))                     # only a moment, as from a rotational SPC
        return ForceFlow(self.xyz, self.els, gpf, [(i, *f) for i, f in self.forces().items()], spc, links)


if __name__ == "__main__":
    import pyvista as pv
    from forceflow_view import view, view_torque
    f = Gearbox(m=3, rings=2, step=4.).solve(); print(len(f.elements), "elements", f.check()); cam = [(-370, -550, 285), (0, 0, 84), (0, 0, 1)]
    p = pv.Plotter(off_screen=True, shape=(1, 3), window_size=(2700, 1100), border=False)
    p.subplot(0, 0); view(f, (1, 0, 0), color_by="end", camera=cam, plotter=p, title="Force along x")
    p.subplot(0, 1); view(f, (1, 0, 0), color_by="end", camera=cam, plotter=p, title="Force along x, shafts=[1, 2, 3]", shafts=(1, 2, 3))
    p.subplot(0, 2); view_torque(f, {name.capitalize(): [i] for i, name in SHAFTS.items()}, camera=cam, plotter=p, title="Torque"); p.screenshot("gearbox.png")
