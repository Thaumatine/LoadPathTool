"""Torque in shafts, from the finished result only.

    t = shaft_torque(ff, [3, 7], "input shaft")     # property ids of the shaft and what turns with it
    print(t)                                        # what puts torque in, what takes it out, the peak
    view_torque(ff, {"input": [3, 7], "output": [5]})      # in forceflow_view

A force line in a twisted shaft runs like a corkscrew and says little. The torque about the
shaft axis is conserved through the elements just like a force, so it can be followed in the same
way: its lines run straight along the shaft, from the tooth to where the torque is taken out.
In a large-displacement result, pass deformed coordinates.
"""
import warnings
import numpy as np
from flowlines import Torque


def shaft_axis(ff, parts):
    """(point, axis) of a round part, from its volume."""
    m = ff.mesh; k = np.isin(m.part, list(parts)); V, X = m.V[k], m.cen[k]
    if not V.sum(): raise ValueError(f"No solid elements with property id {list(parts)}")
    c = V @ X / V.sum(); e, v = np.linalg.eigh((V[:, None] * (X - c)).T @ (X - c) / V.sum()); last = e[2] - e[1] > e[1] - e[0]; pair = e[:2] if last else e[1:]
    if abs(pair[1] - pair[0]) > .1 * pair.mean(): warnings.warn(f"Parts {list(parts)} are not round enough to find the axis: check it, or give axis=(point, direction)")
    a = v[:, 2 if last else 0]; return c, a * np.sign(a[np.abs(a).argmax()])


def find_shafts(ff, names=None):
    """{name: [property ids]}: the round parts that pass torque on about their own axis, put together where
    they share an axis and touch (a shaft and its gears). A suggestion: check the list. Bearing races and
    bolts are left out, as they carry no torque. names = {property id: name} names each shaft after its longest part."""
    m = ff.mesh; u, code = np.unique(m.part, return_inverse=True); code = code.ravel(); k = len(u); A, C, size, good = np.zeros((k, 3)), np.zeros((k, 3)), np.ones(k), np.zeros(k, bool)
    for i in range(k):
        e = np.flatnonzero(code == i)
        if len(e) < 8 or not m.V[e].sum(): continue
        with warnings.catch_warnings(record=True) as w: warnings.simplefilter("always"); C[i], A[i] = shaft_axis(ff, [u[i]])
        rows = np.unique(np.concatenate([c[code[q] == i].ravel() for _, q, c in m.groups])); r = m.X[rows] - C[i]; b = np.linalg.svd(A[i][None])[2][1:]; x, y = r @ b[0], r @ b[1]
        rim = np.zeros(12); np.maximum.at(rim, ((np.arctan2(y, x) / (2 * np.pi) + 1.01) * 12).astype(int) % 12, np.hypot(x, y))      # a square is as "round" as a circle by its inertia, but not by its rim
        good[i] = not w and rim.min() > .92 * rim.max(); size[i] = np.linalg.norm(np.ptp(m.cen[e], axis=0))
    J = ff._element_vectors(None, lambda n, e, f: np.einsum("ij,ij->i", f, np.cross(A[code[e]], m.X[n] - C[code[e]]))); T = np.zeros(k)
    for i in np.flatnonzero(good):                                # net torque through slices along the axis (shaft) and through rings (gear)
        e = np.flatnonzero(code == i); r = m.cen[e] - C[i]; s = r @ A[i]; out = r - s[:, None] * A[i]; q = np.linalg.norm(out, axis=1); net = 0.
        for x, d in ((s, np.broadcast_to(A[i], out.shape)), (q, out / np.maximum(q, 1e-12)[:, None])):
            step = np.ptp(x) / 8
            if step > 1e-3 * size[i]: net = max(net, np.abs(np.bincount(((x - x.min()) / step).astype(int).clip(0, 7), np.einsum("ij,ij->i", J[e], d))).max() / step)
        good[i] = net * size[i] > .2 * np.linalg.norm(J[e], axis=1).sum(); T[i] = net
    pick = np.flatnonzero(good & (T > 1e-3 * T.max())); node = {i: np.zeros(len(m.nid), bool) for i in pick}; group = {i: i for i in pick}
    for _, e, c in m.groups:
        for i in pick: node[i][c[code[e] == i]] = True
    g, n, _ = ff.rows("link"); n = m.node(n)
    for i in pick:
        for j in pick:
            if j <= i or abs(A[i] @ A[j]) < .999 or np.linalg.norm(np.cross(C[j] - C[i], A[i])) > .02 * max(size[i], size[j]): continue
            if (node[i] & node[j]).any() or len(np.intersect1d(g[node[i][n]], g[node[j][n]])): old = group[j]; group = {a: group[i] if b == old else b for a, b in group.items()}
    out = {}
    for b in dict.fromkeys(group.values()): v = [i for i in pick if group[i] == b]; out[(names or {}).get(u[max(v, key=lambda i: np.ptp(m.cen[code == i] @ A[i]))].item(), f"shaft {len(out) + 1}")] = [u[i].item() for i in v]
    return out


class shaft_torque:
    """sources  [(name, position along the axis, torque)]: + is put in, - is taken out (right-hand rule about `axis`)
    peak     largest torque through any cross-section;  `at` its position along the axis, from `point`
    ff       the shaft alone;  direction = Torque(point, axis) for FlowField"""
    def __init__(self, ff, parts, name="shaft", axis=None):
        self.name, self.parts = name, list(parts); self.point, self.axis = axis or shaft_axis(ff, parts); self.direction = Torque(self.point, self.axis); self.axis = self.direction.axis
        self.ff = s = ff.only(parts); m = s.mesh; solid = np.zeros(len(m.nid), bool); span = []; self.sources = []
        for _, _, c in m.groups: solid[c] = True
        x = m.X[solid]; self.radius = float(np.linalg.norm(np.cross(x - self.point, self.axis), axis=1).max()); along = (x - self.point) @ self.axis; self.ends = float(along.min()), float(along.max())
        def add(name, n, F):
            k = solid[n]; n, F = n[k], np.asarray(F, float)[k]
            if len(n): q = np.cross(m.X[n] - self.point, F) @ self.axis; p = (m.X[n] - self.point) @ self.axis; span.append((p.min(), p.max(), q.sum())); self.sources.append((name, float(p.mean()), float(q.sum())))
        for table, text in (("app", "load"), ("spc", "support"), ("body", "mass load")):
            n, F = s.nodal(table); k = solid[n]; n, F = n[k], F[k]; p = (m.X[n] - self.point) @ self.axis; o = np.argsort(p)
            for i in np.split(o, np.flatnonzero(np.diff(p[o]) > .1 * np.ptp(self.ends)) + 1) if len(o) and table != "body" else [o]: add(text, n[i], F[i])      # one entry per gear
        g, n, F = s.rows("link"); n = m.node(n)
        for i in np.unique(g): add(str(i), n[g == i], F[g == i])
        if not span: raise ValueError(f"Nothing acts on {name}")
        lo, hi, q = np.array(span).T; x = np.unique(np.r_[lo, hi]); T = np.abs((q * np.clip((x[:, None] - lo) / np.maximum(hi - lo, 1e-9), 0, 1)).sum(1))      # each source works in evenly over its own length
        self.peak, self.left = float(T.max()), float(abs(q.sum())); full = np.flatnonzero(np.minimum(T[1:], T[:-1]) > .9 * self.peak)
        k = full[np.diff(x)[full].argmax()] if len(full) else max(int(T.argmax()) - 1, 0); self.at = float(x[k:k + 2].mean())

    def __str__(self):
        out = [f"{self.name}: peak torque {self.peak:.4g}, axis ({', '.join(f'{x:.3g}' for x in self.axis)})"] + [f"  {q:12.4g}  {name} at {p:.4g}" for name, p, q in sorted(self.sources, key=lambda r: r[1]) if abs(q) > 1e-3 * self.peak]
        if self.left > .01 * self.peak: out.append(f"  {self.left:12.4g}  is missing in the balance: check that all contact, RBE and support forces are given")
        return "\n".join(out)
