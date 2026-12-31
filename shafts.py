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
