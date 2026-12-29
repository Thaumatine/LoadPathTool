"""Branches must be found without naming any part, and their forces must be exact.

1. One plate, fixed over its whole bottom face, with five different struts to a loaded top plate.
2. A casting on four feet with friction contact, a gap and three materials."""
import os, sys, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
import numpy as np
import example_3d as ex
from branches import branches
from flowlines import FlowField, LOAD, SUPPORT
from forceflow import ForceFlow
from struts import P, els, ff, tables, where, xyz

b = branches(ff); print(b); assert len(b.rows) == 5 and b.error < 1e-9 and np.allclose(sum(r["force"] for r in b.rows), P, atol=1e-6 * 8000)
for s, e in where.items():
    if s == "plate": continue
    r = next(r for r in b.rows if set(r["elements"].tolist()) <= set(e)); q = ff.section(r["centre"] + [0, 0, 1e-3], (0, 0, 1), e); assert np.allclose(r["force"], q["force"], atol=1e-6 * 8000)
assert [n for *_, n in b.stages][0] == 1 and len(b.at(0).rows) == 1                 # the plate itself, one support surface: one branch

# large-model input: plain arrays, single precision forces. Same answer.
n, e, g = (np.array([r[0] for r in tables[0]]), np.array([r[1] for r in tables[0]]), np.array([r[2:] for r in tables[0]], np.float32)); two = lambda t: (np.array([r[0] for r in t]), np.array([r[1:] for r in t]))
big = ForceFlow((np.array(list(xyz)), np.array(list(xyz.values()))), [("CHEXA", np.array(list(els)), np.array([v[1] for v in els.values()]), np.ones(len(els), int))], (n, e, g), two(tables[1]), two(tables[2]))
c = branches(big); assert c.level == b.level and all(np.allclose(x["force"], y["force"], atol=.01) for x, y in zip(b.rows, c.rows))

# the same load on the free node of an RBE instead of on the plate itself
ref = len(xyz) + 1; rbe = ForceFlow({**xyz, ref: np.array([45., 45., 200.])}, els, tables[0], [(ref, *P)], tables[2], [("RBE", ref, *-P)] + [("RBE", *x) for x in tables[1]])
c = branches(rbe); assert len(c.rows) == 5 and all(np.allclose(x["force"], y["force"]) for x, y in zip(b.rows, c.rows))
with warnings.catch_warnings(): warnings.simplefilter("error"); G = FlowField(rbe, P); assert np.isclose(G.entering(LOAD), np.linalg.norm(P))

# flow lines sorted by branch agree with the exact forces (the line field spreads nodal forces over faces: within 2 % on this coarse mesh)
D = P / np.linalg.norm(P); G = FlowField(big, D); t, l, w = G.seeds_load(2000); L = G.trace(t, l); assert all(r[2] == SUPPORT for r in L); net = np.zeros(5)
for r in L:
    own = big.mesh.elem(G.element(r[4])); s = b.distance[own] > b.level
    for i in np.flatnonzero(s[:-1] != s[1:]): j = b._label[own[i if s[i] else i + 1]]; net[j] += w if s[i] else -w
print("lines per branch", net.round(), "exact", [round(r["along"]) for r in b.rows]); assert np.abs(net - [r["along"] for r in b.rows]).max() < .02 * 8000
assert all(b.of_line(G.element(r[4])) >= 0 for r in L)

cast = ex.Model().solve(); b = branches(cast); print(b); feet = ex.feet(cast); assert len(b.rows) == 4 and b.error < 1e-9 and len(b.at(0).rows) == 4
assert np.allclose(sorted(r["force"].tolist() for r in b.rows), sorted(v.tolist() for v in feet.values()), atol=1e-3 * 30e3)
print("ALL CHECKS PASSED")
