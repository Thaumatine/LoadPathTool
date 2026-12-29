"""Branches must be found without naming any part, and their forces must be exact.

1. One plate, fixed over its whole bottom face, with five different struts to a loaded top plate.
2. A casting on four feet with friction contact, a gap and three materials."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import example_3d as ex
from branches import branches
from example_indeterminate import S, C_, hex8i
from flowlines import FlowField, SUPPORT
from forceflow import ForceFlow

H = 10.; STRUT = {"a": (1, 1, 2, 2), "b": (7, 1, 3, 1), "c": (13, 2, 1, 1), "d": (2, 6, 1, 2), "e": (9, 5, 2, 2)}; cells = {}      # x, y, width, depth in cells
for i in range(16):
    for j in range(9):
        for k in range(13):
            strut = next((s for s, (x, y, a, b) in STRUT.items() if x <= i < x + a and y <= j < y + b), None)
            if k < 3 or k >= 11 or strut: cells[i, j, k] = strut if 3 <= k < 11 else "plate"
key, xyz, els, where = {}, {}, {}, {}
def nd(p):
    p = tuple(int(v) for v in p)
    if p not in key: key[p] = len(key) + 1; xyz[key[p]] = np.array(p, float) * H
    return key[p]
for c, s in cells.items(): els[len(els) + 1] = ("CHEXA", [nd(p) for p in (S + 1) / 2 + c], 1); where.setdefault(s, []).append(len(els))
K = hex8i(np.array([xyz[n] for n in els[1][1]]), C_("steel")); N = 3 * len(xyz); d = np.array([[3 * n - 3 + i for n in v[1] for i in range(3)] for v in els.values()])
A = sp.csr_matrix((np.tile(K.ravel(), len(d)), (np.repeat(d, 24, 1).ravel(), np.tile(d, (1, 24)).ravel())), (N, N)); F = np.zeros((len(xyz), 3)); P = np.array([500., 0, -8000.])
top = [n for p, n in key.items() if p[2] == 13 and p[0] <= 8]; F[np.array(top) - 1] = P / len(top); fix = [n for p, n in key.items() if p[2] == 0]
fr = np.setdiff1d(np.arange(N), [3 * n - 3 + i for n in fix for i in range(3)]); u = np.zeros(N); u[fr] = spsolve(A[fr][:, fr].tocsc(), F.ravel()[fr]); R = (A @ u - F.ravel()).reshape(-1, 3); f = -(u[d] @ K).reshape(-1, 8, 3)
tables = ([(n, e, *f[e - 1, i]) for e, v in els.items() for i, n in enumerate(v[1])], [(n, *F[n - 1]) for n in top], [(n, *R[n - 1]) for n in fix]); ff = ForceFlow(xyz, els, *tables)
b = branches(ff); print(b); assert len(b.rows) == 5 and b.error < 1e-9 and np.allclose(sum(r["force"] for r in b.rows), P, atol=1e-6 * 8000)
for s, e in where.items():
    if s == "plate": continue
    r = next(r for r in b.rows if set(r["elements"].tolist()) <= set(e)); q = ff.section(r["centre"] + [0, 0, 1e-3], (0, 0, 1), e); assert np.allclose(r["force"], q["force"], atol=1e-6 * 8000)
assert [n for *_, n in b.stages][0] == 1 and len(b.at(0).rows) == 1                 # the plate itself, one support surface: one branch

# large-model input: plain arrays, single precision forces. Same answer.
n, e, g = (np.array([r[0] for r in tables[0]]), np.array([r[1] for r in tables[0]]), np.array([r[2:] for r in tables[0]], np.float32)); two = lambda t: (np.array([r[0] for r in t]), np.array([r[1:] for r in t]))
big = ForceFlow((np.array(list(xyz)), np.array(list(xyz.values()))), [("CHEXA", np.array(list(els)), np.array([v[1] for v in els.values()]), np.ones(len(els), int))], (n, e, g), two(tables[1]), two(tables[2]))
c = branches(big); assert c.level == b.level and all(np.allclose(x["force"], y["force"], atol=.01) for x, y in zip(b.rows, c.rows))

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
