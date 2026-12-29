"""Test model: a plate fixed over its whole bottom face, five different struts, a top plate."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from example_indeterminate import S, C_, hex8i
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
fr = np.setdiff1d(np.arange(N), [3 * n - 3 + i for n in fix for i in range(3)])

def element_forces(u):
    f = -(u[d] @ K).reshape(-1, 8, 3); return [(n, e, *f[e - 1, i]) for e, v in els.items() for i, n in enumerate(v[1])]

u = np.zeros(N); u[fr] = spsolve(A[fr][:, fr].tocsc(), F.ravel()[fr]); R = (A @ u - F.ravel()).reshape(-1, 3)
tables = (element_forces(u), [(n, *F[n - 1]) for n in top], [(n, *R[n - 1]) for n in fix]); ff = ForceFlow(xyz, els, *tables)
