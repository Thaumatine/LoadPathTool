"""Sheet metal: a 4 mm plate on two bolts, bent by a force at an angle. With sheet= the lines must not
loop inside the thickness, while bolts and cross-sections keep exactly their force."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from example_indeterminate import S, C_, hex8i
from flowlines import FlowField, LOAD, SUPPORT
from forceflow import ForceFlow
from forceflow_view import flow_lines

H, NX, NY, NZ = 2., 50, 24, 2; at = lambda i, j, k: 1 + i + (NX + 1) * (j + (NY + 1) * k)
xyz = {at(i, j, k): H * np.array([i, j, k], float) for i in range(NX + 1) for j in range(NY + 1) for k in range(NZ + 1)}
els = {1 + n: ("CHEXA", [at(*p) for p in ((S + 1) / 2 + c).astype(int).tolist()], 1) for n, c in enumerate((i, j, k) for i in range(NX) for j in range(NY) for k in range(NZ))}
K = hex8i(np.array([xyz[n] for n in els[1][1]]), C_("steel")); N = 3 * len(xyz); d = np.array([[3 * n - 3 + i for n in v[1] for i in range(3)] for v in els.values()])
A = sp.csr_matrix((np.tile(K.ravel(), len(d)), (np.repeat(d, 24, 1).ravel(), np.tile(d, (1, 24)).ravel())), (N, N)); spot = lambda i0, j0, k: [at(i, j, k) for i in range(i0, i0 + 5) for j in range(j0, j0 + 5)]
bolts = {"a": spot(3, 2, 0), "b": spot(8, 17, 0)}; top = spot(43, 5, NZ); F = np.zeros((len(xyz), 3)); F[np.array(top) - 1] = np.array([60., 0, -80.]) / len(top); fix = bolts["a"] + bolts["b"]
fr = np.setdiff1d(np.arange(N), [3 * n - 3 + i for n in fix for i in range(3)]); u = np.zeros(N); u[fr] = spsolve(A[fr][:, fr].tocsc(), F.ravel()[fr]); R = (A @ u - F.ravel()).reshape(-1, 3); f = -(u[d] @ K).reshape(-1, 8, 3)
ff = ForceFlow(xyz, els, [(n, e, *f[e - 1, i]) for e, v in els.items() for i, n in enumerate(v[1])], [(n, *F[n - 1]) for n in top], [(n, *R[n - 1]) for n in fix]); D = np.array([.6, 0, -.8])

raw, F_ = FlowField(ff, D), FlowField(ff, D, sheet=4.); assert F_.imbalance < 1e-7 and F_.patch_error < 1e-7
for name, n in bolts.items():
    k = np.flatnonzero(F_.kind == SUPPORT); k = k[np.isin(F_.nodes_of(k), ff.mesh.node(np.array(n))).any(1)]; got, true = F_.q[k].sum(), -(R[np.array(n) - 1] @ D).sum(); print(f"bolt {name}: {got:.4f} N in the lines, {true:.4f} N from the solver"); assert np.isclose(got, true, atol=1e-5)
    assert (F_.q[k] * np.sign(got) >= -1e-9).all()               # one direction per bolt: no force in and out of the same bolt
for x in (31., 51., 71.):
    a, b = F_.section_flow([x, 0, 0], [1, 0, 0]), raw.section_flow([x, 0, 0], [1, 0, 0]); print(f"cut at x = {x:.0f}: {a:.3f} N with sheet=, {b:.3f} N without"); assert np.isclose(abs(a), 100, atol=.01) and np.isclose(a, b, atol=.01)
def ratio(sheet):
    L, _ = flow_lines(ff, D, 40, sheet=sheet); far = [np.linalg.norm(np.diff(l["points"], axis=0), axis=1).sum() / np.linalg.norm(l["points"][-1] - l["points"][0]) for l in L if not l["uplift"]]; return float(np.median(far)), np.mean([l["end"] == SUPPORT for l in L])
(a, _), (b, ok) = ratio(0.), ratio(4.); print(f"length of a line over the straight way: {a:.2f} without, {b:.2f} with sheet="); assert b < 1.5 < a and ok == 1
print("ALL CHECKS PASSED")
