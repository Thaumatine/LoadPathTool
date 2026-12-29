"""A vibration mode as a load path: inertia from the finished result, no mass matrix.

1. Struts with their own mass: inertia_load() must give w2 * M * phi, and the branches must carry it.
2. Strain energy from the same tables must predict what a stiffer strut does to the frequency.
3. The same model with a heavy point mass on an RBE above the top plate."""
import warnings
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from branches import branches
from flowlines import FlowField, INSIDE, LOAD, SUPPORT
from forceflow import ForceFlow
from loadpath_tools import stiffening_value
from struts import A, H, K, N, d, element_forces, els, fix, fr, top, where, xyz

mass = np.bincount(d.ravel(), minlength=N) * 7.85e-9 * H ** 3 / 8; warnings.simplefilter("error")

def reactions(gpf): r = np.zeros((N // 3, 3)); np.add.at(r, [x[0] - 1 for x in gpf], [x[2:] for x in gpf]); return r

w2, V = eigsh(A[fr][:, fr].tocsc(), k=4, M=sp.diags(mass[fr]).tocsc(), sigma=0)
for w, v in zip(w2, V.T):
    phi = np.zeros(N); phi[fr] = v; g = element_forces(phi); r = reactions(g); ff = ForceFlow(xyz, els, g, (), [(n, *-r[n - 1]) for n in fix])
    R = ff.inertia_load(); n, B = ff.rows("body"); true = (w * mass * phi).reshape(-1, 3); assert np.allclose(B, true[n - 1], atol=1e-8 * abs(true).max()) and np.isclose(np.linalg.norm(B), np.linalg.norm(true))
    assert np.allclose(R, r[np.array(fix) - 1].sum(0)) and ff.check()["node"][1] < 1e-9
    ff = ff.scaled(100 / np.linalg.norm(R)); b = branches(ff); F = FlowField(ff, b.d); L = F.trace(*F.seeds_inside(.1)[:2]); share = [r_["share"] for r_ in b.rows]
    print(f"{np.sqrt(w) / 2 / np.pi:5.0f} Hz  branches {np.round(100 * np.array(share), 1)} %, above the cut {100 * b.covered:.0f} %, lines from mass to mass {100 * np.mean([l[2] == INSIDE for l in L]):.0f} %")
    assert len(b.rows) == 5 and b.error < 1e-6 and np.isclose(sum(share), b.covered, atol=1e-6) and np.isclose(b.at(0).rows[0]["along"], 100) and all(l[2] in (SUPPORT, INSIDE) for l in L)

# x % more stiffness in a region raises the frequency by x/2 % of its share of the strain energy
k = 0; phi = np.zeros(N); phi[fr] = V[:, k]; _, E = stiffening_value(ForceFlow(xyz, els, element_forces(phi), ()), phi, {n: n - 1 for n in xyz}); e = where["e"]; share = sum(E[i] for i in e) / sum(E.values()); D = d[np.array(e) - 1]
A2 = A + .02 * sp.csr_matrix((np.tile(K.ravel(), len(D)), (np.repeat(D, 24, 1).ravel(), np.tile(D, (1, 24)).ravel())), (N, N)); new = eigsh(A2[fr][:, fr].tocsc(), k=1, M=sp.diags(mass[fr]).tocsc(), sigma=0)[0][0]; rise = np.sqrt(new / w2[k]) - 1
print(f"strut e holds {100 * share:.0f} % of the strain energy of mode 1: 2 % stiffer gives {100 * share * .01:.3f} % predicted, {100 * rise:.3f} % real"); assert np.isclose(rise, share * .01, rtol=.03)

# 10 kg point mass at the free node of an RBE: top plate nodes follow that node (translation only)
m = .01; ref = N // 3 + 1; T = 3 * np.array(top) - 3; rest = np.setdiff1d(fr, (T[:, None] + np.arange(3)).ravel()); q = len(rest)
C = sp.csr_matrix((np.ones(q + 3 * len(T)), (np.r_[rest, (T[:, None] + np.arange(3)).ravel()], np.r_[np.arange(q), np.tile(q + np.arange(3), len(T))])), (N, q + 3))
Mr = C.T @ sp.diags(mass) @ C + sp.diags(np.r_[np.zeros(q), np.full(3, m)]); (w,), V = eigsh((C.T @ A @ C).tocsc(), k=1, M=Mr.tocsc(), sigma=0); phi = C @ V[:, 0]; g = element_forces(phi); r = reactions(g)
rbe = [(n, *(-r[n - 1] - w * (mass * phi)[3 * n - 3:3 * n])) for n in top]; links = [("RBE", *x) for x in rbe] + [("RBE", ref, *-np.sum([x[1:] for x in rbe], 0))]
ff = ForceFlow({**xyz, ref: np.array([50., 45., 200.])}, els, g, (), [(n, *-r[n - 1]) for n in fix], links); R = ff.inertia_load(); n, B = ff.rows("body"); assert np.allclose(B[n == ref][0], w * m * V[q:, 0], rtol=1e-6)
ff = ff.scaled(100 / np.linalg.norm(R)); b = branches(ff); F = FlowField(ff, b.d); point = 100 * w * m * (V[q:, 0] @ b.d) / np.linalg.norm(R); print(f"{np.sqrt(w) / 2 / np.pi:5.0f} Hz with 10 kg on an RBE, which gives {point:.0f} % of the force\n{b}")
assert F.entering(LOAD) >= .999 * point and np.isclose(-F.q[F.kind == LOAD].sum(), point, rtol=1e-6) and b.error < 1e-6 and len(b.rows) == 5
print("ALL CHECKS PASSED")
