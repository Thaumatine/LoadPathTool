"""Bolted joint: two CTETRA10 plates, preloaded solid CHEXA bolt, opening contact.
Step 1 preload only; step 2 preload + eccentric service load. Elastic."""
import itertools
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from branches import branches
from forceflow import ForceFlow
from loads import bolt_check
H, E, NU, KP = 10., 2e5, .3, 1e7
lam, mu = E*NU/(1+NU)/(1-2*NU), E/2/(1+NU)
C = np.diag([2*mu]*3+[mu]*3); C[:3, :3] += lam
def Bm(G):
    B = np.zeros((6, 3*len(G)))
    for a, (x, y, z) in enumerate(G):
        B[:, 3*a:3*a+3] = [[x,0,0],[0,y,0],[0,0,z],[y,x,0],[0,z,y],[z,0,x]]
    return B
MID = [(0,1),(1,2),(2,0),(0,3),(1,3),(2,3)]
def tet10(X):
    A = np.linalg.inv(np.c_[np.ones(4), X[:4]]); g = A[1:].T       # grad of L_i
    V = abs(np.linalg.det(np.c_[np.ones(4), X[:4]]))/6; K = np.zeros((30, 30))
    a, b = .5854101966249685, .1381966011250105
    for q in range(4):
        L = np.full(4, b); L[q] = a
        B = Bm([(4*L[i]-1)*g[i] for i in range(4)]+[4*(L[i]*g[j]+L[j]*g[i]) for i, j in MID])
        K += B.T@C@B*V/4
    return K
S = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
def hex8(X, eps0):
    K, f = np.zeros((24, 24)), np.zeros(24)
    for g in S/np.sqrt(3):
        dN = np.array([[S[a,i]*np.prod([1+S[a,j]*g[j] for j in range(3) if j != i])/8
                        for i in range(3)] for a in range(8)])
        J = dN.T@X; B = Bm(dN@np.linalg.inv(J).T); w = np.linalg.det(J)
        K += B.T@C@B*w; f += B.T@C@eps0*w
    return K, f
xyz, els, key, pid = {}, {}, {}, {}
def node(part, p):
    k = (part, *np.round(np.array(p)*2).astype(int))
    if k not in key: key[k] = len(key)+1; xyz[key[k]] = np.array(p, float)*H
    return key[k]
def add(part, typ, pts):
    e = len(els)+1; els[e] = (typ, [node(part, p) for p in pts], part); return e
for part, zs in ((1, (0, 1)), (2, (2, 3))):
    for x, y, z in itertools.product(range(7), range(7), zs):
        if (x, y) == (3, 3): continue                               # bolt hole
        for perm in itertools.permutations(range(3)):               # 6 conforming tets
            v = [np.array([x, y, z], float)]
            for i in perm: v.append(v[-1]+np.eye(3)[i])
            add(part, "CTETRA", v+[(v[i]+v[j])/2 for i, j in MID])
cube = (S+1)/2; shank = []
for x, y, z in itertools.product(range(2, 5), range(2, 5), (-1, 4)): add(3, "CHEXA", cube+[x, y, z])
for z in range(4): shank.append(add(3, "CHEXA", cube+[3, 3, z]))
con = []                                                             # (group, below, above)
for (p, *k), n in list(key.items()):
    if p == 1 and k[2] == 4 and (2, *k) in key: con.append(("plates", n, key[(2, *k)]))
    if p == 3 and k[2] == 0 and (1, *k) in key and not (k[0] in (6,8) and k[1] in (6,8)): con.append(("nut", n, key[(1, *k)]))
    if p == 3 and k[2] == 8 and (2, *k) in key and not (k[0] in (6,8) and k[1] in (6,8)): con.append(("head", key[(2, *k)], n))
N = 3*len(xyz); I, Jj, Vv, KE = [], [], [], {}; F0 = np.zeros(N)
for e, (t, nn, _) in els.items():
    X = np.array([xyz[n] for n in nn]); d = np.concatenate([[3*n-3, 3*n-2, 3*n-1] for n in nn])
    if t == "CTETRA": k, f = tet10(X), np.zeros(30)
    else: k, f = hex8(X, np.array([0, 0, -2e-3 if e in shank else 0, 0, 0, 0.]))
    KE[e] = (k, f, d); F0[d] += f
    I.append(np.repeat(d, len(d))); Jj.append(np.tile(d, len(d))); Vv.append(k.ravel())
K = sp.csr_matrix((np.concatenate(Vv), (np.concatenate(I), np.concatenate(Jj))), (N, N))
fix = [n for (p, x, y, z), n in key.items() if p == 1 and z == 0 and (x <= 1 or x >= 13)]
top = [n for (p, x, y, z), n in key.items() if p == 2 and z == 8 and x >= 12]
fd = np.concatenate([[3*n-3, 3*n-2, 3*n-1] for n in fix]); free = np.setdiff1d(np.arange(N), fd)
def solve(service):
    F = F0.copy(); app = [(n, 0., 0., service/len(top)) for n in top]
    for n, *f in app: F[3*n-3:3*n] += f
    on = np.ones(len(con), bool); seen = 0
    for _ in range(60):
        r, c, v = [], [], []
        for (g, a, b), o in zip(con, on):
            if o:
                for i, k in ((0, KP/10), (1, KP/10), (2, KP)):
                    p, q = 3*a-3+i, 3*b-3+i
                    r += [p, q, p, q]; c += [p, q, q, p]; v += [k, k, -k, -k]
        KK = (K+sp.csr_matrix((v, (r, c)), (N, N))).tocsc(); u = np.zeros(N)
        u[free] = spsolve(KK[free][:, free], F[free])
        gap = np.array([u[3*b-1]-u[3*a-1] for _, a, b in con]); new = gap < 0
        if (new == on).all(): break
        on = new
    else: raise RuntimeError("contact did not converge")
    gpf = []
    for e, (k, f, d) in KE.items():
        fe = (f-k@u[d]).reshape(-1, 3); gpf += [(n, e, *fe[i]) for i, n in enumerate(els[e][1])]
    lk = []
    for (g, a, b), o in zip(con, on):
        if o:
            t = -np.array([KP/10, KP/10, KP])*(u[3*b-3:3*b]-u[3*a-3:3*a])  # on upper node
            lk += [(g, b, *t), (g, a, *(-t))]
    R = K@u-F
    for _, n, *t in lk: R[3*n-3:3*n] -= t
    return ForceFlow(xyz, els, gpf, app, [(n, *R[3*n-3:3*n]) for n in fix], lk), int((~on).sum())
Q = 8000.; mid = np.array([35., 35., 20.])
upper = {"plates": {b for g, a, b in con if g == "plates"}}
s1, o1 = solve(0.); s2, o2 = solve(Q); ds = s2.minus(s1)
print(f"{len(els)} elements, {len(xyz)} nodes, {len(con)} contact pairs; open: {o1} -> {o2}")
row = {}
for name, s in (("preload", s1), ("loaded", s2), ("change", ds)):
    c = s.check(); b = s.section(mid, (0,0,1), shank); p = s.link_resultants(upper)["plates"][2]
    row[name] = (b["axial"], p)
    print(f"{name:8s} bolt {b['axial']:9.1f} N  plate contact {p:9.1f} N  bolt bending {np.linalg.norm(b['moment'][:2]):8.0f} Nmm  worst residual {max(v[1] for v in c.values()):.0e}")
    assert max(v[1] for v in c.values()) < 1e-6
assert abs(row["preload"][0]-row["preload"][1]) < 1e-3*row["preload"][0]    # self-equilibrated
assert abs(row["change"][0]-row["change"][1]-Q) < 1e-3*Q                    # Q = dBolt + contact relief
assert o2 > o1
# everything above z=30: must carry Q and its moment, checked against the applied loads
sec = s2.section((35, 35, 30), (0, 0, 1))
Mref = sum(np.cross(xyz[n]-[35, 35, 30], f) for n, f in s2.app.items())
print("full cut z=30: force", sec["force"].round(2), "moment", sec["moment"].round(0), "applied moment", Mref.round(0))
assert np.allclose(sec["force"], [0, 0, Q], atol=1e-2*Q/100) and np.allclose(sec["moment"], Mref, atol=1e-3*abs(Mref).max())
V = s2.volumes(); assert np.isclose(sum(V.values()), (7*7-1)*4*1000+22*1000)
Fe, _ = ds.flux((0, 0, 1))
for e in els:                                                                # tet10 + hex: flux = -sigma.d
    c = np.mean([xyz[n] for n in els[e][1]], 0)
    sig = -sum(np.outer(xyz[n]-c, ds.gpf[n, e]) for n in els[e][1])/V[e]
    assert np.allclose(sig, sig.T, atol=1e-5) and np.allclose(Fe[e], -sig@[0, 0, 1], atol=1e-5)
b = branches(ds); bolt = next(r for r in b.rows if set(r["elements"].tolist()) <= set(shank)); print(b)      # the bolt is found as a branch
assert np.isclose(bolt["along"], row["change"][0], atol=1e-3*Q) and np.allclose(sum(r["force"] for r in b.rows), [0, 0, Q], atol=1e-6*Q)
for s in (s1, s2):                                                           # bolt force and bending without naming a cut
    B = bolt_check(s, [3])[0]; print(bolt_check(s, [3])); z = B["centre"][2] + B["at"] * B["axis"][2]; cut = s.section((35, 35, z), (0, 0, 1), [e for e, v in els.items() if v[2] == 3])
    assert abs(B["axis"][2]) > .999 and -1 < z < 41 and np.isclose(B["axial"], cut["axial"], rtol=1e-6) and np.isclose(B["bending"], np.linalg.norm(cut["moment"][:2]), rtol=1e-3, atol=1.)
    assert all(np.linalg.norm(s.section((35, 35, z), (0, 0, 1), shank)["moment"][:2]) < 1.001 * B["bending"] + 1 for z in (10., 20., 30.))       # the worst cut is reported
En = ds.flow((0, 0, 1)); got = sum(w for w, _ in ds.paths(En, 400)); print(f"change, 400 strongest paths carry {got:.0f} of {Q:.0f} N")
ds.write_vtk("bolt_change", (0, 0, 1))
print("ALL CHECKS PASSED")
