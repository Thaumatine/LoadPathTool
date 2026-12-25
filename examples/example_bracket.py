"""10 kg on a ribbed aluminium bracket, five preloaded M8 bolts, engine block. mm, N.

Step 1 tightens the bolts, step 2 adds the service load: 10 kg at 10 g downwards.
Node-to-node contact with Coulomb friction (seat and bolt head), solved with Newton's
method; friction in step 2 starts from the stuck state after tightening. Elastic."""
import os, pickle, time
import numpy as np
import scipy.sparse as sp
from pypardiso import PyPardisoSolver
from forceflow import ForceFlow
from bracket_mesh import build, BOLTS, PAD
KN, KT, MU, PRELOAD = 5e5, 2e5, .15, 18000.
F0 = 10*9.81*10                                   # 981 N
MATS = {"bracket": (71e3, .33), "bolt": (210e3, .3), "block": (71e3, .33)}
CENTRE = os.environ.get("BRACKET") == "centre"; FILE = "bracket_centre.pkl" if CENTRE else "bracket.pkl"
M = pickle.load(open(FILE, "rb")) if os.path.exists(FILE) else dict(zip(("xyz", "els", "reg", "con"), build(out=FILE, centre_rib=CENTRE)))
_i = {n: k for k, n in enumerate(M["xyz"])}; X = np.array(list(M["xyz"].values())); NODES = list(M["xyz"]); N = 3*len(X)
T = np.array([[_i[n] for n in nn] for nn in M["els"].values()]); EID = np.array(list(M["els"])); REG = np.array([M["reg"][e] for e in EID])
IDX = _i; con = M["con"]; CA = np.array([_i[a] for _, a, _ in con]); CB = np.array([_i[b] for _, _, b in con]); CG = np.array([g for g, *_ in con])
FIX = np.flatnonzero(X[:, 1] < -14+1e-6); TOP = np.flatnonzero((X[:, 2] > 44-1e-6) & (np.hypot(X[:, 0]-PAD[0], X[:, 1]-PAD[1]) < 18.1))
PID = {"bracket": 1, **{b: i+2 for i, b in enumerate(BOLTS)}}
ELS = {int(e): ("CTETRA", M["els"][e], PID[M["reg"][e].split()[1]] if " B" in M["reg"][e] else 1) for e in EID}


def stiffness():
    """All CTETRA10 matrices at once (straight sides, 4-point rule) + bolt pre-strain forces."""
    c = X[T[:, :4]]; J = c[:, 1:]-c[:, :1]; V = np.abs(np.linalg.det(J))/6; g3 = np.linalg.inv(J).transpose(0, 2, 1)
    g = np.concatenate([-g3.sum(1, keepdims=True), g3], 1); ne = len(T); K = np.zeros((ne, 30, 30)); f0 = np.zeros((ne, 30))
    kind = np.array([r.split()[0] if " B" in r else "bracket" for r in REG]); D = np.zeros((ne, 6, 6))
    for k, (E, nu) in MATS.items():
        l, m = E*nu/(1+nu)/(1-2*nu), E/2/(1+nu); C = np.diag([2*m]*3+[m]*3); C[:3, :3] += l; D[kind == k] = C
    cy = c[:, :, 1].mean(1); shank = (kind == "bolt") & (cy > 0) & (cy < 14); eps = np.zeros((ne, 6)); eps[shank, 1] = -1e-3
    a, b = .5854101966249685, .1381966011250105; MID = [(0,1),(1,2),(2,0),(0,3),(1,3),(2,3)]
    for q in range(4):
        L = np.full(4, b); L[q] = a
        G = np.stack([(4*L[i]-1)*g[:, i] for i in range(4)]+[4*(L[i]*g[:, j]+L[j]*g[:, i]) for i, j in MID], 1); B = np.zeros((ne, 6, 30))
        x, y, z = G[:, :, 0], G[:, :, 1], G[:, :, 2]
        B[:, 0, 0::3] = x; B[:, 1, 1::3] = y; B[:, 2, 2::3] = z; B[:, 3, 0::3] = y; B[:, 3, 1::3] = x
        B[:, 4, 1::3] = z; B[:, 4, 2::3] = y; B[:, 5, 0::3] = z; B[:, 5, 2::3] = x
        DB = D@B; K += np.einsum("eki,ekj,e->eij", B, DB, V/4); f0 += np.einsum("eki,ek,e->ei", DB, eps, V/4)
    return K, f0, V
DOF = (3*T[:, :, None]+np.arange(3)).reshape(len(T), 30)
KE, FE, VOL = stiffness()


def assemble(scale=None, skip=()):
    s = np.ones(len(T)); s[np.isin(REG, list(skip))] = 0
    for r, x in (scale or {}).items(): s[REG == r] *= x
    I = np.repeat(DOF, 30, 1).ravel(); J = np.tile(DOF, (1, 30)).ravel()
    return sp.csr_matrix(((KE*s[:, None, None]).ravel(), (I, J)), (N, N)), s


def load_vector(offset=(0., 0.)):
    """981 N down, acting `offset` (x, y) away from the pad centre: linear over the pad top."""
    Z = np.c_[np.ones(len(TOP)), X[TOP, 0]-PAD[0], X[TOP, 1]-PAD[1]]; w = Z@np.linalg.solve(Z.T@Z, [1, *offset]); F = np.zeros(N); F[3*TOP+2] = -F0*w; return F


def newton(K, F, free, u, old, tol=1e-7, verbose=False):
    """old = (t, slip) after the previous step, or None. Returns u, contact force on B side."""
    m = len(con); A3, B3 = 3*CA, 3*CB; t_old, s_old = old if old else (np.zeros((m, 2)), np.zeros((m, 2))); s = PyPardisoSolver(); tang = [0, 2]
    def contact(u):
        d = u.reshape(-1, 3)[CB]-u.reshape(-1, 3)[CA]; p = np.maximum(-KN*d[:, 1], 0); sl = d[:, tang]; tr = t_old-KT*(sl-s_old); n = np.linalg.norm(tr, axis=1)
        cap = MU*p; slip = n > cap; t = np.where(slip[:, None], tr*(cap/np.maximum(n, 1e-30))[:, None], tr); q = np.zeros((m, 3)); q[:, 1] = p; q[:, tang] = t; return q, p, tr, n, slip, sl
    def residual(u, q): r = F-K@u; np.add.at(r, (B3[:, None]+np.arange(3)), q); np.subtract.at(r, (A3[:, None]+np.arange(3)), q); return r
    q, p, tr, n, slip, sl = contact(u)
    if old is None: p = np.ones(m); slip[:] = False; first = True          # start closed and stuck
    else: first = False
    for it in range(60):
        k = np.zeros((m, 3, 3)); on = p > 0; k[on, 1, 1] = KN; st = on & ~slip
        for j in tang: k[st, j, j] = KT
        i = np.flatnonzero(on & slip)
        if len(i):
            e = tr[i]/n[i][:, None]; P = (np.eye(2)-np.einsum("ij,ik->ijk", e, e))*(KT*MU*p[i]/n[i])[:, None, None]
            for a, ja in enumerate(tang):
                k[i, ja, 1] = MU*KN*e[:, a]
                for b, jb in enumerate(tang): k[i, ja, jb] = P[:, a, b]
        I = np.stack([A3[:, None]+np.arange(3), B3[:, None]+np.arange(3)], 1); r_, c_, v_ = [], [], []
        for a, sa in ((0, -1), (1, 1)):
            for b, sb in ((0, -1), (1, 1)): r_.append(np.repeat(I[:, a], 3, 1).ravel()); c_.append(np.tile(I[:, b], (1, 3)).ravel()); v_.append((sa*sb*k).ravel())
        KT_ = (K+sp.csr_matrix((np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))), (N, N)))[free][:, free].tocsr()
        r = residual(u, q if not first else np.zeros_like(q)); s.factorize(KT_); du = np.zeros(N); du[free] = s.solve(KT_, r[free]); s.free_memory()
        base = np.linalg.norm(r[free]); a = 1.
        for _ in range(8):
            c = contact(u+a*du); rn = np.linalg.norm(residual(u+a*du, c[0])[free])
            if first or rn < base*(1-1e-3*a): break
            a /= 2
        u = u+a*du; q, p, tr, n, slip, sl = c; first = False; ref = max(np.linalg.norm(F), np.linalg.norm(q))
        if verbose: print(f"   it {it} residual {rn/ref:.1e} step {a} closed {(p>0).sum()} sliding {(slip&(p>0)).sum()}", flush=True)
        if rn < tol*ref: return u, q, (q[:, tang].copy(), sl.copy()), dict(closed=int((p > 0).sum()), sliding=int((slip & (p > 0)).sum()), k=k)
    raise RuntimeError("contact did not converge")


class Bracket:
    def __init__(self, scale=None, skip=(), verbose=False):
        self.K, self.s = assemble(scale, skip); fixed = (3*FIX[:, None]+np.arange(3)).ravel(); self.v = verbose
        self.free = np.setdiff1d(np.flatnonzero(self.K.diagonal() > 0), fixed); self.els = {int(e): ELS[int(e)] for e, s in zip(EID, self.s) if s}
        P = np.zeros(N); np.add.at(P, DOF, FE*self.s[:, None]); self.P = P; self.pre = None
    def force(self, u, q, a, F):
        fe = a*FE*self.s[:, None]-self.s[:, None]*np.einsum("eij,ej->ei", KE, u[DOF]); fe = fe.reshape(-1, 10, 3)
        gpf = [(n, int(e), *fe[i, j]) for i, e in enumerate(EID) if self.s[i] for j, n in enumerate(M["els"][e])]
        links = [x for (g, a_, b), f in zip(con, q) if f.any() for x in ((g, b, *f), (g, a_, *(-f)))]
        R = self.K@u-F-a*self.P; np.subtract.at(R, 3*CB[:, None]+np.arange(3), q); np.add.at(R, 3*CA[:, None]+np.arange(3), q)
        return ForceFlow(M["xyz"], self.els, gpf, [(NODES[i], *F[3*i:3*i+3]) for i in TOP], [(NODES[i], *R[3*i:3*i+3]) for i in FIX], links)
    def tighten(self):
        """The model is homogeneous (no gaps), so one solve is scaled to the wanted preload."""
        u, q, old, info = newton(self.K, self.P, self.free, np.zeros(N), None, verbose=self.v); mean = np.mean([q[CG == "head "+b, 1].sum() for b in BOLTS]); a = PRELOAD/abs(mean)
        self.a = a; self.pre = (u*a, q*a, tuple(x*a for x in old), info); return self.pre
    def service(self, offset=(0., 0.), factor=1.):
        if self.pre is None: self.tighten()
        F = load_vector(offset)*factor; self.F = F
        return newton(self.K, self.a*self.P+F, self.free, self.pre[0], self.pre[2], verbose=self.v)


def joint_forces(q, q0):
    """Change caused by the service load, on the bracket at each bolted joint (seat + head)."""
    d = q-q0; return {b: d[CG == "seat "+b].sum(0)-d[CG == "head "+b].sum(0) for b in BOLTS}

if __name__ == "__main__":
    t = time.time(); print(len(T), "elements", len(X), "nodes"); m = Bracket(verbose=True); u0, q0, old, i0 = m.tighten(); print("tightened", round(time.time()-t), "s; bolt forces", {b: round(q0[CG == "head "+b, 1].sum()) for b in BOLTS})
    u, q, _, i = m.service(); print(round(time.time()-t), "s", {k: v for k, v in i.items() if k != "k"}); J = joint_forces(q, q0)
    for b, f in J.items(): print(b, f.round(1), "bolt itself", round((q-q0)[CG == "head "+b, 1].sum(), 1))
    print("sum", sum(J.values()).round(3), "pad moves", (u-u0).reshape(-1, 3)[TOP].mean(0))
    A = m.force(u0, q0, m.a, 0*m.F); B = m.force(u, q, m.a, m.F); print("check", {k: f"{v[1]:.0e}" for k, v in B.check().items()}, {k: f"{v[1]:.0e}" for k, v in B.minus(A).check().items()})
