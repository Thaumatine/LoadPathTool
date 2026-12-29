"""Exhaust manifold that expands more than the cylinder head it is bolted to. mm, N, degrees C.

Steps: tighten the studs, heat up, cool down again. Contact with Coulomb friction at port faces
and nuts, solved with Newton's method; slip is remembered from step to step.

    python example_manifold.py cast        # one-piece log manifold
    python example_manifold.py web         # the same with stiffening webs between runners
    python example_manifold.py joint       # with two slip joints in the collector
Results go to manifold_<design>.pkl, which manifold_lines.py reads. Each run takes about 6 minutes.

Simplifications: assumed temperatures, elastic material with stiffness at operating temperature,
no creep or yielding, small displacements, hole edges not modelled. Stresses above yield mean the
real forces are lower; the load paths and the ranking of designs are what this example shows."""
import os, pickle, sys, time
import numpy as np
import scipy.sparse as sp
from pypardiso import PyPardisoSolver
from forceflow import ForceFlow
from manifold_mesh import CASTING, PORTS, build

KN, KT, MU, PRELOAD = 5e5, 2e5, .2, 15000.           # per node; per stud
ROOM, HEAD = 20., 110.
IRON, STEEL, ALU = (115e3, .29, 13e-6), (195e3, .3, 12.5e-6), (68e3, .33, 23e-6)   # E, nu, expansion
M = pickle.load(open("manifold.pkl", "rb")) if os.path.exists("manifold.pkl") else build()
NODES = list(M["xyz"]); IDX = {n: i for i, n in enumerate(NODES)}; X = np.array([M["xyz"][n] for n in NODES]); N = 3*len(X)
EID = np.array(list(M["els"])); T = np.array([[IDX[n] for n in nn] for nn in M["els"].values()]); REG = np.array([str(M["reg"][e]) for e in EID])
con = M["con"]; CA, CB = np.array([IDX[a] for _, a, _ in con]), np.array([IDX[b] for *_, b in con]); CG = np.array([g for g, *_ in con])
PID = {"casting": 1, **{p: i+2 for i, p in enumerate(PORTS)}}; PART = np.array([1 if r in CASTING else PID[r.split()[1]] for r in REG])
FIX = np.flatnonzero(X[:, 1] < -14+1e-6); fixed = (3*FIX[:, None]+np.arange(3)).ravel(); DOF = (3*T[:, :, None]+np.arange(3)).reshape(len(T), 30)
CEN = X[T[:, :4]].mean(1)
TEMP = np.where(PART == 1, 330+np.clip(CEN[:, 1]/60, 0, 1)*320, np.where(np.char.startswith(REG, "stud") & (CEN[:, 1] > 0), 250., HEAD))
UHEAD = ALU[2]*(HEAD-ROOM)*np.where([1, 0, 1], X[FIX], 0)                  # the head expands freely in its own plane
DESIGN = {"cast": dict(web=0., joint=1.), "web": dict(web=1., joint=1.), "joint": dict(web=0., joint=2e-4)}


def elements():
    """CTETRA10 stiffness and the nodal forces of stud pre-strain and of full heating."""
    c = X[T[:, :4]]; J = c[:, 1:]-c[:, :1]; V = np.abs(np.linalg.det(J))/6; g3 = np.linalg.inv(J).transpose(0, 2, 1); g = np.concatenate([-g3.sum(1, keepdims=True), g3], 1); ne = len(T)
    stud = np.char.startswith(REG, "stud"); mat = np.where((PART == 1)[:, None], IRON, np.where(stud[:, None], STEEL, ALU)); E, nu, al = mat.T
    l, m = E*nu/(1+nu)/(1-2*nu), E/2/(1+nu); D = np.zeros((ne, 6, 6)); D[:, :3, :3] = l[:, None, None]
    for i in range(6): D[:, i, i] += np.where(i < 3, 2*m, m)
    pre = np.zeros((ne, 6)); pre[stud & (CEN[:, 1] > 0) & (CEN[:, 1] < 10), 1] = -1e-3; hot = np.zeros((ne, 6)); hot[:, :3] = (al*(TEMP-ROOM))[:, None]
    K = np.zeros((ne, 30, 30)); fp, ft = np.zeros((ne, 30)), np.zeros((ne, 30)); a, b = .5854101966249685, .1381966011250105
    for q in range(4):
        L = np.full(4, b); L[q] = a
        G = np.stack([(4*L[i]-1)*g[:, i] for i in range(4)]+[4*(L[i]*g[:, j]+L[j]*g[:, i]) for i, j in ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))], 1); B = np.zeros((ne, 6, 30)); x, y, z = G[:, :, 0], G[:, :, 1], G[:, :, 2]
        B[:, 0, 0::3] = x; B[:, 1, 1::3] = y; B[:, 2, 2::3] = z; B[:, 3, 0::3] = y; B[:, 3, 1::3] = x; B[:, 4, 1::3] = z; B[:, 4, 2::3] = y; B[:, 5, 0::3] = z; B[:, 5, 2::3] = x
        W = (V/4)[:, None, None]*(D@B); K += B.transpose(0, 2, 1)@W; fp += np.einsum("eki,ek->ei", W, pre); ft += np.einsum("eki,ek->ei", W, hot)
    return K, fp, ft, D, g, hot, V
KE, FP, FT, DM, GR, HOT, VOL = elements()


class Manifold:
    def __init__(self, design="cast", verbose=True):
        s = np.ones(len(T)); d = DESIGN[design]; s[REG == "web"] = d["web"]; s[REG == "joint"] = d["joint"]; self.s, self.v = s, verbose
        self.K = sp.csr_matrix(((KE*s[:, None, None]).ravel(), (np.repeat(DOF, 30, 1).ravel(), np.tile(DOF, (1, 30)).ravel())), (N, N))
        self.free = np.setdiff1d(np.flatnonzero(self.K.diagonal() > 0), fixed); self.fp, self.ft = (self.gather(FP), self.gather(FT))
        self.u, self.q, self.mem = np.zeros(N), np.zeros((len(con), 3)), (np.zeros((len(con), 2)), np.zeros((len(con), 2))); self.a = 1.; self.heat = 0.; self.first = True
        self.step(0.); f = np.mean([self.q[CG == "nut "+p, 1].sum() for p in PORTS])/2; self.a = PRELOAD/abs(f)      # no gaps, so preload scales
        self.u, self.q, self.mem = self.u*self.a, self.q*self.a, tuple(m*self.a for m in self.mem)
    def gather(self, f): F = np.zeros(N); np.add.at(F, DOF, f*self.s[:, None]); return F
    def contact(self, u):
        t_old, s_old = self.mem; d = u.reshape(-1, 3)[CB]-u.reshape(-1, 3)[CA]; p = np.maximum(-KN*d[:, 1], 0); sl = d[:, [0, 2]]; tr = t_old-KT*(sl-s_old); n = np.linalg.norm(tr, axis=1); slip = n > MU*p
        q = np.zeros((len(con), 3)); q[:, 1] = p; q[:, [0, 2]] = np.where(slip[:, None], tr*(MU*p/np.maximum(n, 1e-30))[:, None], tr); return q, p, tr, n, slip, sl
    def residual(self, u, q, F): r = F-self.K@u; np.add.at(r, 3*CB[:, None]+np.arange(3), q); np.subtract.at(r, 3*CA[:, None]+np.arange(3), q); return r
    def step(self, heat, tol=1e-6):
        """Newton iterations to temperature level `heat` (0 = cold, 1 = hot)."""
        F = self.a*self.fp+heat*self.ft; u = self.u.copy(); u[fixed] = heat*UHEAD.ravel(); S = PyPardisoSolver(); c = self.contact(u); q, p, tr, n, slip, sl = c
        if self.first: p = np.ones(len(con)); slip = np.zeros(len(con), bool); q = 0*q
        for it in range(40):
            k = np.zeros((len(con), 3, 3)); on = p > 0; k[on, 1, 1] = KN; st = on & ~slip; k[st, 0, 0] = k[st, 2, 2] = KT; i = np.flatnonzero(on & slip)
            if len(i):
                e = tr[i]/n[i][:, None]; P = (np.eye(2)-np.einsum("ij,ik->ijk", e, e))*(KT*MU*p[i]/n[i])[:, None, None]
                for a, ja in enumerate((0, 2)):
                    k[i, ja, 1] = MU*KN*e[:, a]
                    for b, jb in enumerate((0, 2)): k[i, ja, jb] = P[:, a, b]
            I = [3*CA[:, None]+np.arange(3), 3*CB[:, None]+np.arange(3)]; r_, c_, v_ = [], [], []
            for a in (0, 1):
                for b in (0, 1): r_.append(np.repeat(I[a], 3, 1).ravel()); c_.append(np.tile(I[b], (1, 3)).ravel()); v_.append(((1 if a == b else -1)*k).ravel())
            A = (self.K+sp.csr_matrix((np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))), (N, N)))[self.free][:, self.free].tocsr()
            r = self.residual(u, q, F)[self.free]; S.factorize(A); du = np.zeros(N); du[self.free] = S.solve(A, r); S.free_memory(everything=True); base, a = np.linalg.norm(r), 1.
            for _ in range(6):
                c = self.contact(u+a*du); rn = np.linalg.norm(self.residual(u+a*du, c[0], F)[self.free])
                if self.first or rn < base*(1-1e-3*a) or it == 0: break
                a /= 2
            u = u+a*du; q, p, tr, n, slip, sl = c; self.first = False
            if rn < tol*np.linalg.norm(q): break
        else: raise RuntimeError("contact did not converge")
        self.u, self.q, self.mem, self.heat = u, q, (q[:, [0, 2]].copy(), sl.copy()), heat
        if self.v: print(f"   heat {heat:.2f}: {it+1} iterations, closed {(p > 0).sum()}, sliding {(slip & (p > 0)).sum()}", flush=True)
    def state(self):
        s = self.s; ok = s > 0; f = self.a*FP*s[:, None]+self.heat*FT*s[:, None]-s[:, None]*np.einsum("eij,ej->ei", KE, self.u[DOF]); f = f.reshape(-1, 10, 3)
        gpf = [(n, int(e), *f[i, j]) for i, e in enumerate(EID) if ok[i] for j, n in enumerate(M["els"][e])]; els = {int(e): ("CTETRA", M["els"][e], int(PART[i])) for i, e in enumerate(EID) if ok[i]}
        L = [x for (g, a, b), t in zip(con, self.q) if t.any() for x in ((g, b, *t), (g, a, *(-t)))]; R = self.residual(self.u, self.q, self.a*self.fp+self.heat*self.ft).reshape(-1, 3)
        return ForceFlow(M["xyz"], els, gpf, (), [(NODES[i], *(-R[i])) for i in FIX], L)
    def stress(self):
        """Von Mises stress at the element centre (elastic)."""
        G = np.concatenate([0*GR, *[(GR[:, [j]]+GR[:, [i]]) for i, j in ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))]], 1); H = np.einsum("eni,enj->eij", self.u[DOF].reshape(-1, 10, 3), G); e = np.stack([H[:, 0, 0], H[:, 1, 1], H[:, 2, 2], H[:, 0, 1]+H[:, 1, 0], H[:, 1, 2]+H[:, 2, 1], H[:, 0, 2]+H[:, 2, 0]], 1)
        s = self.s[:, None]*np.einsum("eij,ej->ei", DM, e-self.heat*HOT); x, y, z, a, b, c = s.T; return np.sqrt(((x-y)**2+(y-z)**2+(z-x)**2)/2+3*(a*a+b*b+c*c))
    def slip(self): d = (self.u.reshape(-1, 3)[CB]-self.u.reshape(-1, 3)[CA]); return {p: float(d[CG == "seat "+p, 0].mean()) for p in PORTS}


if __name__ == "__main__":
    design = sys.argv[1] if len(sys.argv) > 1 else "cast"; t0 = time.time(); m = Manifold(design); base = m.state(); out = {}
    cold = {p: m.q[CG == "seat "+p].sum(0)+0 for p in PORTS}
    for heat, name in ((.125, 0), (.25, "25% heated"), (.375, 0), (.5, "half heated"), (.625, 0), (.75, 0), (.875, 0), (1., "hot"), (.75, 0), (.5, 0), (.25, 0), (0., "cooled down")):
        m.step(heat); push = {p: (m.q[CG == "seat "+p].sum(0)-m.q[CG == "nut "+p].sum(0)) for p in PORTS}
        ff = m.state().minus(base); w = m.stress(); cast = (PART == 1) & (m.s > .1); w = {r: float(np.percentile(w[(REG == r) & cast], 95)) for r in CASTING if ((REG == r) & cast).any()}
        out[heat, len(out)] = dict(name=name, heat=heat, push=push, slip=m.slip(), stress=w, studs={p: float(-m.q[CG == "nut "+p, 1].sum()/2) for p in PORTS}, u=m.u.copy() if name else None, D={k: dict(getattr(ff, k)) for k in ("gpf", "spc", "link")} if name else None, els=sorted(ff.elements) if name else None)
        print(f"{design} {heat:.3f} {name or ''} | along engine kN", {p: round(v[0]/1e3, 2) for p, v in push.items()}, "| slip mm", {p: round(v, 2) for p, v in m.slip().items()}, "| stress MPa", {k: round(v) for k, v in w.items()}, f"| check {max(v[1] for v in ff.check().values()):.0e} {time.time()-t0:.0f}s", flush=True)
    with open(f"manifold_{design}.tmp", "wb") as h: pickle.dump(out, h)
    os.replace(f"manifold_{design}.tmp", f"manifold_{design}.pkl")
