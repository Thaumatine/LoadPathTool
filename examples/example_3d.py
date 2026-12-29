"""3D example: ribbed four-legged iron casting (CTETRA10) on four pads (CHEXA).

  pad A steel, bonded | B steel, contact | C steel, contact with GAP | D polymer, contact
Load on the hub: 30 kN down + 9 kN sideways (+x). Pads fixed underneath.
Small strain, elastic, one step per load, Coulomb friction. mm, N."""
import itertools
import numpy as np
import scipy.sparse as sp
try: from pypardiso import spsolve
except ImportError: from scipy.sparse.linalg import spsolve
from forceflow import ForceFlow
from example_indeterminate import MAT, MID, S, C_, tet10, hex8i

MAT["polymer"] = (3e3, .39)
H, KN, KT, MU, GAP = 6., 2e6, 5e5, .2, .05
FULL = np.array([9e3, 0., -30e3])
PADS = {2: ("A", (0, 0), "steel"), 3: ("B", (10, 0), "steel"), 4: ("C", (10, 10), "steel"), 5: ("D", (0, 10), "polymer")}


def shape(p):
    """Straight block -> splayed legs, rounded plate and hub."""
    x, y, z = p; u, v = x-7, y-7; t = np.clip(z/12, 0, 1)
    r = np.hypot(u, v); f = 1-.55*t*(1-max(abs(u), abs(v))/r) if r else 1
    s = 1+.55*(1-t)
    return np.array([u*f*s, v*f*s, z])*H


xyz, els, key, RING = {}, {}, {}, []
def node(part, p, X=None):
    k = (part, *np.round(np.array(p)*2).astype(int))
    if k not in key: key[k] = len(key)+1; xyz[key[k]] = shape(p) if X is None else X
    return key[k]
def solid(x, y, z):
    leg = (x < 4 or x >= 10) and (y < 4 or y >= 10)
    ring = 4 <= z < 6 and ((1 <= x < 3 or 11 <= x < 13) and 1 <= y < 13 or (1 <= y < 3 or 11 <= y < 13) and 1 <= x < 13)
    return z < 12 and (leg or ring) or 12 <= z < 14 or z >= 14 and 4 <= x < 10 and 4 <= y < 10
for x, y, z in itertools.product(range(14), range(14), range(18)):
    if not solid(x, y, z): continue
    for perm in itertools.permutations(range(3)):
        v = [np.array([x, y, z], float)]
        for i in perm: v.append(v[-1]+np.eye(3)[i])
        if np.linalg.det(np.diff(v, axis=0)) < 0: v[1], v[2] = v[2], v[1]
        X = [shape(p) for p in v]                            # straight-sided tets
        els[len(els)+1] = ("CTETRA", [node(1, p) for p in v]
                           + [node(1, (v[i]+v[j])/2, (X[i]+X[j])/2) for i, j in MID], 1)
        if z < 12 and not ((x < 4 or x >= 10) and (y < 4 or y >= 10)): RING.append(len(els))
for p, (_, (x0, y0), _) in PADS.items():
    for x, y, z in itertools.product(range(4), range(4), (-2, -1)):
        els[len(els)+1] = ("CHEXA", [node(p, q) for q in (S+1)/2+[x0+x, y0+y, z]], p)
con = [(PADS[p][0], n, key[(1, *k)]) for (p, *k), n in key.items() if p > 1 and k[2] == 0]
fix = [n for (p, x, y, z), n in key.items() if z == -4]
top = [n for (p, x, y, z), n in key.items() if z == 36]
N = 3*len(xyz); dofs = {e: (3*np.array(v[1])[:, None]-3+np.arange(3)).ravel() for e, v in els.items()}
IDS = {p: [e for e, v in els.items() if v[2] == p] for p in (1, *PADS)}


class Model:
    def __init__(self, gap=GAP, skip=(), scale=None, extra=None):
        """extra = {node: force} acts together with the load on top, e.g. own weight."""
        self.els = {e: v for e, v in els.items() if e not in set(skip)}
        I, J, V, self.KE = [], [], [], {}
        for e, (t, nn, p) in self.els.items():
            k = (tet10 if t == "CTETRA" else hex8i)(np.array([xyz[n] for n in nn]), C_("iron" if p == 1 else PADS[p][2]))
            k = k*(scale or {}).get(e, 1.); d = dofs[e]; self.KE[e] = k; I.append(np.repeat(d, len(d))); J.append(np.tile(d, len(d))); V.append(k.ravel())
        self.K = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (N, N))
        A, B = np.array([a for _, a, _ in con]), np.array([b for _, _, b in con]); m = 3*len(con)
        self.tied = np.array([g == "A" for g, _, _ in con]); r = np.arange(m); o = np.ones(m)
        G = sp.csr_matrix((np.r_[o, -o], (np.r_[r, r], np.r_[(3*B[:, None]-3+np.arange(3)).ravel(), (3*A[:, None]-3+np.arange(3)).ravel()])), (m, N))
        t3 = np.repeat(self.tied, 3); self.Gt, Gc = G[t3], G[~t3]
        self.F1 = np.zeros(N)
        for n in top: self.F1[3*n-3:3*n] = FULL/len(top)
        for n, f in (extra or {}).items(): self.F1[3*n-3:3*n] += f
        free = np.setdiff1d(np.flatnonzero(self.K.diagonal() > 0), (3*np.array(fix)[:, None]-3+np.arange(3)).ravel())
        self.free = free; K0 = (self.K+KN*self.Gt.T@self.Gt).tocsr()[free][:, free]
        self.U = np.zeros((N, Gc.shape[0]+1))
        self.U[free] = spsolve(K0.tocsc() if "scipy" in spsolve.__module__ else K0, np.c_[Gc.T.toarray(), self.F1][free])
        self.W, self.d1 = Gc@self.U[:, :-1], Gc@self.U[:, -1]
        self.g0 = np.array([gap if g == "C" else 0. for g, _, _ in con])[~self.tied]

    def solve(self, s=1.):
        W, n = self.W, len(self.g0); d = self.d1*s; q = np.zeros(3*n)
        for it in range(20000):
            worst = 0.
            for i in range(n):
                k = 3*i; p = max(0., q[k+2]-(d[k+2]+self.g0[i]+q[k+2]/KN)/(W[k+2, k+2]+1/KN)); dq = p-q[k+2]
                if dq: d += W[:, k+2]*dq; q[k+2] = p
                w = max(W[k, k], W[k+1, k+1])+1/KT; new = q[k:k+2]-(d[k:k+2]+q[k:k+2]/KT)/w; r = np.hypot(*new)
                if r > MU*p: new = new*(MU*p/r)
                d2 = new-q[k:k+2]; worst = max(worst, abs(dq), abs(d2).max())
                if d2.any(): d += W[:, k:k+2]@d2; q[k:k+2] = new
            if worst < 1e-3*s: break
        else: raise RuntimeError("contact did not converge")
        u = self.U[:, :-1]@q+self.U[:, -1]*s; t = np.zeros((len(con), 3))
        t[~self.tied] = q.reshape(-1, 3); t[self.tied] = (-KN*(self.Gt@u)).reshape(-1, 3)
        gpf = []
        self.u, self.t = u, t
        for e, (_, nn, _) in self.els.items():
            f = -(self.KE[e]@u[dofs[e]]).reshape(-1, 3); gpf += [(m, e, *f[i]) for i, m in enumerate(nn)]
        links = [x for (g, a, b), ti in zip(con, t) if ti.any() for x in ((g, b, *ti), (g, a, *(-ti)))]
        R = self.K@u-self.F1*s
        for _, m, *f in links: R[3*m-3:3*m] -= f
        return ForceFlow(xyz, self.els, gpf, [(i+1, *f) for i, f in enumerate(self.F1.reshape(-1, 3)*s) if f.any()], [(m, *R[3*m-3:3*m]) for m in fix], links)


def contact_state(model):
    """Frozen contact of the last solve: (lower node, upper node, normal, kn, kt)."""
    out = []
    for (g, a, b), t in zip(con, model.t):
        if g == "A": out.append((a, b, (0, 0, 1), KN, KN))
        elif t[2] > 0: out.append((a, b, (0, 0, 1), KN, KT if np.hypot(t[0], t[1]) < .9999*MU*t[2] else 0.))
    return out


def feet(ff):
    """Force the casting puts on each pad (x, y, z)."""
    return {PADS[p][0]: ff.section((0, 0, -H), (0, 0, 1), IDS[p])["force"] for p in PADS}

def verify(ff, s):
    assert max(v[1] for v in ff.check().values()) < 1e-6
    assert np.allclose(sum(feet(ff).values()), FULL*s, atol=1e-3*30e3*s)
    M = sum(ff.section((0, 0, -H), (0, 0, 1), IDS[p])["moment"] for p in PADS)
    Mp = sum(np.cross(xyz[n]-[0, 0, -H], f) for n, f in ff.app.items())
    assert np.allclose(M, Mp, atol=1e-3*abs(Mp).max()), (M, Mp)


if __name__ == "__main__":
    print(len(els), "elements,", len(xyz), "nodes"); m = Model()
    for s in (.1, .3, 1.):
        ff = m.solve(s); verify(ff, s)
        print(f"load {s*100:3.0f}%  downward force per foot [N]", {k: round(-f[2]) for k, f in feet(ff).items()},
              " sideways", {k: round(f[0]) for k, f in feet(ff).items()}, flush=True)
    print("ALL CHECKS PASSED")
    from forceflow_view import view
    col = {1: "#8a8984", 2: "#4a5a78", 3: "#4a5a78", 4: "#4a5a78", 5: "#f47230"}
    view(ff, (0, 0, -1), n=120, part_colors=col, screenshot="casting_3d.png", camera=[(230, -330, 230), (0, 0, 42), (0, 0, 1)])
