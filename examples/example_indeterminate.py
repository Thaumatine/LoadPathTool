"""Statically indeterminate example: windowed iron beam on three posts.

  part 1  beam          ductile iron  CTETRA10, two windows -> upper + lower chord
  part 2  left post     steel         CHEXA, bonded to the beam
  part 3  centre post   aluminium     CHEXA, contact, initial gap GAP, friction
  part 4  right post    steel         CHEXA, contact, friction
Load: P downwards on a patch between the centre and right posts. Post feet fixed.
Small strain, elastic, each load solved in one step (no friction history).
Lengths mm, forces N. Needs numpy, scipy (pypardiso is used if installed)."""
import itertools
import sys
import numpy as np
import scipy.sparse as sp
try: from pypardiso import spsolve
except ImportError: from scipy.sparse.linalg import spsolve
from forceflow import ForceFlow

H, KN, KT, MU, GAP = 5., 2e6, 5e5, .15, .02
MAT = {"iron": (170e3, .275), "steel": (210e3, .30), "aluminium": (70e3, .33)}
BASE = {1: "iron", 2: "steel", 3: "aluminium", 4: "steel"}
NAMES = {2: "left", 3: "centre", 4: "right"}
S = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
MID = [(0,1),(1,2),(2,0),(0,3),(1,3),(2,3)]


def C_(mat):
    E, nu = MAT[mat]; l, m = E*nu/(1+nu)/(1-2*nu), E/2/(1+nu)
    C = np.diag([2*m]*3+[m]*3); C[:3, :3] += l; return C
def Bm(G):
    B = np.zeros((6, 3*len(G)))
    for a, (x, y, z) in enumerate(G):
        B[:, 3*a:3*a+3] = [[x,0,0],[0,y,0],[0,0,z],[y,x,0],[0,z,y],[z,0,x]]
    return B
def tet10(X, C):
    T = np.c_[np.ones(4), X[:4]]; g = np.linalg.inv(T)[1:].T; V = abs(np.linalg.det(T))/6
    K = np.zeros((30, 30)); a, b = .5854101966249685, .1381966011250105
    for q in range(4):
        L = np.full(4, b); L[q] = a
        B = Bm([(4*L[i]-1)*g[i] for i in range(4)]+[4*(L[i]*g[j]+L[j]*g[i]) for i, j in MID])
        K += B.T@C@B*V/4
    return K
def hex8i(X, C):
    """Hex8 with incompatible modes (no shear locking in bending)."""
    K = np.zeros((33, 33)); J0 = (S/8).T@X; J0i = np.linalg.inv(J0)
    for g in S/np.sqrt(3):
        dN = np.array([[S[a,i]*np.prod([1+S[a,j]*g[j] for j in range(3) if j != i])/8
                        for i in range(3)] for a in range(8)])
        J = dN.T@X
        B = Bm(np.vstack([dN@np.linalg.inv(J).T, np.diag(-2*g)@J0i.T]))
        K += B.T@C@B*np.linalg.det(J)
    return K[:24,:24]-K[:24,24:]@np.linalg.solve(K[24:,24:], K[24:,:24])


xyz, els, key = {}, {}, {}
def node(part, p):
    k = (part, *np.round(np.array(p)*2).astype(int))
    if k not in key: key[k] = len(key)+1; xyz[key[k]] = np.array(p, float)*H
    return key[k]
def add(part, typ, pts): els[len(els)+1] = (typ, [node(part, p) for p in pts], part)
ZP = 12                                                   # post height in cells (60 mm)
for x, y, z in itertools.product(range(32), range(4), range(ZP, ZP+8)):
    if ZP+2 <= z < ZP+6 and (6 <= x < 13 or 19 <= x < 26): continue        # windows
    for perm in itertools.permutations(range(3)):
        v = [np.array([x, y, z], float)]
        for i in perm: v.append(v[-1]+np.eye(3)[i])
        if np.linalg.det(np.diff(v, axis=0)) < 0: v[1], v[2] = v[2], v[1]
        add(1, "CTETRA", v+[(v[i]+v[j])/2 for i, j in MID])
POST = {2: 0, 3: 14, 4: 28}
for p, x0 in POST.items():
    for x, y, z in itertools.product(range(x0, x0+4), range(4), range(ZP)):
        add(p, "CHEXA", (S+1)/2+[x, y, z])
con = [(NAMES[p], n, key[(1, *k)]) for (p, *k), n in key.items() if p > 1 and k[2] == 2*ZP]
fix = [n for (p, x, y, z), n in key.items() if z == 0]
top = [n for (p, x, y, z), n in key.items() if p == 1 and z == 2*(ZP+8) and 42 <= x <= 48]
N = 3*len(xyz); XC = {p: np.array([(x0+2)*H, 2*H, 30.]) for p, x0 in POST.items()}
IDS = {p: [e for e, v in els.items() if v[2] == p] for p in (1, 2, 3, 4)}
dofs = {e: (3*np.array(v[1])[:, None]-3+np.arange(3)).ravel() for e, v in els.items()}


class Model:
    def __init__(self, mats=BASE, gap=GAP):
        cache, self.KE, I, J, V = {}, {}, [], [], []
        for e, (t, nn, p) in els.items():
            X = np.array([xyz[n] for n in nn]); X = X-X[0]
            k = (t, p, X.tobytes())
            if k not in cache: cache[k] = (tet10 if t == "CTETRA" else hex8i)(X, C_(mats[p]))
            self.KE[e] = cache[k]; d = dofs[e]
            I.append(np.repeat(d, len(d))); J.append(np.tile(d, len(d))); V.append(cache[k].ravel())
        self.K = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (N, N))
        # the bonded left post is part of the structure; the other contacts are condensed
        self.A = np.array([a for _, a, _ in con]); self.B = np.array([b for _, _, b in con])
        self.tied = np.array([g == "left" for g, _, _ in con]); m = len(con)
        rows = np.arange(3*m); one = np.ones(3*m)
        up = (3*self.B[:, None]-3+np.arange(3)).ravel(); lo = (3*self.A[:, None]-3+np.arange(3)).ravel()
        G = sp.csr_matrix((np.r_[one, -one], (np.r_[rows, rows], np.r_[up, lo])), (3*m, N))
        t3 = np.repeat(self.tied, 3); self.Gt, self.Gc = G[t3], G[~t3]
        self.free = np.setdiff1d(np.arange(N), (3*np.array(fix)[:, None]-3+np.arange(3)).ravel())
        F1 = np.zeros(N); F1[3*np.array(top)-1] = -1/len(top)              # unit load
        K0 = (self.K+KN*self.Gt.T@self.Gt).tocsr()[self.free][:, self.free]
        self.U = np.zeros((N, self.Gc.shape[0]+1))                         # unit responses
        self.U[self.free] = spsolve(K0.tocsc() if "scipy" in spsolve.__module__ else K0,
                                    np.c_[self.Gc.T.toarray(), F1][self.free])
        self.W = self.Gc@self.U[:, :-1]; self.d1 = self.Gc@self.U[:, -1]
        self.g0 = np.array([gap if g == "centre" else 0. for g, _, _ in con])[~self.tied]

    def solve(self, P):
        """Block Gauss-Seidel on contact forces: normal >= 0, friction <= MU * normal."""
        app = [(n, 0., 0., -P/len(top)) for n in top]; F = np.zeros(N)
        for n, *f in app: F[3*n-3:3*n] += f
        W, n = self.W, len(self.g0); d = self.d1*P; q = np.zeros(3*n); con_ = [c for c, t in zip(con, self.tied) if not t]
        for it in range(20000):
            worst = 0.
            for i in range(n):
                k = 3*i
                p = max(0., q[k+2]-(d[k+2]+self.g0[i]+q[k+2]/KN)/(W[k+2, k+2]+1/KN))
                dq = p-q[k+2]; worst = max(worst, abs(dq))
                if dq: d += W[:, k+2]*dq; q[k+2] = p
                w = max(W[k, k], W[k+1, k+1])+1/KT
                new = q[k:k+2]-(d[k:k+2]+q[k:k+2]/KT)/w; r = np.hypot(*new)
                if r > MU*p: new = new*(MU*p/r)
                dq2 = new-q[k:k+2]; worst = max(worst, abs(dq2).max())
                if dq2.any(): d += W[:, k:k+2]@dq2; q[k:k+2] = new
            if worst < 1e-8*P: break
        else: raise RuntimeError("contact did not converge")
        u = self.U[:, :-1]@q+self.U[:, -1]*P
        t = np.zeros((len(con), 3)); t[~self.tied] = q.reshape(-1, 3)
        t[self.tied] = (-KN*(self.Gt@u)).reshape(-1, 3)
        gpf = []
        for e, (_, nn, _) in els.items():
            f = -(self.KE[e]@u[dofs[e]]).reshape(-1, 3); gpf += [(n, e, *f[i]) for i, n in enumerate(nn)]
        links = []
        for (g, a, b), ti in zip(con, t):
            if ti.any(): links += [(g, b, *ti), (g, a, *(-ti))]
        R = self.K@u-F
        for _, n, *f in links: R[3*n-3:3*n] -= f
        ff = ForceFlow(xyz, els, gpf, app, [(n, *R[3*n-3:3*n]) for n in fix], links)
        qq = q.reshape(-1, 3); shut = qq[:, 2] > 0
        slide = shut & (np.linalg.norm(qq[:, :2], axis=1) > .9999*MU*qq[:, 2])
        info = {g: f"{sum(shut[i] for i in range(len(con_)) if con_[i][0] == g)}/{sum(c[0] == g for c in con_)} closed, "
                   f"{sum(slide[i] for i in range(len(con_)) if con_[i][0] == g)} sliding" for g in ("centre", "right")}
        return ff, info, it+1


def post_forces(ff):
    """Compression in each post, from a section cut at mid height."""
    return {NAMES[p]: -ff.section(XC[p], (0, 0, 1), IDS[p])["axial"] for p in POST}

def chord_forces(ff):
    """Vertical force through the chords above/below window 2, either side of the load."""
    out = {}
    for name, zlo, zhi in (("upper", 90, 100), ("lower", 60, 70)):
        ids = [e for e in IDS[1] if zlo < np.mean([xyz[n][2] for n in els[e][1]]) < zhi]
        for side, x, sg in (("towards centre", 100., 1), ("towards right", 125., -1)):
            out[side, name] = -sg*ff.section((x, 10, 80), (1, 0, 0), ids)["force"][2]
    return out

def verify(ff, P):
    c = ff.check(); assert max(v[1] for v in c.values()) < 1e-6, c
    assert abs(sum(post_forces(ff).values())-P) < 1e-4*P
    O = np.zeros(3); M = np.zeros(3)                      # global moment balance through the posts
    for p in POST:
        s = ff.section(XC[p], (0, 0, 1), IDS[p]); M += s["moment"]+np.cross(XC[p], s["force"])
    Mp = sum(np.cross(xyz[n], f) for n, f in ff.app.items())
    assert np.allclose(M, Mp, atol=1e-4*abs(Mp).max()), (M, Mp)


def plot(model):
    """Writes indeterminate_flow.png and indeterminate_shares.png."""
    import pyvista as pv, matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from forceflow_view import view
    col = {1: "#8a8984", 2: "#4a5a78", 3: "#f47230", 4: "#4a5a78"}
    p = pv.Plotter(off_screen=True, shape=(2, 1), window_size=(1400, 1700), border=False)
    for i, P in enumerate((2e3, 40e3)):
        ff, _, _ = model.solve(P); f = post_forces(ff); p.subplot(i, 0)
        view(ff, (0, 0, -1), n=70, plotter=p, part_colors=col, radius=.35, camera=[(80, -330, 62), (80, 10, 47), (0, 0, 1)],
             title=f"{P/1e3:.0f} kN: " + ("gap open, two posts carry the load" if i == 0 else "gap closed, three posts carry the load"))
        mat = {2: "steel, bonded", 3: "aluminium, 0.02 mm gap", 4: "steel, contact"}
        for q in POST:
            x = XC[q][0]
            p.add_point_labels([[x, 0, -7]], [f"{mat[q]}\n{abs(f[NAMES[q]])/1e3:.1f} kN ({100*abs(f[NAMES[q]])/P:.0f}%)"],
                               font_size=22, text_color="#0b0b0b", shape=None, show_points=False, always_visible=True, justification_horizontal="center", justification_vertical="center")
        p.add_mesh(pv.Arrow(start=(112.5, 10, 118), direction=(0, 0, -1), scale=16), color="#0b0b0b")
        p.camera.parallel_projection = True; p.camera.parallel_scale = 76
    p.screenshot("indeterminate_flow.png")
    Ps = np.array([1, 2, 2.5, 3, 3.5, 4, 5, 7, 10, 15, 20, 30, 45, 60])*1e3
    F = np.array([list(post_forces(model.solve(P)[0]).values()) for P in Ps]); sh = 100*F/Ps[:, None]
    print(np.c_[Ps, sh].round(1))
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="#fcfcfb"); ax.set_facecolor("#fcfcfb")
    for j, (n, c) in enumerate((("Left, steel", "#257de0"), ("Centre, aluminium", "#f47230"), ("Right, steel", "#00b894"))):
        ax.plot(Ps/1e3, sh[:, j], color=c, lw=2, marker="o", ms=5); ax.text(61.5, sh[-1, j], n, va="center", fontsize=12, color="#0b0b0b")
    ax.set_ylim(-3, 85); ax.set_xlim(0, 61); ax.set_xlabel("Applied load (kN)", fontsize=12); ax.set_ylabel("Share of load (%)", fontsize=12)
    ax.grid(axis="y", color="#e4e3de"); ax.set_axisbelow(True); ax.tick_params(labelsize=11)
    for k in ("top", "right"): ax.spines[k].set_visible(False)
    ax.set_title("The centre post takes over once its gap closes", loc="left", fontsize=14)
    fig.savefig("indeterminate_shares.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    print(len(els), "elements,", len(xyz), "nodes")
    base = Model()
    print("\n  load P      left    centre     right   [N]   shares            contact")
    for P in (2e3, 5e3, 10e3, 20e3, 40e3, 60e3):
        ff, info, it = base.solve(P); verify(ff, P); f = post_forces(ff)
        print(f"{P:8.0f} "+"".join(f"{x:10.0f}" for x in f.values())+"         "
              +" / ".join(f"{100*x/P:.0f}%" for x in f.values())+f"   {info} it {it}")
    print("\nSame load, different stiffness (P = 40 kN):")
    for name, m in (("base", base), ("centre post steel", Model({**BASE, 3: "steel"})),
                    ("no gap", Model(gap=0.)), ("gap never closes", Model(gap=9.))):
        ff, _, _ = m.solve(40e3); verify(ff, 40e3); f = post_forces(ff)
        print(f"  {name:20s}"+"".join(f"{x:10.0f}" for x in f.values()))
    ff, _, _ = base.solve(40e3); f = post_forces(ff); c = chord_forces(ff)
    print("\nInside the casting at 40 kN, vertical force carried past window 2:")
    for side in ("towards centre", "towards right"):
        a, b = c[side, "upper"], c[side, "lower"]
        print(f"  {side:15s} upper chord {a:8.0f}   lower chord {b:8.0f}   sum {a+b:8.0f}")
    assert abs(sum(c.values())-40e3) < 1e-3*40e3
    assert abs(c["towards right", "upper"]+c["towards right", "lower"]-f["right"]) < 1e-3*40e3
    print("ALL CHECKS PASSED")
    if "--plot" in sys.argv: plot(base)
