"""Load paths in a typical two-storey timber-frame house (9.6 x 7.2 m). SI units: m, N.

Studs, joists and trusses are 3D beams (C24), sheathing is shear panels. Loads act at the
nodes. Linear elastic, small displacements, supports hold in both directions (anchored sill).
Ground floor either has a load-bearing centre wall or, with open_plan=True, a glulam beam on
two posts. Loads are characteristic values without safety factors: an illustration, not a design.

    python example_house.py            # table of results
"""
import itertools
from collections import defaultdict
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from forceflow import ForceFlow

L, W, S1, H = 9.6, 7.2, .6, 2.5                 # length, width, stud spacing, storey height
PITCH = np.tan(np.radians(30)); ROWS = (0., .9, 2.1, 2.5)
XS = np.round(np.arange(0, L+.01, S1), 3); YS = np.round(np.arange(0, W+.01, S1), 3); TX = XS[::2]
E, G, EB, GB = 11e9, .69e9, 3.5e9, 1.08e9       # C24 timber, OSB
SLIP = .25                                       # panel stiffness left after nail slip
#            wall: (axis, fixed coordinate, storey) -> openings (from, to, sill, head)
OPEN = {("front", 0): [(1.8, 3.0, .9, 2.1), (5.4, 7.2, 0, 2.1)], ("front", 1): [(1.8, 3.0, .9, 2.1), (6.6, 7.8, .9, 2.1)],
        ("back", 0): [(1.2, 2.4, .9, 2.1), (4.2, 5.4, 0, 2.1), (7.2, 8.4, .9, 2.1)], ("back", 1): [(1.2, 2.4, .9, 2.1), (7.2, 8.4, .9, 2.1)],
        ("left", 0): [(3.0, 4.2, .9, 2.1)], ("left", 1): [(3.0, 4.2, .9, 2.1)], ("right", 0): [], ("right", 1): [(3.0, 4.2, .9, 2.1)],
        ("centre", 0): [(3.6, 4.8, 0, 2.1)]}
SEC = {"stud": (.045, .145), "trimmer": (.09, .145), "plate": (.09, .145), "header": (.09, .22), "joist": (.045, .22), "rim": (.045, .22),
       "chord": (.045, .17), "web": (.045, .095), "batten": (.045, .07), "beam": (.115, .315), "post": (.115, .115), "sill": (.045, .145)}


class House:
    def __init__(self, open_plan=False):
        self.id, self.xyz, self.el, self.bars = {}, {}, {}, []       # bars: drawn members
        self.open_plan = open_plan
        for w in ("front", "back"):
            for s in (0, 1): self.wall(w, s)
        for w in ("left", "right"):
            for s in (0, 1): self.wall(w, s)
        if open_plan:
            self.line("beam", "centre", [(x, W/2, H) for x in XS], (0, 0, 1), pin="ends")
            for x in (3.6, 6.0): self.line("post", "centre", [(x, W/2, 0), (x, W/2, H)], (0, 1, 0))
        else: self.wall("centre", 0)
        self.floor(); self.roof(); self.solve_setup()

    # ---------- building ----------
    def node(self, p):
        k = tuple(np.round(p, 3)+0.)
        if k not in self.id: self.id[k] = len(self.id)+1; self.xyz[self.id[k]] = np.array(k)
        return self.id[k]
    def line(self, sec, part, pts, up, pin="ends", mat=E):
        """A member through pts; pin: 'ends', 'all' (pinned at every point) or None."""
        n = [self.node(p) for p in pts]; self.bars.append((sec, part, pts[0], pts[-1], up))
        for i in range(len(n)-1):
            a, b = pin == "all" or pin == "ends" and i == 0, pin == "all" or pin == "ends" and i == len(n)-2
            self.el[len(self.el)+1] = ("bar", [n[i], n[i+1]], part, dict(sec=sec, up=up, pin=(a, b)))
    def tie(self, part, a, b, area): self.el[len(self.el)+1] = ("tie", [self.node(a), self.node(b)], part, dict(ea=EB*area))
    def panel(self, part, p, t, g=GB): self.el[len(self.el)+1] = ("panel", [self.node(q) for q in p], part, dict(gt=g*t*SLIP))
    def wall(self, w, s):
        long = w in ("front", "back", "centre"); c = {"front": 0, "back": W, "centre": W/2, "left": 0, "right": L}[w]; U = XS if long else YS
        P = lambda u, z: (u, c, z+s*H) if long else (c, u, z+s*H)
        out = (0, 1, 0) if long else (1, 0, 0); ops = OPEN[w, s]
        hole = lambda u, z: any(a < u < b and lo <= z < hi for a, b, lo, hi in ops)
        for u in U:
            zs, run = ROWS, []
            for z0, z1 in zip(zs, zs[1:]):
                if hole(u, z0):
                    if run: self.line("stud", w, run, out)
                    run = []
                else: run = (run or [P(u, z0)])+[P(u, z1)]
            edge = any(u in (a, b) for a, b, *_ in ops)
            if run: self.line("trimmer" if edge else "stud", w, run, out)
        self.line("plate", w, [P(u, H) for u in U], out, pin=None)
        if s: self.line("sill", w, [P(u, 0) for u in U], out, pin=None)
        for a, b, lo, hi in ops:
            r = [P(u, hi) for u in U if a <= u <= b]; self.line("header", w, r, (0, 0, 1))
            if lo: self.line("sill", w, [P(u, lo) for u in U if a <= u <= b], out)
        for u0, u1 in zip(U, U[1:]):
            m = (u0+u1)/2
            for z in ROWS[1:3]:
                if not (hole(m, z-.01) and hole(m, z)): self.tie(w, P(u0, z), P(u1, z), .011*.6)
            for z0, z1 in zip(ROWS, ROWS[1:]):
                if not hole(m, z0): self.panel(w, [P(u0, z0), P(u1, z0), P(u1, z1), P(u0, z1)], .011)
    def floor(self):
        h = len(YS)//2
        for x in XS[1:-1]:
            for y in (YS[:h+1], YS[h:]): self.line("joist", "floor", [(x, v, H) for v in y], (0, 0, 1))
        for y in YS[1:-1]:
            for a, b in zip(XS, XS[1:]): self.tie("floor", (a, y, H), (b, y, H), .022*S1)
        for (a, b), (c, d) in itertools.product(zip(XS, XS[1:]), zip(YS, YS[1:])): self.panel("floor", [(a, c, H), (b, c, H), (b, d, H), (a, d, H)], .022)
    def roof(self):
        z0 = 2*H; top = lambda y: z0+min(y, W-y)*PITCH; h = len(YS)//2
        for x in TX:
            self.line("chord", "roof", [(x, y, z0) for y in YS], (0, 0, 1))
            for y in (YS[:h+1], YS[h:]): self.line("chord", "roof", [(x, v, top(v)) for v in y], (0, 0, 1))
            for a, b in ((1.8, 2.4), (2.4, 3.6), (3.6, 4.8), (4.8, 5.4)):
                p = [(x, a, top(a)), (x, b, z0)] if a in (1.8, 3.6) else [(x, a, z0), (x, b, top(b))]
                self.line("web", "roof", p, (1, 0, 0))
        for a, b in zip(TX, TX[1:]):
            for y in YS[1:-1]:
                self.line("batten", "roof", [(a, y, top(y)), (b, y, top(y))], (0, 0, 1), pin="all"); self.tie("ceiling", (a, y, z0), (b, y, z0), .013*S1)
            for c, d in zip(YS, YS[1:]):
                self.panel("roof", [(a, c, top(c)), (b, c, top(c)), (b, d, top(d)), (a, d, top(d))], .017, .5e9)
                self.panel("ceiling", [(a, c, z0), (b, c, z0), (b, d, z0), (a, d, z0)], .013, .7e9)

    # ---------- stiffness ----------
    def stiffness(self, typ, nn, a):
        X = np.array([self.xyz[n] for n in nn]); D = X[1]-X[0]; l = np.linalg.norm(D); K = np.zeros((6*len(nn),)*2)
        if typ == "tie":
            e = np.r_[-D/l, 0, 0, 0, D/l, 0, 0, 0]; return a["ea"]/l*np.outer(e, e)
        if typ == "panel":                                     # constant shear only
            s = D/l; q = X[3]-X[0]; h = np.linalg.norm(q); t = q/h; B = np.zeros(24)
            for i, (xi, et) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))): B[6*i:6*i+3] = et/(2*h)*s+xi/(2*l)*t
            return a["gt"]*l*h*np.outer(B, B)
        b, h = SEC[a["sec"]]; x = D/l; y = np.cross(a["up"], x); y /= np.linalg.norm(y); z = np.cross(x, y); R = np.kron(np.eye(4), np.array([x, y, z]))
        A, Iy, Iz = b*h, b*h**3/12, h*b**3/12; J = min(b, h)**3*max(b, h)/3*.8          # depth h along `up`
        k = K; k[0, 0] = k[6, 6] = E*A/l; k[0, 6] = k[6, 0] = -E*A/l; k[3, 3] = k[9, 9] = G*J/l; k[3, 9] = k[9, 3] = -G*J/l
        for (v, r), I, s in (((1, 5), Iz, 1), ((2, 4), Iy, -1)):
            i = [v, r, v+6, r+6]; k[np.ix_(i, i)] = E*I/l**3*np.array([[12, 6*l*s, -12, 6*l*s], [6*l*s, 4*l*l, -6*l*s, 2*l*l], [-12, -6*l*s, 12, -6*l*s], [6*l*s, 2*l*l, -6*l*s, 4*l*l]])
        rel = [d for e, o in zip(a["pin"], (0, 6)) if e for d in (4+o, 5+o)]
        for d in rel: k = k-np.outer(k[:, d], k[d])/k[d, d] if k[d, d] > 1e-6 else k
        return R.T@k@R
    def solve_setup(self):
        n = 6*len(self.xyz); I, J, V, self.K = [], [], [], {}
        for e, (t, nn, _, a) in self.el.items():
            k = self.stiffness(t, nn, a); d = np.concatenate([6*(i-1)+np.arange(6) for i in nn]); self.K[e] = (k, d); I.append(np.repeat(d, len(d))); J.append(np.tile(d, len(d))); V.append(k.ravel())
        K = sp.csc_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (n, n)); soft = np.tile([0, 0, 0, 1., 1., 1.], n//6)
        self.fix = [i for i, x in self.xyz.items() if x[2] == 0]; f = np.concatenate([6*(i-1)+np.arange(3) for i in self.fix])
        self.free = np.setdiff1d(np.arange(n), f); self.n = n; self.lu = splu((K+sp.diags(soft)).tocsc()[self.free][:, self.free])

    # ---------- loads ----------
    def nodal(self, case):
        F = defaultdict(lambda: np.zeros(3)); top = lambda y: 2*H+min(y, W-y)*PITCH
        def area(q, z, xs):                                   # vertical load per plan area
            for x in xs:
                for y in YS:
                    wx = (xs[1]-xs[0])*(.5 if x in (0, L) else 1); wy = S1*(.5 if y in (0, W) else 1); F[self.node((x, y, z(y)))][2] -= q*wx*wy
        if case == "snow": area(1600., top, TX)
        if case == "floor": area(2000., lambda y: H, XS)
        if case == "weight":
            area(600., top, TX); area(600., lambda y: H, XS)
            for e, (t, nn, w, a) in self.el.items():           # walls 0.4 kN/m2, on their panels
                if t == "panel" and w in ("front", "back", "left", "right", "centre"):
                    X = np.array([self.xyz[i] for i in nn]); A = np.linalg.norm(X[1]-X[0])*np.linalg.norm(X[3]-X[0])
                    for i in nn: F[i][2] -= 400*A/4
        if case == "wind":                                     # +y: pressure in front, suction behind
            for w, y, p in (("front", 0, 500.), ("back", W, 300.)):
                for s in (0, 1):
                    for u0, u1 in zip(XS, XS[1:]):
                        for z0, z1 in zip(ROWS, ROWS[1:]):
                            for u, z in itertools.product((u0, u1), (z0, z1)):
                                f = p*S1*(z1-z0)/4; hit = [(a, b) for a, b, lo, hi in OPEN[w, s] if a < u < b and lo <= z < hi and not (z == lo and lo > 0)]
                                to = [(u, 1.)] if not hit else [(hit[0][0], (hit[0][1]-u)/(hit[0][1]-hit[0][0])), (hit[0][1], (u-hit[0][0])/(hit[0][1]-hit[0][0]))]
                                for v, share in to: F[self.id[tuple(np.round((v, y, z+s*H), 3)+0.)]][1] += f*share
        return F
    def solve(self, case):
        F = self.nodal(case); f = np.zeros(self.n)
        for i, v in F.items(): f[6*(i-1):6*(i-1)+3] += v
        u = np.zeros(self.n); u[self.free] = self.lu.solve(f[self.free]); gpf, R = [], defaultdict(lambda: np.zeros(3))
        for e, (k, d) in self.K.items():
            q = -(k@u[d]).reshape(-1, 6)[:, :3]
            for i, v in zip(self.el[e][1], q): gpf.append((i, e, *v)); R[i] -= v
        spc = [(i, *(R[i]-F.get(i, np.zeros(3)))) for i in self.fix]
        els = {e: ({"bar": "CBAR", "tie": "CROD", "panel": "CQUAD4"}[t], nn, w) for e, (t, nn, w, _) in self.el.items()}
        return ForceFlow(self.xyz, els, gpf, [(i, *v) for i, v in F.items()], spc), u.reshape(-1, 6)[:, :3]


def lines(ff, direction, n=160, group=None, fine=25):
    """Split the member forces into n lines of equal force from load to support.

    Closed loops (force going round between sheathing and studs) are removed first; they
    carry nothing to a support. fine*n lines are traced; every fine-th is kept, sorted by
    group(line), so the lines drawn per group match its share. Load that acts straight on a
    support has no path and is left out. Returns [[vertex, ...]], force per line."""
    G_ = defaultdict(dict)
    for (a, b), q in ff.flow(direction).items(): G_[a][b] = q
    while True:                                                # cancel loops
        state, stack, cyc = {}, [], None
        for r in list(G_):
            if r in state: continue
            state[r] = 1; stack = [(r, iter(list(G_[r])))]
            while stack and cyc is None:
                v, it = stack[-1]
                w = next(it, None)
                if w is None: state[v] = 2; stack.pop(); continue
                if w not in G_[v]: continue
                if state.get(w) == 1: path = [x for x, _ in stack]; cyc = path[path.index(w):]+[w]
                elif w not in state: state[w] = 1; stack.append((w, iter(list(G_.get(w, {})))))
            if cyc: break
        if not cyc: break
        m = min(G_[a][b] for a, b in zip(cyc, cyc[1:]))
        for a, b in zip(cyc, cyc[1:]):
            G_[a][b] -= m
            if G_[a][b] <= 1e-9*max(m, 1): del G_[a][b]
    for b in [b for b in G_["LOAD"] if "SUPPORT" in G_[b]]: del G_["LOAD"][b]
    n *= fine; total = sum(G_["LOAD"].values()); w = total/n; used = defaultdict(float); out = []
    for i in range(n):
        v, p = "LOAD", ["LOAD"]
        while v != "SUPPORT" and G_[v]:                       # take the branch that is furthest behind its share
            t = sum(used[v, b] for b in G_[v])+w; s = sum(G_[v].values()); b = max(G_[v], key=lambda b: t*G_[v][b]/s-used[v, b]); used[v, b] += w; v = b; p.append(b)
        out.append(p)
    if group: out.sort(key=group)
    return out[fine//2::fine], w*fine


CASES = {"snow": (0, 0, -1), "floor": (0, 0, -1), "weight": (0, 0, -1), "wind": (0, 1, 0)}
def end_wall(h, p):
    """Wall whose member delivers the line to the ground."""
    return h.el[next(v[1] for v in reversed(p) if v[0] == "e")][2]

if __name__ == "__main__":
    from collections import Counter
    for op in (False, True):
        h = House(op); print("OPEN PLAN" if op else "CENTRE WALL", len(h.xyz), "nodes", len(h.el), "elements")
        for c, d in CASES.items():
            ff, u = h.solve(c); k = ff.check(); d = np.array(d); tot = sum(f@d for f in ff.app.values()); R = {n: -f@d for n, f in ff.spc.items()}
            assert max(v[1] for v in k.values()) < 1e-4, k; assert abs(sum(R.values())-tot) < 1e-4*tot
            P, w = lines(ff, d, group=lambda p: end_wall(h, p)); cnt = Counter(end_wall(h, p) for p in P); ends = Counter(p[-1] for p in P)
            by = defaultdict(float)
            for (n, e), f in ff.gpf.items():
                if n in R: by[h.el[e][2]] += f@d
            big = sorted(R, key=lambda n: -R[n])[:4]
            print(f"  {c:7s} {tot/1e3:6.1f} kN, max move {1e3*np.abs(u).max():.1f} mm |", {a: f"{v/1e3:.1f}" for a, v in by.items()}, "| lines", {a: round(x*w/1e3, 1) for a, x in cnt.items()}, set(ends), "| biggest", [(h.xyz[n][:2].tolist(), round(R[n]/1e3, 1)) for n in big])
