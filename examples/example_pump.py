"""10 kg pump on a folded steel bracket, shaken by the block of an inline six. mm, N, t, s.

The engine gives the bracket a MOTION, not a force. The force comes from the mass of the pump:
it runs from the pump through the bracket to the bolts, and turns round every half period.

Linear frequency response, as after bolt preload: the bracket is held where the four bolts clamp
it, and those spots follow the block. The block rolls about the crankshaft, which is the main
shaking of an inline six at order 3 (firing), 6 and 9.

    python example_pump.py        table and pictures (pump_*.png)
"""
import gmsh
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh, splu
try: from pypardiso import PyPardisoSolver
except ImportError: PyPardisoSolver = None
from forceflow import ForceFlow

T, W, D, H = 4., 180., 150., 130.                                # sheet thickness, width, depth of the shelf, height of the back plate
BOLTS = {"upper left": (62., -32.), "upper right": (-62., -32.), "lower left": (62., -106.), "lower right": (-62., -106.)}      # x, z on the block; left and right as seen from the pump
FEET = [(-50., 60.), (50., 60.), (-50., 125.), (50., 125.)]     # x, y on the shelf
PUMP, CG, INERTIA = .010, (0., 92., 75.), (28., 33., 33.)        # 10 kg, centre of gravity, moments of inertia t mm2 (Ixx, Iyy, Izz)
CRANK = (0., -280., -200.)                                       # a point on the roll axis, which runs along x
E, NU, RHO, LOSS, G = 210e3, .3, 7.85e-9, .04, 9810.             # loss factor .04 = 2 % damping
A_, B_ = .5854101966249685, .1381966011250105; MID = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]


def mesh(webs="none", size=11., T=T, feet=FEET):
    """Folded sheet: back plate on the block (y = 0) and shelf (top at z = 0). webs: "none", "one" or "two" side plates."""
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ; r = 6.
    def plate(pts, h, axis):
        p = [o.addPoint(*q) for q in pts]; s = o.addPlaneSurface([o.addCurveLoop([o.addLine(p[i], p[(i + 1) % len(p)]) for i in range(len(p))])])
        return [x for x in o.extrude([(2, s)], *(h * np.eye(3)[axis])) if x[0] == 3]
    q = {k: o.addPoint(-W / 2, y, z) for k, (y, z) in dict(a=(0, -H), b=(0, -r - T), c=(r + T, 0), d=(D, 0), e=(D, -T), f=(r + T, -T), g=(T, -r - T), h=(T, -H), m=(r + T, -r - T)).items()}
    c = [o.addLine(q["a"], q["b"]), o.addCircleArc(q["b"], q["m"], q["c"]), o.addLine(q["c"], q["d"]), o.addLine(q["d"], q["e"]), o.addLine(q["e"], q["f"]), o.addCircleArc(q["f"], q["m"], q["g"]), o.addLine(q["g"], q["h"]), o.addLine(q["h"], q["a"])]
    body = [x for x in o.extrude([(2, o.addPlaneSurface([o.addCurveLoop(c)]))], W, 0, 0) if x[0] == 3]
    side = {"none": [], "one": [-W / 2], "two": [-W / 2, W / 2 - T]}[webs]
    add = [v for x in side for v in plate([(x, 2., -2.), (x, D - 8, -2.), (x, D - 8, -14.), (x, 14., -H + 6), (x, 2., -H + 6)], T, 0)]
    if add: body = o.fuse(body, add)[0]
    cut = [(3, o.addCylinder(x, -1, z, 0, T + 2, 0, 5.5)) for x, z in BOLTS.values()] + [(3, o.addCylinder(x, y, -T - 1, 0, 0, T + 2, 4.5)) for x, y in feet]; body = o.cut(body, cut)[0]
    # clamped rings under the bolt heads and pump feet get their own edge in the mesh
    ring = [(2, o.addDisk(x, 0, z, 10.5, 10.5, zAxis=[0, 1, 0])) for x, z in BOLTS.values()] + [(2, o.addDisk(x, y, 0, 9, 9)) for x, y in feet]
    o.fragment(body, ring); o.synchronize(); gmsh.model.removeEntities([e for e in gmsh.model.getEntities(2) if not len(gmsh.model.getAdjacencies(*e)[0])], True)
    for k, v in {"Mesh.MeshSizeMax": size, "Mesh.MeshSizeMin": 3., "Mesh.MeshSizeFromCurvature": 12}.items(): gmsh.option.setNumber(k, v)
    gmsh.model.mesh.generate(3); gmsh.model.mesh.optimize("Netgen"); gmsh.model.mesh.setOrder(2)
    tag, X, _ = gmsh.model.mesh.getNodes(); X = X.reshape(-1, 3); of = np.zeros(int(tag.max()) + 1, int); of[tag.astype(int)] = np.arange(len(tag))
    ty, _, nn = gmsh.model.mesh.getElements(3); assert list(ty) == [11]; t = of[nn[0].astype(int)].reshape(-1, 10)[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]]; gmsh.finalize()
    use, t = np.unique(t, return_inverse=True); X = X[use]; t = t.reshape(-1, 10)
    for k, (i, j) in enumerate(MID): X[t[:, 4 + k]] = (X[t[:, i]] + X[t[:, j]]) / 2          # straight sides
    return X, t


class Pump:
    def __init__(self, webs="none", size=11., sheet=T, closer=0., lower=0., pump=PUMP):
        """closer, lower: the pump moved towards the block and down, mm."""
        feet = [(x, y - closer) for x, y in FEET]; cg = CG - np.array([0, closer, lower]); X, t = mesh(webs, size, sheet, feet); self.t = t; n = len(X); self.ref = n; self.X = X = np.vstack([X, cg]); c = X[t[:, :4]]; J = c[:, 1:] - c[:, :1]; V = np.abs(np.linalg.det(J)) / 6; ne = len(t)
        g3 = np.linalg.inv(J).transpose(0, 2, 1); g = np.concatenate([-g3.sum(1, keepdims=True), g3], 1); l, m = E * NU / (1 + NU) / (1 - 2 * NU), E / 2 / (1 + NU); C = np.diag([2 * m] * 3 + [m] * 3); C[:3, :3] += l; self.K = np.zeros((ne, 30, 30))
        for q in range(4):
            L = np.full(4, B_); L[q] = A_; N = np.stack([(4 * L[i] - 1) * g[:, i] for i in range(4)] + [4 * (L[i] * g[:, j] + L[j] * g[:, i]) for i, j in MID], 1); B = np.zeros((ne, 6, 30)); x, y, z = N.transpose(2, 0, 1)
            B[:, 0, 0::3] = x; B[:, 1, 1::3] = y; B[:, 2, 2::3] = z; B[:, 3, 0::3] = y; B[:, 3, 1::3] = x; B[:, 4, 1::3] = z; B[:, 4, 2::3] = y; B[:, 5, 0::3] = z; B[:, 5, 2::3] = x; self.K += np.einsum("eki,kl,elj,e->eij", B, C, B, V / 4, optimize=True)
        self._modes = None; self.dof = (3 * t[:, :, None] + np.arange(3)).reshape(ne, 30); K = sp.csr_matrix((self.K.ravel(), (np.repeat(self.dof, 30, 1).ravel(), np.tile(self.dof, (1, 30)).ravel())), (3 * n + 6, 3 * n + 6))
        w = np.bincount(t.ravel(), np.repeat(RHO * V, 10) * np.tile([1 / 36] * 4 + [4 / 27] * 6, ne), n); w /= w.sum() / (RHO * V.sum()); self.mass = np.r_[np.repeat(w, 3), [pump] * 3, np.array(INERTIA) * pump / PUMP]; self.weight = V.sum() * RHO
        on = lambda ax, p, r: np.flatnonzero((abs(X[:n, ax]) < 1e-6) & (np.hypot(*(np.delete(X[:n], ax, 1) - p).T) < r + 1e-3))
        self.bolts = {k: on(1, p, 10.5) for k, p in BOLTS.items()}; self.feet = [on(2, p, 9.) for p in feet]; self.fix = np.concatenate(list(self.bolts.values())); foot = np.concatenate(self.feet); self.foot = foot
        free = np.setdiff1d(np.arange(n), np.r_[self.fix, foot]); f3 = (3 * free[:, None] + np.arange(3)).ravel(); q = len(f3); I, J_, S = [f3, 3 * n + np.arange(6)], [np.arange(q), q + np.arange(6)], [np.ones(q), np.ones(6)]
        for a in range(3):                                        # feet move with the pump as one rigid body (RBE2)
            I.append(3 * foot + a); J_.append(np.full(len(foot), q + a)); S.append(np.ones(len(foot)))
            for b in range(3): I.append(3 * foot + a); J_.append(np.full(len(foot), q + 3 + b)); S.append(np.cross(np.eye(3)[b], X[foot] - X[n])[:, a])
        self.C = sp.csr_matrix((np.concatenate(S), (np.concatenate(I), np.concatenate(J_))), (3 * n + 6, q + 6)); self.k = (self.C.T @ K @ self.C).tocsc(); self.m = (self.C.T @ sp.diags(self.mass) @ self.C).tocsc(); self.n = n
        a = np.cross([1., 0, 0], X - CRANK); u = np.r_[a.ravel(), [1., 0, 0]]; self.base = u / np.linalg.norm(a[self.fix].mean(0)); self.d = a[self.fix].mean(0) / np.linalg.norm(a[self.fix].mean(0))      # rolling of the block, 1 on average at the bolts

    def modes(self, k=12):
        """The first k frequencies (Hz) and mode shapes, block held still."""
        if self._modes is None:
            o = {}; s = None
            if PyPardisoSolver: s = PyPardisoSolver(); A = self.k.tocsr(); s.factorize(A); o = dict(OPinv=LinearOperator(A.shape, matvec=lambda b: s.solve(A, np.asarray(b).ravel()), dtype=float))
            w, V = eigsh(self.k, k=k, M=self.m, sigma=0, **o); i = np.argsort(w); self._modes = np.sqrt(w[i]) / 2 / np.pi, self.C @ V[:, i]
            if s: s.free_memory(everything=True)
        return self._modes

    def curve(self, hz):
        """Acceleration of the pump for 1 g at the block, over a list of frequencies (sum of 12 modes)."""
        f, V = self.modes(); w2 = (2 * np.pi * np.asarray(hz)) ** 2; r = slice(3 * self.ref, 3 * self.ref + 3); part = V.T @ (self.mass * self.base) / np.einsum("ij,i,ij->j", V, self.mass, V)
        return np.linalg.norm(self.base[r] + (w2[:, None] / ((2 * np.pi * f) ** 2 * (1 + 1j * LOSS) - w2[:, None]) * part) @ V[r].T, axis=1)

    def shake(self, hz, g=1.):
        """Complex motion (absolute) for a block acceleration of g at the bolts."""
        w2 = (2 * np.pi * hz) ** 2; u0 = -g * G / w2 * self.base; b = self.C.T @ (w2 * self.mass * u0); A = self.k - w2 * self.m; B = LOSS * self.k
        if PyPardisoSolver: s = PyPardisoSolver(); r = s.solve(sp.bmat([[A, -B], [B, A]]).tocsr(), np.r_[b, 0 * b]); s.free_memory(everything=True); r = r[:len(b)] + 1j * r[len(b):]
        else: r = splu((A + 1j * B).tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True)).solve(b.astype(complex))
        return u0 + self.C @ r

    def forces(self, hz, u, phase=None):
        """The load path at one instant: a ForceFlow in balance, by default when the force on the block peaks."""
        w2 = (2 * np.pi * hz) ** 2; f = -(1 + 1j * LOSS) * np.einsum("eij,ej->ei", self.K, u[self.dof]); body = w2 * self.mass * u; N = np.zeros(3 * self.n + 6, complex); np.add.at(N, self.dof.ravel(), f.ravel()); N += body; F = body[:3 * self.n + 3].reshape(-1, 3).sum(0)
        if phase is None: th = np.linspace(0, np.pi, 721); phase = th[np.argmax(np.linalg.norm((F[:, None] * np.exp(1j * th)).real, axis=0))]
        s = np.exp(1j * phase); f, body, N = (f * s).real.reshape(-1, 10, 3), (body * s).real[:3 * self.n + 3].reshape(-1, 3), (N * s).real[:3 * self.n + 3].reshape(-1, 3); self.phase = phase; ids = np.arange(len(self.t)) + 1
        gpf = (self.t.ravel() + 1, np.repeat(ids, 10), f.reshape(-1, 3)); link = [("RBE", int(i) + 1, *-N[i]) for i in self.foot] + [("RBE", self.ref + 1, *N[self.foot].sum(0))]
        return ForceFlow({i + 1: x for i, x in enumerate(self.X)}, {int(i): ("CTETRA", (c + 1).tolist(), 1) for i, c in zip(ids, self.t)}, gpf, (), [(int(i) + 1, *-N[i]) for i in self.fix], link, [(i + 1, *b) for i, b in enumerate(body)])

    def bolt_forces(self, ff): n, R = ff.rows("spc"); return {k: R[np.isin(n - 1, i)].sum(0) for k, i in self.bolts.items()}


if __name__ == "__main__":
    from branches import branches
    from forceflow_view import view
    for webs in ("one", "two"):
        p = Pump(webs); f, _ = p.modes(); print(f"\n{webs} side plate(s): bracket {1000 * p.weight:.1f} kg, first modes {f[:3].round()} Hz")
        for hz, rpm in ((30., 600.), (f[0], 20 * f[0])):
            u = p.shake(hz); ff = p.forces(hz, u); a = np.linalg.norm(u[3 * p.ref:3 * p.ref + 3]) * (2 * np.pi * hz) ** 2 / G; L = np.linalg.norm(ff.load())
            print(f"{hz:4.0f} Hz (order 3 at {rpm:.0f} rpm): block 1 g, pump {a:.1f} g, {L:.0f} N on the block. Bolts N", {k: round(float(np.linalg.norm(v))) for k, v in p.bolt_forces(ff).items()}); assert max(v[1] for v in ff.check().values()) < 1e-6
            b = branches(ff); view(ff, b.d, 60, branches=b, sheet=T, camera=(.8, 1, .45), screenshot=f"pump_{webs}_{hz:.0f}Hz.png", title=f"{webs} side plate(s), {hz:.0f} Hz")
