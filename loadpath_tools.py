"""Design questions on top of the flow lines.

through()          which force passes a rib/wall, where it comes from, where it goes
moved()            where the force went between two load steps or two designs
ustar()            tangent U* / U** from a stiffness matrix (symmetric, contact frozen)
stiffening_value() which elements reduce the deflection most per volume
"""
from collections import Counter
import numpy as np
import scipy.sparse as sp
from flowlines import FlowField, SUPPORT
from forceflow_view import flow_lines


def through(ff, direction, elements, n=2000, part_name=str, min_share=.25, field=None):
    """Lines that run through `elements` (a rib, wall, bolt...).

    Returns dict(lines, per_line, table={(from, to): force}, distinct, total). `distinct`
    counts each line once; `total` counts every pass, so total > distinct means that force
    circulates and uses the region more than once. A pass counts when
    its path inside is at least min_share of the region's length, so lines that only
    clip a corner are left out. "from" is "load" or the part whose support pulls."""
    el = set(elements); F = field or FlowField(ff, direction)
    X = np.array([ff.xyz[k] for e in el for k in ff.elements[e][1]]); size = np.ptp(X, axis=0).max()
    L, w = flow_lines(ff, direction, n, field=F); keep = []; passes = 0; E = np.array(sorted(el))
    for l in L:
        s = np.linalg.norm(np.diff(l["points"], axis=0), axis=1)
        i = np.isin(l["own"], E); run = np.cumsum(np.r_[True, i[1:] != i[:-1]]) - 1       # stretches in / out
        k = int((np.bincount(run, s * i) >= min_share * size).sum())
        if k: keep.append(l); passes += k
    c = Counter((part_name(l["start_part"]) if l["uplift"] else "load", part_name(l["end_part"])) for l in keep)
    return dict(lines=keep, per_line=w, distinct=w * len(keep), total=w * passes, table={k: v * w for k, v in c.most_common()})


def moved(before, after, direction, n=60, match_load=False, part_name=str):
    """Lines from the support that LOST force to the support that GAINED it.

    match_load=True first scales `before` to the load of `after` (compare load steps).
    Returns dict(lines, per_line, table={(from, to): force}, change=ForceFlow)."""
    d = np.asarray(direction, float); d = d / np.linalg.norm(d); tot = lambda f: sum(v @ d for v in f.app.values())
    if match_load: before = before.scaled(tot(after) / tot(before))
    if abs(tot(after) - tot(before)) > 1e-6 * abs(tot(after)): raise ValueError("Loads differ: use match_load=True")
    D = after.minus(before); D.app.clear(); F = FlowField(D, d); part = lambda t: D.elements[F.own[t]][2]
    gross = -F.q[(F.kind == SUPPORT) & (F.q < 0)].sum(); m = 4000
    t, lam, w = F.seeds_support(gross / m); R = F.trace(t, lam); out = []
    for (p, g, e, z, v), s in zip(R, t):
        if e == SUPPORT and part(z) != part(s):
            out.append(dict(points=p, flux=g, end=e, start_part=part(s), end_part=part(z), own=F.own[v], uplift=False))
    out.sort(key=lambda o: (str(o["start_part"]), str(o["end_part"])))
    table = Counter((part_name(o["start_part"]), part_name(o["end_part"])) for o in out)
    k = max(1, len(out) // n)
    return dict(lines=out[k // 2::k], per_line=w * k, table={a: b * w for a, b in table.most_common()}, change=D)


def contact_stiffness(pairs, index, ndof):
    """Frozen contact springs: pairs = (node a, node b, normal, kn, kt).
    Leave open nodes out. kt = 0 for sliding nodes ignores that friction follows the
    contact pressure, which can be badly wrong: prefer contact_from_steps()."""
    r, c, v = [], [], []
    for a, b, nrm, kn, kt in pairs:
        m = np.asarray(nrm, float); m = m / np.linalg.norm(m); k = kn * np.outer(m, m) + kt * (np.eye(3) - np.outer(m, m))
        I = np.r_[3 * index[a] + np.arange(3), 3 * index[b] + np.arange(3)]; K = np.block([[k, -k], [-k, k]])
        r.append(np.repeat(I, 6)); c.append(np.tile(I, 6)); v.append(K.ravel())
    return sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (ndof, ndof))


def contact_from_steps(late, early, u_late, u_early, index, pairs, kn, kt):
    """Effective contact springs over a small load step, from solver output only.

    pairs = [(group, node a, node b, normal)], b on the side the normal points to. The
    tangential stiffness is (friction change)/(slip change), so sliding contacts
    whose friction grows with pressure are represented. Capped at kn, kt."""
    out, z = [], np.zeros(3); at = lambda u, n: u[3 * index[n]:3 * index[n] + 3]
    for g, a, b, nrm in pairs:
        f1, f0 = late.link.get((g, b), z), early.link.get((g, b), z)
        if not (np.any(f1) or np.any(f0)): continue
        m = np.asarray(nrm, float); m = m / np.linalg.norm(m); df = f1 - f0
        du = at(u_late, b) - at(u_late, a) - at(u_early, b) + at(u_early, a); gn = du @ m; s = du - gn * m
        k1 = -(df @ m) / gn if abs(gn) > 1e-14 else kn; k2 = -(df @ s) / (s @ s) if s @ s > 1e-24 else kt
        out.append((a, b, m, float(np.clip(k1, 0, kn)), float(np.clip(k2, 0, kt))))
    return out


def _solver(A):
    """Solve with many right-hand sides; pypardiso when installed."""
    try:
        from pypardiso import PyPardisoSolver
        s = PyPardisoSolver(); A = A.tocsr(); s.factorize(A); return lambda B: s.solve(A, B)
    except ImportError:
        from scipy.sparse.linalg import splu
        return splu(A.tocsc()).solve


def ustar(K, index, fixed_dofs, load, nodes=None, mode="load", block=600):
    """Tangent U* at each node: 1 = rigidly tied to the load, 0 = not tied to it.

    K      tangent stiffness incl. contact, symmetric. First check that K^-1 * load gives
           the displacement change of the real nonlinear step
    index  {node: row/3};  load {node: (fx, fy, fz)} = the load increment
    mode   "load": U** (distributed load held constant); "displacement": U* (the
           loaded nodes keep their displacement). Returns ({node: value}, u)."""
    nd = K.shape[0]; F = np.zeros(nd)
    for n, f in load.items(): F[3 * index[n]:3 * index[n] + 3] += f
    free = np.setdiff1d(np.flatnonzero(K.diagonal() > 0), fixed_dofs); u = np.zeros(nd)
    S = _solver(K[free][:, free]); u[free] = S(F[free]).ravel(); E = F @ u / 2
    if mode == "displacement":
        held = np.concatenate([3 * index[n] + np.arange(3) for n in load]); free = np.setdiff1d(free, held)
        S = _solver(K[free][:, free])
    pos = np.full(nd, -1); pos[free] = np.arange(len(free)); out = {}
    todo = []
    for n in (nodes if nodes is not None else index):
        p = pos[3 * index[n]:3 * index[n] + 3]
        if (p < 0).any(): out[n] = 1. if n in load else 0.
        else: todo.append((n, p))
    for i in range(0, len(todo), block // 3):
        part = todo[i:i + block // 3]; P = np.array([p for _, p in part]).ravel(); B = np.zeros((len(free), len(P)))
        B[P, np.arange(len(P))] = 1; X = S(B)
        for j, (n, p) in enumerate(part):
            uc = u[free[p]]; dE = uc @ np.linalg.solve(X[p][:, 3 * j:3 * j + 3], uc) / 2
            out[n] = float(dE / E) if mode == "load" else float(dE / (E + dE))
    return out, u


def stiffening_value(ff_step, du, index, volumes=None):
    """{element: value}: share of the strain energy per share of the volume.

    ff_step = change in forces over a small load step (later.minus(earlier)), du = change
    in displacement. Making an element 1 % stiffer lowers the compliance by 1 % of its
    energy share, so 5 means five times the average payback per kg."""
    E = {}
    for (n, e), f in ff_step.gpf.items(): E[e] = E.get(e, 0.) - f @ du[3 * index[n]:3 * index[n] + 3] / 2
    V = {**ff_step.volumes(), **(volumes or {})}; tE = sum(E.values()); tV = sum(V[e] for e in E)
    return {e: (x / tE) / (V[e] / tV) for e, x in E.items()}, E


def support_influence(ff, unit_move, index):
    """How each element's stiffness steers force into one support.

    unit_move = change in displacement when only that support moves 1 mm along the
    direction of interest (one small extra load step with an enforced displacement).
    Returns {element: change of the support's reaction along that direction per
    100 % stiffness change}. First order: use it for sign and ranking."""
    g = {}
    for (n, e), f in ff.gpf.items(): g[e] = g.get(e, 0.) - f @ unit_move[3 * index[n]:3 * index[n] + 3]
    return g


def balance_value(influence, reaction, target=None):
    """{element: change in uneven loading per 100 % stiffness}; negative = evens out.

    influence = {support: support_influence(...)}, reaction = {support: force}. Unevenness is
    the standard deviation from `target` ({support: wanted force}; default: all equal).
    Give targets in proportion to what each support can carry if they differ."""
    m = sum(reaction.values()) / len(reaction); d = {k: reaction[k] - (target[k] if target else m) for k in reaction}
    s = np.sqrt(sum(x * x for x in d.values()) / len(d)); out = {}
    for k, g in influence.items():
        for e, x in g.items(): out[e] = out.get(e, 0.) + d[k] * x / (len(d) * s)
    return out


def branch_balance(ff, branches, direction):
    """How a load is split between parallel branches, and how even the split could be.

    A branch is any piece of material that carries part of the load next to others: a rib,
    wall, boss, bolt, or a strip of a thick section. branches = {name: (elements, point,
    normal)}: a cut through each, its normal pointing from the load towards the support.
    The cuts may face different ways, but together must separate load from support.
    direction = the force component to follow.

    Statics fixes the sum of the branch forces and their moments, so the most even split
    varies linearly with position. Returns {name: (force, best, avoidable)}; avoidable is
    the part that stiffness changes can move between branches."""
    d = np.asarray(direction, float); d = d / np.linalg.norm(d); names = list(branches)
    f = np.array([-ff.section(p, n, es)["force"] @ d for es, p, n in branches.values()])
    X = np.array([p for _, p, _ in branches.values()], float); X = X - X.mean(0); X = X - np.outer(X @ d, d)
    A = np.c_[np.ones(len(names)), X]; best = A @ np.linalg.lstsq(A, f, rcond=None)[0]
    return {k: (float(a), float(b), float(a - b)) for k, a, b in zip(names, f, best)}
