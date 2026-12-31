"""Shafts and gears: horizontal - bevel - vertical - bevel - horizontal, rotation held through RBEs.

1. A rotational SPC on an RBE is a support, not a load.
2. Torque: exact in every shaft, straight lines from tooth to support.
3. Force lines with shafts=: no corkscrews, and every bearing still gets its exact force.
4. Bearings as RBE - CBUSH - RBE: lines pass through them to the housing.
5. With 40 parts the shafts and their gears are found by themselves, and idle parts are recognised."""
import os, sys, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
import numpy as np
from scipy.spatial import cKDTree
import example_gearbox as g
from flowlines import FlowField, LINK, LOAD
from forceflow import ForceFlow
from forceflow_view import busy_parts, flow_lines, view, view_torque
from shafts import find_shafts, shaft_torque

length = lambda x: np.linalg.norm(np.diff(x, axis=0), axis=1).sum(); SH = (1, 2, 3); peak = {1: g.T1, 2: g.T1 * g.A1 / g.R1, 3: g.T1 * g.A1 / g.R1 * g.R3 / g.A3}
for springs in (False, True):
    G = g.Gearbox(springs=springs); f = G.solve(); assert max(v for _, v in f.check().values()) < 1e-9; print("bearings:", "RBE - CBUSH - RBE" if springs else "contact")
    for i in SH:
        t = shaft_torque(f, [i], g.SHAFTS[i]); print(t); assert np.isclose(t.peak, peak[i], rtol=1e-6) and t.left < 1e-6 * t.peak and np.isclose(abs(t.axis @ g.AXIS[i][1]), 1, atol=1e-6) and t.ff.check()["node"][1] < 1e-9
        F = FlowField(t.ff, t.direction); L = F.trace(*F.seeds_all(300)[:2]); assert np.isclose(F.inflow(), peak[i], rtol=.01) and F.imbalance < 1e-9
        way = np.mean([length(r[0]) for r in L]) / np.ptp([s[1] for s in t.sources if abs(s[2]) > .5 * t.peak]); print(f"   torque lines are {way:.2f} x the distance between the gears or from gear to support"); assert way < 2.2      # in and out along the gear radius included
    bore = {q[2]: q[0] for q in G.pairs}; tree = cKDTree([G.xyz[q[1]] for q in G.pairs]); at = lambda x: [G.pairs[k][0] for k in tree.query(x)[1]]
    for d in np.eye(3):
        F = FlowField(f, d, SH); tooth = sum(max(q @ d, 0) for q in G.forces().values()); assert np.isclose(F.entering(LOAD), tooth); true = dict.fromkeys(bore.values(), 0.); field, lines = dict(true), dict(true)
        for (_, n), q in f.link.items():
            if n in bore: true[bore[n]] += q @ d
        k = np.flatnonzero((F.kind == LINK) & (np.repeat(F.part(np.arange(len(F.T))), 4) == 4))                 # what the field sends into each housing seat
        for b, q in zip(at(F.X[F.nodes_of(k)].mean(1)), F.q[k]): field[b] -= q
        w = tooth / 1500
        for seeds in (F.seeds_load(1500), F.seeds_support(w)):       # and what the lines carry there
            for r in F.trace(*seeds[:2]):
                part = F.part(r[4]) == 4; k = np.flatnonzero(part[:-1] != part[1:])
                if len(k):
                    for b, sign in zip(at(r[0][k + 1]), part[k + 1]): lines[b] += w if sign else -w
        print(f"   force along {d}: load {tooth:.0f} N, bearings", {b.replace(" shaft, bearing", ""): (round(true[b]), round(lines[b])) for b in true}, "(exact, lines)")
        assert all(abs(field[b] - true[b]) < 1e-6 * tooth and abs(lines[b] - true[b]) < .05 * tooth for b in true)

with warnings.catch_warnings(record=True) as w: warnings.simplefilter("always"); A = flow_lines(f, (1, 0, 0))[0]; assert any("shafts=[" in str(x.message) for x in w)
with warnings.catch_warnings(): warnings.simplefilter("error"); B = flow_lines(f, (1, 0, 0), shafts=SH)[0]
a, b = (np.mean([length(l["points"]) for l in x]) for x in (A, B)); print(f"mean length of a force line {a:.0f} mm, with shafts= {b:.0f} mm"); assert b < .3 * a and {l["start_part"] for l in B} == {1, 2, 3}

# an SPC table without moments, but with a row for the held node, is understood as well
n, F = f.rows("spc"); h = ForceFlow(f.xyz, f.elements, [(*k, *v) for k, v in f.gpf.items()], [(k, *v) for k, v in f.app.items()], [(k, *v) for k, v in zip(n.tolist(), F)], [(*k, *v) for k, v in f.link.items()])
assert np.isclose(FlowField(h, (0, 1, 0)).entering(LOAD), sum(max(q[1], 0) for q in G.forces().values()))
view_torque(f, {g.SHAFTS[i]: [i] for i in SH}, screenshot="torque.png"); assert os.path.getsize("torque.png") > 1e4

for springs in (False, True):
    G = g.Gearbox(springs=springs); N = G.many_parts(); f = G.solve(); found = find_shafts(f, N); print(len(N), "parts, shafts found:", {k: [N[i] for i in v] for k, v in found.items()})
    assert found == {s: [i for i, n in N.items() if n == s or n.startswith(s + ", gear")] for s in g.SHAFTS.values()}
F = FlowField(f, (0, 1, 0), [i for v in found.values() for i in v]); busy = {N.get(i, "spring") for i in busy_parts(F)}; assert not any("bolt" in n or n == "cover" for n in busy) and all(n in busy for n in N.values() if "block" in n)
view(f, (0, 1, 0), shafts="auto", color_by="end", names=N, screenshot="parts.png"); view_torque(f, screenshot="auto.png"); assert os.path.getsize("parts.png") > 1e4 and os.path.getsize("auto.png") > 1e4
import example_3d; assert not find_shafts(example_3d.Model().solve())                 # square pads are not shafts
print("ALL CHECKS PASSED")
