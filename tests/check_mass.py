"""Gravity / g-load on a casting on four feet (friction contact) together with a surface load.

mass_load() must split the two, the flow lines must carry both, and the lines and the
branches must agree with the force on every foot."""
import os, sys, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
import numpy as np
import example_3d as ex
from branches import branches
from flowlines import FlowField, INSIDE, LOAD, SUPPORT
from forceflow import ForceFlow

RHO, G = 7.2e-9, np.array([0, 0, -1000 * 9810.])                 # t/mm3, mm/s2: 1000 g downwards
V = ForceFlow(ex.xyz, ex.els, ()).volumes(); W = {}
for e in ex.IDS[1]:                                              # consistent mass of a CTETRA10
    for i, n in enumerate(ex.els[e][1]): W[n] = W.get(n, 0) + RHO * V[e] * (-1 / 20 if i < 4 else 1 / 5) * G
weight = -sum(W.values())[2]; ff = ex.Model(extra=W).solve(); down = (0, 0, -1); foot = {k: -f[2] for k, f in ex.feet(ff).items()}
print(f"own weight at 1000 g {weight:.0f} N, surface load {-ex.FULL[2]:.0f} N, feet", {k: round(v) for k, v in foot.items()}); assert abs(sum(foot.values()) - weight + ex.FULL[2]) < 1

with warnings.catch_warnings(record=True) as w: warnings.simplefilter("always"); FlowField(ff, down); assert any("mass_load" in str(x.message) for x in w)
R = ff.mass_load({1: RHO}, G); print("split off as mass load", R.round(1)); assert np.allclose(R, [0, 0, -weight], atol=1e-6 * weight)
assert np.allclose(ff.rows("app")[1].sum(0), ex.FULL, atol=1e-6 * weight) and ff.check()["node"][1] < 1e-6
with warnings.catch_warnings(): warnings.simplefilter("error"); F = FlowField(ff, down)
print("in the lines: surface", round(F.entering(LOAD)), "mass", round(F.entering(INSIDE)), "imbalance", f"{F.imbalance:.0e}"); assert abs(F.entering(INSIDE) - weight) < 1e-6 * weight and F.imbalance < 1e-9

w = 25.; net = dict.fromkeys(foot, 0.); name = lambda t: ex.PADS[F.part(t)][0]
for seeds in (F.seeds_load(round(F.entering(LOAD) / w)), F.seeds_inside(w), F.seeds_support(w)):
    L = F.trace(*seeds[:2]); assert np.mean([r[2] == SUPPORT for r in L]) > .99
    for r, t in zip(L, seeds[0]):
        if r[2] == SUPPORT: net[name(r[3])] += seeds[2]
        if F.part(t) != 1: net[name(t)] -= seeds[2]              # started where a support pulls
print("lines per foot", {k: round(v) for k, v in net.items()}); assert all(abs(net[k] - foot[k]) < .01 * sum(foot.values()) for k in foot)
back = F.trace(*F.seeds_inside(200.)[:2], sign=-1); assert {r[2] for r in back} <= {LOAD, INSIDE, SUPPORT}      # backwards: to a load, or to where the mass is

b = branches(ff); print(b); assert len(b.rows) == 4 and b.error < 1e-6
assert np.allclose(sorted(r["force"][2] for r in b.at(0).rows), sorted(-v for v in foot.values()), atol=1e-3 * weight)
part = ff.minus(ff.scaled(.25)); assert np.allclose(part.load(), .75 * ff.load())
print("ALL CHECKS PASSED")
