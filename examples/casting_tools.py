"""The design tools of loadpath_tools.py on the casting of example_3d.py (a few minutes)."""
import numpy as np
import example_3d as ex
from loadpath_tools import (branch_balance, contact_from_steps, contact_stiffness, moved,
                            stiffening_value, through, ustar)

name = lambda p: ex.PADS.get(p, ("casting",))[0]
show = lambda t: ", ".join(f"{a}->{b} {v:.0f} N" for (a, b), v in t.items())
down, side = (0, 0, -1), (1, 0, 0)
cen = {e: np.mean([ex.xyz[n] for n in ex.els[e][1]], axis=0) for e in ex.IDS[1]}
front = [e for e in ex.RING if abs(cen[e][1]) > abs(cen[e][0]) and cen[e][1] < 0]

m = ex.Model(); full = m.solve(1.); u1 = m.u.copy(); ex.verify(full, 1.)
near = m.solve(.99); u0 = m.u.copy()

T = through(full, side, front, part_name=name)
print("1. Front ring bar, sideways force:", show(T["table"]))
print(f"   every pass {T['total']:.0f} N, exact section {abs(full.section((0, 0, 30), side, front)['force'][0]):.0f} N")

nogap = ex.Model(gap=0.).solve(1.)
print("2. Gap at C closed, force moved:", show(moved(full, nogap, down, part_name=name)["table"]))

B = {}
for k, (sx, sy) in dict(A=(-1, -1), B=(1, -1), C=(1, 1), D=(-1, 1)).items():
    es = [e for e in ex.IDS[1] if cen[e][2] < 72 and e not in set(ex.RING) and cen[e][0]*sx > 0 and cen[e][1]*sy > 0]
    X = [ex.xyz[n] for e in es for n in ex.els[e][1] if abs(ex.xyz[n][2] - 48) < .1]; B[k] = (es, np.r_[np.mean(X, axis=0)[:2], 48.], down)
print("3. Branch forces: now / most even / avoidable")
r = branch_balance(full, B, down); assert abs(sum(v[0] for v in r.values()) - 30e3) < 1
for k, v in r.items(): print(f"   {k}: " + " / ".join(f"{x:.0f}" for x in v))

idx = {n: n - 1 for n in ex.xyz}; pairs = [(g, a, b, (0, 0, 1)) for g, a, b in ex.con]
K = m.K + contact_stiffness(contact_from_steps(full, near, u1, u0, idx, pairs, ex.KN, ex.KT), idx, ex.N)
fixed = (3*np.array(ex.fix)[:, None] - 3 + np.arange(3)).ravel(); load = {n: ex.FULL/len(ex.top) for n in ex.top}
pick = {k: min(ex.xyz, key=lambda n: np.linalg.norm(ex.xyz[n] - b[1])) for k, b in B.items()}
U, ut = ustar(K, idx, fixed, load, list(pick.values())); err = np.linalg.norm(.01*ut - (u1 - u0))/np.linalg.norm(u1 - u0)
print("4. U** halfway down each branch:", {k: round(U[n], 3) for k, n in pick.items()}, f"| tangent error {100*err:.0f}%"); assert err < .1
val, _ = stiffening_value(full.minus(near), u1 - u0, idx); top = [e for e in ex.IDS[1] if cen[e][2] > 72]; V = full.volumes()
print(f"5. Deflection payback per volume, hub and plate: {sum(val[e]*V[e] for e in top)/sum(V[e] for e in top):.1f} x average")
