"""Flow lines must conserve force: every line reaches a support, and the lines through
each chord of the windowed beam agree with the exact section forces."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
import numpy as np
import example_indeterminate as ex
from flowlines import FlowField, SUPPORT

D, P = np.array([0, 0, -1.]), 40e3
ff, _, _ = ex.Model().solve(P); ex.verify(ff, P)
F = FlowField(ff, D); tet, lam, w = F.seeds_load(1000); lines = F.trace(tet, lam)
ok = sum(r[2] == SUPPORT for r in lines); print("lines reaching a support:", ok, "of", len(lines)); assert ok >= 990
assert F.imbalance < 1e-9 and F.body_error < 1e-6
for x in (50., 100., 125.):
    for lo, hi in ((60, 70), (90, 100)):
        ids = [e for e in ex.IDS[1] if lo < np.mean([ex.xyz[n][2] for n in ex.els[e][1]]) < hi]
        exact = -ff.section((x, 10, 80), (1, 0, 0), ids)["force"] @ D; n = 0
        for p, *_ in lines:
            s = p[:, 0] - x - .01
            for j in np.flatnonzero((s[:-1] < 0) != (s[1:] < 0)):
                z = p[j, 2] + (p[j+1, 2] - p[j, 2]) * s[j] / (s[j] - s[j+1])
                if lo <= z <= hi: n += 1 if s[j] < 0 else -1
        print(f"x={x:.0f} z={lo}-{hi}: section {exact:8.0f} N, lines {n*w:8.0f} N"); assert abs(n * w - exact) < .04 * P
print("ALL CHECKS PASSED")
