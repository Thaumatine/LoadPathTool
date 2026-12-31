"""The number of lines is a free choice: it must not change the total force, the shares or the total thickness."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
from collections import Counter
import numpy as np
import example_3d as ex
from flowlines import FlowField
from forceflow_view import flow_lines, held_parts, line_radius, view, view_compare

ff = ex.Model().solve(); down = (0, 0, -1); F = FlowField(ff, down); P = -ex.FULL[2]; foot = {k: -f[2] / P for k, f in ex.feet(ff).items()}; area = []
assert held_parts(ff) == set(ex.PADS)
for n in (1, 3, 12, 50, 200):
    L, w = flow_lines(ff, down, n, field=F); main = [l for l in L if not l["uplift"]]; c = Counter(ex.PADS[l["end_part"]][0] for l in main)
    r = line_radius(L, w, F.size); area.append(n * r ** 2); print(f"{n:4d} lines of {w:6.0f} N, radius {r:.2f} mm:", {k: c[k] for k in foot}, "exact", {k: round(float(n * x), 1) for k, x in foot.items()})
    assert len(main) == n and np.isclose(n * w, P) and all(abs(c[k] - n * x) < 1 + .015 * n for k, x in foot.items())
assert np.allclose(area, area[0])

# two designs side by side: closing the gap under foot C evens out the load. The branches are matched by place
new = ex.Model(gap=0.).solve(); _, pairs = view_compare(ff, new, down, screenshot="compare.png"); after = {k: -f[2] / P for k, f in ex.feet(new).items()}; print("share before and after", np.round(pairs, 3).tolist())
assert np.allclose(sorted(pairs), sorted(zip(foot.values(), after.values())), atol=1e-6) and os.path.getsize("compare.png") > 1e4
view(ff, down, n=12, screenshot="lines.png"); assert os.path.getsize("lines.png") > 1e4
print("ALL CHECKS PASSED")
