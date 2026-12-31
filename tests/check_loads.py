"""External and internal loads of a small marine drive: thrust and side force, and the tooth forces of two bevel pairs."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
import numpy as np
import example_drive as d
import example_gearbox as g
from flowlines import FlowField, LOAD
from shafts import shaft_torque
from loads import Loads, view_bolts, view_loads

SH = (1, 2, 3); inner = d.Drive(external=False).solve(); both = d.Drive().solve(); outer = both.minus(inner); ft = d.Drive(external=False).forces()
L = Loads(both, d.NAMES); print(L); ext = {s["name"]: s for s in L.sets if s["kind"] == "external"}; inn = [s for s in L.sets if s["kind"] == "internal"]
assert L.mixed and set(ext) == {"load on output shaft", "load on housing"} and np.allclose(ext["load on output shaft"]["force"], d.THRUST) and np.allclose(ext["load on housing"]["force"], d.SIDE)
assert len(inn) == 2 and all("vertical shaft" in s["name"] for s in inn) and np.isclose(sum(s["size"] for s in inn) * 2, sum(np.linalg.norm(sum(ft[n] for n in nodes)) for v in d.Drive(external=False).loads.values() for nodes in v))
assert np.allclose(L.external, -L.reaction, atol=1e-3)
try: L.follow(); raise SystemExit("paths of mixed loads must be refused")
except ValueError as e: print("mixed:", e)

# thrust sits on the node whose rotation is held: a load for the force, a support for the torque
assert np.isclose(FlowField(outer, d.THRUST, SH).entering(LOAD), 3000)
a, b = Loads(inner, d.NAMES).follow(shafts=SH), Loads(outer, d.NAMES).follow(shafts=SH); print(a); print(b)
assert {s["kind"] for s in a.sets} == {"internal"} and {s["kind"] for s in b.sets} == {"external"}
assert all(s["ends"]["other loads"] > .7 for s in a.sets) and b.sets[0]["ends"]["supports"] > .9 and all(s["ends"]["other loads"] < .01 for s in b.sets)
view_loads(both, d.NAMES, screenshot="map.png"); view_loads({"Tooth forces": inner, "Thrust and water": outer}, d.NAMES, screenshot="paths.png"); assert min(os.path.getsize(x) for x in ("map.png", "paths.png")) > 1e4

# the housing would spin without its mounts: they take the output torque minus the input torque
n, R = inner.rows("spc"); X = np.array([inner.xyz[i] for i in n]); moment = np.cross(X, R).sum(0); print("reaction torque at the mounts", moment.round(), "Nmm, at the shaft ends", Loads(inner).torque.round())
out = g.T1 * g.A1 / g.R1 * g.R3 / g.A3; assert np.allclose(moment, [out - g.T1, 0, 0], atol=1e-3 * out) and np.allclose(Loads(both).torque, -moment, atol=1e-3 * out)
for f in (inner, both): assert np.allclose([shaft_torque(f, [i]).peak for i in SH], [g.T1, g.T1 * g.A1 / g.R1, out], rtol=1e-3)      # thrust does not disturb the torque
print("ALL CHECKS PASSED")
