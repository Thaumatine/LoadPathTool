"""Writes the data in web/drive/index.html from example_drive.py: the parts, and the lines of torque, gear forces and external loads."""
import json, os, re
import numpy as np
from example_drive import Drive, NAMES
from example_gearbox import SHAFTS
from flowlines import FlowField, smooth
from forceflow_view import bundle, skin
from loads import Loads
from shafts import shaft_torque

k = dict(m=3, rings=2, step=4.); SH = (1, 2, 3); gears, both = Drive(external=False, **k).solve(), Drive(**k).solve(); outer = both.minus(gears); size = 330.; r1 = lambda x: np.rint(np.asarray(x) * 10).astype(int).ravel().tolist()

def thin(points, flux, width):
    x = smooth(points, flux, width)[0]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]; t = np.linspace(0, s[-1], int(np.clip(s[-1] / 9, 6, 90))); return np.stack([np.interp(t, s, x[:, i]) for i in range(3)], 1)

def loads(ff, n=22):
    L = Loads(ff, NAMES).follow(n=400, shafts=SH); out = []
    for i, s in enumerate(L.sets):
        good = [l for l in s["lines"] if l["end_part"] != "circling" and len(l["points"]) > 2]
        out += [[r1(thin(l["points"], l["flux"], size * .04)), i, round(.022 * size * np.sqrt(s["size"] / 3411 / n), 2)] for l in bundle(good, max(1, round(len(good) / n)))]
    held = sum(s["size"] * s["ends"]["supports"] for s in L.sets) / sum(s["size"] for s in L.sets)
    return dict(lines=out, sets=[dict(name=s["name"], kind=s["kind"], size=round(s["size"]), at=r1(s["centre"]), d=[round(float(x), 3) for x in s["force"] / s["size"]], ends={a: round(b, 3) for a, b in s["ends"].items()}) for s in L.sets], held=round(held, 3))

def torque(ff, n=24):
    out, peak = [], []; start = {1: (-150, 0, 0), 2: (0, 0, 0), 3: (0, 0, 170)}      # where the power comes in
    for i in SH:
        t = shaft_torque(ff, [i]); F = FlowField(t.ff, t.direction); L = [dict(points=q, flux=m, uplift=False, end_part=e, branch=-1) for q, m, e, *_ in F.trace(*F.seeds_all(15 * n)[:2])]; peak.append(round(t.peak / 1000, 1))
        for l in bundle(L, 15):
            x = thin(l["points"], l["flux"], F.size * .05); far = np.linalg.norm(x[[0, -1]] - start[i], axis=1); out.append([r1(x if far[0] < far[1] else x[::-1]), i - 1, round(.022 * size / np.sqrt(n) * np.sqrt(t.peak / 153846), 2)])
    return dict(lines=out, peak=peak)

def bearings(ff):
    """Force of the housing on the shaft in every bearing, N."""
    shaft = {n for e in ff.elements.values() if e[2] in SH for n in e[1]}; out = {}
    for (g, n), f in ff.link.items():
        if "bearing" in g and "housing" not in g and n in shaft: out[g] = out.get(g, 0) + f
    return {g: round(float(np.linalg.norm(f))) for g, f in out.items()}

parts = []
for pid, s in skin(both).items():
    e = s.extract_feature_edges(40, boundary_edges=False, manifold_edges=False, non_manifold_edges=False); q = e.points[e.lines.reshape(-1, 3)[:, 1:]] if e.n_points else np.zeros((0, 3)); parts.append(dict(name=NAMES[pid], v=r1(s.points), f=s.faces.reshape(-1, 4)[:, 1:].ravel().tolist(), e=r1(q)))
n, R = both.rows("spc"); mounts = [both.xyz[i] for i in n if i not in both.turn["spc"]]; g, G = gears.rows("spc"); X = np.array([gears.xyz[i] for i in g])
scene = dict(parts=parts, torque=torque(gears), gears=loads(gears), outer=loads(outer), bearings=dict(gears=bearings(gears), outer=bearings(outer), both=bearings(both)), reaction=round(float(np.linalg.norm(np.cross(X, G).sum(0))) / 1000, 1), mounts=[r1(np.mean([x for x in mounts if (x[0] < -50) == a], 0)) for a in (True, False)])
f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web", "drive", "index.html"); page = open(f, encoding="utf-8").read(); page, hits = re.subn(r'(<script type="application/json" id="scene">\n).*?(\n</script>)', lambda m: m[1] + json.dumps(scene, separators=(",", ":")) + m[2], page, flags=re.S); assert hits == 1; open(f, "w", encoding="utf-8").write(page); print(os.path.getsize(f)); print({k: v for k, v in scene.items() if k not in ("parts",) and k != "torque" and k != "gears" and k != "outer"}); print(scene["torque"]["peak"], [scene[q]["sets"] for q in ("gears", "outer")], scene["gears"]["held"])
