"""Writes the data in web/pump/index.html from example_pump.py: parts, motion and lines of two brackets, and the response curves."""
import gc, json, os, re
import numpy as np
from scipy.spatial import cKDTree
from branches import branches
from example_pump import BOLTS, G, Pump, T
from flowlines import FlowField, smooth
from forceflow_view import flow_lines, skin

HZ = np.arange(10., 320., 2.); ints = lambda x, k=10: np.rint(np.asarray(x) * k).astype(int).ravel().tolist(); out = dict(designs=[], bolts=list(BOLTS), at=[ints([x, 0, z]) for x, z in BOLTS.values()])
even = lambda x, step=8.: (lambda s: np.stack([np.interp(np.linspace(0, s[-1], int(np.clip(s[-1] / step, 5, 60))), s, x[:, i]) for i in range(3)], 1))(np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))])

def curve(p):
    f = p.modes()[0][0]; hz = np.unique(np.r_[HZ, f + np.linspace(-8, 8, 33)]); return dict(first=round(float(f), 1), hz=hz.round(1).tolist(), g=p.curve(hz).round(2).tolist(), kg=round(1000 * p.weight, 1))

for webs, name in (("one", "One side plate"), ("two", "Two side plates")):
    p = Pump(webs); C = curve(p); X = p.X; tree = cKDTree(X[:-1]); model = None; cases = []
    for hz in (30., p.modes()[0][0]):
        u = p.shake(hz); ff = p.forces(hz, u); b = branches(ff); F = FlowField(ff, b.d, sheet=T); L, w = flow_lines(ff, b.d, 60, field=F, branches=b); u = u * np.exp(1j * p.phase); U = u[:3 * len(X)].reshape(-1, 3); top = np.abs(np.linalg.norm(U[-1])); k = 1000 / top
        move = lambda x: ints(U[tree.query(x)[1]].real, k) + ints(U[tree.query(x)[1]].imag, k)
        if model is None:
            (s,), = [list(skin(ff).values())]; e = s.extract_feature_edges(40, boundary_edges=False, manifold_edges=False, non_manifold_edges=False); e = e.points[e.lines.reshape(-1, 3)[:, 1:]].reshape(-1, 3); model = dict(v=ints(s.points), f=s.faces.reshape(-1, 4)[:, 1:].ravel().tolist(), e=ints(e))
        lines = []; force = p.bolt_forces(ff)
        for l in L:
            x = smooth(l["points"], l["flux"], 16.)[0]
            if len(x) < 2: continue
            end = int(np.argmin([np.hypot(*(x[-1][[0, 2]] - q)) for q in BOLTS.values()])) if x[-1][1] < 8 else -1
            if l["uplift"]: end = int(np.argmin([np.hypot(*(x[0][[0, 2]] - q)) for q in BOLTS.values()]))      # from bolt to bolt: colour of the bolt that pushes
            x = even(x); d = np.array(move(x)).reshape(2, -1, 3)
            if not l["uplift"]: x = np.vstack([X[-1], x]); d = np.concatenate([np.array(ints(U[-1].real, k) + ints(U[-1].imag, k)).reshape(2, 1, 3), d], 1)
            lines.append([ints(x), d.ravel().tolist(), end])
        a = np.linalg.norm(U[-1]) * (2 * np.pi * hz) ** 2 / G; print(name, round(hz, 1), "Hz", round(a, 2), "g; curve says", np.interp(hz, C["hz"], C["g"]).round(2), "N", np.linalg.norm(ff.load()).round(), "lines", len(lines), np.bincount([l[2] + 1 for l in lines]), "from bolt to bolt", sum(l["uplift"] for l in L), {q: np.linalg.norm(v).round() for q, v in force.items()})
        base = (-G / (2 * np.pi * hz) ** 2) * np.exp(1j * p.phase) * p.base[:-6].reshape(-1, 3); spin = u[-3:]; roll = (-G / (2 * np.pi * hz) ** 2) * np.exp(1j * p.phase) * p.base[-3:]
        c = lambda z, q=1e5: ints(z.real * k, q / 1000) + ints(z.imag * k, q / 1000)
        cases.append(dict(hz=round(float(hz), 1), pump=round(float(a), 1), force=round(float(np.linalg.norm(ff.load()))), d=b.d.round(3).tolist(), mm=round(float(top), 4), block=round(float(np.linalg.norm(base[p.fix].mean(0))), 4), verts=move(np.array(s.points)), edges=move(e), cg=c(U[-1]), spin=c(spin), roll=c(roll), bolts=[round(float(np.linalg.norm(v))) for v in force.values()], pull=[round(float(-v[1])) for v in force.values()], lines=lines, fixed=[c(base[i].mean(0)) for i in p.bolts.values()]))
    out["designs"].append(dict(name=name, model=model, cases=cases, curve=C)); out["cg"] = ints(X[-1]); del p, ff, F, b; gc.collect()
p = Pump("two", sheet=6., closer=25., lower=15.); out["better"] = dict(name="Two plates, 6 mm, pump closer", curve=curve(p)); print("better", out["better"]["curve"]["first"], max(out["better"]["curve"]["g"]))
f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web", "pump", "index.html"); page = open(f, encoding="utf-8").read(); data = json.dumps(out, separators=(",", ":")); page, hits = re.subn(r'(<script type="application/json" id="scene">\n).*?(\n</script>)', lambda m: m[1] + data + m[2], page, flags=re.S); assert hits == 1; open(f, "w", encoding="utf-8").write(page); print(len(data))
