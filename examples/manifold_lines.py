"""Flow lines of example_manifold.py from port to port, for the web page."""
import json, os, pickle, time
from collections import Counter
import numpy as np
import pyvista as pv
from example_manifold import CASTING, DESIGN, EID, M, PART, PID, REG, T, X
from flowlines import FlowField, SUPPORT, smooth
from forceflow import ForceFlow
from forceflow_view import flow_lines
NM = {v: k for k, v in PID.items()}

def load(o):
    keep = set(o["els"]); f = ForceFlow(M["xyz"], {int(e): ("CTETRA", M["els"][e], int(PART[i])) for i, e in enumerate(EID) if int(e) in keep}, ())
    for k, v in o["D"].items(): getattr(f, k).update(v)
    return f

def surface(mask):
    g = pv.UnstructuredGrid(np.c_[np.full(mask.sum(), 4), T[mask][:, :4]].ravel(), np.full(mask.sum(), 10, np.uint8), X)
    s = g.extract_surface(algorithm="dataset_surface").clean().compute_normals(consistent_normals=True, auto_orient_normals=True, split_vertices=False)
    e = s.extract_feature_edges(38, boundary_edges=False, manifold_edges=False, non_manifold_edges=False); L = e.lines.reshape(-1, 3)[:, 1:]; q = lambda a: (np.asarray(a)*10).round().astype(int).ravel().tolist()
    return dict(v=q(s.points), f=s.regular_faces.ravel().tolist(), e=q(e.points[L]))

if __name__ == "__main__":
    R = {d: pickle.load(open(f"manifold_{d}.pkl", "rb")) for d in DESIGN if os.path.exists(f"manifold_{d}.pkl")}; cast = np.isin(REG, CASTING); web = REG == "web"; J = REG == "joint"
    out = dict(cast=surface(cast & ~web), web=surface(web), joint=surface(J), studs=surface(np.char.startswith(REG, "stud")), head=surface(np.char.startswith(REG, "head")), views=[], curve={})
    for d, r in R.items():
        out["curve"][d] = [[round(o["heat"], 3), round((o["push"]["P1"][0]-o["push"]["P4"][0])/2e3, 2)] for o in r.values()]
        for o in r.values():
            if not o["name"] or o["name"].startswith("25"): continue
            t0 = time.time(); f = load(o); F = FlowField(f, (1, 0, 0)); g = F.entering(SUPPORT); L, w = flow_lines(f, (1, 0, 0), 150, field=F)
            pair = lambda l: tuple(sorted((NM[l["start_part"]], NM[l["end_part"]]))); L = [l for l in L if pair(l)[0] != pair(l)[1]]; L.sort(key=pair)
            c = Counter(pair(l) for l in L); n = max(1, round(len(L)*w/250)); keep = [L[int((i+.5)/n*len(L))] for i in range(n)]; ls = []
            for l in keep:
                p, _ = smooth(l["points"], l["flux"], 9.); i = np.unique(np.linspace(0, len(p)-1, min(90, max(4, int(len(p)*.6)))).astype(int)); ls.append([(p[i]*10).round().astype(int).ravel().tolist(), "".join(x[1] for x in pair(l)), int(NM[l["start_part"]] < NM[l["end_part"]])])
            v = dict(design=d, stage=o["name"], per=250, lines=ls, push={p: round(float(x[0])/1e3, 2) for p, x in o["push"].items()}, slip={p: round(x, 2) for p, x in o["slip"].items()}, stress={a: round(x) for a, x in o["stress"].items()}, pairs={"".join(x[1] for x in a): round(m*w/1e3, 1) for a, m in c.items()})
            out["views"].append(v); print(d, o["name"], len(ls), v["per"], v["push"], v["pairs"], f"entering {g/1e3:.1f} imbalance {F.imbalance:.0e} corr {F.correction:.2f} {time.time()-t0:.0f}s", flush=True)
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web", "manifold"); os.makedirs(p, exist_ok=True); json.dump(out, open(os.path.join(p, "scene.json"), "w"), separators=(",", ":")); print(os.path.getsize(os.path.join(p, "scene.json")))
