"""Writes web/house/scene.json from example_house.py."""
import json, os
from collections import defaultdict
import numpy as np
from example_house import CASES, SEC, House, end_wall, lines

out = dict(models=[], views=[]); rnd = np.random.default_rng(3); r2 = lambda p: [round(float(x), 2) for x in p]
for op in (False, True):
    h = House(op); cat = {"sill": "plate", "rim": "joist", "trimmer": "stud"}
    out["models"].append(dict(bars=[[*r2(a), *r2(b), SEC[s][0], SEC[s][1], *up, cat.get(s, s)] for s, _, a, b, up in h.bars],
                              panels=[[c for n in nn for c in r2(h.xyz[n])] for t, nn, p, _ in h.el.values() if t == "panel" and p in ("front", "back", "left", "right", "centre", "roof")]))
    for c, d in CASES.items():
        ff, _ = h.solve(c); d = np.array(d, float); assert max(v[1] for v in ff.check().values()) < 1e-4
        M = sum(np.cross(h.xyz[n], f) for src in (ff.app, ff.spc) for n, f in src.items()); tot = sum(f@d for f in ff.app.values()); assert np.abs(M).max() < 1e-3*tot*10, M
        P, w = lines(ff, d, 170, group=lambda p: end_wall(h, p)); ls = []
        for p in P:
            o = rnd.normal(size=3); o *= .055*rnd.random()**.4/np.linalg.norm(o); pts = []
            for k, i in p[1:-1]:
                if k == "n": pts.append(h.xyz[i]+o)
                elif h.el[i][0] == "panel": pts.append(np.mean([h.xyz[n] for n in h.el[i][1]], axis=0)+o)
            ls.append([[round(float(x)*100) for q in pts for x in q], end_wall(h, p)])
        by, top = defaultdict(float), defaultdict(float); at = defaultdict(lambda: defaultdict(float))
        for (n, e), f in ff.gpf.items():
            if n in ff.spc: by[h.el[e][2]] += f@d; at[h.el[e][2]][n] += f@d
        for k, v in at.items(): top[k] = max(v.values())
        out["views"].append(dict(case=c, open=int(op), per=round(w), total=round(tot), walls={k: [round(by[k]), round(top[k])] for k in ("front", "back", "centre", "left", "right")}, lines=ls))
        print(op, c, round(w), {k: (round(by[k]/1e3, 1), round(top[k]/1e3, 1)) for k in by})
f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web", "house", "scene.json"); json.dump(out, open(f, "w"), separators=(",", ":")); print(os.path.getsize(f))
