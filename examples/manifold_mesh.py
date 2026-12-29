"""Exhaust manifold on a cylinder head: geometry and CTETRA10 mesh (gmsh). mm.
x along the engine, y out of the head, z up. Four separate port flanges, two studs each."""
import pickle
import numpy as np
PORTS = {"P1": -135., "P2": -45., "P3": 45., "P4": 135.}
BOLT_Z = 34.
CASTING = ("flange", "runner", "collector", "joint", "outlet", "web")
def build(size=8.5, out="manifold.pkl"):
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ
    ycyl = lambda x, z, y0, y1, r: (3, o.addCylinder(x, y0, z, 0, y1-y0, 0, r))
    def oval(x, y0, y1, r):                      # port flange outline: hull of port and stud bosses
        a = [ycyl(x, 0, y0, y1, 26*r), ycyl(x, BOLT_Z, y0, y1, 12*r), ycyl(x, -BOLT_Z, y0, y1, 12*r)]
        s = (26-12)*r/BOLT_Z; c = np.sqrt(1-s*s); P = [(26*r*c, 26*r*s), (12*r*c, BOLT_Z+12*r*s), (-12*r*c, BOLT_Z+12*r*s), (-26*r*c, 26*r*s), (-26*r*c, -26*r*s), (-12*r*c, -BOLT_Z-12*r*s), (12*r*c, -BOLT_Z-12*r*s), (26*r*c, -26*r*s)]
        p = [o.addPoint(x+u, y0, v) for u, v in P]; l = [o.addLine(p[i], p[(i+1) % 8]) for i in range(8)]
        f = o.addPlaneSurface([o.addCurveLoop(l)]); b = next(e for e in o.extrude([(2, f)], 0, y1-y0, 0) if e[0] == 3)
        return o.fuse([b], a)[0]
    C = (78., -22.)                              # collector axis (y, z)
    tube = lambda x, r, y0=9: (3, o.addCylinder(x, y0, 0, 0, C[0]-y0, C[1], r))
    inner = [ycyl(x, 0, -1, 10, 17) for x in PORTS.values()]+[tube(x, 17) for x in PORTS.values()]
    inner += [(3, o.addCylinder(-152, *C, 304, 0, 0, 20)), (3, o.addCylinder(0, *C, 0, 0, -80, 20))]
    inner = o.fuse(inner[:1], inner[1:])[0]
    outer = {"runner": [tube(x, 21.5) for x in PORTS.values()], "collector": [(3, o.addCylinder(-157, *C, 314, 0, 0, 25))],
             "outlet": [(3, o.addCylinder(0, *C, 0, 0, -62, 25)), (3, o.addCylinder(0, C[0], C[1]-72, 0, 0, 10, 38))],
             "web": [(3, o.addBox(x, 24, -13, 90, 34, 6)) for x in (-135, 45)]}
    joint = [(3, o.addCylinder(x-8, *C, 16, 0, 0, 25.0)) for x in (-90, 90)]
    fl = [v for x in PORTS.values() for v in oval(x, 0, 10, 1)]
    order, taken, reg = ["flange", "collector", "outlet", "runner", "web"], [], {}
    outer["flange"] = fl
    for k in order:
        v = outer[k]
        if len(v) > 1 and k == "outlet": v = o.fuse(v[:1], v[1:])[0]
        v = o.cut(v, taken+inner, removeTool=False)[0] if taken else o.cut(v, inner, removeTool=False)[0]
        reg[k] = v; taken = taken+v
    bands = joint; col = reg["collector"]; reg["joint"] = o.intersect(col, bands, removeObject=False, removeTool=False)[0]
    reg["collector"] = o.cut(col, bands)[0]
    o.remove(inner, True)
    holes = [ycyl(x, z, -1, 11, 5) for x in PORTS.values() for z in (-BOLT_Z, BOLT_Z)]
    reg["flange"] = o.cut(reg["flange"], holes)[0]
    names, vols = [], []
    for k in CASTING:
        for v in reg[k]: names.append(k); vols.append(v)
    for p, x in PORTS.items():
        st = [o.fuse([ycyl(x, z, -14, 10, 4)], [ycyl(x, z, 10, 17, 8)])[0][0] for z in (-BOLT_Z, BOLT_Z)]
        hd = o.cut(oval(x, -14, 0, 1.12), st+[ycyl(x, 0, -15, 1, 17)], removeTool=False)[0]
        for v in st: names.append("stud "+p); vols.append(v)
        for v in hd: names.append("head "+p); vols.append(v)
    keep = {t for _, t in vols}; o.remove([v for v in o.getEntities(3) if v[1] not in keep], True)
    _, m = o.fragment(vols, []); o.synchronize(); region = {}
    for n, ent in zip(names, m):
        for _, t in ent: region.setdefault(t, n)
    g = gmsh.option.setNumber; g("Mesh.MeshSizeFromCurvature", 10); g("Mesh.MeshSizeMax", size); g("Mesh.MeshSizeMin", 3.2)
    gmsh.model.mesh.generate(3); gmsh.model.mesh.optimize("Netgen"); gmsh.model.mesh.setOrder(2)
    tag, X, _ = gmsh.model.mesh.getNodes(); xyz = dict(zip(tag.astype(int).tolist(), X.reshape(-1, 3))); els, reg = {}, {}
    for t, n in region.items():
        for q, c in zip(*gmsh.model.mesh.getElements(3, t)[::2]):
            assert q == 11
            for e in c.reshape(-1, 10).astype(int): els[len(els)+1] = [int(i) for i in e[[0, 1, 2, 3, 4, 5, 6, 7, 9, 8]]]; reg[len(els)] = n
    gmsh.finalize()
    for e in els.values():                       # straight edges
        for k, (i, j) in enumerate([(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]): xyz[e[4+k]] = (xyz[e[i]]+xyz[e[j]])/2
    body = {e: "casting" if reg[e] in CASTING else reg[e].split()[1] for e in els}; of = {}
    for e, nn in els.items():
        for n in nn: of.setdefault(n, set()).add(body[e])
    new, con, nxt = {}, [], max(xyz)+1           # separate nodes on contact faces
    for n, b in of.items():
        if len(b) == 2:
            k = next(x for x in b if x != "casting"); new[n, k] = nxt; xyz[nxt] = xyz[n].copy(); y = xyz[n][1]; assert min(abs(y), abs(y-10)) < 1e-6, xyz[n]
            con.append(("seat "+k, nxt, n) if y < 5 else ("nut "+k, n, nxt)); nxt += 1
    for e, nn in els.items(): els[e] = [new.get((n, body[e]), n) for n in nn]
    used = {n for nn in els.values() for n in nn}; M = dict(xyz={n: x for n, x in xyz.items() if n in used}, els=els, reg=reg, con=con)
    pickle.dump(M, open(out, "wb")); return M
if __name__ == "__main__":
    from collections import Counter
    import scipy.sparse as sp
    M = build(); x, e = M["xyz"], M["els"]; V = np.array([abs(np.linalg.det([x[n[i]]-x[n[0]] for i in (1, 2, 3)]))/6 for n in e.values()]); R = np.array(list(M["reg"].values()))
    print(len(e), "tets", len(x), "nodes", dict(Counter(R)), dict(Counter(c[0] for c in M["con"]))); print("min vol", V.min(), {r: round(V[R == r].sum()/1000, 1) for r in set(R)})
    i = {n: k for k, n in enumerate(x)}; a = np.array([[i[n] for n in nn] for nn in e.values()]); G = sp.csr_matrix((np.ones(a[:, 1:].size), (np.repeat(a[:, 0], 9), a[:, 1:].ravel())), (len(x),)*2)
    print("bodies", sp.csgraph.connected_components(G, False)[0]); w = np.array([r != "web" for r in R]); b = a[w]
    lo = np.array([x[n] for n in x]); print("bounds", lo.min(0), lo.max(0))
