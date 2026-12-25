"""Bracket on an engine block: geometry and CTETRA10 mesh (gmsh). mm.
y points out of the block, z up. Regions share nodes; contact faces get double nodes."""
import numpy as np, gmsh, pickle
BOLTS = {"B1": (-50, 50), "B2": (50, 50), "B3": (-50, -20), "B4": (50, -20), "B5": (5, -55)}
PAD = (25., 110.)
def build(size=7., out="bracket.pkl", centre_rib=False):
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ
    ycyl = lambda x, z, y0, y1, r: (3, o.addCylinder(x, y0, z, 0, y1-y0, 0, r))
    def prism(pts, axis, h):
        p = [o.addPoint(*q) for q in pts]; l = [o.addLine(p[i], p[(i+1) % len(p)]) for i in range(len(p))]
        s = o.addPlaneSurface([o.addCurveLoop(l)]); v = np.zeros(3); v[axis] = h
        return next(e for e in o.extrude([(2, s)], *v) if e[0] == 3)
    P = {}
    # flange: rounded hull of the bosses
    hull = [prism([(-50, 4, -34), (-50, 4, 64), (50, 4, 64), (50, 4, -34), (12, 4, -67), (-2, 4, -67)], 1, 10),
            prism([(-64, 4, -20), (-64, 4, 50), (64, 4, 50), (64, 4, -20)], 1, 10)]
    hull += [ycyl(x, z, 4, 14, 14) for x, z in BOLTS.values()]
    P["flange"] = o.fuse(hull[:1], hull[1:])[0]
    P["shelf"] = [prism([(-48, 14, 28), (48, 14, 28), (43, 110, 28), (7, 110, 28)], 2, 10)]
    P["pad"] = [(3, o.addCylinder(*PAD, 24, 0, 0, 20, 18))]
    def rib(x0, x1, t, zb=-38):                      # triangular web under the shelf, from flange to pad
        a, b = np.array([x0, 14.]), np.array([x1, 104.]); n = np.array([b[1]-a[1], a[0]-b[0]]); n = n/np.linalg.norm(n)*t/2
        k = (14-a[1])/(b[1]-a[1])
        pts = [(*a, 28), (*b, 28), (*b, 14), (*a, zb)]
        p = [o.addPoint(q[0]-n[0], q[1]-n[1], q[2]) for q in pts]; l = [o.addLine(p[i], p[(i+1) % 4]) for i in range(4)]
        s = o.addPlaneSurface([o.addCurveLoop(l)]); v = next(e for e in o.extrude([(2, s)], 2*n[0], 2*n[1], 0) if e[0] == 3)
        box = (3, o.addBox(-200, 14, -200, 400, 300, 400)); return o.intersect([v], [box])[0]
    P["left rib"] = rib(-32, 14, 8); P["right rib"] = rib(34, 30, 8)
    boss = [ycyl(x, z, 0, 4, 13) for x, z in BOLTS.values()]
    # carve overlaps so every point belongs to one region
    P["pad"] = P["pad"]; P["shelf"] = o.cut(P["shelf"], P["pad"], removeTool=False)[0]
    P["left rib"] = o.cut(P["left rib"], P["pad"], removeTool=False)[0]; P["right rib"] = o.cut(P["right rib"], P["pad"]+P["left rib"], removeTool=False)[0]
    P["bosses"] = boss
    if centre_rib:
        P["centre rib"] = o.cut(rib(5, 22, 8, -44), P["pad"]+P["left rib"]+P["right rib"], removeTool=False)[0]
    holes = [ycyl(x, z, -1, 15, 4.5) for x, z in BOLTS.values()]
    P["flange"] = o.cut(P["flange"], holes, removeTool=False)[0]; P["bosses"] = o.cut(P["bosses"], holes, removeTool=False)[0]; o.remove(holes, True)
    bolts, block = [], []
    for x, z in BOLTS.values():
        s = o.fuse([ycyl(x, z, -14, 14, 4)], [ycyl(x, z, 14, 20, 7.5)])[0]; bolts.append(s[0])
        block.append(o.cut([ycyl(x, z, -14, 0, 16)], s, removeTool=False)[0][0])
    names, vols = [], []
    for k in ("flange", "bosses", "shelf", "pad", "left rib", "right rib", *(["centre rib"] if centre_rib else [])):
        for v in P[k]: names.append(k); vols.append(v)
    for i, b in enumerate(BOLTS): names += ["bolt "+b, "block "+b]; vols += [bolts[i], block[i]]
    _, m = o.fragment(vols, []); o.synchronize(); region = {}
    for n, ent in zip(names, m):
        for _, t in ent: region[t] = n
    gmsh.model.mesh.setSize(gmsh.model.getEntities(0), size)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 10); gmsh.option.setNumber("Mesh.MeshSizeMax", size); gmsh.option.setNumber("Mesh.MeshSizeMin", 2.8)
    gmsh.model.mesh.generate(3); gmsh.model.mesh.optimize("Netgen"); gmsh.model.mesh.setOrder(2)
    # straight sides: midside nodes at the middle of their edges
    tag, X, _ = gmsh.model.mesh.getNodes(); xyz = dict(zip(tag.astype(int), X.reshape(-1, 3))); els, reg = {}, {}
    for t, n in region.items():
        ty, _, nn = gmsh.model.mesh.getElements(3, t)
        for q, c in zip(ty, nn):
            assert q == 11
            for e in c.reshape(-1, 10).astype(int):
                e = e[[0, 1, 2, 3, 4, 5, 6, 7, 9, 8]]; els[len(els)+1] = [int(i) for i in e]; reg[len(els)] = n
    gmsh.finalize()
    for e in els.values():
        for k, (i, j) in enumerate([(0,1),(1,2),(2,0),(0,3),(1,3),(2,3)]): xyz[e[4+k]] = (xyz[e[i]]+xyz[e[j]])/2
    # split nodes: bracket / bolt+block are separate bodies
    body = {e: "bracket" if reg[e] in ("flange", "bosses", "shelf", "pad", "left rib", "right rib", "centre rib") else reg[e].split()[1] for e in els}
    of = {}
    for e, nn in els.items():
        for n in nn: of.setdefault(n, set()).add(body[e])
    new, con, nxt = {}, [], max(xyz)+1
    for n, b in of.items():
        assert len(b) <= 2, b
        if len(b) == 2:
            k = next(x for x in b if x != "bracket"); new[n, k] = nxt; xyz[nxt] = xyz[n].copy()
            y = xyz[n][1]; assert min(abs(y), abs(y-14)) < 1e-6, xyz[n]
            con.append(("seat "+k, nxt, n) if y < 7 else ("head "+k, n, nxt)); nxt += 1   # (inner, outer) along +y
    for e, nn in els.items(): els[e] = [new.get((n, body[e]), n) for n in nn]
    used = {n for nn in els.values() for n in nn}; xyz = {n: x for n, x in xyz.items() if n in used}
    pickle.dump(dict(xyz=xyz, els=els, reg=reg, con=con), open(out, "wb")); return xyz, els, reg, con
if __name__ == "__main__":
    from collections import Counter
    x, e, r, c = build(); print(len(e), "tets", len(x), "nodes", len(c), "contact pairs", Counter(r.values()), Counter(k[0] for k in c))
    V = [np.linalg.det(np.array([x[n][k]-x[n0][k] for n in nn[1:4] for k in range(3)]).reshape(3, 3))/6 for nn in e.values() for n0 in [nn[0]]]
    print("min vol", min(V), "total", sum(V))
