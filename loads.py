"""External and internal loads, told apart from the finished result.

    print(Loads(ff, names={1: "housing", 7: "pinion"}))
    view_loads(ff)                                                      # a map of the loads
    view_loads({"Gear forces": s2.minus(s1), "Thrust": s3.minus(s2)})   # and their paths, step by step
    print(bolt_check(s1, [12])); view_bolts(s1, [12])                   # preload: force and bending of every bolt

Internal: two applied loads that cancel, force and moment, such as the tooth forces on the two gears
of a mesh. Their force closes in a loop through shafts, bearings and housing, and a good loop is short.
Where the shaft ends are held in rotation, the difference between input and output torque still has to go
through the housing to its supports: the reaction torque. External: everything else, such as thrust, weight or water pressure. It has to end at a support.

Which loads are external and internal can be read from any result. Their PATHS can only be told apart
when they are applied in separate steps. In a result where they act together there is only
the total force flow: the lines of a thrust may then end at a gear, only because the tooth force is
larger there. So for such a result only the map is drawn.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from flowlines import FlowField, INSIDE, LOAD, SUPPORT, tets


class Loads:
    """sets = [dict(kind, name, force, size, nodes, mate, ...)], largest first. size = force of one side."""
    def __init__(self, ff, names=None, tol=.03):
        self.ff, self.names = ff, names or {}; m = ff.mesh; n, F = ff.nodal("app"); k = np.any(F != 0, axis=1); n, F = n[k], F[k]; T = ff.turn["app"]; extra = m.node(np.array(list(T))) if T else np.zeros(0, int)
        n = np.r_[n, np.setdiff1d(extra, n)]; F = np.vstack([F, np.zeros((len(n) - len(F), 3))]); M = np.cross(m.X[n], F); at = {a: i for i, a in enumerate(n.tolist())}
        for a, v in T.items(): M[at[int(m.node(np.array([a]))[0])]] += v
        solid, mark = np.zeros(len(m.nid), bool), np.full(len(m.nid), -1); mark[n] = np.arange(len(n)); I, J = [], []; self.part = np.full(len(m.nid), -1); u, code = np.unique(m.part, return_inverse=True); code = code.ravel()
        for t, e, c in m.groups:
            if t not in ("CTETRA", "CHEXA", "CPENTA"): continue
            solid[c] = True; c_ = mark[c]; h = np.flatnonzero((c_ >= 0).any(1)); q, w = np.nonzero(c_[h] >= 0); I.append(e[h][q]); J.append(c_[h][q, w])
            for j in range(c.shape[1]): self.part[c[:, j]] = code[e]
        g, rn, _ = ff.rows("link"); rn = m.node(rn); groups = []; lab = np.zeros(0, int)
        if len(n):                                                # loaded nodes that share an element are one load
            I, J = np.concatenate(I), np.concatenate(J); e, I = np.unique(I, return_inverse=True); lab = connected_components(sp.csr_matrix((np.ones(len(I)), (J, len(n) + I.ravel())), (len(n) + len(e),) * 2), False)[1][:len(n)]
        for i in np.unique(lab):
            k = lab == i; rows = n[k]; free = rows[~solid[rows]]
            if len(free): s = rn[np.isin(g, np.unique(g[np.isin(rn, free)]))]; faces = np.unique(np.r_[rows[solid[rows]], s[solid[s]]])      # on the free node of an RBE
            else: faces = rows
            p = self.part[faces]; p = u[np.bincount(p[p >= 0]).argmax()].item() if (p >= 0).any() else None; w = np.linalg.norm(F[k], axis=1); w = w if w.sum() else np.ones(len(w))
            groups.append(dict(part=p, nodes=faces, force=F[k].sum(0), moment=M[k].sum(0), centre=w @ m.X[rows] / w.sum()))
        size = tets(ff).size; f = np.array([np.linalg.norm(x["force"]) for x in groups]); t = np.array([np.linalg.norm(x["moment"] - np.cross(x["centre"], x["force"])) for x in groups]); left = list(np.argsort(-(f + t / size))); self.sets = []; rest = {}
        name = lambda p: str(self.names.get(p, f"part {p}"))
        while left:
            i = left.pop(0); a = groups[i]; big = f[i] + t[i] / size; miss = [(np.linalg.norm(a["force"] + groups[j]["force"]) + np.linalg.norm(a["moment"] + groups[j]["moment"]) / size) / max(big, 1e-300) for j in left]
            if miss and min(miss) < tol and f[i] > .01 * big:
                b = groups[left.pop(int(np.argmin(miss)))]; self.sets.append(dict(kind="internal", name=f"{name(a['part'])} / {name(b['part'])}", force=a["force"], size=float(f[i]), nodes=a["nodes"], mate=b["nodes"], centre=(a["centre"] + b["centre"]) / 2))
            else: rest.setdefault(a["part"], []).append(a)
        for p, v in rest.items():
            q = sum(x["force"] for x in v); s = float(np.linalg.norm(q))
            if s: self.sets.append(dict(kind="external", name=f"load on {name(p)}", force=q, size=s, nodes=np.unique(np.concatenate([x["nodes"] for x in v])), mate=None, centre=sum(np.linalg.norm(x["force"]) * x["centre"] for x in v) / sum(np.linalg.norm(x["force"]) for x in v)))
        n, F = ff.rows("body")
        if len(n): q = F.sum(0).astype(float); s = float(np.linalg.norm(q)); self.sets.append(dict(kind="external", name="mass load", force=q, size=s, nodes=None, mate=None, centre=m.X[m.node(n)].mean(0)))
        self.sets.sort(key=lambda x: -x["size"]); self.external = sum((s["force"] for s in self.sets if s["kind"] == "external"), np.zeros(3)); self.reaction = np.asarray(ff.rows("spc")[1], float).sum(0)
        self.torque = sum(ff.turn["spc"].values(), np.zeros(3)); self.torque = self.torque * (np.linalg.norm(self.torque) > 1e-6 * size * max([x["size"] for x in self.sets], default=0))      # held by rotational SPCs, as on the shaft ends

    @property
    def mixed(self): return len({s["kind"] for s in self.sets}) > 1

    def follow(self, n=200, shafts=()):
        """Lines of every load, along its own force. Adds to each set: lines; ends = share of the force that
        ends at other loads, at supports, or circles in bending; route = median length of the lines."""
        if self.mixed: raise ValueError("External and internal loads act together here, so their paths cannot be told apart. Use the change between load steps: Loads(step2.minus(step1))")
        for s in self.sets:
            F = FlowField(self.ff, s["force"] / s["size"], shafts); t, l, w = F.seeds_inside(max(F.entering(INSIDE), 1e-300) / n) if s["nodes"] is None else F.seeds_nodes(s["nodes"], n); s["lines"] = []
            for p, q, e, _, v in F.trace(t, l) if len(t) else []:
                to = "supports" if e == SUPPORT else "other loads" if e in (LOAD, INSIDE) else "circling"; s["lines"].append(dict(points=p, flux=q, own=F.element(v), end=e, end_part=to, start_part=None, uplift=False, branch=-1))
            L = s["lines"]; s["ends"] = {k: sum(x["end_part"] == k for x in L) / max(len(L), 1) for k in ("other loads", "supports", "circling")}; ok = [np.linalg.norm(np.diff(x["points"], axis=0), axis=1).sum() for x in L if x["end_part"] != "circling"]; s["route"] = float(np.median(ok)) if ok else np.nan
        return self

    def __str__(self):
        v = lambda x: "(" + ", ".join(f"{a:.4g}" for a in np.where(np.abs(x) < 1e-6 * max(np.abs(x).max(), 1e-300), 0, x)) + ")"; out = []
        for kind, text in (("external", "External loads, held by the supports"), ("internal", "Internal loads, equal and opposite")):
            out.append(text + ("" if any(s["kind"] == kind for s in self.sets) else ": none"))
            for s in self.sets:
                if s["kind"] != kind: continue
                e = s.get("ends"); out.append(f"  {s['size']:10.4g} N  {s['name']}  {v(s['force'])}" + ("" if e is None else "\n                ends at " + ", ".join(f"{k} {100 * x:.0f} %" for k, x in e.items() if x > .005).replace("ends at circling", "circling") + f"; route {s['route']:.0f} mm"))
        if np.linalg.norm(self.torque) > 0: out.append(f"Shafts held in rotation take {v(self.torque / 1000)} Nm, so the other supports take the opposite reaction torque {v(-self.torque / 1000)} Nm" + ("" if not any(s["kind"] == "external" for s in self.sets) else ", besides the moment of the external loads"))
        return "\n".join(out + [f"External total {v(self.external)}, reactions {v(self.reaction)}"])


class bolt_check(list):
    """[dict(axial, shear, bending, ratio, offset, at, diameter, centre, axis, elements)], one per bolt, worst first.

    From GPFORCE at cuts along the shank, so it holds for preload alone as well as for the loaded state.
    ratio = bending stress / axial stress in a round shank, 8 M / (N d). offset = M / N, how far the
    force runs beside the bolt axis. A bolt that is supported unevenly under its head bends while
    it is tightened: ratio is then high with preload alone. One property id may hold many bolts."""
    def __init__(self, ff, parts, cuts=24):
        m = ff.mesh; keep = np.isin(m.part, list(parts)); row = np.full(len(m.nid), -1); I, J = [], []
        if not keep.any(): raise ValueError(f"No elements with property id {list(parts)}")
        for _, e, c in m.groups: k = keep[e]; I.append(np.repeat(e[k], c.shape[1])); J.append(c[k].ravel())
        I, J = np.concatenate(I), np.concatenate(J); e, i = np.unique(I, return_inverse=True); n, j = np.unique(J, return_inverse=True); lab = connected_components(sp.csr_matrix((np.ones(len(i)), (i.ravel(), len(e) + j.ravel())), (len(e) + len(n),) * 2), False)[1][:len(e)]
        bolt = np.full(len(m.eid), -1); bolt[e] = lab; got = [(a[k], b[k], f[k]) for a, b, f in ff.gpf_blocks() for k in [bolt[b] >= 0]]; N, E, F = (np.concatenate(x) for x in zip(*got))
        for b in range(lab.max() + 1):
            q = e[lab == b]; V, X = m.V[q], m.cen[q]; c = V @ X / V.sum(); a = np.linalg.eigh((V[:, None] * (X - c)).T @ (X - c))[1][:, 2]; a = a * np.sign(a[np.abs(a).argmax()]); k = bolt[E] == b; en, nn, f = E[k], N[k], F[k]; s = (m.X[nn] - c) @ a; lo, hi = s.min(), s.max(); rows = []
            for x in lo + (hi - lo) * (np.arange(1, cuts) / cuts):
                up = (m.cen[en] - c) @ a > x; A = np.unique(nn[up]); cut = np.intersect1d(A, nn[~up])
                if not len(cut): continue
                h = up & np.isin(nn, cut); y = m.X[cut] - c; y = y - (y @ a)[:, None] * a; d = 2 * np.linalg.norm(y, axis=1).max(); z = float(((m.X[cut] - c) @ a).mean()); f0 = f[h].sum(0); M = np.cross(m.X[nn[h]] - c - z * a, f[h]).sum(0); ax = -f0 @ a
                rows.append((d, z, -ax, np.linalg.norm(f0 + ax * a), np.linalg.norm(M - (M @ a) * a)))
            if not rows: continue
            R = np.array(rows); R = R[R[:, 0] < 1.15 * R[:, 0].min()]; d = R[:, 0].min(); ratio = 8 * R[:, 4] / np.maximum(np.abs(R[:, 2]) * d, 1e-300); i = int(np.argmax(R[:, 4]))
            self.append(dict(axial=float(R[i, 2]), shear=float(R[i, 3]), bending=float(R[i, 4]), ratio=float(ratio[i]), offset=float(R[i, 4] / max(abs(R[i, 2]), 1e-300)), at=float(R[i, 1]), diameter=float(d), centre=c, axis=a, elements=m.eid[q]))
        self.sort(key=lambda r: -r["bending"] / r["diameter"] ** 3)

    def __str__(self):
        out = ["  axial N    shear N  bending Nmm  bending/axial stress  offset mm  d mm   bolt at"]
        return "\n".join(out + [f"{r['axial']:9.4g}  {r['shear']:9.4g}  {r['bending']:11.4g}  {100 * r['ratio']:18.0f} %  {r['offset']:9.2g}  {r['diameter']:4.3g}   ({', '.join(f'{x:.4g}' for x in r['centre'])})" for r in self])


def _lines(p, L, n, radius, colour, size):
    from forceflow_view import bundle, pv, smooth
    good = [l for l in L if l["end_part"] != "circling" and len(l["points"]) > 2]
    for l in bundle(good, max(1, round(len(good) / n))): x, _ = smooth(l["points"], l["flux"], size * .04); p.add_mesh(pv.lines_from_points(x).tube(radius=radius), color=colour, ambient=.35, diffuse=.7)


def view_loads(states, names=None, n=24, shafts="auto", most=8, camera=None, screenshot=None, show=None):
    """states = one result, or {title: result} for several side by side, best the change between two steps.
    Arrows show the applied loads: one for an external load, a pair for an internal one. If a state holds only
    one of the two kinds, the path of every load is drawn as well, along its own force, with about n lines each
    and a thickness that follows the force. Lines that only circle in bending are left out and counted in the list."""
    from forceflow_view import SERIES, arrow, colour_key, finish, glass, ids, pv
    states = states if isinstance(states, dict) else {"": states}; got = {k: Loads(f, names) for k, f in states.items()}; got = {k: L for k, L in got.items() if L.sets}
    if not got: raise ValueError("No applied loads. For bolt preload, use view_bolts()")
    top = max(s["size"] for L in got.values() for s in L.sets); p = pv.Plotter(off_screen=screenshot is not None, shape=(1, len(got)), window_size=(1400 * len(got), 1150) if len(got) > 1 else (1600, 1150), border=False)
    for i, (title, L) in enumerate(got.items()):
        p.subplot(0, i); p.set_background("#ffffff"); ff, m = L.ff, L.ff.mesh; size = tets(ff).size; sets = L.sets[:most]; seen = {}; rows, tips = [], []
        if not L.mixed: L.follow(shafts=ids(ff, shafts))
        print(f"{title}\n{L}" if title else L); total = sum(len(s.get("lines", ())) for s in sets)
        for s in sets:
            for l in s.get("lines", ()):
                for q in np.unique(m.part[m.elem(l["own"])]).tolist(): seen[q] = seen.get(q, 0) + 1
        X = glass(p, ff, {q for q, k in seen.items() if k > .01 * total} if total else set(m.part.tolist()), show=show)
        for s, c in zip(sets, SERIES):
            if "lines" in s: _lines(p, s["lines"], n, .022 * size * np.sqrt(s["size"] / top / n), c, size)
            d = s["force"] / s["size"]; r = max(.012 * size * np.sqrt(s["size"] / top), .003 * size); long = .07 * size + 5 * r; e = s.get("ends")
            for x, k in ((s["centre"], d),) if s["kind"] == "external" else ((s["centre"] + (long + r) * d, d), (s["centre"] - (long + r) * d, -d)): arrow(p, x, k, long, r, c if total == 0 else "#2b2f36"); tips += [x, x - long * k]
            rows.append((f"{s['name']}  {s['size'] / 1000:.3g} kN" + ("" if s["kind"] == "external" else " each way") + (f", {100 * e['circling']:.0f} % circling" if e and e["circling"] > .05 else ""), c))
        w = np.array([s["size"] for s in sets]); held = np.nansum([s["size"] * s["ends"]["supports"] for s in sets]) / w.sum() if total else 0; text = title or ("Applied loads" if L.mixed else "")
        if total: text += f"\ninternal: {100 * held:.0f} % via the supports" + (f"\nreaction torque {np.linalg.norm(L.torque) / 1000:.3g} Nm" if np.linalg.norm(L.torque) else "") if sets[0]["kind"] == "internal" else "\nexternal: to the supports"
        elif L.mixed: text += "\nthey act together: give separate steps to see the paths"
        wide = colour_key(p, rows); finish(p, camera, text, None, False, np.vstack([X, tips]), .05, .25 * wide); camera = camera if camera is not None and np.size(camera) == 3 else p.camera_position
    if len(got) > 1 and camera is not None and np.size(camera) != 3: p.link_views()
    finish(p, p.camera_position, None, screenshot, True, None); return got


def view_bolts(ff, parts, n=16, camera=None, screenshot=None, show=None, title="Bolt force and bending", kinds=((.15, "#00b894"), (.4, "#f2a600"), (np.inf, "#d63a3a"))):
    """The closed loops of the bolt force: up through every bolt, back through the clamped parts. The colour is
    the bending stress in the shank as a share of the axial stress (limits in kinds, to be set by you)."""
    from forceflow_view import colour_key, finish, glass, labels, pv
    B = bolt_check(ff, parts); print(B); p = pv.Plotter(off_screen=screenshot is not None, window_size=(1600, 1150)); p.set_background("#ffffff"); size = tets(ff).size; top = max(abs(b["axial"]) for b in B); fields, text, seen = [], [], set(parts)
    for b in B:
        F = next((f for a, f in fields if abs(a @ b["axis"]) > .9999), None)
        if F is None: F = FlowField(ff, b["axis"]); fields.append((b["axis"], F))
        t, l, _ = F.seeds_section(b["centre"] + b["at"] * b["axis"] + 1e-3 * b["diameter"] * b["axis"], b["axis"], b["elements"], 10 * n); c = next(c for lim, c in kinds if b["ratio"] < lim)
        for s in (1, -1):
            L = [dict(points=x, flux=q, end_part="", start_part=None, uplift=False, branch=-1) for x, q, *_ , v in F.trace(t, l, s, max_length=6 * np.ptp((ff.mesh.X[np.unique(F.T[np.isin(F.row, ff.mesh.elem(b["elements"]))])] - b["centre"]) @ b["axis"]) / 5)]
            _lines(p, L, n, .022 * size * np.sqrt(abs(b["axial"]) / top / len(B) / n), c, size)
        text.append((b["centre"] + (.62 * np.ptp((ff.mesh.cen[ff.mesh.elem(b["elements"])] - b["centre"]) @ b["axis"]) + .03 * size) * b["axis"], f"{b['axial'] / 1000:.3g} kN\n{100 * b['ratio']:.0f} %"))
    X = glass(p, ff, set(ff.mesh.part.tolist()), show=show); labels(p, text, 22); lim = [0, *(k for k, _ in kinds)]; wide = colour_key(p, [(f"bending {100 * a:.0f} to {100 * b:.0f} % of axial" if np.isfinite(b) else f"bending over {100 * a:.0f} % of axial", c) for a, b, c in zip(lim, lim[1:], (c for _, c in kinds))])
    finish(p, camera, title, screenshot, True, np.vstack([X, [x for x, _ in text]]), .05, .25 * wide); return B
