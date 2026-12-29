"""Native 3D views of force-conserving flow lines (pip install pyvista).

    view(ff, (0, 0, 1))                                  # interactive window
    view(ff, (0, 0, 1), cut=("y", 35))                   # cut open at y = 35
    view(ff, (0, 0, 1), color_by="end")                  # colour by the part it ends in
    view(ff, (0, 0, 1), branches=branches(ff))           # colour by the branch it runs through
    view(preload, (0, 0, 1), seed_elements=shank_ids)    # closed preload loops
    view(ff, (0, 0, 1), screenshot="flow.png")           # image, no window
"""
import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from flowlines import FlowField, INSIDE, LOAD, SUPPORT, blocks, smooth, tets

BLUES = LinearSegmentedColormap.from_list("ff", ["#b7d3f6", "#2a78d6", "#0d366b"])
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NAME = "Flux |J|/V (MPa)"


def skin(ff):
    """{property_id: PyVista surface} of the solid parts."""
    g = tets(ff); u, code = np.unique(ff.mesh.part, return_inverse=True); code = code.ravel()[g.row]; keep = []
    for s in blocks(len(g.nbr)): b = g.nbr[s]; keep.append(s.start + np.flatnonzero((b < 0) | (code[b // 4] != code[np.arange(s.start, s.stop) // 4])))
    f = np.concatenate(keep); out = {}
    for i, p in enumerate(u.tolist()):
        k = f[code[f // 4] == i]
        if len(k): n, tri = np.unique(g.nodes_of(k), return_inverse=True); out[p] = pv.PolyData(g.X[n], np.c_[np.full(len(k), 3), tri.reshape(-1, 3)].ravel())
    return out


def flow_lines(ff, direction, n=100, seed_elements=None, uplift=True, field=None, branches=None):
    """[{points, flux, end, start_part, end_part, uplift, own, branch}], and the force per line.

    Lines from the load carry P/n each; those of a mass load start inside the material.
    Where a support pulls on the model, extra lines of the same force start there if they
    end at another part or, with `branches`, run through another branch (uplift=True).
    Without a load along `direction` (thermal expansion, preload) the lines run from support
    to support, or, if the supports carry nothing, along the closed loops inside; the force
    per line is then nan, and the lines show the route only.
    With seed_elements, lines run both ways from a cut through those elements."""
    F = field or FlowField(ff, direction); out = []; size = F.size
    def add(R, start, up):
        for (p, m, e, t, v), s in zip(R, start):
            own = F.element(v); out.append(dict(own=own, points=p, flux=m, end=e, start_part=F.part(s), end_part=F.part(t), uplift=up, branch=branches.of_line(own) if branches else -1))
    if seed_elements is not None:
        m = ff.mesh; k = m.elem(np.array(list(seed_elements))); c = m.cen[k].mean(0) + 1e-4 * size * F.d
        t, l, w = F.seeds_section(c, F.d, seed_elements, n)
        for s in (1, -1): add(F.trace(t, l, s, max_length=size), t, False)
        return out, w
    surface, inside = F.entering(LOAD), F.entering(INSIDE)
    if surface + inside < 1e-6 * F.ref:
        g = F.entering(SUPPORT); far = lambda o: o["start_part"] != o["end_part"] or np.linalg.norm(o["points"][0] - o["points"][-1]) > .1 * size
        if g > 1e-3 * F.ref:
            t, l, w = F.seeds_support(g / (20 * n)); add(F.trace(t, l), t, True)
            out = sorted((o for o in out if o["end"] == SUPPORT and far(o)), key=lambda o: (str(o["start_part"]), str(o["end_part"])))
            if out: k = max(1, round(len(out) / n)); return out[k // 2::k], w * k
        t, l, w = F.seeds_loops(n); out = []
        for s in (1, -1): add(F.trace(t, l, s, max_length=size), t, False)
        return out, w
    # trace 10x as many, then keep every 10th sorted by destination: counts match the shares
    pick = lambda ls: sorted(ls, key=lambda o: (str(o["start_part"]) if o["uplift"] else "", str(o["end_part"]), o["branch"]))[5::10]
    w = (surface + inside) / (10 * n); k = round(surface / w)
    if k: t, l, _ = F.seeds_load(k); add(F.trace(t, l), t, False)
    t, l, _ = F.seeds_inside(w); add(F.trace(t, l), t, False); main = pick(out); out = []
    if uplift:
        t, l, _ = F.seeds_support(w); add(F.trace(t, l), t, True)
        for o in out:                                             # they belong to the branch that is pulled
            down, o["branch"] = o["branch"], branches.of_line(o["own"], up=True) if branches else -1; o["other"] = o["end_part"] != o["start_part"] or o["branch"] != down
        main += pick([o for o in out if o["end"] == SUPPORT and o["other"]])
    return main, 10 * w


def view(ff, direction, n=100, seed_elements=None, cut=None, color_by="flux", radius=None, clim=None, title=None,
         screenshot=None, plotter=None, camera=None, part_colors=None, lines=None, branches=None):
    """Flow lines in a see-through body. cut=("x"|"y"|"z", value) shows only the half
    beyond that plane. color_by: "flux" or "end" (part the line ends in). With branches =
    branches(ff), lines are coloured by branch and labelled with its share of the load."""
    L, w = lines or flow_lines(ff, direction, n, seed_elements, branches=branches); parts = skin(ff); by = "branch" if branches else "end_part" if color_by == "end" else None
    p = plotter or pv.Plotter(off_screen=screenshot is not None, window_size=(1400, 1000)); p.set_background("#fcfcfb")
    size = tets(ff).size; o = [0, 0, 0]
    if cut: o["xyz".index(cut[0])] = cut[1]
    ends = range(len(branches.rows)) if branches else sorted({l["end_part"] for l in L}, key=str); hue = {e: SERIES[i % len(SERIES)] for i, e in enumerate(ends)}
    for part, s in parts.items():
        s = s.compute_normals(consistent_normals=True, auto_orient_normals=True, split_vertices=False)
        if cut:
            rim = s.slice(cut[0], origin=o); s = s.clip(cut[0], origin=o, invert=False)
            if rim.n_points: p.add_mesh(rim, color="#0b0b0b", line_width=3, lighting=False)
        e = s.extract_feature_edges(40, boundary_edges=False, manifold_edges=False, non_manifold_edges=False)
        col = (part_colors or {}).get(part) or (hue.get(part) if by == "end_part" else None)
        if s.n_points: p.add_mesh(s, color=col or "#b9b8b3", opacity=.16 if col else .06, lighting=False, show_scalar_bar=False)
        if e.n_points: p.add_mesh(e, color="#8a8984", line_width=1.5, lighting=False)
    groups = {}
    for l in L: groups.setdefault(l[by] if by else 0, []).append(l)
    if clim is None and L: clim = (0, float(np.percentile(np.concatenate([l["flux"] for l in L]), 97)))
    for k, ls in groups.items():
        P, C, M, a = [], [], [], 0
        for l in ls:
            x, m = smooth(l["points"], l["flux"], size * .03)
            if len(x) < 2: continue
            P.append(x); M.append(m); C += [len(x), *range(a, a + len(x))]; a += len(x)
        if not P: continue
        pd = pv.PolyData(np.vstack(P), lines=np.array(C)); pd[NAME] = np.concatenate(M)
        if cut:
            pd = pd.clip(cut[0], origin=o, invert=False)
            if not isinstance(pd, pv.PolyData): pd = pd.extract_geometry()
            if not pd.n_points: continue
        tube = pd.tube(radius=radius or size * .0022)
        if by: p.add_mesh(tube, color=hue.get(k, "#8a8984"), ambient=.4, diffuse=.7)
        else:
            p.add_mesh(tube, scalars=NAME, cmap=BLUES, clim=clim, ambient=.45, diffuse=.6,
                       scalar_bar_args=dict(title=NAME + " " * p.renderers.active_index, color="#0b0b0b", vertical=False, n_labels=4, fmt="%.2g" if clim and clim[1] < 10 else "%.0f",
                                            position_x=.25, position_y=.03, width=.5, height=.07, title_font_size=24, label_font_size=22))
    if branches:
        tag = lambda r: f"{100 * r['share']:.0f} %" if np.isfinite(r["share"]) else f"{np.linalg.norm(r['force']):.3g} N"
        p.add_point_labels(np.array([r["centre"] for r in branches.rows]), [tag(r) for r in branches.rows], font_size=26, text_color="#0b0b0b", shape_color="#fcfcfb",
                           shape_opacity=.85, show_points=False, always_visible=True)
    note = f"each line = {w:.3g} N" if np.isfinite(w) else "closed loops: route only, not amount"
    p.add_text("\n".join(x for x in (title, note) if x), font_size=14, color="#0b0b0b", position="upper_left")
    p.camera_position = camera or "iso"
    if plotter is None: p.show(screenshot=screenshot) if screenshot else p.show()
    return p
