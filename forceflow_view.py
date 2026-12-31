"""Native 3D views of force-conserving flow lines (pip install pyvista).

    view(ff, (0, 0, 1))                                  # interactive window
    view(ff, (0, 0, 1), cut=("y", 35))                   # cut open at y = 35
    view(ff, (0, 0, 1), color_by="end")                  # colour by the part it ends in
    view(ff, (0, 0, 1), branches=branches(ff))           # colour by the branch it runs through
    view(preload, (0, 0, 1), seed_elements=shank_ids)    # closed preload loops
    view(ff, (0, 0, 1), shafts=[3, 7])                   # no corkscrews in these shafts and gears
    view_torque(ff, {"input": [3, 7], "output": [5]})    # torque through every shaft
    view_summary(ff)                                     # for a report: one tube per branch, with arrows
    view_compare(before, after)                          # two designs side by side
    any of them with screenshot="flow.png"               # image, no window
"""
import warnings
import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import linear_sum_assignment
from branches import branches as find_branches
from flowlines import FlowField, INSIDE, LOAD, SUPPORT, blocks, smooth, tets
from shafts import shaft_torque

BLUES = LinearSegmentedColormap.from_list("ff", ["#b7d3f6", "#2a78d6", "#0d366b"])
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NAME = "Flow density (MPa)"


def skin(ff):
    """{property_id: PyVista surface} of the solid parts."""
    g = tets(ff); u, code = np.unique(ff.mesh.part, return_inverse=True); code = code.ravel()[g.row]; keep = []
    for s in blocks(len(g.nbr)): b = g.nbr[s]; keep.append(s.start + np.flatnonzero((b < 0) | (code[b // 4] != code[np.arange(s.start, s.stop) // 4])))
    f = np.concatenate(keep); out = {}
    for i, p in enumerate(u.tolist()):
        k = f[code[f // 4] == i]
        if len(k): n, tri = np.unique(g.nodes_of(k), return_inverse=True); out[p] = pv.PolyData(g.X[n], np.c_[np.full(len(k), 3), tri.reshape(-1, 3)].ravel())
    return out


def bundle(lines, k):
    """One line for every k: the number per destination follows the shares, also for a few lines, and
    each line shown is the one of middle length among the k it stands for."""
    groups = {}
    for o in lines: groups.setdefault((str(o["start_part"]) if o["uplift"] else "", str(o["end_part"]), o["branch"]), []).append(o)
    share = {g: len(v) / k for g, v in groups.items()}; take = {g: int(x) for g, x in share.items()}; long = lambda o: np.linalg.norm(np.diff(o["points"], axis=0), axis=1).sum(); out = []
    for g in sorted(share, key=lambda g: take[g] - share[g])[:round(len(lines) / k) - sum(take.values())]: take[g] += 1
    for g in sorted(groups):
        if take[g]: out += [sorted((groups[g][i] for i in b), key=long)[len(b) // 2] for b in np.array_split(np.arange(len(groups[g])), take[g])]
    return out


def flow_lines(ff, direction, n=100, seed_elements=None, uplift=True, field=None, branches=None, shafts=()):
    """[{points, flux, end, start_part, end_part, uplift, own, branch}], and the force per line.

    Lines from the load carry P/n each; those of a mass load start inside the material.
    Where a support pulls on the model, extra lines of the same force start there if they
    end at another part or, with `branches`, run through another branch (uplift=True). So do
    the lines of loads that act against `direction`.
    Without a load along `direction` (thermal expansion, preload) the lines run from support
    to support, or, if the supports carry nothing, along the closed loops inside; the force
    per line is then nan, and the lines show the route only.
    With seed_elements, lines run both ways from a cut through those elements.
    shafts = property ids of shafts and gears: no corkscrews there (see FlowField)."""
    F = field or FlowField(ff, direction, shafts); out = []; size = F.size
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
            out = [o for o in out if o["end"] == SUPPORT and far(o)]
            if out: k = max(1, round(len(out) / n)); return bundle(out, k), w * k
        t, l, w = F.seeds_loops(n); out = []
        for s in (1, -1): add(F.trace(t, l, s, max_length=size), t, False)
        return out, w
    many = max(10, round(1000 / n)); w = (surface + inside) / (many * n); k = round(surface / w)      # trace many more than are shown
    if k: t, l, _ = F.seeds_load(k); add(F.trace(t, l), t, False)
    t, l, _ = F.seeds_inside(w); add(F.trace(t, l), t, False); main = bundle(out, many); out = []
    if uplift:
        t, l, _ = F.seeds_support(w); add(F.trace(t, l), t, True)
        for o in out:
            if o["end"] in (LOAD, INSIDE):                        # a load against the direction, such as the other gear of a mesh: draw it from load to support
                o.update(points=o["points"][::-1], flux=o["flux"][::-1], own=o["own"][::-1], start_part=o["end_part"], end_part=o["start_part"], other=True, end=SUPPORT); o["branch"] = branches.of_line(o["own"]) if branches else -1; continue
            down, o["branch"] = o["branch"], branches.of_line(o["own"], up=True) if branches else -1      # they belong to the branch that is pulled
            o["other"] = o["end_part"] != o["start_part"] or o["branch"] != down
        main += bundle([o for o in out if o["end"] == SUPPORT and o["other"]], many)
    if not len(shafts): winding(F, main)
    return main, many * w


def winding(F, lines):
    """Hint when lines go round and round in a part: usually torque in a shaft."""
    m = F.ff.mesh; names, code = np.unique(m.part, return_inverse=True); code = code.ravel(); total, count = np.zeros(len(names)), np.zeros(len(names))
    for l in lines:
        c = code[m.elem(l["own"])]; total += np.bincount(c, np.linalg.norm(np.diff(l["points"], axis=0), axis=1), len(names)); count[np.unique(c)] += 1
    bad = [str(names[i]) for i in np.flatnonzero(count > .02 * len(lines)) if total[i] / count[i] > 2.5 * np.linalg.norm(np.ptp(m.cen[code == i], axis=0))]
    if bad: warnings.warn(f"The lines go round and round in part {', '.join(bad)}. For shafts under torque, use shafts=[{', '.join(bad)}] or view_torque()")


def held_parts(ff):
    """Parts with a support: they keep their colour however many lines are drawn."""
    m = ff.mesh; n, f = ff.nodal("spc"); held = np.zeros(len(m.nid), bool); held[n[np.any(f != 0, axis=1)]] = True
    return {p for _, i, c in m.groups for p in np.unique(m.part[i[held[c].any(1)]]).tolist()}


def line_radius(L, w, size):
    """Tube radius with a cross-section in proportion to the share of the force that a line carries:
    all tubes together have the same area whether there are 3 lines or 300."""
    n = sum(not l["uplift"] for l in L) or len(L)
    if not np.isfinite(w): n /= 2                                 # traced both ways: two pieces per line
    return .022 * size / np.sqrt(max(n, 1))


def glass(p, ff, focus=None, colours=None, show=None, cut=None, opacity=.14):
    """The parts as tinted glass. focus = property ids: the other parts are fainter. show = property ids to draw.
    Returns points to frame the picture with."""
    X = []
    for part, s in skin(ff).items():
        if show is not None and part not in show: continue
        near = focus is None or part in focus; o = [0, 0, 0]
        if cut:
            o["xyz".index(cut[0])] = cut[1]; rim = s.slice(cut[0], origin=o); s = s.clip(cut[0], origin=o, invert=False)
            if rim.n_points: p.add_mesh(rim, color="#0b0b0b", line_width=3, lighting=False)
        if not s.n_points: continue
        edges = s.extract_feature_edges(40, boundary_edges=False, manifold_edges=False, non_manifold_edges=False); col = (colours or {}).get(part); X.append(s.points[::max(1, s.n_points // 5000)])
        s = s.compute_normals(consistent_normals=True, auto_orient_normals=True, split_vertices=True, feature_angle=35)
        p.add_mesh(s, color=col or "#c3c8cf", opacity=opacity * (1.5 if col else 1) if near else .4 * opacity, smooth_shading=True, specular=.4, specular_power=18, ambient=.3, show_scalar_bar=False)
        if edges.n_points: p.add_mesh(edges, color="#7b828c" if near else "#b9bdc3", line_width=1.5 if near else 1, lighting=False)
    if not X: raise ValueError(f"Nothing to draw: no solid parts with property id {show}")
    return np.vstack(X)


def finish(p, camera, title, screenshot, own, X, low=.05):
    """Frame the picture and show or save it. camera = viewing direction such as (1, -1, .5), a PyVista
    camera position, or None. X = points that must be in the picture, low = free strip at the bottom."""
    if title: p.add_text(title, font_size=14, color="#0b0b0b", position="upper_left")
    if camera is None or np.size(camera) == 3 and not isinstance(camera, str):
        v = np.array((.62, -.85, .42) if camera is None else camera, float); v /= np.linalg.norm(v); up = np.array([0, 1., 0] if abs(v[2]) > .98 else [0, 0, 1.]); r = np.cross(up, v); r /= np.linalg.norm(r); up = np.cross(v, r)
        Q = X @ np.array([r, up, v]).T; mid = (Q.min(0) + Q.max(0)) / 2; W, H = p.window_size; a = p.renderer.GetViewport(); ratio = (a[2] - a[0]) * W / ((a[3] - a[1]) * H); t = np.tan(np.radians(p.camera.view_angle / 2)); high = .09
        for _ in range(20):                                       # the closest distance at which every point fits, then centre again
            D = Q - mid; dist = max((np.abs(D[:, 0]) / (t * ratio * .94) + D[:, 2]).max(), (np.abs(D[:, 1]) / (t * (1 - low - high)) + D[:, 2]).max())
            y, x = D[:, 1] / (dist - D[:, 2]), D[:, 0] / (dist - D[:, 2]); mid[:2] += np.array([x.max() + x.min(), y.max() + y.min()]) / 2 * dist
        mid[1] += t * dist * (high - low); c = mid @ np.array([r, up, v]); camera = [tuple(c + v * dist), tuple(c), tuple(up)]
    p.camera_position = camera; p.renderer.ResetCameraClippingRange()
    if not own: return
    if screenshot: p.enable_depth_peeling(8); p.enable_anti_aliasing("ssaa"); p.show(screenshot=screenshot); return
    p.add_key_event("k", lambda: keep(p)); p.add_text("k: keep this picture", font_size=8, color="#8a8984", position="lower_left", name="hint"); p.show()


def keep(p, name="loadpath"):
    """Save the picture as it stands on the screen and print its camera, to use again as camera=."""
    import glob
    p.remove_actor("hint", render=False); file = f"{name}_{len(glob.glob(name + '_*.png')) + 1}.png"; p.screenshot(file, scale=2); print(f"{file}   camera={[tuple(round(float(x), 1) for x in v) for v in p.camera_position]}")


def view(ff, direction, n=100, seed_elements=None, cut=None, color_by="flux", radius=None, clim=None, title=None,
         screenshot=None, plotter=None, camera=None, part_colors=None, lines=None, branches=None, shafts=(), show=None):
    """Flow lines in a see-through body. cut=("x"|"y"|"z", value) shows only the half
    beyond that plane. color_by: "flux" or "end" (part the line ends in). With branches =
    branches(ff), lines are coloured by branch and labelled with its share of the load.
    Fewer lines (n) carry more force each and are drawn thicker; radius= sets it by hand.
    show = property ids of the parts to draw (default all); lines are drawn everywhere.
    camera = viewing direction such as (1, -1, .5) or a full PyVista camera position. In the
    window, k saves the picture and prints the camera."""
    L, w = lines or flow_lines(ff, direction, n, seed_elements, branches=branches, shafts=shafts); by = "branch" if branches else "end_part" if color_by == "end" else None
    p = plotter or pv.Plotter(off_screen=screenshot is not None, window_size=(1600, 1150)); p.set_background("#ffffff")
    size = tets(ff).size; o = [0, 0, 0]; thick = radius or line_radius(L, w, size)
    if cut: o["xyz".index(cut[0])] = cut[1]
    ends = range(len(branches.rows)) if branches else sorted({l["end_part"] for l in L} | held_parts(ff), key=str); hue = {e: SERIES[i % len(SERIES)] for i, e in enumerate(ends)}
    X = glass(p, ff, None, {**(hue if by == "end_part" else {}), **(part_colors or {})}, show, cut)
    groups = {}
    for l in L: groups.setdefault(l[by] if by else 0, []).append(l)
    if clim is None and L: clim = (0, float(np.percentile(np.concatenate([l["flux"] for l in L]), 97)))
    for k, ls in groups.items():
        P, C, M, a = [], [], [], 0
        for l in ls:
            x, m = smooth(l["points"], l["flux"], max(size * .03, 4 * thick))
            if len(x) < 2: continue
            P.append(x); M.append(m); C += [len(x), *range(a, a + len(x))]; a += len(x)
        if not P: continue
        pd = pv.PolyData(np.vstack(P), lines=np.array(C)); pd[NAME] = np.concatenate(M)
        if cut:
            pd = pd.clip(cut[0], origin=o, invert=False)
            if not isinstance(pd, pv.PolyData): pd = pd.extract_geometry()
            if not pd.n_points: continue
        tube = pd.tube(radius=thick)
        if by: p.add_mesh(tube, color=hue.get(k, "#8a8984"), ambient=.4, diffuse=.7)
        else:
            p.add_mesh(tube, scalars=NAME, cmap=BLUES, clim=clim, ambient=.45, diffuse=.6,
                       scalar_bar_args=dict(title=NAME + " " * p.renderers.active_index, color="#0b0b0b", vertical=False, n_labels=2, fmt="%.2g" if clim and clim[1] < 10 else "%.0f",
                                            position_x=.68, position_y=.02, width=.3, height=.07, title_font_size=22, label_font_size=20))
    if branches:
        tag = lambda r: f"{100 * r['share']:.0f} %" if np.isfinite(r["share"]) else f"{np.linalg.norm(r['force']):.3g} N"
        p.add_point_labels(np.array([r["centre"] for r in branches.rows]), [tag(r) for r in branches.rows], font_size=26, text_color="#0b0b0b", shape_color="#fcfcfb",
                           shape_opacity=.85, show_points=False, always_visible=True)
    note = f"each line = {w:.0f} N" if w >= 100 else f"each line = {w:.3g} N" if np.isfinite(w) else "closed loops: route only, not amount"
    finish(p, camera, "\n".join(x for x in (title, note) if x), screenshot, plotter is None, X, .05 if by else .11); return p


# ---------- pictures for a report ----------
def tube(p, x, radius, colour):
    """A smooth tube through points x."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]; k = np.r_[True, np.diff(s) > 1e-6 * s[-1]]; s, x = s[k], x[k]; t = np.linspace(0, s[-1], 14)
    p.add_mesh(pv.Spline(np.array([np.interp(t, s, x[:, i]) for i in range(3)]).T, 160).tube(radius=radius, n_sides=40), color=colour, ambient=.3, diffuse=.75, specular=.25, smooth_shading=True)


def arrow(p, tip, d, length, radius, colour):
    p.add_mesh(pv.Arrow(start=tip - d * length, direction=d, scale=length, tip_length=.45, tip_radius=2.2 * radius / length, shaft_radius=radius / length, shaft_resolution=40, tip_resolution=40), color=colour, ambient=.35, diffuse=.7)


def labels(p, items, size=26):
    p.add_point_labels(np.array([x for x, _ in items]), [t for _, t in items], font_size=size, bold=True, text_color="#1a1d21", shape=None, show_points=False, always_visible=True,
                       justification_horizontal="center", justification_vertical="center")


def newtons(f): return f"{f / 1000:.3g} kN" if abs(f) >= 1000 else f"{f:.3g} N"


def branch_path(F, b, i, n=150):
    """The route of a branch, from the load (or, for a pulled branch, from the far end) to its support:
    the line closest to the middle of n lines through the cut, smoothed. None: no line gets there."""
    r = b.rows[i]; s = 1 if r["along"] >= 0 else -1; m = F.ff.mesh; t = np.flatnonzero(np.isin(F.row, m.elem(r["elements"]))); w = np.maximum(s * (F.flux(t) @ F.d) * F.V[t], 0); rng = np.random.default_rng(0)
    if not w.sum(): return None
    c = np.cumsum(w); t = t[np.searchsorted(c, (np.arange(n) + .5) / n * c[-1])]; lam = rng.dirichlet(np.ones(4), n); P, loaded = [], []
    for near, far in zip(F.trace(t, lam, s, max_length=3 * F.size), F.trace(t, lam, -s, max_length=3 * F.size)):
        if near[2] != SUPPORT: continue
        x = far[0]; loaded.append(far[2] in (LOAD, INSIDE))
        if not loaded[-1] and len(far[4]): x = x[:b.distance[F.row[far[4]]].argmax() + 2]                # stop where it turns back towards the supports
        P.append(smooth(np.vstack([x[::-1], near[0][1:]]), np.zeros(len(x) + len(near[0]) - 1), F.size * .09)[0])
    if not P: return None
    if s > 0 and any(loaded): P = [x for x, k in zip(P, loaded) if k]             # the others only turn round in the branch: local bending
    u = np.linspace(0, 1, 40); Q = np.array([x[np.rint(u * (len(x) - 1)).astype(int)] for x in P]); return P[int(np.linalg.norm(Q - np.median(Q, axis=0), axis=2).mean(1).argmin())]


def view_summary(ff, branches=None, field=None, shafts=(), load=None, colours=None, before=None, title=None, camera=None, plotter=None, screenshot=None, show=None):
    """One tube per branch: its thickness follows the force in the branch, its route is the
    middle one of the flow lines through that branch. Arrows show the load and the reactions. A pulled
    branch has its arrow pointing the other way and a minus sign.
    For a report: how the force spreads or circulates inside a branch is not shown, see view()."""
    b = branches or find_branches(ff)
    if b.d is None: raise ValueError("No net load to share out: give a direction, view_summary(ff, branches(ff, (1, 0, 0)))")
    F = field or FlowField(ff, b.d, shafts); size = F.size; load = load or (max(abs(r["along"]) for r in b.rows) if b.free else abs(b.load @ b.d)); colours = colours or range(len(b.rows))
    p = plotter or pv.Plotter(off_screen=screenshot is not None, window_size=(1600, 1150)); p.set_background("#ffffff"); X = glass(p, ff, show=show); text = []; d = b.d; thick = lambda f: .027 * size * np.sqrt(abs(f) / load)
    for i, (r, c) in enumerate(zip(b.rows, colours)):
        f = r["along"]; up = f < 0; rad = max(thick(f), .0012 * size); hue = SERIES[c % len(SERIES)]; long = .05 * size + 2 * rad; x = branch_path(F, b, i)
        if x is not None: tube(p, x, rad, hue)
        e = r["centre"] if x is None else x[-1]; tip = e + d * (.012 * size + (long if up else 0)); arrow(p, tip, d if up else -d, long, rad, hue); share = "" if b.free else f"{100 * r['share']:.0f} %\n"
        if before and c in before: share = f"{100 * r['share']:.0f} % (was {100 * before[c]:.0f} %)\n"
        text.append((e + d * (.05 * size + long), share + newtons(f)))
    if not b.free:
        w = [np.concatenate(x) for x in zip(*((n, np.linalg.norm(q, axis=1)) for n, q in (ff.nodal("app"), ff.nodal("body"))))]; k = w[0].astype(int); X = ff.mesh.X[k]; c = w[1] @ X / w[1].sum()
        if len(ff.rows("body")[0]): c = c - d * max(0, ((F.X[F.T[:, 0]] - c) @ -d).max())             # a mass load: arrow outside the part
        arrow(p, c - d * .01 * size, d, .11 * size, .017 * size, "#2b2f36"); text.append((c - d * .16 * size, "Load " + newtons(load if before is None else abs(b.load @ d))))
    labels(p, text); at = np.array([x for x, _ in text]); finish(p, camera, title, screenshot, plotter is None, np.vstack([X, at + .05 * size * b.d, at - .05 * size * b.d])); return p


def match(a, b):
    """Branch of b -> the branch of a at the same place, by position."""
    A, B = (np.array([r["centre"] for r in x.rows]) for x in (a, b)); D = np.linalg.norm(A[:, None] - B[None], axis=2); return {int(j): int(i) for i, j in zip(*linear_sum_assignment(D))}


def view_compare(before, after, direction=None, names=("Before", "After"), shafts=(), camera=None, screenshot=None, branches=None, show=None):
    """Two designs side by side: same camera, colours and thickness scale. The labels on the right
    show the share before and after. Returns the plotter and [(share before, share after)] per branch."""
    a, b = branches or (find_branches(before, direction), find_branches(after, direction)); same = match(a, b); new = iter(range(len(a.rows), 99)); colours = [same[j] if j in same else next(new) for j in range(len(b.rows))]
    p = pv.Plotter(off_screen=screenshot is not None, shape=(1, 2), window_size=(2000, 1000), border=False); load = abs(a.load @ a.d); top = lambda x: max(abs(r["share"]) for r in x.rows); old = {i: r["share"] for i, r in enumerate(a.rows)}
    p.subplot(0, 0); view_summary(before, a, shafts=shafts, load=load, title=f"{names[0]}: largest share {100 * top(a):.0f} %", camera=camera, plotter=p, show=show)
    camera = camera or p.camera_position; p.subplot(0, 1); view_summary(after, b, shafts=shafts, load=load, colours=colours, before=old, title=f"{names[1]}: largest share {100 * top(b):.0f} %", camera=camera, plotter=p, show=show); p.link_views()
    finish(p, p.camera_position, None, screenshot, True, None); now = {c: r["share"] for c, r in zip(colours, b.rows)}
    return p, [(old.get(c, 0.), now.get(c, 0.)) for c in sorted(old.keys() | now.keys())]


def view_torque(ff, shafts, n=40, axes=None, unit=("Nm", 1e-3), title=None, camera=None, plotter=None, screenshot=None, show=None):
    """Torque lines through every shaft. shafts = {name: [property ids of the shaft and its gears]};
    axes = {name: (point, direction)} where the axis cannot be found from the shape.

    Every line carries 1/n of the peak torque of its shaft, and its cross-section follows that torque,
    so a slow shaft with more torque looks thicker. Without losses each line is also the same
    share of the power in all shafts of a gear train. unit = (name, factor) from force x length."""
    T = {k: shaft_torque(ff, v, k, (axes or {}).get(k)) for k, v in shafts.items()}; top = max(t.peak for t in T.values()); size = tets(ff).size; text = []
    p = plotter or pv.Plotter(off_screen=screenshot is not None, window_size=(1600, 1150)); p.set_background("#ffffff"); X = glass(p, ff, {x for v in shafts.values() for x in v}, show=show, opacity=.18)
    for i, (name, t) in enumerate(T.items()):
        print(t)
        if t.peak < 1e-6 * top: continue
        F = FlowField(t.ff, t.direction); k = max(1, round(n * F.inflow() / t.peak)); many = max(3, round(400 / k)); L = [dict(points=q, flux=m, uplift=False, end_part=e, branch=-1) for q, m, e, *_ in F.trace(*F.seeds_all(many * k)[:2])]
        for l in bundle(L, many):
            x, _ = smooth(l["points"], l["flux"], F.size * .05)
            if len(x) > 2: p.add_mesh(pv.lines_from_points(x).tube(radius=.022 * size / np.sqrt(n) * np.sqrt(t.peak / top)), color=SERIES[i % len(SERIES)], ambient=.4, diffuse=.7)
        side = np.cross(t.axis, np.cross([0, 0, 1.], t.axis)); side = side / np.linalg.norm(side) if np.linalg.norm(side) > .1 else np.array([1., 0, 0])
        text.append((t.point + t.at * t.axis + 1.15 * t.radius * side, f"{name}\n{t.peak * unit[1]:.4g} {unit[0]}"))
    labels(p, text, 22); finish(p, camera, title, screenshot, plotter is None, np.vstack([X, *(x for x, _ in text)])); return p
