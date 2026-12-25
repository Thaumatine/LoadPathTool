"""Native 3D views of force-conserving flow lines (pip install pyvista).

    view(ff, (0, 0, 1))                                  # interactive window
    view(ff, (0, 0, 1), cut=("y", 35))                   # cut open at y = 35
    view(ff, (0, 0, 1), color_by="end")                  # colour by the part it ends in
    view(preload, (0, 0, 1), seed_elements=shank_ids)    # closed preload loops
    view(ff, (0, 0, 1), screenshot="flow.png")           # image, no window
"""
import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from flowlines import FlowField, SUPPORT, smooth

BLUES = LinearSegmentedColormap.from_list("ff", ["#b7d3f6", "#2a78d6", "#0d366b"])
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
KINDS = {"CTETRA": (10, 4), "CHEXA": (12, 8), "CPENTA": (13, 6)}
NAME = "Flux |J|/V (MPa)"


def to_grid(ff):
    """Corner-node PyVista grid of the solid elements, with part (property) ids."""
    ix, cells, types, part = {}, [], [], []
    for typ, nn, p in ff.elements.values():
        if typ not in KINDS: continue
        kind, m = KINDS[typ]; cells += [m, *(ix.setdefault(n, len(ix)) for n in nn[:m])]; types.append(kind); part.append(p)
    g = pv.UnstructuredGrid(np.array(cells), np.array(types, np.uint8), np.array([ff.xyz[n] for n in ix]))
    g.cell_data["part"] = np.array(part)
    return g


def flow_lines(ff, direction, n=100, seed_elements=None, uplift=True, field=None):
    """[{points, flux, end, start_part, end_part, uplift}], and the force per line.

    Lines from the load carry P/n each. Where a support pulls on the model, extra
    lines of the same force start there if they end at another part (uplift=True).
    With seed_elements, lines run both ways from a cut through those elements."""
    F = field or FlowField(ff, direction); out = []; size = np.linalg.norm(np.ptp(F.X, axis=0))
    part = lambda t: ff.elements[F.own[t]][2]
    def add(R, start, up):
        for (p, m, e, t, v), s in zip(R, start): out.append(dict(own=F.own[v], points=p, flux=m, end=e, start_part=part(s), end_part=part(t), uplift=up))
    if seed_elements is not None:
        c = np.mean([ff.xyz[k] for e in seed_elements for k in ff.elements[e][1]], axis=0) + 1e-4 * size * F.d
        t, l, w = F.seeds_section(c, F.d, seed_elements, n)
        for s in (1, -1): add(F.trace(t, l, s, max_length=size), t, False)
        return out, w
    # trace 10x as many, then keep every 10th sorted by destination: counts match the shares
    pick = lambda ls: sorted(ls, key=lambda o: (str(o["start_part"]) if o["uplift"] else "", str(o["end_part"])))[5::10]
    t, l, w = F.seeds_load(10 * n); add(F.trace(t, l), t, False); main = pick(out); out = []
    if uplift:
        t, l, _ = F.seeds_support(w); add(F.trace(t, l), t, True)
        main += pick([o for o in out if o["end"] == SUPPORT and o["end_part"] != o["start_part"]])
    return main, 10 * w


def view(ff, direction, n=100, seed_elements=None, cut=None, color_by="flux", radius=None, clim=None, title=None,
         screenshot=None, plotter=None, camera=None, part_colors=None, lines=None):
    """Flow lines in a see-through body. cut=("x"|"y"|"z", value) shows only the half
    beyond that plane. color_by: "flux" or "end" (part the line ends in)."""
    g = to_grid(ff); L, w = lines or flow_lines(ff, direction, n, seed_elements)
    p = plotter or pv.Plotter(off_screen=screenshot is not None, window_size=(1400, 1000)); p.set_background("#fcfcfb")
    size = g.length; o = [0, 0, 0]
    if cut: o["xyz".index(cut[0])] = cut[1]
    ends = sorted({l["end_part"] for l in L}); hue = {e: SERIES[i % len(SERIES)] for i, e in enumerate(ends)}
    for part in np.unique(g["part"]):
        pg = g.threshold([part, part], scalars="part")
        s = pg.extract_surface(algorithm="dataset_surface").compute_normals(consistent_normals=True, auto_orient_normals=True, split_vertices=False)
        if cut:
            face = pg.slice(cut[0], origin=o); s = s.clip(cut[0], origin=o, invert=False)
            if face.n_points:
                rim = face.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False, non_manifold_edges=False)
                p.add_mesh(rim, color="#0b0b0b", line_width=3, lighting=False)
        e = s.extract_feature_edges(40, boundary_edges=False, manifold_edges=False, non_manifold_edges=False)
        col = (part_colors or {}).get(int(part)) or (hue.get(part) if color_by == "end" else None)
        if s.n_points: p.add_mesh(s, color=col or "#b9b8b3", opacity=.16 if col else .06, lighting=False, show_scalar_bar=False)
        if e.n_points: p.add_mesh(e, color="#8a8984", line_width=1.5, lighting=False)
    groups = {}
    for l in L: groups.setdefault(l["end_part"] if color_by == "end" else 0, []).append(l)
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
        if color_by == "end": p.add_mesh(tube, color=hue[k], ambient=.4, diffuse=.7)
        else:
            p.add_mesh(tube, scalars=NAME, cmap=BLUES, clim=clim, ambient=.45, diffuse=.6,
                       scalar_bar_args=dict(title=NAME + " " * p.renderers.active_index, color="#0b0b0b", vertical=False, n_labels=4, fmt="%.0f",
                                            position_x=.25, position_y=.03, width=.5, height=.07, title_font_size=24, label_font_size=22))
    note = f"each line = {w:.0f} N" if np.isfinite(w) else ""
    p.add_text("\n".join(x for x in (title, note) if x), font_size=14, color="#0b0b0b", position="upper_left")
    p.camera_position = camera or "iso"
    if plotter is None: p.show(screenshot=screenshot) if screenshot else p.show()
    return p
