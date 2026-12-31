# Load path

Load paths in nonlinear finite element models with contact, friction, plasticity and
bolt preload. Written with Nastran SOL 601 output in mind (GPFORCE and contact forces).

**Status:** early. Checked on small elastic models with its own test solvers. Not yet run on
real SOL 601 results, and there is no OP2/NAS adapter yet.

## Idea

Everything starts from one finished result. The main path (`forceflow`, `branches`, `flowlines`,
`forceflow_view`) needs no stiffness matrix, no extra load step and no change to the model.

In a converged static state the forces at every node and element balance, whatever the
material or contact does. For one force component, that makes force a flow that can be
followed from load to support. Averaged stresses do not conserve this flow, so
`flowlines.py` corrects them as little as possible until every element balances and nothing
crosses a free surface. Each line then carries a fixed force and ends at a support.

| File | What it does |
|---|---|
| `forceflow.py` | Nodal forces, balance check, section forces, load-step difference, mass and inertia loads |
| `branches.py` | Finds the branches by itself, with the exact force and moment in each |
| `flowlines.py` | Balanced flow field and line tracing |
| `shafts.py` | Torque in shafts: what puts it in, what takes it out, the peak |
| `loads.py` | External and internal loads apart; axial force and bending of bolts |
| `forceflow_view.py` | 3D views in PyVista: flow lines, summary, two designs side by side, torque |
| `loadpath_tools.py` | Optional design tools: force through a part, what moved between two states. Some of them (U*, stiffening value, load balance) need a stiffness matrix or a second solution |

A *branch* is any piece of material that carries part of the load next to others: a rib,
wall, boss, bolt, or a strip of a thick section.

## Install

    pip install -e ".[examples,test]"
    pytest

## Use

```python
from branches import branches
from forceflow import ForceFlow
from forceflow_view import view

ff = ForceFlow(xyz, elements, gpf, applied, reactions, links)
print(ff.check())                          # do this first: must be close to zero

b = branches(ff); print(b)                 # finds the branches, with force, share and moment
view(ff, b.d, branches=b)                  # flow lines coloured by branch

change = loaded.minus(preloaded)           # effect of the service load on a bolted joint
ff.mass_load({1: 7.2e-9}, (0, 0, -9810))   # gravity or g-load: density per property, acceleration
```

What each input must hold (see the `ForceFlow` docstring for the layout):

- forces acting **on** the node, in the basic coordinate system, all from the same load step
- `gpf`: only the element rows of GPFORCE, including midside nodes
- `links`: contact and MPC/RBE forces, with **both** sides of each pair. A load, mass or support may sit on the free node of an RBE; the lines then start or end where the RBE holds the solid
- deformed coordinates if displacements are large

## Branches

`branches()` cuts the model at 60 distances from its supports, measured through the material and
across contacts. Where the cut falls apart into separate pieces, each piece is a branch, so nothing
has to be named: seven brackets on one fixed base plate come out as seven branches. The forces are
sums of GPFORCE over the cut nodes, so they add up to the load exactly. `print(b)` also lists how
many branches there are at each distance; `b.at(35.)` gives the split at another one. With bolt
preload, use `branches(loaded.minus(preloaded))`: contact and bolt then show up as branches of the joint.

## Number of lines

`view(ff, d, n=200)` draws 200 thin lines, `n=3` draws three thick ones. Every line carries the same
force, written in the view, and its cross-section follows that force, so all lines together are equally
thick whatever `n` is. Each line shown is a typical one of the bundle it stands for. With few lines, a path that carries
less than one line may not be drawn; `branches=b` still labels every branch with its share. Thickness is relative to
the total force of that view: to compare two load cases, set `radius=` by hand.

## Pictures for a report

- `view_summary(ff)` draws one tube per branch. Its thickness follows the force, and arrows show load and
  reactions with their share. A pulled branch has a minus sign and its arrow points the other way. The tube
  is a typical path: use `view()` to see how the force spreads inside a branch.
- `view_compare(before, after)` puts two designs side by side with the same camera, colours and thickness
  scale, and writes the old share next to the new one. Branches are paired by position, so the
  meshes may differ.

All views (`view`, `view_summary`, `view_compare`, `view_torque`) are PyVista:

- Without `screenshot="name.png"` they open a window. Turn the model, then press **k** to save the picture
  in double resolution and print its camera.
- `camera=(1, -1, .5)` looks from that side and fits the model in the frame. A printed camera works too, so
  the next model can be shown from exactly the same place.
- With many parts, those that no line runs through are drawn as a thin outline and the picture is framed on the others.
  `show=[1, 4]` draws only these property ids. The lines are always drawn everywhere.
- `color_by="end"` lists the parts where the lines end. `names={1: "Housing", 7: "Pinion"}` replaces the property
  ids in that list. Beyond eight parts, the ones with the fewest lines share grey.

## Shafts, gears and torque

A force line in a twisted shaft runs like a corkscrew. That is correct, because the torsional shear is part
of the same force component, but it says nothing about the way to the bearings. Two options:

```python
view(ff, (1, 0, 0), shafts=[3, 7])                                # property ids of shafts and gears
view_torque(ff, {"input": [3, 7], "vertical": [8], "output": [5]})
print(shaft_torque(ff, [3, 7], "input"))                          # from shafts import shaft_torque
```

- `shafts=` lets force lines take the shortest way through these parts. The force through each
  cross-section and into each bearing stays exact, but the route inside the shaft is simplified.
- `shafts="auto"`, and `view_torque(ff)` without a list, find the shafts and their gears by themselves: round parts that pass
  torque on about their own axis. `print(find_shafts(ff))` shows the result. Check it once per model.
- `view_torque()` follows the torque about the axis of each shaft. The lines run from the tooth to the
  other gear or to the support. The axis is found from the shape, or give `axes={name: (point, direction)}`.
- Each line is the same share of the torque of its own shaft, so in a gear train without losses it is
  also the same share of the power in every shaft. Units N and mm are assumed; change with `unit=`.
- A rotational SPC on an RBE carries no force, only a moment. Give `reactions` as
  `(node, fx, fy, fz, mx, my, mz)` so that it is recognised as a support. The same goes for `applied` torques.

## External and internal loads

```python
from loads import Loads, view_loads, bolt_check, view_bolts
print(Loads(ff, names)); view_loads(ff, names)                             # which loads there are
view_loads({"Gear forces": s2.minus(s1), "Thrust": s3.minus(s2)}, names)   # their paths, step by step
print(bolt_check(s1, [12])); view_bolts(s1, [12])                          # bolts after tightening
```

- **Internal** loads are pairs that cancel in force and moment (within 3 %), such as the tooth forces of a mesh. A good
  path is a short closed loop. Where shafts are held by rotational SPCs, the housing still passes the reaction torque
  (output minus input torque) to its supports. It is printed. The title says how much of the force goes via the supports: the
  part that holds the reaction torque is needed, any more than that is mounts working against each other.
- **External** loads are all others. They end at the supports.
- The kinds can be read from any result, but **the paths need separate steps**, for example preload, then gear forces, then thrust.
  Where loads act together there is only one total force flow, and the lines of one load can end at another just because
  that one is larger. Only the map of the loads is drawn then. With friction the order of the steps can matter a little.
  If the gear forces alone do not converge, put the thrust first: any order works, as long as they are separate.
- Shaft torque needs no separate steps: `view_torque()` is the same with or without thrust, as thrust along a shaft gives no torque.
- `bolt_check()` gives axial force, shear and bending of every bolt from GPFORCE at cuts along the shank. A bolt that is supported
  unevenly bends while it is tightened: a high bending stress with preload alone. One property id may hold many bolts.
- `view_bolts()` draws the closed loops of the bolt force through the clamped parts, coloured by bending.

## Gravity and g-loads

A mass load starts everywhere inside the material, not on a surface. OLOAD does not tell the two
apart, so call `mass_load()` first. It checks that most nodes really carry density x acceleration
and warns if they do not. Lines then start inside the material as well, in proportion to the mass.

## Sheet metal

Where a sheet bends, force runs out along one face and back along the other, so lines turn round inside
the thickness and near bolts and hardly get anywhere. Give the thickness (the largest, if there are several):

```python
view(ff, b.d, branches=b, sheet=4.)                            # 4 mm sheet
```

The model is then divided into patches about four thicknesses wide. The net force from patch to patch and into
every bolt stays exact, only the loops inside a patch are left out. Bending stress itself is not in this picture.
Needs solid elements; one CTETRA10 through the thickness is enough.

## Parts shaken by an engine

The engine gives a bracket a motion, not a force. The force comes from the mass on the bracket, runs from there to
the bolts, and turns round every half period. Use one frequency and one phase angle of a frequency response,
the one where the force on the block peaks, and call `inertia_load()` as for a mode.
`examples/example_pump.py` shows it for a 10 kg pump on an inline six.

## Vibration modes

A mode shape is a static state whose only load is inertia, so one mode of a normal modes run works
like any other result. Pass its GPFORCE, SPC forces, and contact and MPC/RBE forces, then call
`inertia_load()`. It takes what is missing in the balance of each node as inertia, so no mass matrix is needed.

```python
mode = ForceFlow(xyz, elements, gpf, (), reactions, links)     # all from the same mode
R = mode.inertia_load()                                        # resultant, to compare with the reactions
mode = mode.scaled(100 / np.linalg.norm(R))                    # a mode has no real amplitude: use percent
b = branches(mode); print(b)
view(mode, b.d)                                                # or branches=b to colour by branch
```

- Leave nothing out: a missing contact or RBE force would be taken for inertia, and `check()` cannot see it.
- Shares can exceed 100 % or be negative. A mass above or beside the joint also gives a moment, which one side pulls and the other pushes.
- Some lines run from mass to mass, where parts move in opposite directions. Free-free modes have only such lines and no branches.
- Use one mode, or one phase angle of a frequency response, at a time. SRSS or CQC results do not balance.
- For newtons under a base shake, scale the resultant to effective mass x acceleration x amplification.
- To raise a frequency, look at element strain energy (ESE) as well. A region with 20 % of the energy that gets 10 % stiffer raises it by about 1 %, before added mass. The lines show why the region matters.
- A normal modes run is linear, so contact is frozen in one state, for example after bolt preload.

## Large models

Pass numpy arrays instead of dicts and lists (`ForceFlow` docstring). They are used without copying
and the large tables are read in blocks, so `np.load(..., mmap_mode="r")` works too. Read one load
step from the OP2, plus the preload step if there is one, not the whole file: for 10 million CTETRA10,
GPFORCE is about 100 million rows per step.

Measured with 2 cores and 8 GB of memory, on a synthetic model (base plate, seven struts, top plate):

| CTETRA10 elements | Branches | Flow field, per direction | 130 lines | Everything, incl. checks | Peak memory |
|---|---|---|---|---|---|
| 162,000 | 0.4 s | 0.8 s | 0.3 s | 2 s | 0.5 GB |
| 1.29 million | 2 s | 11 s | 1 s | 16 s | 1.3 GB |
| 10.4 million | 15 s | 103 s | 4 s | 2.5 min | 6.3 GB |

Reading the OP2 and the mesh comes on top of this.

Supported solids: CTETRA (4, 10), CPENTA (6, 15), CHEXA (8, 20). Shells, beams,
springs and RBEs are not traced inside: lines jump through them to the next solid, for example through a
bearing made of RBE - CBUSH - RBE. Include these elements in `elements` and their rows in `gpf`.

## Examples

Run from `examples/`:

- `example_indeterminate.py`: beam on three supports, one with a gap that closes under load
- `example_3d.py`, `casting_tools.py`: casting with uneven supports, and all the design tools
- `example_bracket.py`, `bracket_study.py`: 10 kg on a ribbed bracket with five preloaded bolts
- `example_gearbox.py`: two bevel gear pairs and three shafts, force and torque
- `example_drive.py`: small marine drive with thrust, side force and tooth forces
- `example_house.py`: two-storey timber-frame house under snow, floor load, weight and wind
- `example_manifold.py`, `manifold_lines.py`: exhaust manifold heated and cooled on a cylinder head, with slip

`web/` holds the interactive pages. Serve a folder with `python -m http.server` to open one. `web/drive/index.html`, the marine gearbox, has its data inside and opens with a double-click; `examples/drive_export.py` renews that data. So has `web/pump/index.html`, a pump bracket shaken by an engine, from `examples/pump_export.py`.

## Thermal loads and preload

These balance themselves, so there may be no applied load. Lines then run from support to
support, or in closed loops inside the part if the supports carry nothing. For loops the lines
show the route, not the amount. Thermal forces must be inside the element forces, not listed as
applied loads: heat a one-material part that can expand freely, and every element force should
be close to zero. `ustar()` and `stiffening_value()` do not apply to thermal loads.

## Known limits

- Forces acting inside the mesh, such as a bolt preload plane, are left out of the lines (a warning is given). Mass loads are included after `mass_load()`.
- Two branches closer together than one element, or touching through the mesh, count as one. A thick section without gaps is one branch.
- A boss or lug with more than 0.5 % of a mass load counts as a branch, since its own weight passes its root (`min_share`).
- Across contact, a line jumps to the closest matching face, so detail right at the interface is approximate.
- Tangent U* needs a symmetric stiffness matrix. Check it against a real nonlinear step first.
- The large models above are synthetic (one linear body, no contact). `flow()`, `paths()`, `write_vtk()` and `loadpath_tools.py` still use Python dicts and suit small models only.
- There is no reader for .nas or .op2 files here: the arrays must come from your own parser.
- `minus()` and `moved()` need the same mesh numbering in both models, apart from added or removed elements. `view_compare()` does not.
