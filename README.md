# Load path

Load paths in nonlinear finite element models with contact, friction, plasticity and
bolt preload. Written with Nastran SOL 601 output in mind (GPFORCE and contact forces).

**Status:** early. Checked on small elastic models with its own test solvers. Not yet run on
real SOL 601 results, and there is no OP2/NAS adapter yet.

## Idea

In a converged static state the forces at every node and element balance, whatever the
material or contact does. For one force component, that makes force a flow that can be
followed from load to support. Averaged stresses do not conserve this flow, so
`flowlines.py` corrects them as little as possible until every element balances and nothing
crosses a free surface. Each line then carries a fixed force and ends at a support.

| File | What it does |
|---|---|
| `forceflow.py` | Nodal forces, balance check, section forces, load-step difference |
| `flowlines.py` | Balanced flow field and line tracing |
| `forceflow_view.py` | 3D views in PyVista |
| `loadpath_tools.py` | Force through a part, what moved between two states, split between branches, load balance, tangent U*, stiffening value |

A *branch* is any piece of material that carries part of the load next to others: a rib,
wall, boss, bolt, or a strip of a thick section.

## Install

    pip install -e ".[examples,test]"
    pytest

## Use

```python
from forceflow import ForceFlow
from forceflow_view import view

ff = ForceFlow(xyz, elements, gpf, applied, reactions, links)
print(ff.check())                          # do this first: must be close to zero
view(ff, direction=(0, 0, -1), color_by="end")

change = loaded.minus(preloaded)           # effect of the service load on a bolted joint
```

What each input must hold (see the `ForceFlow` docstring for the layout):

- forces acting **on** the node, in the basic coordinate system, all from the same load step
- `gpf`: only the element rows of GPFORCE, including midside nodes
- `links`: contact and MPC/RBE forces, with **both** sides of each pair
- deformed coordinates if displacements are large

Supported solids: CTETRA (4, 10), CPENTA (6, 15), CHEXA (8, 20). Shells and beams are not traced.

## Examples

Run from `examples/`:

- `example_indeterminate.py`: beam on three supports, one with a gap that closes under load
- `example_3d.py`, `casting_tools.py`: casting with uneven supports, and all the design tools
- `example_bracket.py`, `bracket_study.py`: 10 kg on a ribbed bracket with five preloaded bolts

`web/` holds the two interactive pages. Serve a folder with `python -m http.server` to open one.

## Known limits

- Forces acting inside the mesh, such as a bolt preload plane, are left out of the lines (a warning is given).
- Across contact, a line jumps to the closest matching face, so detail right at the interface is approximate.
- Tangent U* needs a symmetric stiffness matrix. Check it against a real nonlinear step first.
- Largest model tried: about 15,000 elements. Memory and speed on large models are untested.
- Comparing two designs needs the same mesh numbering, apart from added or removed elements.
