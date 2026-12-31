"""Small marine drive: the gearbox of example_gearbox.py in one common housing on two mounts.

External loads: propeller thrust on the output shaft (at the free node whose rotation is held) and a
side force from the water on the housing. Internal loads: the tooth forces, equal and opposite.

    python example_drive.py          both kinds of load side by side (drive.png)
"""
import itertools
import numpy as np
from example_gearbox import Gearbox, HOUSING, S

THRUST, SIDE = np.array([-3000., 0, 0]), np.array([0, -800., 0]); WALL = 5; NAMES = {1: "input shaft", 2: "vertical shaft", 3: "output shaft", 4: "bearing blocks", WALL: "housing"}


class Drive(Gearbox):
    def __init__(self, external=True, internal=True, **k):
        super().__init__(block=30., **k); self.internal = internal; self.fix = set(); h = 6.; grid = {}; inside = lambda x, z: abs(x) < 36 or (z < 36 and x < 36) or (z > 138 and x > -36)
        def node(i, j, l):
            if (i, j, l) not in grid: grid[i, j, l] = self.key["wall", i, j, l] = len(self.key) + 1; self.xyz[grid[i, j, l]] = np.array([-132 + h * i, 30 + h * j, -36 + h * l])
            return grid[i, j, l]
        for i, j, l in itertools.product(range(44), range(3), range(40)):
            if inside(-129 + h * i, -33 + h * l): self.els[len(self.els) + 1] = ("CHEXA", [node(*((S[a] + 1) / 2 + [i, j, l]).astype(int)) for a in range(8)], WALL)
        blocks = {n for e in self.els.values() if e[2] == HOUSING for n in e[1]}; seat = [(np.mean([self.xyz[p[2]] for p in self.pairs if p[0] == g], 0), g) for g in dict.fromkeys(p[0] for p in self.pairs)]
        for n in sorted(blocks):                                  # every node on the back of a bearing block is bolted to the housing
            x = self.xyz[n]
            if x[1] < 30 - 1e-6: continue
            a, b = (x[0] + 132) / h, (x[2] + 36) / h; i, l = min(int(a), 43), min(int(b), 39); a, b = a - i, b - l
            self.ties.append((min(seat, key=lambda s: np.linalg.norm(s[0] - x))[1] + " to housing", n, [grid[i, 0, l], grid[i + 1, 0, l], grid[i, 0, l + 1], grid[i + 1, 0, l + 1]], np.array([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b])))
        for (i, j, l), n in grid.items():
            if l == 0 and (i <= 5 or i >= 23): self.fix.add(n)
        end = [n for (i, j, l), n in grid.items() if l == 40]
        if external: self.extra = {self.rbe[3][0]: THRUST, **{n: SIDE / len(end) for n in end}}

    def forces(self):
        return super().forces() if self.internal else {n: np.array(f, float) for n, f in self.extra.items()}


if __name__ == "__main__":
    from loads import view_loads
    k = dict(m=3, rings=2, step=4.); step1 = Drive(external=False, **k).solve(); step2 = Drive(**k).solve(); print(len(step2.elements), "elements", step2.check()); cam = (.35, -1, .35)
    view_loads(step2, NAMES, camera=cam, screenshot="drive_loads.png")                         # which loads there are
    view_loads({"Tooth forces": step1, "Thrust and water": step2.minus(step1)}, NAMES, camera=cam, screenshot="drive.png")      # and their paths
