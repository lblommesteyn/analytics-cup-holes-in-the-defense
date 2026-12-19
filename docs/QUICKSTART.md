# Quickstart

```python
from spaceholes import frame_field
from spaceholes.field import to_grid

f = frame_field(188630, 24760)          # game id, tracking frameIdx (downloads the game on first use)
print(f["A"], f["A_holes"])             # exploitable space, and the part in empty holes
H = to_grid(f["H"])                      # (x, y) grid over the offensive half court, 1 ft cells

from spaceholes.viz import plot_field, plot_players
import matplotlib.pyplot as plt
ax = plt.gca(); plot_field(ax, f["H"], vmax=1.2)
p = f["positions"]; plot_players(ax, p["off_xy"][0], p["def_xy"][0], p["ball"][0])
plt.show()
```

* `C`: P(the offense reaches each cell first), from kinematic arrival times with SkillCorner's per-position error.
* `V`: open-shot value of each cell, fitted on the other nine games.
* `H = C × V`, and `A = Σ max(0, H − 0.5)`.

Lower-level pieces are in `spaceholes.motion` (arrival times), `spaceholes.control` (Voronoi, kinematic, probabilistic
control), `spaceholes.value` and `spaceholes.events` (aligning any series to SkillCorner's dynamic events).
Run the tests with `python -m pytest tests`.
