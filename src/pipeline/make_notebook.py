"""Build submission.ipynb: the full-evidence companion to the README. Run, then execute the notebook."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md(r"""
# Holes in the Defense
### Help defense leaves the biggest holes in basketball. Here is how to measure them from broadcast tracking.

*SkillCorner × PySport Analytics Cup 2.0 · Basketball · Liga ACB 2025-26 open data.* This notebook is the full evidence behind the
[README](README.md). Every number is computed from `results/`, which `src/pipeline/` builds from SkillCorner's public release.
""")
code(r"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "src"))
warnings.filterwarnings("ignore")
import pandas as pd
from IPython.display import Image, display
from spaceholes import figures as F, report
from spaceholes.config import FIG_DIR

# Set True to rebuild every result from SkillCorner's GitHub release (~10 min per game per core).
RUN_PIPELINE = False
if RUN_PIPELINE:
    import subprocess
    for s in ["01_compute_fields", "01b_value_maps", "02_event_analysis", "03_validation", "04_robustness", "07_action_values",
              "08_hole_lifetimes", "12_deeper_questions", "05_case_studies", "13_slim_results", "14_hero", "15_figures"]:
        subprocess.run([sys.executable, f"src/pipeline/{s}.py"], check=True)

display(Image(str(FIG_DIR / "hero_drive_still.png"), width=560))   # animated: figures/hero_drive.gif
""")
md(r"""
*[▶ Watch it animated](figures/hero_drive.gif).* *A drive from the top pulls three defenders into the lane. The bright, hatched space that opens on the weak side is a **hole**:
valuable court the offense would reach before any defender, with nobody standing in it yet. The purple trace is the
offense's **exploitable space** $A$, which more than doubles in a second and a half.*

**At a glance**

| | |
|---|---|
| **The measure** | $A$: court the offense reaches first × what a shot there is worth, five times a second, with SkillCorner's own tracking error built in |
| **It's right where baselines are wrong** | picks +50, drives +44, closeouts −16 vs. no action; Voronoi calls the closeout an offensive gain |
| **It predicts** | +0.04 AUC for a shot in the next 3 s over 16 spacing features, held out by game |
| **Help leaves the holes** | 52% of all hole space opens when a defender helps toward the ball, six times what beaten on-ball defenders leave |
| **The skip pass** | spends team space (−18) to deliver the most open receiver of any pass |
""")
md(r"""
## 1. The model

Four steps, shown below on the frame from the animation (computed live from the raw tracking):

1. **Who gets there first.** Each player keeps his velocity through a 0.2 s reaction time, then accelerates toward the spot
   (20 ft/s², 20 ft/s, the 99th and 99.9th percentiles of the tracking). Arrival time $T_i$ is Gaussian with
   $\sigma_i^2 = 0.15^2 + (\kappa_i\,\mathrm{predError}_i/10)^2 + (0.1\,\mu_i)^2$, so SkillCorner's stated position error
   (×1.5 for extrapolated players) widens it. $C_O(q)=P(\min_{O}T < \min_{D}T)$ has a closed form via Clark's recursion
   (within 0.016 of Monte Carlo, 14× faster than integrating).
2. **What it's worth.** $V(q)$ = expected points of an open or lightly contested shot from $q$, kernel-smoothed on the **other nine**
   games and shrunk to a parametric shape where shots are thin.
3. **Exploitable space.** $H = C_O V$ and $A=\int \max(0, H-0.5)\,dq$.
4. **Holes.** Space with $H>0.5$ more than 5 ft from every attacker. Nobody is standing there, but a cutter would win the race to it.
""")
code(r"""
F.fig_model(188630, 24725 + 35);
""")
md(r"""
## 2. Does $A$ measure advantage?

For every marked action I compare $A$ over the 1.5 s after it with the second before, and subtract the same change at 1,350 random
moments with no action nearby (where $A$ drifts up by about 11 as the shot clock runs).
""")
code(r"""
d = report.load_deltas()
F.headline_table(d)
""")
md(r"""
The ordering is the one a coach would give, and nothing was tuned to produce it. Almost everything a pick or drive creates is
**empty holes** rather than open players: the measure is seeing the defense pulled out of shape. Now the same alignment on two
simpler descriptions of the floor:
""")
code(r"""
F.fig_actions_vs_baselines(d);
""")
md(r"""
Voronoi (nearest body wins) scores a closeout as **+23 for the offense**: a defender sprinting at the ball gives up the cells behind
him. It also scores handoffs negative. Knowing how players move fixes the signs, and adding uncertainty is what makes the measure
*predictive*:
""")
code(r"""
F.fig_prediction();
""")
md(r"""
Each frame predicts the next three seconds, training on nine games and testing on the tenth (neighbouring frames are never split).
Gradient boosting narrows the gaps but the field still helps on blow-bys and on SkillCorner's grade of the next shot
($R^2$ 0.16 → 0.20). Nothing predicts the *points* a chance ends with ($R^2 \le 0.002$): the field describes the next three seconds,
not the whole possession.
""")
md(r"""
## 3. Who leaves the holes?

I tracked 15,795 holes frame to frame. Each one is attributed to the defender who stood nearest its birthplace one second earlier,
and that second is classified with SkillCorner's matchups and the ball:

* **on-ball defender beaten** — he was assigned to the handler;
* **switch** — his assignment changed;
* **helped toward the ball** — he closed at least 3 ft on the ball;
* **outpaced** — he didn't move away; the offense's movement took the space;
* **drifted away** — none of the above.
""")
code(r"""
F.fig_who_leaves();
""")
md(r"""
**Help is where holes come from.** Help rotations leave 43% of holes and 52% of hole space. Those holes are twice the size of a
beaten on-ball defender's and draw the ball almost twice as often. Drifting away is rare (10%) but leaves the most-used holes of all.
A third open with the defender not moving at all: the offense simply outran him.

**But this isn't a player rating yet.** A defender's first-half rate predicts his second-half rate at a rank correlation of only
**0.06** (113 defenders). Ten games can't tell a bad defender from a busy one, so I report causes and leave out a leaderboard.
""")
md(r"""
## 4. Does the offense find them? The skip pass

$A$ scores a pass by what the defense does while the ball is in the air, so long passes look bad. To read a pass the way a coach
does, I give each player an **openness** $O$: the best $H$ within 4 ft of him, in points, measured at release.
""")
code(r"""
F.fig_passes();
""")
md(r"""
The skip spends team space, yet it delivers the most open receiver of any pass and the highest assist-opportunity rate. Two cautions:

* Passers find the most open teammate 24% of the time, the same as a random choice among four. Openness away from the ball isn't
  *reachable* openness, so a passing model has to price the lane and the flight.
* The receiver's nearest-defender distance predicts an assist opportunity better than $O$ does (AUC 0.62 vs 0.54).
""")
md(r"""
## 5. One currency for coverage calls
""")
code(r"""
F.fig_coverages(d);
""")
md(r"""
Fighting over a screen concedes about 25 more than switching or going under. A show concedes more than a drop. A step-up screen
concedes more than twice what a wing screen does. A whipped off-ball screen concedes nothing.

## 6. Does openness convert?
""")
code(r"""
report.q3_table()
""")
md(r"""
Field goal percentage rises from 36% to 51% across shooter-openness terciles. But openness adds nothing to SkillCorner's
`shotQuality` as a predictor of the make (AUC 0.711 vs 0.709): their grade already contains the space, plus shot type and distance.
For threes, nothing predicts the make in ten games. This is the honest scope of the field: it measures **how advantage is created
and repaired**, not who converts it.

## 7. Ablations
""")
code(r"""
F.ablation_table()
""")
md(r"""
I recomputed 1,010 event windows under each change. Nothing the tracking or the movement constants could plausibly get wrong moves the
results. The two choices that should matter do: the value map, and above all the control model.

## 8. Using it, and its limits

* **Scouting:** which coverage concedes least against a given action.
* **Defensive review:** was a hole the price of stopping the ball, or one nobody had to leave?
* **Film tagging:** big holes the ball never reached are advantages left on the floor.

**Limits.** The data are ten games. The model can't see defensive intent: a defender sagging off a poor shooter on purpose registers
as a hole. Every player shares one movement model. **Next:** a passing model that prices reachable openness, and per-player movement
limits, on full-season tracking. The library (`src/spaceholes`) runs unchanged on any SkillCorner basketball game.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, ROOT / "submission.ipynb")
words = sum(len(c.source.split()) for c in cells if c.cell_type == "markdown")
print(f"submission.ipynb written; markdown words: {words}")
