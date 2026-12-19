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
### A measure of offensive advantage from broadcast tracking that reads screens, drives, coverages and passes the way coaches do.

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
from spaceholes.config import FIG_DIR, OUT_DIR

# Set True to rebuild every result from SkillCorner's GitHub release (~10 min per game per core).
RUN_PIPELINE = False
if RUN_PIPELINE:
    import subprocess
    for s in ["01_compute_fields", "01b_value_maps", "02_event_analysis", "03_validation", "04_robustness", "07_action_values",
              "08_hole_lifetimes", "12_deeper_questions", "05_case_studies", "13_slim_results", "14_hero", "15_figures",
              "16_shot_quality", "17_coverage_controls"]:
        subprocess.run([sys.executable, f"src/pipeline/{s}.py"], check=True)

display(Image(str(FIG_DIR / "hero_drive_still.png"), width=560))   # animated: figures/hero_drive.gif
""")
md(r"""
*[▶ Watch it animated](figures/hero_drive.gif).* *A drive from the top pulls three defenders into the lane. The bright, hatched space that opens on the weak side is a **hole**:
valuable court the offense would reach before any defender, with nobody standing in it yet. The purple trace is the
offense's **exploitable space** $A$, which more than doubles in a second and a half. (Chosen by rule: an 85th-97th
percentile drive with clean tracking.)*

**At a glance**

| | |
|---|---|
| **The measure** | $A$: court the offense reaches first × what a shot there is worth, five times a second, with SkillCorner's own tracking error built in |
| **It's right where baselines are wrong** | picks +50, drives +44, closeouts −16 vs. no action; Voronoi calls the closeout an offensive gain |
| **It predicts** | +0.04 AUC for a shot in the next 3 s over 16 spacing features, held out by game |
| **One currency for coverages** | switching or going under goes with ~23 less space than fighting over, after game and ball-handler fixed effects |
| **The skip pass** | spends team space (−18), yet 38% of skips become assist opportunities (≤24% for other passes) |
| **Not yet** | which defender left a hole: hole births follow what defenders were doing anyway |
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
## 3. Who leaves the holes? A negative result

I tracked 15,533 holes frame to frame on trusted samples only: no blind frames, at most two extrapolated players, and no
linking across camera cuts. Each hole is attributed to the defender who stood nearest its birthplace one second earlier, and his
second is classified **from his own movement only**:

* **guarding the ball**: assigned (SkillCorner matchups) to the handler;
* **switching**: his assignment changed;
* **helped toward the ball**: he himself closed at least 3 ft on where the ball *was*;
* **stood still**: he moved less than 2 ft;
* **moved elsewhere**: anything else.

The key step is the **base rate**: 13,576 random defender-seconds classified the same way. A behaviour that leaves holes
should precede them more often than defenders do it.
""")
code(r"""
F.fig_who_leaves();
""")
md(r"""
**No behaviour stands out.** Every behaviour precedes holes at almost its base rate. Help is, if anything, slightly
*under*-represented (0.85). The one difference is size: holes near the on-ball defender carry 1.44× the space, because the
ball's surroundings are valuable.

An earlier version of this analysis, with "help" defined as *the distance to the ball shrinking* and no base rate, reported that help
leaves most holes. Both choices were wrong. Mostly the ball was moving toward the defender, and defenders spend a third of
their time near the ball anyway. Per-defender rates are also unstable (first-half vs second-half rank correlation 0.16).
Nearest-defender attribution can't assign blame. A counterfactual is needed: where *should* the defender have been?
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
The skip spends team space (−18; 95% CI with games resampled −33 to −2). Yet the receiver gains +0.08 points of openness
[0.04, 0.12], driven by control rather than by standing in a better spot, and 38% [31–45%] of skips become assist opportunities,
against at most 24% (CI up to 28%) for shorter passes. The openness gain over 20–30 ft passes is within noise. Two cautions:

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
These are associations: defenses choose coverages by personnel and situation. To check them, I regressed each pick's change in
$A$ on its coverage labels, controlling for screen location, the pre-pick level of $A$, game, and ball handler (fixed effects),
with games resampled for intervals:

"""
)
code(r"""
print(open(OUT_DIR / "coverage_controls.txt").read().split("+ game + ball-handler fixed effects")[1])
""")
md(r"""
Switching or going under goes with about 23 less space than fighting over the screen, and a wing screen with about 20 less than a
middle one. Both survive every control. **Show vs drop does not** (−4.5 [−15, +5]) once the ball handler is fixed, so I don't claim it.

## 6. What makes a better shot? (the Cup theme)

SkillCorner's `shotQuality` is a proprietary model. Held out by game, how much of it do location, shot type and the closest
defender explain, and does the field add anything?
""")
code(r"""
print(open(OUT_DIR / "shot_quality.txt").read().split("partial Spearman")[0])
report.q3_table()
""")
md(r"""
**No.** Given where and how a shot is taken and the closest defender, the field adds nothing to `shotQuality` ($R^2$ 0.360 →
0.363) and nothing to predicting the make. Field goal percentage does rise from 36% to 51% across shooter-openness terciles, but
`shotQuality` already contains that. Possessions with more advantage shoot about 5 ft closer, with twice the rim share. That link
disappears once you control for where the ball already was 1–3 s before the shot (partial ρ = +0.04, p = 0.16), so I don't claim
it. This is the field's honest scope: it measures **how advantage is created and repaired**, not what makes a shot good.

## 7. Ablations
""")
code(r"""
F.ablation_table()
""")
md(r"""
I recomputed 1,010 event windows under each change. Nothing the tracking or the movement constants could plausibly get wrong moves the
results. The two choices that should matter do: the value map, and above all the control model.

## 8. Using it, and its limits

* **Scouting:** compare coverages against an opponent's actions in one currency.
* **Film tagging:** big holes the ball never reached are advantages left on the floor.

**Limits.** The data are ten games. The model can't see defensive intent: a defender sagging off a poor shooter on purpose registers
as a hole, and the 0.5-point threshold counts much of the perimeter. Every player shares one movement model. **Next:** counterfactual
hole attribution, a passing model that prices reachable openness, and per-player movement limits, on full-season tracking. The library (`src/spaceholes`) runs unchanged on any SkillCorner basketball game.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, ROOT / "submission.ipynb")
words = sum(len(c.source.split()) for c in cells if c.cell_type == "markdown")
print(f"submission.ipynb written; markdown words: {words}")
