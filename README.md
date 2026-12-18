# Holes in the Defense: who opens them, who leaves them, and who finds them

**SkillCorner × PySport Analytics Cup, Research Track (basketball).** Submission: [`submission.ipynb`](submission.ipynb).

## Abstract

#### Introduction
Coaches describe possessions as *advantage*, but the play-by-play records only how the possession ended. I measure the advantage itself, every 0.2 s, from SkillCorner's broadcast tracking of ten Liga ACB games, and ask where holes in the defense come from and whether the offense finds them.

#### Methods
For every square foot of the half court, kinematic arrival times with Gaussian uncertainty driven by SkillCorner's per-position error give, in closed form, the probability $C_O$ that the offense arrives first. Multiplying by the open-shot value of the spot (fitted on the other nine games) gives a field $H$. The exploitable space $A$ integrates $H$ above half a point. Space more than 5 ft from every attacker is an **empty hole**. I align $A$ to 10,000 marked actions against a random no-action null, compare it with Voronoi and distance baselines, and predict the next 3 s leave-one-game-out. I then track 15,795 holes, attribute each to the defender nearest its birthplace a second earlier, and classify that second with SkillCorner's matchups.

#### Results
Relative to the null, picks create +50, drives +44, off-ball screens +12; the closeout, the one defensive action, is the only one that destroys space (−16). Nearly all of a pick's or drive's gain is empty holes. Euclidean Voronoi scores the closeout **positive** (+23). The field adds 0.04 AUC to 16 spacing features for a shot in the next 3 s (0.72 → 0.77) and separates coverages the coaching way: fighting over a screen concedes +59, going under +29; a whipped off-ball screen concedes nothing. Results survive resampling positions from their stated error (ΔA correlation 0.995).

| ΔA over null | Pick | Drive | Handoff | Closeout | Pass |
|---|---|---|---|---|---|
| Probabilistic field | **+49.8** | **+44.2** | +7.9 | **−15.6** | −8.2 |
| Voronoi | +26.9 | +24.8 | −20.1 | **+23.2** | +1.4 |
| Handler nearest-defender dist (ft) | +0.3 | −1.0 | +0.7 | +4.0 | +1.9 |

*Q1, passes:* team space falls during a skip pass (−18), yet the skip moves the ball to the most open spot of any pass and has the highest assist-opportunity rate (0.38). *Q2, who leaves holes:* help rotations leave 43% of holes and **52% of hole mass**, are twice the size of holes left by a beaten on-ball defender, and are used by the ball twice as often (figure). A defender's rate is not yet a stable trait (first-half vs second-half rank correlation 0.06). *Q3, conversion:* FG% rises from 36% to 51% across shooter-openness terciles, but adds nothing to SkillCorner's `shotQuality`, and nothing predicts chance points.

![Where holes come from](figures/fig_q2_causes.png)

#### Conclusion
An interpretable, uncertainty-aware field turns tracking into a single currency of advantage that ranks actions, coverages and repairs the way coaches do, where area and distance baselines fail. Most holes are the price of help, not of a beaten defender. The next step is a passing model that prices reachable openness, on full-season tracking.

---

## Repository

| Path | What it is |
| --- | --- |
| `submission.ipynb` | The submission notebook (under 2,000 words). Reads the result tables in `results/` and rebuilds one field live from raw tracking. |
| `src/spaceholes/` | Library: data download and orientation, time-to-arrival, Clark closed-form control, value maps, field summaries, event alignment, the Q1-Q3 analyses, plotting. |
| `scripts/` | Pipeline stages `01`-`12` (fields → events → validation → robustness → case studies → figures → action values → hole tracking → deeper questions). |
| `results/` | Summary tables written by the stages (small; frame-level caches are git-ignored). |
| `figures/` | Figures written by the stages. |
| `replay/` | Interactive replay of eight possessions (open `replay/index.html`). |

**Data.** Nothing large is stored here. On first use `src/spaceholes/io.py` downloads each game's files from [SkillCorner/opendata-basketball](https://github.com/SkillCorner/opendata-basketball) into `data/` (git-ignored).

**Run.**

```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute submission.ipynb      # ~2 min: reads results/, downloads one game
# full rebuild (~10 min per game per core): set RUN_PIPELINE = True in the first code cell, or run scripts/01..12 in order
```

Data © SkillCorner (see their release for terms). Analysis code MIT.
