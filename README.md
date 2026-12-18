# Holes in the Defense

**Help defense leaves the biggest holes in basketball. Here is how to measure them from broadcast tracking.**

SkillCorner × PySport Analytics Cup 2.0 · Basketball · Liga ACB 2025-26 open data · 🎬 [3-minute video](VIDEO_URL) · ▶️ [animated example](figures/hero_drive.gif) · 📓 [full analysis notebook](submission.ipynb)

### At a glance

* **One number for advantage.** *Exploitable space* $A$: court the offense would reach first, weighted by its shot value, five times a second.
* **It moves the way coaches say it should.** Picks +50, drives +44, closeouts −16 against random moments with no action. Voronoi gets two of these signs wrong.
* **Help leaves the holes.** 43% of empty holes, and 52% of all hole space, open when a defender helps toward the ball: six times the hole space left by beaten on-ball defenders.
* **The skip pass spends space to buy a shooter.** Team space falls during a skip (−18), but the skip delivers the most open receiver of any pass and the highest assist-opportunity rate (38%).

## 1. The question

Coaches talk about *advantage*: a screen puts a defender a step behind, help leaves a shooter, a rotation repairs it. The play-by-play records only how the possession ended. I wanted to measure the advantage itself, then ask where holes in a defense come from and whether the offense finds them.

## 2. The model

![Figure 1](figures/fig1_model.png)

**Figure 1.** One frame, 1.4 s into a drive. ② × ③ = ④. Hatched areas are **empty holes**: valuable space more than 5 ft from every attacker.

* **Who gets there first.** Each player keeps his velocity through a 0.2 s reaction time, then accelerates toward the spot (limits of 20 ft/s and 20 ft/s², fitted from the tracking). Arrival times are Gaussian, with spread from SkillCorner's own per-position error. The probability that the offense arrives first has a closed form (Clark's minimum of Gaussians).
* **What it's worth.** Expected points of an open or lightly contested shot, fitted on the *other nine* games.
* **Exploitable space.** $A=\int\max(0,H-0.5)\,dq$: space that is likely the offense's *and* worth at least half a point.

## 3. Does it measure advantage?

I aligned $A$ to every marked action and to random moments with no action. Nothing was tuned.

* **Direction and size.** Screens and drives create space; the closeout, the one defensive action, is the only one that destroys it (Figure 2, top). Nearly all of what a pick or drive creates is *empty* space: the defense pulled out of shape.
* **Baselines fail.** Voronoi scores the closeout **+23**, because a defender sprinting at the ball gives up the cells behind him. Nearest-defender distance barely moves for any action.
* **Prediction.** Training on nine games and testing on the tenth, the field adds 0.04 AUC to 16 spacing and defender features for "a shot in the next 3 s" (0.72 → 0.77). It also improves prediction of SkillCorner's *shot quality* for the next shot ($R^2$ 0.16 → 0.20). Voronoi adds about a third as much.
* **Robustness.** Resampling positions from their stated error, or varying any movement constant, keeps per-action changes correlated above 0.96. Only the control model matters (Voronoi: 0.39).

![Figure 2](figures/readme_results.png)

**Figure 2.** *Top:* change in exploitable space after each action under three models of court control; red marks a sign a coach would call wrong. *Bottom:* 14,271 holes, each attributed to the defender who stood nearest its birthplace a second earlier, by what that defender did.

## 4. What it finds

**Help leaves the holes (Figure 2, bottom).** Using SkillCorner's matchups, I classified what the responsible defender did in the second before each hole opened. When he moved at least 3 ft toward the ball, his hole is twice the size of a beaten on-ball defender's (65 vs 36) and draws the ball almost twice as often (9.5% vs 5.3%). A third of holes open with the defender not moving at all: the offense outran him.

**But not yet a player rating.** A defender's first-half rate barely predicts his second-half rate (rank correlation 0.06). Ten games can't separate a bad defender from a busy one, so I report causes, not names.

**Coverages, in one currency.** Fighting over a screen concedes +59, switching +36, going under +29. A show concedes more than a drop (+58 vs +47). A step-up screen concedes more than twice what a wing screen does (+65 vs +27). A *whipped* off-ball screen concedes nothing.

**What it doesn't do.** Shooter openness lifts FG% from 36% to 51% across terciles but adds nothing to SkillCorner's `shotQuality`, and nothing predicts a chance's points. The field measures how advantage is created and repaired, not who converts it.

## 5. How a team would use it

* **Scouting:** which coverage concedes least against a given action.
* **Defensive review:** was a hole the price of stopping the ball, or one nobody had to leave?
* **Film tagging:** big holes the ball never reached are advantages left on the floor.

## 6. Limits

Ten games. No defensive intent: sagging off a poor shooter registers as a hole. One movement model for everyone. Next: a passing model that prices *reachable* openness, on full-season tracking.

## Reproduce

Python 3.12. From a clean environment:

```bash
git clone https://github.com/lblommesteyn/analytics-cup-holes-in-the-defense && cd analytics-cup-holes-in-the-defense
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .                                          # installs the spaceholes package + pinned deps
jupyter nbconvert --to notebook --execute submission.ipynb   # ~2 min, reads results/, downloads one game
```

Games download on first use from [SkillCorner/opendata-basketball](https://github.com/SkillCorner/opendata-basketball); no data is stored here. To rebuild every result, run `src/pipeline/01…15` in order (about 10 minutes per game per core).

`src/spaceholes/` is the reusable library; `src/pipeline/` holds the stages; `results/` holds the tables behind every number.

*An early version of the field (without the hole attribution, pass and conversion analyses) was posted on my site in September 2026. Data © SkillCorner. Code: MIT ([LICENSE.md](LICENSE.md)).*
