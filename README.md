# Holes in the Defense

**A measure of offensive advantage from broadcast tracking that reads screens, drives, coverages and passes the way coaches do, where simpler models of space get the sign wrong.**

SkillCorner × PySport Analytics Cup 2.0 · Basketball · Liga ACB 2025-26 open data · 🎬 [3-minute video](VIDEO_URL) · ▶️ [animated example](figures/hero_drive.gif) · 📓 [full analysis notebook](submission.ipynb)

### At a glance

* **One number for advantage.** *Exploitable space* $A$: court the offense would reach first, weighted by its shot value, five times a second.
* **Right where baselines are wrong.** Picks +50, drives +44, closeouts −16 against random moments with no action. Voronoi scores the closeout as an offensive *gain*.
* **One currency for coverage calls.** A handler fighting over a screen goes with +59, switching +36, going under +29. A whipped off-ball screen goes with nothing.
* **The skip pass.** Team space falls while the ball is in the air (−18), yet 38% of skips become assist opportunities, against at most 24% for any other pass length.
* **What it can't do yet.** Say *which defender* left a hole. Hole births track what defenders were doing anyway (§4).

## 1. The question

Coaches talk about *advantage*: a screen puts a defender a step behind, a rotation repairs it. The play-by-play records only how the possession ended. I wanted one continuous measure of advantage, from broadcast tracking, that behaves the way basketball says it should.

## 2. The model

![Figure 1](figures/fig1_model.png)

**Figure 1.** One frame, 1.4 s into a drive. ② × ③ = ④. Hatched areas are **empty holes**: valuable space more than 5 ft from every attacker.

* **Who gets there first.** Each player keeps his velocity through a 0.2 s reaction time, then accelerates toward the spot (limits of 20 ft/s and 20 ft/s², fitted from the tracking). Arrival times are Gaussian, with spread from SkillCorner's own per-position error. The probability that the offense arrives first has a closed form (Clark's minimum of Gaussians).
* **What it's worth.** Expected points of an open or lightly contested shot, fitted on the *other nine* games.
* **Exploitable space.** $A=\int\max(0,H-0.5)\,dq$: space that is likely the offense's *and* worth at least half a point.

## 3. Does it measure advantage?

![Figure 2](figures/readme_results.png)

**Figure 2.** *Top:* change in $A$ after each action under three models of court control. Red marks a sign a coach would call wrong. *Bottom:* the same measure split by SkillCorner's coverage labels.

* **Direction and size.** Screens and drives create space, and the closeout is the only action that destroys it. Nearly all of it is *empty* space: the defense pulled out of shape. Nothing was tuned; results hold against a shot-clock-matched null.
* **Baselines fail.** Voronoi scores the closeout **+23**, because a defender sprinting at the ball gives up the cells behind him.
* **Prediction.** Held out by game, the field adds 0.04 AUC to 16 spacing and defender features for "a shot in the next 3 s" (logistic, 0.72 → 0.77); gradient boosting narrows that below 0.01 but still improves prediction of SkillCorner's next-shot *quality* ($R^2$ 0.16 → 0.20).
* **Robustness.** Resampling positions from their stated error, or varying any movement constant, keeps per-action changes correlated above 0.96. Only the control model matters (Voronoi: 0.39).
* **Coverages (bottom).** These are associations, not effects: defenses choose coverages by personnel. Still, the ordering matches coaching vocabulary: over > switch > under, and show > drop. A step-up screen goes with more than twice the space of a wing screen.

## 4. What it finds, and what it doesn't

**The skip pass spends space to buy a shot.** Team space falls most during a skip (−18; 95% CI with games resampled −33 to −2). Yet the receiver is more open than the passer, by +0.08 points [0.04, 0.12], and 38% [31–45%] of skips become assist opportunities.

**Who leaves a hole? Not answerable yet, and that is a result.** I tracked 15,533 holes (trusted frames only), attributed each to the defender nearest its birthplace a second earlier, and classified his second (guarding the ball, switching, helping, standing still, moving elsewhere) alongside 13,576 random defender-seconds. Every behaviour precedes holes at almost exactly its base rate (ratios 0.85–1.04). An earlier version suggested "help leaves the holes"; that was the ball moving toward defenders, with no base rate. Per-defender rates are also unstable (first-half vs second-half rank correlation 0.16). The one difference: holes near the on-ball defender are bigger (1.44× the space).

**Conversion.** Shooter openness lifts FG% from 36% to 51% across terciles but adds nothing to SkillCorner's `shotQuality`. The field measures how advantage is created, not who converts it.

## 5. How a team would use it

* **Scouting:** compare coverages against an opponent's actions in one currency.
* **Film tagging:** big holes the ball never reached are advantages left on the floor.
* **Research:** a reusable, uncertainty-aware control model for any SkillCorner game.

## 6. Limits

Ten games. No defensive intent: sagging off a poor shooter registers as a hole, and the 0.5-point threshold counts much of the perimeter. One movement model for everyone. Next: counterfactual attribution and a passing model that prices *reachable* openness, on full-season tracking.

## Reproduce

Python 3.11+. From a clean environment:

```bash
git clone https://github.com/lblommesteyn/analytics-cup-holes-in-the-defense && cd analytics-cup-holes-in-the-defense
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .                                          # installs the spaceholes package + pinned deps
jupyter nbconvert --to notebook --execute submission.ipynb   # ~2 min, reads results/, downloads one game
```

Games download on first use from [SkillCorner/opendata-basketball](https://github.com/SkillCorner/opendata-basketball); no data is stored here. To rebuild every result, run `src/pipeline/01…15` in order (about 10 minutes per game per core). `src/spaceholes/` is the reusable library, `src/pipeline/` the stages, and `results/` the tables behind every number.

*An early version of the field (without the hole tracking, attribution, pass and conversion analyses) was posted on my site in September 2026. Data © SkillCorner. Code: MIT ([LICENSE.md](LICENSE.md)).*
