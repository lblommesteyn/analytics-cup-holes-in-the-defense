# Video script: "Holes in the Defense" (≤ 3 minutes)

The rules require the video to be presented and voiced by you, and the README to be in your own words. Treat this as a draft:
rewrite the lines the way you'd say them. Screen cues are in *[brackets]*; every visual is already in `figures/`.
The slide deck used for the recording follows the same order, with these lines as speaker notes.

---

**0:00–0:20 · Hook** *[figures/hero_drive.gif, full screen]*
Watch this drive. Three defenders collapse into the lane, and for about a second the whole weak side belongs to the offense.
Coaches call that *advantage*. The box score never sees it. I wanted to measure it, frame by frame, from broadcast tracking.

**0:20–0:55 · Why and what** *[figures/fig1_model.png, panels ① → ④]*
Using SkillCorner's ACB tracking, for every square foot of the half court I ask: who gets there first? Each player has a
reaction time, acceleration and top speed, and SkillCorner's own position error makes each arrival time uncertain, which gives
a closed-form probability that the offense wins the race. Multiply by what an open shot from that spot is worth, and you get
*exploitable space*. Valuable space that nobody is standing in is a **hole**.

**0:55–1:30 · Does it work?** *[figures/fig2_actions_vs_baselines.png, then fig3_prediction.png]*
I lined this up against every action SkillCorner tags. Picks and drives create space, and closeouts, the one defensive action,
destroy it. A standard Voronoi model gets that backwards: it calls a closeout an offensive gain. Held out by game, the field also
predicts what happens in the next three seconds better than spacing and defender-distance features.

**1:30–2:10 · Coaching uses** *[figures/fig6_coverages.png, then fig5_skip_pass.png]*
Because everything is on one scale, coverage calls compare directly. When the handler's defender switches or goes under, the
offense gets about 23 less space than when he fights over, and that holds after controlling for game and ball handler. These are
associations, not effects, but the ordering is the coaching vocabulary. And the skip pass, which looks bad for team space, turns into an assist opportunity more often than any other pass.

**2:10–2:40 · What it can't do yet** *[figures/fig4_who_leaves_holes.png]*
I also asked: who leaves the holes? My first answer was "help defense", and it was wrong. Once I compared against how often
defenders do each thing anyway, every behaviour sits right at its base rate. Pinning a hole on the nearest defender doesn't assign
blame. You need a counterfactual for where he should have been. I'm reporting that, because it's where this work goes next.

**2:40–3:00 · Open source and next steps** *[GitHub repo page]*
It's all open source: a pip-installable library and a pipeline that rebuilds every number from SkillCorner's public data.
Next: counterfactual attribution, and a passing model that prices which holes are actually reachable. Thanks for watching.
