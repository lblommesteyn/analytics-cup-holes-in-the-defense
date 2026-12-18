# Video script: "Holes in the Defense" (≤ 3 minutes, ~420 spoken words)

The rules require the video to be presented and voiced by you, and the README to be in your own words. Treat this as a draft:
rewrite the lines the way you'd say them. Screen cues are in *[brackets]*; every visual is already in `figures/`.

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

**1:30–2:15 · The finding** *[figures/fig4_who_leaves_holes.png]*
Then I tracked about sixteen thousand holes and asked who left them. The answer isn't the beaten on-ball defender. Over half of
all hole space opens when a defender **helps** toward the ball, and those holes are twice the size and get used twice as often.
Help is the price of stopping the ball, and now it has a number. I'm careful here: in ten games this isn't stable enough to rate
individual defenders, so I report causes, not names.

**2:15–2:40 · Coaching uses** *[figures/fig6_coverages.png, then fig5_skip_pass.png]*
Because everything is on one scale, coverage calls compare directly: going under or switching concedes less than fighting over,
and a show concedes more than a drop. And the skip pass, which looks bad for team space, delivers the most open shooter of any pass.

**2:40–3:00 · Open source and next steps** *[GitHub repo page]*
It's all open source: a pip-installable library and a pipeline that rebuilds every number from SkillCorner's public data.
Next: a passing model that prices which holes are actually reachable, on full-season tracking. Thanks for watching.
