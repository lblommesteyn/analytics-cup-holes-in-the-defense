# Video script: "Holes in the Defense" (at most 3 minutes; aim for about 2:40)

The rules require the video to be presented and voiced by you, and the README to be in your own words: treat these lines as a draft
and say them your way. They are the speaker notes of the slide deck used for the recording, one block per slide. Visuals: the
possession animations are rendered by `src/pipeline/18_deck_assets.py`; the rest of the numbers are in `results/`.

**1. Cold open: the drive**
Watch this drive. Three defenders collapse into the lane, and for about a second the whole weak side belongs to the offense.

**2. The question**
Coaches call that advantage. The box score never sees it. So I set out to measure it: how much valuable court the offense would reach before the defense, five times a second, from SkillCorner’s broadcast tracking.

**3. The model, step by step**
For every square foot, I ask who gets there first. Each player has a reaction time, an acceleration and a top speed, and SkillCorner’s own position error makes each arrival time uncertain. That gives a closed-form probability that the offense wins the race. Multiply by what an open shot from that spot is worth, and you get exploitable space. Valuable space that nobody is standing in is a hole.

**4. A ball screen**
Now line it up against every action SkillCorner tags. A ball screen: within a second the whole strong side opens up. Across 1,176 picks, screens create about fifty units of space, almost all of it empty space the defense has been pulled out of.

**5. A closeout**
And a closeout: a defender sprints at the catch and the space around the shooter disappears. It’s the one defensive action in the data, and the only one that takes space away.

**6. Voronoi gets it backwards**
The standard way to measure space, Voronoi, where the nearest body wins, gets this backwards. A defender sprinting at the ball gives up the cells behind him, so Voronoi calls a closeout an offensive gain, and it scores handoffs negative. Knowing how players move gets every direction right.

**7. It predicts**
It also knows something new. Held out by game, it predicts a shot in the next three seconds better than spacing and defender-distance features, by about four points of AUC, and more than Voronoi adds.

**8. Coverage calls**
Because everything is on one scale, coverage calls compare directly. When the handler’s defender switches or goes under, the offense gets about twenty-three less space than when he fights over, and that holds after controlling for the game and the ball handler. These are associations, not effects, but the ordering is the coaching vocabulary.

**9. The skip pass**
And the skip pass. It looks bad for team space, because the defense recovers while the ball is in the air. But thirty-eight percent of skips become assist opportunities, against at most twenty-four for any shorter pass. It spends space to buy a shot.

**10. What it can't do yet**
I also asked who leaves the holes. My first answer was help defense, and it was wrong. Once I compared against how often defenders do each thing anyway, every behaviour sits right at its base rate. Pinning a hole on the nearest defender doesn’t assign blame; you’d need a counterfactual for where he should have been. That’s where this goes next.

**11. Open source and next steps**
It’s all open source: a pip-installable, tested library and a pipeline that rebuilds every number from SkillCorner’s public data. Next: counterfactual attribution for who leaves a hole, and a passing model that prices which holes are reachable, on full-season tracking. Thanks for watching.
