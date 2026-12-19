# Video script: "Holes in the Defense" (at most 3 minutes; about 350 spoken words, roughly 2:20)

The rules require the video to be presented and voiced by you, and the README to be in your own words: treat these lines as a draft
and say them your way. They are the speaker notes of the slide deck used for the recording, one block per slide. The possession
animations are rendered by `src/pipeline/18_deck_assets.py`; every number is in `results/`.

**1. Cold open: the drive**
Watch this drive. Three defenders collapse into the lane, and for about a second the whole weak side belongs to the offense.

**2. The question**
Coaches call that advantage. The box score never sees it. So I measured it: how much valuable court the offense would reach first, five times a second, from broadcast tracking.

**3. The model, step by step**
For every square foot: who gets there first? Each player has a reaction time, an acceleration and a top speed, and SkillCorner’s own tracking error makes arrival uncertain. Multiply that probability by what an open shot there is worth, and you get exploitable space. Valuable space nobody is standing in is a hole.

**4. A ball screen**
Now line it up against every tagged action. After a ball screen, the strong side opens up. Across almost twelve hundred picks, screens create about fifty units of space, nearly all of it empty.

**5. A closeout**
A closeout does the opposite. It’s the one defensive action in the data, and the only one that takes space away.

**6. Voronoi gets it backwards**
The standard approach, Voronoi, gets this backwards. A defender sprinting at the ball gives up the cells behind him, so Voronoi calls a closeout an offensive gain. Knowing how players move fixes every sign.

**7. It predicts**
And it knows something new: held out by game, it predicts a shot in the next three seconds better than spacing and defender features.

**8. Coverage calls**
For coaches, coverage calls now share one scale. When the handler’s defender switches or goes under, the offense gets about twenty-three less space than when he fights over, even after controlling for game and ball handler.

**9. The skip pass**
The skip pass looks bad for team space, because the defense recovers while the ball flies. But thirty-eight percent of skips become assist opportunities, more than any shorter pass.

**10. What it can't do yet**
I also asked who leaves the holes. My first answer, help defense, was wrong: every behaviour sits at its base rate. Blaming the nearest defender doesn’t work; you’d need a counterfactual for where he should have been.

**11. Open source and next steps**
It’s all open source: a tested library and a pipeline that rebuilds every number from SkillCorner’s public data. Next: counterfactual attribution, a passing model, and full seasons. Thanks for watching.
