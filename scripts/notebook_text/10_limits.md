## 8. Limitations and next steps

* **Ten games.** Per-game AUC spreads of 0.01-0.04 are the honest error bars. Player-level numbers in Q2 are shrunk and descriptive, not a rating.
* **No defensive intent.** A defender sagging off a non-shooter on purpose shows up as a hole. The empirical value map corrects for this on average but not player by player.
* **One movement model for everyone.** It has no size, fatigue or dribbling slowdown. The robustness checks show the conclusions don't depend on the constants, but player-specific limits would sharpen the field.
* **Three seconds, not a possession.** The field predicts the next three seconds and not the points a chance ends with.

**Next.** The Q1 openness measure is the start of a passing model: value a pass by the openness it delivers, net of the flight time it hands the defense. Q2 gives the defensive side, a per-defender account of the space he gives up, split into help that was needed and drift that wasn't. Both need more than ten games, and both run unchanged on SkillCorner's full-season tracking.
