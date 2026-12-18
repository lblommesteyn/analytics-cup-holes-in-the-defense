Field goal percentage rises from 35.6% to 50.7% across openness terciles, and openness correlates with SkillCorner's `shotQuality` at 0.28. It adds nothing to `shotQuality` as a predictor of the make (AUC 0.711 vs 0.709). SkillCorner's grade already contains the space, plus shot type and distance, which $O$ doesn't see. For threes, nothing predicts the make in ten games. Together with the null result on chance points, this is the field's honest scope. It measures **how advantage is created and repaired**, not who scores from it.

## Robustness

I recomputed 1,010 event windows under 24 alternative configurations, resampling every position from its stated tracking error and varying every movement constant, the threshold and the grid. Per-event changes stay correlated above 0.96 with the reference, and the action ranking stays at or near 1.0. Only the two choices that should matter do: the value map (0.86) and the control model (kinematic 0.80, **Voronoi 0.39**).
