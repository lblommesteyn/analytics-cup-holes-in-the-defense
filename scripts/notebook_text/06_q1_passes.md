Adding the field to 16 spacing and defender-distance features lifts AUC by about 0.04 for a shot or an open shot, and by 0.045 for an assist opportunity or a paint touch. Voronoi adds a third as much. Gradient boosting narrows the gap but still gains on blow-bys and on SkillCorner's grade of the next shot ($R^2$ 0.16 → 0.20). Nothing predicts the points the chance ends with ($R^2 \le 0.002$). The field describes the next three seconds, not the possession.

## 6. Q1: Do passes find holes?

$A$ measures the *team's* space, so a pass is scored by what the defense does while the ball is in the air. To read a pass the way a coach does, I give every player an **openness** $O$: the best value of $H$ within 4 ft of him, in points. Then, at the moment of release, I compare the receiver with the passer and with the other three teammates.
