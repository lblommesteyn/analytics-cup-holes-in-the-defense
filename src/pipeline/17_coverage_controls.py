"""Stage 17: do the coverage differences survive controls?

Pick-level regression of the change in exploitable space on coverage labels, controlling for screen location, the
pre-pick level of A (regression to the mean), game, and ball handler (fixed effects). 95% CIs by resampling games.
Writes results/coverage_controls.txt.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spaceholes.config import OUT_DIR  # noqa: E402

M = "prob_emp_A_tau0.5"
d = pd.read_parquet(OUT_DIR / "event_deltas.parquet")
d = d[(d.kind == "pick") & (d[f"{M}__n_valid"] >= 8)].dropna(subset=[f"{M}__delta", f"{M}__pre"])
d = d[d.bhrDefType.isin(["over", "switch", "under"]) & d.scrDefType.isin(["show", "soft", "switch"]) & d.locationType.isin(["middle", "wing", "stepUp"])]
d["y"] = d[f"{M}__delta"]
TERMS = ["handler: switch vs over", "handler: under vs over", "screener: drop vs show", "location: wing vs middle", "location: step-up vs middle"]


def design(x, fe=("game_id", "actor0")):
    X = pd.DataFrame({
        "const": 1.0,
        TERMS[0]: (x.bhrDefType == "switch").astype(float), TERMS[1]: (x.bhrDefType == "under").astype(float),
        TERMS[2]: (x.scrDefType == "soft").astype(float), TERMS[3]: (x.locationType == "wing").astype(float),
        TERMS[4]: (x.locationType == "stepUp").astype(float), "pre_A": x[f"{M}__pre"] / 100.0}, index=x.index)
    for f in fe:
        X = pd.concat([X, pd.get_dummies(x[f].astype(str), prefix=f, drop_first=True, dtype=float)], axis=1)
    return X


def fit(x, fe):
    X = design(x, fe)
    lam = np.eye(X.shape[1]) * 1e-3
    lam[0, 0] = 0
    b = np.linalg.solve(X.T.values @ X.values + lam, X.T.values @ x.y.values)
    return pd.Series(b, index=X.columns)[TERMS]


rng = np.random.default_rng(0)
games = d.game_id.unique()
L = [f"picks: {len(d)}  (switch rows have scrDefType=switch too; 'drop' = SkillCorner 'soft')", ""]
raw = {TERMS[0]: d[d.bhrDefType == "switch"].y.mean() - d[d.bhrDefType == "over"].y.mean(),
       TERMS[1]: d[d.bhrDefType == "under"].y.mean() - d[d.bhrDefType == "over"].y.mean(),
       TERMS[2]: d[d.scrDefType == "soft"].y.mean() - d[d.scrDefType == "show"].y.mean(),
       TERMS[3]: d[d.locationType == "wing"].y.mean() - d[d.locationType == "middle"].y.mean(),
       TERMS[4]: d[d.locationType == "stepUp"].y.mean() - d[d.locationType == "middle"].y.mean()}
for label, fe in (("controls: location + pre-level", ()), ("+ game fixed effects", ("game_id",)), ("+ game + ball-handler fixed effects", ("game_id", "actor0"))):
    est = fit(d, fe)
    boots = []
    for _ in range(500):
        gs = rng.choice(games, len(games))
        x = pd.concat([d[d.game_id == g] for g in gs], ignore_index=True)
        try:
            boots.append(fit(x, fe))
        except np.linalg.LinAlgError:
            pass
    B = pd.DataFrame(boots)
    L.append(label)
    for t in TERMS:
        lo, hi = B[t].quantile([0.025, 0.975])
        L.append(f"  {t:30s} raw {raw[t]:+6.1f}   adjusted {est[t]:+6.1f}  [{lo:+6.1f}, {hi:+6.1f}]")
    L.append("")
txt = "\n".join(L)
(OUT_DIR / "coverage_controls.txt").write_text(txt)
print(txt)
