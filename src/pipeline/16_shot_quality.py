"""Stage 16: what makes one shot better than another? (the Analytics Cup basketball theme)

SkillCorner's shotQuality is a proprietary model. Here it is decomposed, held out by game, into what location explains,
what the closest defender adds, and what the field adds: the shooter's openness and the advantage the offense built in the
3 s before the shot. Then the same question for whether the shot goes in.
Writes results/shot_quality.txt and results/shot_quality.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spaceholes.config import FPS, GAME_IDS, OUT_DIR  # noqa: E402
from spaceholes.io import load_events  # noqa: E402

MAIN = "prob_emp_A_tau0.5"

S = pd.read_parquet(OUT_DIR / "shots_open.parquet")
rows = []
for g in GAME_IDS:
    sh = load_events(g)["shots"].set_index("id")
    ch = load_events(g)["chances"].reset_index()
    cmap = dict(zip(ch["id"], ch["index"]))
    pf = pd.read_parquet(OUT_DIR / f"frames_{g}.parquet", columns=["frame", "chance_idx", MAIN, "prob_emp_A_hole", "n_extrap"]).sort_values("frame")
    for _, s in S[S.game == g].iterrows():
        r = sh.loc[s.shot_id]
        f, c = int(r.startFrame), cmap.get(r.chanceId, -1)
        w = pf[(pf.chance_idx == c) & (pf.frame <= f) & (pf.frame >= f - 3 * FPS)]
        if len(w) < 5:
            continue
        rows.append(dict(game=g, shot_quality=r.shotQuality, made=int(s.made), three=int(bool(r.three)), distance=r.distance,
                         catch_shoot=float(bool(r.catchAndShoot)) if r.catchAndShoot is not None else np.nan,
                         dribbles=r.dribblesBefore, from_paint=float(bool(r.createdFromPaint)), closest_def=r.closestDefDist,
                         shot_type=str(r.shotType), O_shooter=s.O_shooter, A_now=w[MAIN].iloc[-1], A_hole_now=w["prob_emp_A_hole"].iloc[-1],
                         A_max3=w[MAIN].max(), A_mean3=w[MAIN].mean(), n_extrap=w.n_extrap.iloc[-1]))
D = pd.DataFrame(rows).dropna(subset=["shot_quality", "distance", "closest_def"])
D = D[D.n_extrap <= 2]
D = pd.concat([D, pd.get_dummies(D.shot_type, prefix="type", dtype=float)], axis=1)
types = [c for c in D.columns if c.startswith("type_")]
D[["catch_shoot", "dribbles"]] = D[["catch_shoot", "dribbles"]].fillna(D[["catch_shoot", "dribbles"]].median())
D.to_csv(OUT_DIR / "shot_quality.csv", index=False)

SETS = {
    "where & how (distance, 3pt, shot type, catch/dribbles)": ["distance", "three", "catch_shoot", "dribbles", "from_paint"] + types,
    "+ closest defender (SkillCorner)": ["distance", "three", "catch_shoot", "dribbles", "from_paint", "closest_def"] + types,
    "+ field (openness, advantage before the shot)": ["distance", "three", "catch_shoot", "dribbles", "from_paint", "closest_def",
                                                      "O_shooter", "A_now", "A_hole_now", "A_max3", "A_mean3"] + types,
    "field only": ["O_shooter", "A_now", "A_hole_now", "A_max3", "A_mean3"],
}


def logo(target, cols, kind):
    ys, ps, per = [], [], []
    for g in D.game.unique():
        tr, te = D[D.game != g], D[D.game == g]
        if kind == "ridge":
            m = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        elif kind == "gbm":
            m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15)
        else:
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        m.fit(tr[cols], tr[target])
        p = m.predict_proba(te[cols])[:, 1] if kind == "logit" else m.predict(te[cols])
        ys.append(te[target].values)
        ps.append(p)
        per.append(roc_auc_score(te[target], p) if kind == "logit" else r2_score(te[target], p))
    y, p = np.concatenate(ys), np.concatenate(ps)
    return (roc_auc_score(y, p) if kind == "logit" else r2_score(y, p)), np.std(per)


L = [f"shots with clean tracking: {len(D)}", "", "SkillCorner shotQuality, leave-one-game-out R^2 (per-game sd):"]
for name, cols in SETS.items():
    r1, s1 = logo("shot_quality", cols, "ridge")
    r2, s2 = logo("shot_quality", cols, "gbm")
    L.append(f"  {name:55s} linear {r1:.3f} ({s1:.3f})   boosted {r2:.3f} ({s2:.3f})")
L += ["", "Make, leave-one-game-out AUC (logistic):"]
for name, cols in list(SETS.items()) + [("SkillCorner shotQuality alone", ["shot_quality"]), ("shotQuality + field", ["shot_quality", "O_shooter", "A_now", "A_hole_now", "A_max3", "A_mean3"])]:
    a, s_ = logo("made", cols, "logit")
    L.append(f"  {name:55s} {a:.3f} ({s_:.3f})")
# partial correlations with shot quality after location and defender
base = SETS["+ closest defender (SkillCorner)"]
res_q = D.shot_quality - make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(D[base], D.shot_quality).predict(D[base])
L += ["", "partial Spearman with shotQuality, after where/how + closest defender:"]
for c in ["O_shooter", "A_now", "A_hole_now", "A_max3", "A_mean3"]:
    rc = D[c] - make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(D[base], D[c]).predict(D[base])
    rho, p = stats.spearmanr(rc, res_q)
    L.append(f"  {c:12s} rho = {rho:+.3f}  (p = {p:.1e})")
D["adv_tercile"] = pd.qcut(D.A_max3.rank(method="first"), 3, labels=["low", "mid", "high"])
L += ["", "by the most advantage the offense had in the 3 s before the shot (tercile):"]
for t, d in D.groupby("adv_tercile", observed=True):
    L.append(f"  {t:5s} n={len(d):4d}  shotQuality {d.shot_quality.mean():5.1f}  FG% {d.made.mean():.3f}  distance {d.distance.mean():4.1f} ft  "
             f"closest def {d.closest_def.mean():4.1f} ft  3PA share {d.three.mean():.2f}")
txt = "\n".join(L)
(OUT_DIR / "shot_quality.txt").write_text(txt)
print(txt)
