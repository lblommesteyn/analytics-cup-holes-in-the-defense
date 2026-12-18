"""Tables and figures for submission.ipynb, built from the pipeline's result files."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import OUT_DIR

MAIN = "prob_emp_A_tau0.5"
KIND_LABEL = {"pick": "Pick (on-ball screen)", "drive": "Drive", "off_ball_screen": "Off-ball screen", "isolation": "Isolation",
              "handoff": "Handoff", "pass": "Pass", "closeout": "Closeout (defensive)", "null": "No action (null)"}
ORDER = ["pick", "drive", "off_ball_screen", "isolation", "handoff", "pass", "closeout", "null"]


def load_deltas():
    slim = OUT_DIR / "event_deltas_slim.parquet"
    d = pd.read_parquet(slim if slim.exists() else OUT_DIR / "event_deltas.parquet")
    return d[d[f"{MAIN}__n_valid"] >= 8]


def excess(d, metric):
    col = f"{metric}__delta"
    null = d.loc[d.kind == "null", col].mean()
    return d.groupby("kind")[col].mean() - null


def action_table(d):
    col = f"{MAIN}__delta"
    t = pd.DataFrame({
        "n": d.groupby("kind").size(),
        "ΔA over null": excess(d, MAIN),
        "P(ΔA > 0)": d.groupby("kind")[col].apply(lambda s: (s.dropna() > 0).mean()),
        "empty-hole part": excess(d, "prob_emp_A_hole"),
        "open-player part": excess(d, "prob_emp_A_occ"),
    }).reindex(ORDER)
    t.index = [KIND_LABEL[k] for k in t.index]
    return t.round(2)


def baseline_table(d):
    kinds = ["pick", "drive", "off_ball_screen", "handoff", "closeout", "pass"]
    rows = {"Probabilistic A (this work)": MAIN, "Kinematic A (no uncertainty)": "kin_emp_A_tau0.5",
            "Voronoi A": "vor_emp_A_tau0.5", "Handler nearest-defender dist (ft)": "handler_ndd", "Offensive convex hull (ft²)": "off_hull"}
    t = pd.DataFrame({name: excess(d, m).reindex(kinds) for name, m in rows.items()}).T
    t.columns = [KIND_LABEL[k] for k in kinds]
    return t.round(1)


def coverage_table(d):
    col = f"{MAIN}__delta"
    null = d.loc[d.kind == "null", col].mean()
    rng = np.random.default_rng(0)
    out = []

    def add(label, x):
        x = x.dropna().values
        if len(x) < 20:
            return
        boots = [rng.choice(x, len(x)).mean() for _ in range(1000)]
        out.append(dict(context=label, n=len(x), excess=x.mean() - null,
                        lo=np.percentile(boots, 2.5) - null, hi=np.percentile(boots, 97.5) - null))

    pk = d[d.kind == "pick"]
    for v, lab in (("over", "over"), ("switch", "switch"), ("under", "under")):
        add(f"Pick, handler defended {lab}", pk.loc[pk.bhrDefType == v, col])
    for v, lab in (("show", "screener's man shows"), ("soft", "screener's man drops")):
        add(f"Pick, {lab}", pk.loc[pk.scrDefType == v, col])
    for v in ("stepUp", "middle", "wing"):
        add(f"Pick location: {v}", pk.loc[pk.locationType == v, col])
    ob = d[d.kind == "off_ball_screen"]
    for v in ("trail", "whip"):
        add(f"Off-ball screen, cutter {v}", ob.loc[ob.cutterDefType == v, col])
    ps = d[d.kind == "pass"].copy()
    ps["bin"] = pd.cut(ps["distance"].astype(float), [0, 12, 20, 30, 100], labels=["<12 ft", "12-20 ft", "20-30 ft", ">30 ft (skip)"])
    for v, g in ps.groupby("bin", observed=True):
        add(f"Pass {v}", g[col])
    t = pd.DataFrame(out).set_index("context").round(1)
    t.columns = ["n", "ΔA over null", "95% CI low", "95% CI high"]
    return t


def validation_table(model="logit"):
    r = pd.read_csv(OUT_DIR / "validation_results.csv")
    r = r[r.model == model]
    val = "auc" if model in ("logit", "gbm") else "r2"
    t = r.pivot_table(index="target", columns="features", values=val)
    return t.round(3)


def plot_event_curves(ax_list=None):
    slim = OUT_DIR / "event_curves_slim.npz"
    z = np.load(slim if slim.exists() else OUT_DIR / "event_curves.npz", allow_pickle=True)
    offs, kind = z["offs"], z["kind"]
    if ax_list is None:
        _, ax_list = plt.subplots(1, 2, figsize=(11, 3.6), sharey=False)
    colors = {"pick": "#7b2cbf", "drive": "#e63946", "off_ball_screen": "#c77dff", "handoff": "#9d4edd",
              "pass": "#2a9d8f", "closeout": "#264653", "null": "0.6"}
    for ax, (m, title) in zip(ax_list, ((MAIN, "Probabilistic field (this work)"), ("vor_emp_A_tau0.5", "Euclidean Voronoi"))):
        M = z[m]
        base = np.nanmean(M[:, (offs >= -1.0) & (offs <= 0)], axis=1, keepdims=True)
        D = M - base
        for k, c in colors.items():
            sel = kind == k
            ax.plot(offs, np.nanmean(D[sel], 0), color=c, lw=2 if k in ("pick", "drive", "closeout") else 1.2, label=KIND_LABEL[k])
        ax.axvline(0, color="k", lw=0.5)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlim(-2, 3)
        ax.set_xlabel("seconds from action")
        ax.set_title(title, fontsize=10)
    ax_list[0].set_ylabel("A minus pre-action level")
    ax_list[0].legend(fontsize=7, frameon=False)
    return ax_list


def q1_table():
    P = pd.read_parquet(OUT_DIR / "passes.parquet")
    P["dist"] = pd.cut(P["distance"], [0, 12, 20, 30, 200], labels=["<12 ft", "12-20 ft", "20-30 ft", ">30 ft (skip)"])
    P["dA"] = P["A_catch"] - P["A_release"]
    P["gain"] = P["O_receiver"] - P["O_passer"]
    P["to_best"] = P["O_receiver"] >= P["O_best_other"] - 1e-6
    t = P.groupby("dist", observed=True).agg(n=("dA", "size"), team_dA=("dA", "mean"), O_passer=("O_passer", "mean"),
                                             O_receiver=("O_receiver", "mean"), openness_gained=("gain", "mean"),
                                             to_most_open=("to_best", "mean"), assist_opp_rate=("assist_opp", "mean"))
    return t.round(3)


def q2_table():
    H = pd.read_parquet(OUT_DIR / "hole_attribution.parquet")
    t = H.groupby("cause").agg(holes=("mass", "size"), mean_mass=("mass", "mean"), lifetime_s=("lifetime_s", "mean"), used_by_ball=("used", "mean"))
    t.insert(1, "share", t.holes / t.holes.sum())
    return t.sort_values("share", ascending=False).round(3)


def q3_table():
    S = pd.read_parquet(OUT_DIR / "shots_open.parquet").dropna(subset=["shot_quality", "O_shooter"])
    S["openness tercile"] = pd.qcut(S.O_shooter.rank(method="first"), 3, labels=["low", "mid", "high"])
    return S.groupby("openness tercile", observed=True).agg(shots=("made", "size"), mean_O=("O_shooter", "mean"),
                                                           FG_pct=("made", "mean"), mean_shotQuality=("shot_quality", "mean")).round(3)
