"""Stage 12: deeper questions (needs stages 1, 1b and 8).

Q1 do passes find holes?  Q2 who leaves the holes and why?  Q3 does openness at the shot convert?
Writes results/deeper.txt, results/passes.parquet, results/hole_attribution.parquet, results/shots_open.parquet
and figures/fig_q1_passes.png, figures/fig_q2_causes.png.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spaceholes.config import FIG_DIR, GAME_IDS, OUT_DIR  # noqa: E402
from spaceholes.deeper import (CAUSES, GameField, attribute_holes, base_rate_seconds, defender_exposure,  # noqa: E402
                               pass_table, shot_table, team_names)


def logo_auc(df, feats, target):
    ys, ps = [], []
    for g in df.game.unique():
        tr, te = df[df.game != g], df[df.game == g]
        if te[target].nunique() < 2:
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(tr[feats], tr[target])
        ys.append(te[target].values)
        ps.append(m.predict_proba(te[feats])[:, 1])
    return roc_auc_score(np.concatenate(ys), np.concatenate(ps))


def main():
    holes = pd.read_parquet(OUT_DIR / "holes.parquet")
    P, Hh, S, expo, team_samples, B = [], [], [], [], [], []
    for g in GAME_IDS:
        gf = GameField(g)
        P.append(pass_table(gf))
        Hh.append(attribute_holes(gf, holes))
        B.append(base_rate_seconds(gf))
        S.append(shot_table(gf))
        e = defender_exposure(gf)
        expo.append(e.assign(game=g))
        poss = gf.ev["possessions"]
        pidx = gf.ctx.possession_idx[gf.rows]
        dteam = poss["defTeamId"].values[pidx[pidx >= 0]]
        team_samples.append(pd.Series(dteam).value_counts())
        print(g, "done", flush=True)
    P, Hh, S, B = (pd.concat(x, ignore_index=True) for x in (P, Hh, S, B))
    B.to_parquet(OUT_DIR / "base_rate_seconds.parquet", index=False)
    expo_g = pd.concat(expo, ignore_index=True)
    expo = expo_g.groupby("def_id").samples.sum()
    team_samples = pd.concat(team_samples).groupby(level=0).sum()
    P.to_parquet(OUT_DIR / "passes.parquet", index=False)
    Hh.to_parquet(OUT_DIR / "hole_attribution.parquet", index=False)
    S.to_parquet(OUT_DIR / "shots_open.parquet", index=False)
    teams = team_names(GAME_IDS)
    L = []

    # ---------------- Q1
    P["dA"] = P["A_catch"] - P["A_release"]
    P["gain_O"] = P["O_receiver"] - P["O_passer"]
    P["to_best"] = P["O_receiver"] >= P["O_best_other"] - 1e-6
    P["dist_bin"] = pd.cut(P["distance"], [0, 12, 20, 30, 200], labels=["<12 ft", "12-20 ft", "20-30 ft", ">30 ft (skip)"])
    L.append("Q1. Do passes find holes?  (complete half-court passes; openness O = best H within 4 ft of the player)")
    L.append(f"passes: {len(P)}")
    L.append(f"{'distance':16s} {'n':>5s} {'dA (team)':>10s} {'O passer':>9s} {'O receiver':>11s} {'O gained':>9s} {'to most open':>13s} {'assist opp':>11s}")
    for b, d in P.groupby("dist_bin", observed=True):
        L.append(f"{b:16s} {len(d):5d} {d.dA.mean():10.1f} {d.O_passer.mean():9.3f} {d.O_receiver.mean():11.3f} {d.gain_O.mean():+9.3f} {d.to_best.mean():13.2f} {d.assist_opp.mean():11.2f}")
    L.append(f"all              {len(P):5d} {P.dA.mean():10.1f} {P.O_passer.mean():9.3f} {P.O_receiver.mean():11.3f} {P.gain_O.mean():+9.3f} {P.to_best.mean():13.2f} {P.assist_opp.mean():11.2f}")
    L.append("('to most open' = receiver was the most open of the four teammates; a random choice would give 0.25)")
    rngp = np.random.default_rng(1)
    pb = []
    for _ in range(1000):  # resample whole games
        gs = rngp.choice(GAME_IDS, len(GAME_IDS))
        x = pd.concat([P[P.game == g] for g in gs])
        pb.append(x.groupby("dist_bin", observed=True).agg(gain=("gain_O", "mean"), ao=("assist_opp", "mean"), dA=("dA", "mean")))
    pb = pd.concat(pb)
    ci = pb.groupby(level=0).quantile([0.025, 0.975]).unstack()
    ci.to_csv(OUT_DIR / "pass_ci.csv")
    for b_ in ci.index:
        L.append(f"  95% CI (games resampled) {b_:14s} openness gained [{ci.loc[b_, ('gain', 0.025)]:+.3f}, {ci.loc[b_, ('gain', 0.975)]:+.3f}]  "
                 f"assist opp [{ci.loc[b_, ('ao', 0.025)]:.2f}, {ci.loc[b_, ('ao', 0.975)]:.2f}]  team dA [{ci.loc[b_, ('dA', 0.025)]:+.1f}, {ci.loc[b_, ('dA', 0.975)]:+.1f}]")
    rho, p = stats.spearmanr(P["distance"], P["gain_O"])
    L.append(f"spearman(distance, openness gained) = {rho:.3f} (p = {p:.1e})")
    q = P.dropna(subset=["ndd_receiver", "O_receiver"])
    L.append("assist opportunity from the receiver's state at release (leave-one-game-out AUC): "
             f"nearest-defender distance {logo_auc(q, ['ndd_receiver'], 'assist_opp'):.3f}, "
             f"openness O {logo_auc(q, ['O_receiver'], 'assist_opp'):.3f}, both {logo_auc(q, ['ndd_receiver', 'O_receiver'], 'assist_opp'):.3f}")
    missed = P[(~P.to_best) & (P.O_best_other >= 1.0) & (P.O_receiver < 0.5)]
    L.append(f"'missed open man' (a teammate had O >= 1.0 pt while the receiver had < 0.5): {len(missed)} passes ({len(missed) / len(P):.1%})")
    L.append("")

    # ---------------- Q2
    L.append("Q2. Who leaves the holes, and why?  (hole births attributed to the defender nearest the birthplace 1 s earlier;")
    L.append("    trusted samples only, holes born right after a chance start or camera cut excluded)")
    L.append(f"holes attributed: {len(Hh)} of {len(holes)} tracked;  base-rate defender-seconds: {len(B)}")
    L.append(f"nearest defender was {Hh.dist_before.median():.1f} ft from the birthplace (median) and moved {Hh.moved.median():.1f} ft that second")

    def shares(h, b):
        out = pd.DataFrame({"holes": h.cause.value_counts(normalize=True), "mass": h.groupby("cause").mass.sum() / h.mass.sum(),
                            "base": b.cause.value_counts(normalize=True)}).reindex(CAUSES).fillna(0)
        out["ratio_holes"] = out.holes / out.base
        out["ratio_mass"] = out.mass / out.base
        return out

    T = shares(Hh, B)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(1000):  # resample whole games: holes within a game are not independent
        gs = rng.choice(GAME_IDS, len(GAME_IDS))
        hb = pd.concat([Hh[Hh.game == g] for g in gs])
        bb = pd.concat([B[B.game == g] for g in gs])
        boots.append(shares(hb, bb)[["ratio_holes", "ratio_mass"]])
    lo = pd.concat(boots).groupby(level=0).quantile(0.025).reindex(CAUSES)
    hi = pd.concat(boots).groupby(level=0).quantile(0.975).reindex(CAUSES)
    T["mean_mass"] = Hh.groupby("cause").mass.mean().reindex(CAUSES)
    T["used"] = Hh.groupby("cause").used.mean().reindex(CAUSES)
    T["ratio_holes_lo"], T["ratio_holes_hi"] = lo.ratio_holes, hi.ratio_holes
    T["ratio_mass_lo"], T["ratio_mass_hi"] = lo.ratio_mass, hi.ratio_mass
    T.to_csv(OUT_DIR / "hole_causes.csv")
    L.append(f"{'what the defender did':24s} {'holes':>6s} {'space':>6s} {'all secs':>8s} {'ratio holes [95% CI]':>22s} {'ratio space [95% CI]':>22s} {'mean size':>9s} {'used':>6s}")
    for c, r in T.iterrows():
        L.append(f"{c:24s} {r.holes:6.3f} {r.mass:6.3f} {r.base:8.3f}   {r.ratio_holes:5.2f} [{r.ratio_holes_lo:4.2f}, {r.ratio_holes_hi:4.2f}]   "
                 f"{r.ratio_mass:5.2f} [{r.ratio_mass_lo:4.2f}, {r.ratio_mass_hi:4.2f}] {r.mean_mass:9.1f} {r.used:6.3f}")
    L.append("(ratio = share of holes or of hole space / share of all defender-seconds; > 1 means over-represented)")
    L.append("")
    pp = Hh.groupby("def_id").agg(n=("mass", "size"), mass=("mass", "sum"))
    pp["samples"] = expo.reindex(pp.index).values
    pp = pp[pp.samples >= 1500]  # >= 5 min of half-court defence
    k = 1500
    prior = pp.mass.sum() / pp.samples.sum()
    pp["mass_per100_shrunk"] = 100 * (pp.mass + prior * k) / (pp.samples + k)
    L.append(f"defenders with >= 5 min of half-court defence: {len(pp)}; hole mass vacated per 100 samples, shrunk toward the mean ({100 * prior:.1f})")
    # no named leaderboard: the split-half check below shows the per-defender rate is not yet reliable
    L.append(f"  range of shrunk rates: {pp.mass_per100_shrunk.min():.1f} to {pp.mass_per100_shrunk.max():.1f}")
    sh = pp.mass_per100_shrunk.std()
    # split-half reliability: each defender's rate in first halves (periods 1-2) vs second halves (3-4)
    Hh["half"] = (Hh.period >= 3).astype(int)
    rates = []
    for hv in (0, 1):
        m = Hh[Hh.half == hv].groupby("def_id").mass.sum()
        e = expo_g[expo_g.half == hv].groupby("def_id").samples.sum()
        rates.append((m.reindex(e.index).fillna(0) / e)[e >= 750])
    both = pd.concat(rates, axis=1, join="inner")
    rel = stats.spearmanr(both.iloc[:, 0], both.iloc[:, 1])[0] if len(both) > 5 else np.nan
    L.append(f"  spread (sd) across defenders {sh:.1f}; first-half vs second-half rank correlation {rel:.2f} over {len(both)} defenders "
             f"with >= 2.5 min in each half")
    L.append("")

    # ---------------- Q3
    S = S.dropna(subset=["shot_quality", "O_shooter"])
    S["made"] = S["made"].astype(int)
    L.append("Q3. Does openness at the shot convert?  (shooter openness 0.2 s before release)")
    L.append(f"shots: {len(S)}  spearman(O, shotQuality) = {stats.spearmanr(S.O_shooter, S.shot_quality)[0]:.3f}  "
             f"spearman(O, closest defender) = {stats.spearmanr(S.O_shooter, S.closest_def, nan_policy='omit')[0]:.3f}")
    for lab, d in (("all", S), ("twos", S[~S.three]), ("threes", S[S.three])):
        L.append(f"  make AUC ({lab}, n={len(d)}): shotQuality {logo_auc(d, ['shot_quality'], 'made'):.3f}  O {logo_auc(d, ['O_shooter'], 'made'):.3f}  "
                 f"both {logo_auc(d, ['shot_quality', 'O_shooter'], 'made'):.3f}")
    S["O_tercile"] = pd.qcut(S.O_shooter.rank(method="first"), 3, labels=["low O", "mid O", "high O"])
    L.append("  FG% by openness tercile: " + ", ".join(f"{k}: {v:.3f}" for k, v in S.groupby("O_tercile", observed=True).made.mean().items()))

    txt = "\n".join(L)
    (OUT_DIR / "deeper.txt").write_text(txt)
    print(txt)

    # ---------------- figures
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    g = P.groupby("dist_bin", observed=True)
    ax[0].bar(range(len(g)), g.dA.mean().values, color="#888")
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_xticks(range(len(g)), g.dA.mean().index, fontsize=8)
    ax[0].set_title("Change in team space A over the pass", fontsize=10)
    ax[1].bar(range(len(g)), g.gain_O.mean().values, color="#d95f02")
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_xticks(range(len(g)), g.gain_O.mean().index, fontsize=8)
    ax[1].set_title("Openness gained: receiver minus passer (pts)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_q1_passes.png", dpi=150)
    fig, ax = plt.subplots(figsize=(6, 3))
    c = Hh.groupby("cause").agg(share=("mass", "size"), mass=("mass", "sum"))
    c["share"] /= c["share"].sum()
    c["mass"] /= c["mass"].sum()
    c = c.sort_values("share")
    y = np.arange(len(c))
    ax.barh(y - 0.2, c.share, 0.4, label="share of holes", color="#888")
    ax.barh(y + 0.2, c.mass, 0.4, label="share of hole mass", color="#d95f02")
    ax.set_yticks(y, c.index)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Where holes come from", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_q2_causes.png", dpi=150)


if __name__ == "__main__":
    main()
