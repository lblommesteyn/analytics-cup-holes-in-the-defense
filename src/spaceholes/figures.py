"""Figures for submission.ipynb. One style throughout: offense blue, defense red, the field in magma,
our model in purple, baselines in grey. Every figure makes one claim, stated in its title."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch

from .config import GRID_Q, GX, GY, OUT_DIR
from .field import to_grid

OFF, DEF, BALL = "#2f7bd9", "#e0453a", "#f2a531"
OURS, KIN, VOR, GREY, INK = "#7b2cbf", "#b18ad8", "#9a9a9a", "#c8c8c8", "#1d1d1f"
GOOD, BAD = "#2a9d8f", "#e0453a"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555",
    "axes.labelcolor": INK, "xtick.color": "#444", "ytick.color": "#444", "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})

KIND = {"pick": "Pick", "drive": "Drive", "off_ball_screen": "Off-ball screen", "handoff": "Handoff", "isolation": "Isolation",
        "pass": "Pass", "closeout": "Closeout"}
# The direction a coach expects each action to move the offense's advantage.
EXPECTED = {"pick": +1, "drive": +1, "off_ball_screen": +1, "handoff": +1, "closeout": -1}


def _excess(d, metric):
    col = f"{metric}__delta"
    return d.groupby("kind")[col].mean() - d.loc[d.kind == "null", col].mean()


def _players(ax, pos, i, vel=None, handler=None, radius=None, s=70):
    off, de = pos["off_xy"][i], pos["def_xy"][i]
    if radius:
        for x, y in off:
            ax.add_patch(plt.Circle((x, y), radius, fill=False, ec="white", lw=0.7, ls=":", alpha=0.8, zorder=4))
    if vel is not None:
        ov, dv = vel
        ax.quiver(off[:, 0], off[:, 1], ov[i][:, 0], ov[i][:, 1], color=OFF, scale=90, width=0.005, zorder=4)
        ax.quiver(de[:, 0], de[:, 1], dv[i][:, 0], dv[i][:, 1], color=DEF, scale=90, width=0.005, zorder=4)
    ax.scatter(off[:, 0], off[:, 1], s=s, c=OFF, ec="white", lw=1, zorder=5)
    ax.scatter(de[:, 0], de[:, 1], s=s, c=DEF, ec="white", lw=1, zorder=5)
    b = pos["ball"][i]
    ax.scatter([b[0]], [b[1]], s=s * 0.45, c=BALL, ec=INK, lw=0.8, zorder=6)
    if handler is not None and handler >= 0:
        ax.scatter([off[handler, 0]], [off[handler, 1]], s=s * 3, facecolors="none", ec="#ffd23f", lw=1.8, zorder=6)


# ------------------------------------------------------------------ Figure 1: the model
def fig_model(game, frame):
    """The model in four steps, on one real frame (YOLO / Transformer-style overview figure)."""
    from .control import control_probabilistic
    from .io import attack_frame_positions, attack_frame_velocity, build_frame_context, load_events, load_tracking
    from .viz import draw_half_court, plot_field
    from .config import CACHE_DIR

    tr, ev = load_tracking(game), load_events(game)
    ctx = build_frame_context(tr, ev)
    r = tr.row_of_frame()[frame]
    pos = attack_frame_positions(tr, ctx, [r])
    ov, dv = attack_frame_velocity(tr, ctx, [r])
    vm = CACHE_DIR / "value_maps_loo.npz"
    if vm.exists():
        V = np.load(vm)[str(game)]
    else:
        from .config import GAME_IDS
        from .value import fit_empirical_value
        V, _ = fit_empirical_value(pd.concat([load_events(o)["shots"] for o in GAME_IDS if o != game]), bandwidth=5.0, prior_weight=4.0)
    C = control_probabilistic(pos["off_xy"], ov, pos["off_pe"], pos["off_det"], pos["def_xy"], dv, pos["def_pe"], pos["def_det"])[0]
    H = C * V
    near = np.linalg.norm(GRID_Q[None] - pos["off_xy"][0][:, None], axis=-1).min(0) < 5
    hole = np.where((H > 0.5) & ~near, H, 0)
    h = np.flatnonzero(pos["off_id"][0] == ctx.handler_id[r])
    h = h[0] if len(h) else -1

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))
    fig.subplots_adjust(wspace=0.28, left=0.01, right=0.99, top=0.80, bottom=0.04)
    ax = axes[0]
    draw_half_court(ax, color="0.35")
    _players(ax, pos, 0, vel=(ov, dv), handler=h)
    ax.set_title("① Tracking: where everyone is\nand where they're going", fontsize=10.5)
    plot_field(axes[1], C, vmax=1, cmap="RdBu")
    _players(axes[1], pos, 0, handler=h, s=45)
    axes[1].set_title("② Who gets there first\n$C_O$ = P(offense arrives first)", fontsize=10.5)
    plot_field(axes[2], V, vmax=1.5, cmap="viridis")
    axes[2].set_title("③ What the spot is worth\n$V$ = points of an open shot", fontsize=10.5)
    plot_field(axes[3], H, vmax=1.2)
    axes[3].contourf(GX, GY, to_grid(hole), levels=[0.5, 10], colors="none", hatches=["////"])
    axes[3].contour(GX, GY, to_grid(H), levels=[0.5], colors="white", linewidths=0.8)
    _players(axes[3], pos, 0, handler=h, radius=5, s=45)
    A = np.maximum(H - 0.5, 0).sum()
    axes[3].set_title(f"④ Exploitable space $H = C_O\\times V$\nA = {A:.0f};  hatched = empty holes", fontsize=10.5)
    for a, b, txt in ((0, 1, "arrival times\n+ tracking error"), (1, 2, "×"), (2, 3, "=")):
        p0 = axes[a].get_position()
        p1 = axes[b].get_position()
        x = (p0.x1 + p1.x0) / 2
        fig.text(x, 0.43, txt, ha="center", va="center", fontsize=18 if len(txt) == 1 else 8, color=INK, fontweight="bold")
    fig.suptitle("The model: four steps from tracking to holes in the defense", x=0.01, ha="left", fontsize=13, fontweight="bold")
    return fig


# ------------------------------------------------------------------ Figure 2: actions vs baselines
def fig_actions_vs_baselines(d):
    kinds = ["pick", "drive", "off_ball_screen", "handoff", "pass", "closeout"]
    models = [("Euclidean Voronoi", "vor_emp_A_tau0.5", VOR), ("Kinematic, no uncertainty", "kin_emp_A_tau0.5", KIN),
              ("Probabilistic (this work)", "prob_emp_A_tau0.5", OURS)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    y = np.arange(len(kinds))[::-1]
    for ax, (name, m, col) in zip(axes, models):
        e = _excess(d, m).reindex(kinds)
        wrong = [EXPECTED.get(k, 0) * v < 0 for k, v in zip(kinds, e.values)]
        ax.barh(y, e.values, color=[BAD if w else col for w in wrong], height=0.62)
        ax.axvline(0, color=INK, lw=0.8)
        for yi, v, w in zip(y, e.values, wrong):
            if w and v < 0:  # keep the warning clear of the axis labels
                ax.text(2, yi, f"{v:+.0f}  ✗ wrong sign", va="center", ha="left", fontsize=8.5, color=BAD, fontweight="bold")
            else:
                ax.text(v + (2 if v >= 0 else -2), yi, f"{v:+.0f}" + ("  ✗ wrong sign" if w else ""), va="center",
                        ha="left" if v >= 0 else "right", fontsize=8.5, color=BAD if w else INK, fontweight="bold" if w else "normal")
        n_wrong = sum(wrong)
        ax.set_title(f"{name}\n{'all signs right' if n_wrong == 0 else f'{n_wrong} wrong sign' + ('s' if n_wrong > 1 else '')}",
                     color=col if n_wrong == 0 else INK)
        ax.set_xlabel("change in exploitable space vs. no action")
        lim = np.nanmax(np.abs(e.values)) * 1.6
        ax.set_xlim(-lim, lim)
    axes[0].set_yticks(y, [KIND[k] for k in kinds])
    fig.suptitle("Models that know how players move get every action's direction right; Voronoi calls a closeout an offensive gain",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ Figure 3: prediction ladder
def fig_prediction():
    r = pd.read_csv(OUT_DIR / "validation_results.csv")
    r = r[r.model == "logit"]
    sets = ["ball_only", "baseline", "baseline+voronoi", "baseline+kinematic", "baseline+prob"]
    labels = ["ball\nonly", "+16 spacing &\ndefender feats", "+ Voronoi", "+ kinematic", "+ probabilistic\n(this work)"]
    targets = {"shot_3s": "any shot", "open_shot_3s": "open shot", "rim_shot_3s": "rim shot", "assist_opp_3s": "assist opportunity",
               "paint_touch_3s": "paint touch"}
    fig, ax = plt.subplots(figsize=(9, 4.3))
    cols = plt.cm.Purples(np.linspace(0.45, 0.95, len(targets)))
    for (t, lab), c in zip(targets.items(), cols):
        v = r[r.target == t].set_index("features").auc.reindex(sets).values
        ax.plot(range(len(sets)), v, "-o", color=c, lw=2, ms=5)
        ax.text(len(sets) - 0.9, v[-1], f"{lab}  {v[-1]:.3f}  (+{v[-1] - v[1]:.3f})", va="center", fontsize=9, color=c)
    ax.axvspan(3.5, 4.5, color=OURS, alpha=0.07)
    ax.set_xticks(range(len(sets)), labels, fontsize=9)
    ax.set_xlim(-0.2, len(sets) + 1.6)
    ax.set_ylabel("held-out AUC, next 3 s\n(train 9 games, test the 10th)")
    ax.set_title("Each richer model of space predicts the next three seconds better; uncertainty adds the most", fontsize=11)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ Figure 4: Q2 who leaves holes
def fig_who_leaves():
    H = pd.read_parquet(OUT_DIR / "hole_attribution.parquet")
    order = ["help toward the ball", "outpaced (did not move away)", "on-ball defender beaten", "drifted away", "switch"]
    lab = {"help toward the ball": "Helped toward the ball", "outpaced (did not move away)": "Outpaced (didn't move)",
           "on-ball defender beaten": "On-ball defender beaten", "drifted away": "Drifted away", "switch": "Switch"}
    g = H.groupby("cause").agg(n=("mass", "size"), mass=("mass", "sum"), size=("mass", "mean"), used=("used", "mean")).reindex(order)
    g["share_n"], g["share_m"] = g.n / g.n.sum(), g.mass / g.mass.sum()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True, gridspec_kw=dict(width_ratios=[1.4, 1, 1]))
    y = np.arange(len(order))[::-1]
    hl = [c == "help toward the ball" for c in order]
    axes[0].barh(y + 0.18, g.share_n, 0.36, color=GREY, label="share of holes")
    axes[0].barh(y - 0.18, g.share_m, 0.36, color=[OURS if h else "#8f8f8f" for h in hl], label="share of hole size")
    for yi, a, b in zip(y, g.share_n, g.share_m):
        axes[0].text(b + 0.01, yi - 0.18, f"{b:.0%}", va="center", fontsize=8.5)
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].set_title("Where holes come from")
    axes[1].barh(y, g["size"], color=[OURS if h else "#8f8f8f" for h in hl])
    axes[1].set_title("Mean hole size (ft²·pts)")
    for yi, v in zip(y, g["size"]):
        axes[1].text(v + 1, yi, f"{v:.0f}", va="center", fontsize=8.5)
    axes[2].barh(y, g["used"], color=[OURS if h else "#8f8f8f" for h in hl])
    for yi, v in zip(y, g["used"]):
        axes[2].text(v + 0.002, yi, f"{v:.1%}", va="center", fontsize=8.5)
    axes[2].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[2].set_title("Ball goes there before it closes")
    axes[0].set_yticks(y, [lab[c] for c in order])
    fig.suptitle("Help defense leaves over half of all hole space; its holes are twice the size of a beaten on-ball defender's",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ Figure 5: Q1 skip pass
def fig_passes():
    P = pd.read_parquet(OUT_DIR / "passes.parquet")
    bins = ["<12 ft", "12-20 ft", "20-30 ft", ">30 ft\n(skip)"]
    P["bin"] = pd.cut(P["distance"], [0, 12, 20, 30, 200], labels=bins)
    g = P.assign(dA=P.A_catch - P.A_release, gain=P.O_receiver - P.O_passer).groupby("bin", observed=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    x = np.arange(len(bins))
    c = ["#8f8f8f"] * 3 + [OURS]
    axes[0].bar(x, g.dA.mean(), color=c)
    axes[0].axhline(0, color=INK, lw=0.8)
    axes[0].set_title("Team space during the pass ↓")
    axes[0].set_ylabel("change in team space A")
    axes[1].bar(x, g.gain.mean(), color=c)
    axes[1].set_title("Openness delivered to the receiver ↑")
    axes[1].set_ylabel("receiver minus passer (pts)")
    axes[2].bar(x, g.assist_opp.mean(), color=c)
    axes[2].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[2].set_title("Becomes an assist opportunity ↑")
    for a in axes:
        a.set_xticks(x, bins, fontsize=9)
    fig.suptitle("The skip pass spends team space to buy an open shooter", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ Figure 6: coverages
def fig_coverages(d):
    col = "prob_emp_A_tau0.5__delta"
    null = d.loc[d.kind == "null", col].mean()
    rng = np.random.default_rng(0)
    pk, ob = d[d.kind == "pick"], d[d.kind == "off_ball_screen"]
    rows = [("Ball screen: handler's defender", None, None),
            ("  fights over", pk, pk.bhrDefType == "over"), ("  switches", pk, pk.bhrDefType == "switch"), ("  goes under", pk, pk.bhrDefType == "under"),
            ("Ball screen: screener's defender", None, None),
            ("  shows", pk, pk.scrDefType == "show"), ("  drops", pk, pk.scrDefType == "soft"),
            ("Ball screen: location", None, None),
            ("  step-up", pk, pk.locationType == "stepUp"), ("  middle", pk, pk.locationType == "middle"), ("  wing", pk, pk.locationType == "wing"),
            ("Off-ball screen: cutter's defender", None, None),
            ("  trails", ob, ob.cutterDefType == "trail"), ("  whips through", ob, ob.cutterDefType == "whip")]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    y = len(rows)
    yt, yl = [], []
    for lab, df, m in rows:
        y -= 1
        yt.append(y)
        yl.append(lab)
        if df is None:
            continue
        x = df.loc[m, col].dropna().values
        bs = [rng.choice(x, len(x)).mean() for _ in range(1000)]
        e, lo, hi = x.mean() - null, np.percentile(bs, 2.5) - null, np.percentile(bs, 97.5) - null
        ax.plot([lo, hi], [y, y], color=OURS, lw=2.2, solid_capstyle="round")
        ax.scatter([e], [y], color=OURS, s=40, zorder=3)
        ax.text(hi + 1.5, y, f"{e:+.0f}  (n={len(x)})", va="center", fontsize=8.5, color="#444")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(yt, yl, fontsize=9)
    for t in ax.get_yticklabels():
        if not t.get_text().startswith("  "):
            t.set_fontweight("bold")
    ax.set_xlabel("space conceded to the offense vs. no action (95% bootstrap CI)")
    ax.set_xlim(-12, 90)
    ax.set_title("One currency for every coverage call", fontsize=12)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ Table: ablations
def ablation_table():
    t = pd.read_csv(OUT_DIR / "robustness_summary.csv").set_index("variant")
    rows = [("reference", "Reference model"),
            ("perturb_positions_1", "Positions resampled from SkillCorner's stated error"),
            ("no_extrap_inflation", "No extra error for extrapolated players"),
            ("sigma0_x2", "Decision noise ×2"), ("sigma0_half", "Decision noise ×½"),
            ("vmax_17", "Top speed 17 ft/s (−15%)"), ("amax_14", "Acceleration 14 ft/s² (−30%)"),
            ("reaction_0", "No reaction time"), ("tau_0.3", "Threshold τ = 0.3"), ("tau_0.7", "Threshold τ = 0.7"),
            ("grid_2ft_geom", "2 ft grid (parametric value)"), ("value_geom", "Parametric value map, not empirical"),
            ("model_kin", "Kinematic control, no uncertainty"), ("model_vor", "Euclidean Voronoi control")]
    out = pd.DataFrame([dict(Change=lab, **{"corr(ΔA) with reference": t.loc[k, "r_delta"], "action ranking (Spearman)": t.loc[k, "spearman_kind_ranking"],
                                            "same sign": t.loc[k, "sign_agreement"]}) for k, lab in rows]).set_index("Change")
    return out.style.format("{:.2f}").background_gradient(cmap="Purples_r", vmin=0.3, vmax=1.0, axis=None).set_caption(
        "Table 2. Ablations on 1,010 event windows. Nothing the tracking or the movement constants could plausibly get wrong moves the results; "
        "changing the control model does.")


def headline_table(d):
    kinds = ["pick", "drive", "off_ball_screen", "handoff", "isolation", "pass", "closeout"]
    t = pd.DataFrame({
        "n": d.groupby("kind").size(),
        "ΔA vs. no action": _excess(d, "prob_emp_A_tau0.5"),
        "…of which empty holes": _excess(d, "prob_emp_A_hole"),
        "…of which open players": _excess(d, "prob_emp_A_occ"),
        "P(ΔA > 0)": d.groupby("kind")["prob_emp_A_tau0.5__delta"].apply(lambda s: (s.dropna() > 0).mean()),
    }).reindex(kinds)
    t.index = [KIND[k] for k in kinds]
    return t.style.format({"n": "{:,.0f}", "ΔA vs. no action": "{:+.1f}", "…of which empty holes": "{:+.1f}",
                           "…of which open players": "{:+.1f}", "P(ΔA > 0)": "{:.2f}"}).bar(
        subset=["ΔA vs. no action"], align=0, color=["#f3b6b1", "#d6c2ee"]).set_caption(
        "Table 1. Change in exploitable space in the 1.5 s after each action, relative to random moments with no action.")
