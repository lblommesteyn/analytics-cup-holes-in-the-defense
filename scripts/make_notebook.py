"""Build submission.ipynb from the cells below (prose + code). Run, then execute the notebook."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md(open(ROOT / "scripts" / "notebook_text" / "00_intro.md").read())
code("""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display
pd.set_option("display.precision", 3)

from spaceholes.config import GAME_IDS, OUT_DIR, FIG_DIR
from spaceholes import report

# The full pipeline (scripts/01-13) takes about 10 minutes per game on one core and writes the result
# tables in results/. This notebook reads those tables. Set RUN_PIPELINE = True to rebuild everything
# from SkillCorner's public GitHub release (downloaded on first use; nothing large is stored here).
RUN_PIPELINE = False
if RUN_PIPELINE:
    import subprocess
    for s in ["01_compute_fields", "01b_value_maps", "02_event_analysis", "03_validation", "07_action_values",
              "08_hole_lifetimes", "12_deeper_questions", "05_case_studies", "06_figures", "13_slim_results"]:
        subprocess.run([sys.executable, f"scripts/{s}.py"], check=True)
""")
md(open(ROOT / "scripts" / "notebook_text" / "01_model.md").read())
code("""
# The model on one live frame, computed from the raw tracking (downloads one game, ~35 MB, on first run).
from spaceholes.io import load_tracking, load_events, build_frame_context, attack_frame_positions, attack_frame_velocity
from spaceholes.control import control_voronoi, control_probabilistic
from spaceholes.value import fit_empirical_value
from spaceholes.viz import plot_field, plot_players

g = 114243
tr, ev = load_tracking(g), load_events(g)
ctx = build_frame_context(tr, ev)
others = pd.concat([load_events(o)["shots"] for o in GAME_IDS if o != g], ignore_index=True)
V, _ = fit_empirical_value(others, bandwidth=5.0, prior_weight=4.0)   # open-shot value, other nine games

rof = tr.row_of_frame()                                     # an on-ball screen in the half court; look 1 s after it
rows = [rof[f + 25] for f in ev["picks"]["frame"].astype(int) if f + 25 < len(rof)]
r = [x for x in rows if x >= 0 and ctx.in_frontcourt[x] and ctx.off_is_home[x] >= 0][40]
pos = attack_frame_positions(tr, ctx, [r]); ov, dv = attack_frame_velocity(tr, ctx, [r])
C_vor = control_voronoi(pos["off_xy"], pos["def_xy"])[0]
C_prob = control_probabilistic(pos["off_xy"], ov, pos["off_pe"], pos["off_det"], pos["def_xy"], dv, pos["def_pe"], pos["def_det"])[0]
H = C_prob * V
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for a, f, t, cm, vm in ((ax[0], C_vor, "Euclidean Voronoi control", "RdBu", 1), (ax[1], C_prob, "Probabilistic control $C_O$", "RdBu", 1),
                        (ax[2], H, f"$H = C_O V$;  A = {np.maximum(H - 0.5, 0).sum():.0f}", "magma", 1.2)):
    plot_field(a, f, vmax=vm, cmap=cm); plot_players(a, pos["off_xy"][0], pos["def_xy"][0], pos["ball"][0], ov[0], dv[0], occupancy_radius=5 if a is ax[2] else None)
    a.set_title(t, fontsize=10)
plt.tight_layout(); plt.show()
""")
md(open(ROOT / "scripts" / "notebook_text" / "02_actions.md").read())
code("""
d = report.load_deltas()
report.action_table(d)
""")
md(open(ROOT / "scripts" / "notebook_text" / "03_baselines.md").read())
code("""
display(report.baseline_table(d))
report.plot_event_curves(); plt.tight_layout(); plt.show()
""")
md(open(ROOT / "scripts" / "notebook_text" / "04_coverages.md").read())
code("""
report.coverage_table(d)
""")
md(open(ROOT / "scripts" / "notebook_text" / "05_prediction.md").read())
code("""
v = report.validation_table("logit")
v[["ball_only", "baseline", "baseline+voronoi", "baseline+kinematic", "baseline+prob"]]
""")
md(open(ROOT / "scripts" / "notebook_text" / "06_q1_passes.md").read())
code("""
display(report.q1_table())
display(Image(str(FIG_DIR / "fig_q1_passes.png"), width=800))
""")
md(open(ROOT / "scripts" / "notebook_text" / "07_q2_who.md").read())
code("""
display(report.q2_table())
display(Image(str(FIG_DIR / "fig_q2_causes.png"), width=520))
""")
md(open(ROOT / "scripts" / "notebook_text" / "08_q3_convert.md").read())
code("""
report.q3_table()
""")
md(open(ROOT / "scripts" / "notebook_text" / "09_robustness.md").read())
code("""
pd.read_csv(OUT_DIR / "robustness_summary.csv")
""")
md(open(ROOT / "scripts" / "notebook_text" / "10_limits.md").read())

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, ROOT / "submission.ipynb")
words = sum(len(c.source.split()) for c in cells if c.cell_type == "markdown")
print(f"submission.ipynb written; markdown words: {words}")
