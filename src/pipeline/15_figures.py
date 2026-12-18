"""Stage 15: the notebook / README figure set (one claim per figure) and the README's two-panel results figure."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spaceholes import figures as F  # noqa: E402
from spaceholes import report  # noqa: E402
from spaceholes.config import FIG_DIR  # noqa: E402

HERO = (188630, 24725 + 35)  # the hero drive, 1.4 s after it starts

d = report.load_deltas()
out = {
    "fig1_model.png": lambda: F.fig_model(*HERO),
    "fig2_actions_vs_baselines.png": lambda: F.fig_actions_vs_baselines(d),
    "fig3_prediction.png": F.fig_prediction,
    "fig4_who_leaves_holes.png": F.fig_who_leaves,
    "fig5_skip_pass.png": F.fig_passes,
    "fig6_coverages.png": lambda: F.fig_coverages(d),
}
for name, make in out.items():
    fig = make()
    fig.savefig(FIG_DIR / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(name)

# README Figure 2: two panels stacked (actions vs baselines; where holes come from)
ims = [Image.open(FIG_DIR / n).convert("RGB") for n in ("fig2_actions_vs_baselines.png", "fig4_who_leaves_holes.png")]
w = max(i.width for i in ims)
ims = [i.resize((w, int(i.height * w / i.width))) for i in ims]
canvas = Image.new("RGB", (w, sum(i.height for i in ims) + 30), "white")
y = 0
for i in ims:
    canvas.paste(i, (0, y))
    y += i.height + 30
canvas.save(FIG_DIR / "readme_results.png", optimize=True)
print("readme_results.png")
