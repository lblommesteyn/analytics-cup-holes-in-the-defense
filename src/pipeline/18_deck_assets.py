"""Stage 18: assets for the video deck (written to cache/deck/, not committed).

Title-free, higher-resolution possession animations (the drive, a pick opening a hole, a closeout repairing one) and
the four model panels as separate dark images, so the deck can build the model one step at a time.
"""

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from spaceholes.config import CACHE_DIR, GRID_Q, GX, GY  # noqa: E402
from spaceholes.control import control_probabilistic  # noqa: E402
from spaceholes.field import to_grid  # noqa: E402
from spaceholes.io import attack_frame_positions, attack_frame_velocity, build_frame_context, load_events, load_tracking  # noqa: E402
from spaceholes.viz import plot_field  # noqa: E402

spec = importlib.util.spec_from_file_location("social", HERE / "09_social_media.py")
social = importlib.util.module_from_spec(spec)
spec.loader.exec_module(social)

OUT = CACHE_DIR / "deck"
OUT.mkdir(parents=True, exist_ok=True)
BG = social.BG
which = sys.argv[1:] or ["drive", "pick", "closeout", "panels"]

if "drive" in which:
    social.render(188630, 24725, 2.0, 4.0, "drive", title="", event_label="the drive", hole_xy=(0, 0), dpi=130, out_dir=OUT, still_t=1.4)
if "pick" in which:
    social.render(188630, 91657, 1.5, 3.5, "pick", title="", event_label="the screen", hole_xy=(0, 0), dpi=130, out_dir=OUT, still_t=1.0)
if "closeout" in which:
    social.render(179612, 83057, 1.5, 3.0, "closeout", title="", event_label="the closeout", hole_xy=(0, 0), dpi=130, out_dir=OUT, still_t=1.2)

if "panels" in which:
    g, f = 188630, 24725 + 35
    tr, ev = load_tracking(g), load_events(g)
    ctx = build_frame_context(tr, ev)
    r = tr.row_of_frame()[f]
    pos = attack_frame_positions(tr, ctx, [r])
    ov, dv = attack_frame_velocity(tr, ctx, [r])
    V = np.load(CACHE_DIR / "value_maps_loo.npz")[str(g)]
    C = control_probabilistic(pos["off_xy"], ov, pos["off_pe"], pos["off_det"], pos["def_xy"], dv, pos["def_pe"], pos["def_det"])[0]
    H = C * V
    near = np.linalg.norm(GRID_Q[None] - pos["off_xy"][0][:, None], axis=-1).min(0) < 5
    off, de, ball = pos["off_xy"][0], pos["def_xy"][0], pos["ball"][0]
    h = np.flatnonzero(pos["off_id"][0] == ctx.handler_id[r])

    def players(ax, vel=False, rings=False):
        if rings:
            for x, y in off:
                ax.add_patch(plt.Circle((x, y), 5, fill=False, ec="white", lw=1, ls=":", alpha=0.8, zorder=4))
        if vel:
            ax.quiver(off[:, 0], off[:, 1], ov[0][:, 0], ov[0][:, 1], color=social.OFF, scale=90, width=0.006, zorder=4)
            ax.quiver(de[:, 0], de[:, 1], dv[0][:, 0], dv[0][:, 1], color=social.DEF, scale=90, width=0.006, zorder=4)
        ax.scatter(off[:, 0], off[:, 1], s=260, c=social.OFF, ec="white", lw=1.6, zorder=5)
        ax.scatter(de[:, 0], de[:, 1], s=260, c=social.DEF, ec="white", lw=1.6, zorder=5)
        ax.scatter([ball[0]], [ball[1]], s=110, c=social.BALL, ec="black", zorder=6)
        if len(h):
            ax.scatter([off[h[0], 0]], [off[h[0], 1]], s=700, facecolors="none", ec="#ffe66d", lw=2.6, zorder=6)

    def save(name, draw):
        fig = plt.figure(figsize=(6, 6.4), facecolor=BG, dpi=160)
        ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
        ax.set_facecolor(BG)
        draw(ax)
        for sp in ax.spines.values():
            sp.set_visible(False)
        fig.savefig(OUT / name, facecolor=BG)
        plt.close(fig)
        print(name)

    save("panel1_tracking.png", lambda ax: (plot_field(ax, np.zeros_like(V), vmax=1), players(ax, vel=True)))
    save("panel2_control.png", lambda ax: (plot_field(ax, C, vmax=1, cmap="RdBu"), players(ax)))
    save("panel3_value.png", lambda ax: plot_field(ax, V, vmax=1.5, cmap="viridis"))

    def p4(ax):
        plot_field(ax, H, vmax=1.2)
        ax.contourf(GX, GY, to_grid(np.where((H > 0.5) & ~near, 1.0, 0.0)), levels=[0.5, 1.5], colors="none", hatches=["///"])
        ax.contour(GX, GY, to_grid(H), levels=[0.5], colors="white", linewidths=1.2)
        players(ax, rings=True)

    save("panel4_holes.png", p4)
