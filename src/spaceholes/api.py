"""One-call entry point: the exploitable-space field for any frame of any SkillCorner ACB game."""

from functools import lru_cache

import numpy as np
import pandas as pd

from .config import GAME_IDS, GRID_Q
from .control import control_probabilistic
from .io import attack_frame_positions, attack_frame_velocity, build_frame_context, load_events, load_tracking
from .value import fit_empirical_value


@lru_cache(maxsize=4)
def _game(game_id):
    tr, ev = load_tracking(game_id), load_events(game_id)
    return tr, ev, build_frame_context(tr, ev)


@lru_cache(maxsize=16)
def value_map(game_id):
    """Open-shot value V(q), fitted on the other games of the release (leave-one-game-out)."""
    others = pd.concat([load_events(g)["shots"] for g in GAME_IDS if g != game_id], ignore_index=True)
    v, _ = fit_empirical_value(others, bandwidth=5.0, prior_weight=4.0)
    return v


def frame_field(game_id, frame, tau=0.5, occupied_radius=5.0):
    """Compute the field at one tracking frame (25 fps frameIdx) of a live possession.

    Returns a dict with C (P(offense first)), V (open-shot value), H = C*V (all flat over GRID_Q, reshape with
    spaceholes.field.to_grid), A (exploitable space), A_holes (the part more than `occupied_radius` ft from every
    attacker), the attack-frame positions, and the grid. Data download from SkillCorner's GitHub on first use.
    """
    tr, ev, ctx = _game(game_id)
    r = tr.row_of_frame()[frame]
    if r < 0 or ctx.off_is_home[r] < 0:
        raise ValueError(f"frame {frame} is not a live frame with a team in possession")
    pos = attack_frame_positions(tr, ctx, [r])
    ov, dv = attack_frame_velocity(tr, ctx, [r])
    C = control_probabilistic(pos["off_xy"], ov, pos["off_pe"], pos["off_det"], pos["def_xy"], dv, pos["def_pe"], pos["def_det"])[0]
    V = value_map(game_id)
    H = C * V
    above = np.maximum(H - tau, 0)
    empty = np.linalg.norm(GRID_Q[None] - pos["off_xy"][0][:, None], axis=-1).min(0) >= occupied_radius
    return dict(C=C, V=V, H=H, A=float(above.sum()), A_holes=float((above * empty).sum()), positions=pos, grid=GRID_Q)
