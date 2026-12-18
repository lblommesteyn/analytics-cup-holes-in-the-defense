"""Deeper questions on top of the exploitable-space field.

Q1  Do passes find holes?   Per-player openness O_p = max of H within 4 ft of the player.  At each
    pass release we compare the receiver's openness with the passer's and with the best other
    teammate's: does the ball go to the open man, and are skip passes credited once the field
    is read at the ball's destination instead of as a change in A?
Q2  Who leaves the holes, and why?  Each tracked hole (stage 8) is attributed to the defender who
    was nearest its birthplace one second earlier, and that defender's second is classified:
    guarding the ball, switching, helping toward the ball, standing still or moving elsewhere, and compared with the
    same classification of random defender-seconds (the base rate).
Q3  Does openness convert?  Shooter openness at release against the make, next to SkillCorner's
    own shotQuality.
"""

import numpy as np
import pandas as pd

from .config import CACHE_DIR, FPS, GRID_Q, OUT_DIR
from .io import attack_frame_positions, build_frame_context, load_events, load_game_data, load_tracking

OPEN_R = 4.0  # ft: a player's openness is the best H within this radius of him


def player_names(game_ids):
    names = {}
    for g in game_ids:
        gd = load_game_data(g)
        for side in ("homeTeam", "awayTeam"):
            for p in gd[side]["players"]:
                names[p["playerId"]] = f"{p.get('firstName', '')[:1]}. {p.get('lastName', '')}".strip()
    return names


def team_names(game_ids):
    out = {}
    for g in game_ids:
        gd = load_game_data(g)
        for side in ("homeTeam", "awayTeam"):
            out[gd[side]["teamId"]] = gd[side]["teamName"]
    return out


class GameField:
    """Stored 5 Hz control field of one game, times its leave-one-game-out value map."""

    def __init__(self, g):
        self.g = g
        self.tr = load_tracking(g)
        self.ev = load_events(g)
        self.ctx = build_frame_context(self.tr, self.ev)
        self.pf = pd.read_parquet(OUT_DIR / f"frames_{g}.parquet")
        z = np.load(CACHE_DIR / f"fields_{g}.npz")
        self.rows = z["rows"]
        self.C = z["prob"]
        self.V = np.load(CACHE_DIR / "value_maps_loo.npz")[str(g)].astype(np.float32)
        self.sample_frames = self.tr.frame[self.rows]
        ch = self.ev["chances"].reset_index()
        self.chance_index = dict(zip(ch["id"], ch["index"]))

    def sample_at(self, frame, tol=3):
        """Index of the stored sample nearest to `frame` (within tol frames) or -1."""
        i = np.searchsorted(self.sample_frames, frame)
        best, bd = -1, tol + 1
        for j in (i - 1, i):
            if 0 <= j < len(self.sample_frames):
                d = abs(int(self.sample_frames[j]) - int(frame))
                if d < bd:
                    best, bd = j, d
        return best

    def H(self, i):
        return self.C[i].astype(np.float32) * self.V

    def openness(self, i, xy):
        """Best H within OPEN_R of each point in xy (k,2)."""
        h = self.H(i)
        d = np.linalg.norm(GRID_Q[None, :, :] - np.asarray(xy)[:, None, :], axis=-1)
        return np.where(d <= OPEN_R, h[None, :], 0).max(1)

    def positions(self, sample_idx):
        return attack_frame_positions(self.tr, self.ctx, np.array([self.rows[sample_idx]]))


# ---------------------------------------------------------------- Q1 passes
def pass_table(gf: GameField):
    p = gf.ev["passes"]
    p = p[(p["complete"] == True) & (p["backcourt"] != True) & (p["inbounds"] != True)]  # noqa: E712
    recs = []
    for _, r in p.iterrows():
        i = gf.sample_at(int(r["startFrame"]))
        j = gf.sample_at(int(r["endFrame"])) if np.isfinite(r["endFrame"]) else -1
        if i < 0:
            continue
        pos = gf.positions(i)
        ids = pos["off_id"][0]
        if r["passerId"] not in ids or r["receiverId"] not in ids:
            continue
        O = gf.openness(i, pos["off_xy"][0])
        k_p, k_r = int(np.flatnonzero(ids == r["passerId"])[0]), int(np.flatnonzero(ids == r["receiverId"])[0])
        others = [k for k in range(5) if k not in (k_p, k_r)]
        ndd = np.linalg.norm(pos["def_xy"][0][:, None, :] - pos["off_xy"][0][None, :, :], axis=-1).min(0)
        rec = dict(game=gf.g, pass_id=r["id"], distance=r["distance"], assist_opp=bool(r["assistOpp"]),
                   led_to_shot=bool(r["ledToShot"]), O_passer=O[k_p], O_receiver=O[k_r], O_best_other=O[others].max(),
                   ndd_receiver=ndd[k_r], ndd_best_other=ndd[others].max(),
                   A_release=gf.pf["prob_emp_A_tau0.5"].values[i])
        if j >= 0:
            posj = gf.positions(j)
            idsj = posj["off_id"][0]
            if r["receiverId"] in idsj:
                kr = int(np.flatnonzero(idsj == r["receiverId"])[0])
                rec["O_receiver_catch"] = gf.openness(j, posj["off_xy"][0][[kr]])[0]
                rec["A_catch"] = gf.pf["prob_emp_A_tau0.5"].values[j]
        recs.append(rec)
    return pd.DataFrame(recs)


# ---------------------------------------------------------------- Q2 hole attribution
def matchup_lookup(ev):
    m = ev["matchups"]
    return {d: g[["startFrame", "endFrame", "offPlayerId"]].values for d, g in m.groupby("defPlayerId")}


def assigned(mlook, def_id, frame):
    a = mlook.get(def_id)
    if a is None:
        return -1
    hit = a[(a[:, 0] <= frame) & (a[:, 1] >= frame)]
    return int(hit[-1, 2]) if len(hit) else -1


CAUSES = ["guarding the ball", "switch", "helped toward the ball", "stood still", "moved elsewhere"]


def classify_second(tr, ctx, mlook, did, r0, r1, help_ft=3.0, still_ft=2.0):
    """What defender `did` did between live rows r0 and r1 (about 1 s apart), from his own movement only.

    guarding the ball: assigned (SkillCorner matchups) to the handler at r0;
    switch: his assignment changed between r0 and r1;
    helped toward the ball: he himself closed >= help_ft on where the ball WAS at r0 (so the ball moving to him doesn't count);
    stood still: he moved < still_ft;  moved elsewhere: anything else.
    Returns (cause, k0, k1) or None if he isn't on the floor at both rows.
    """
    p0 = attack_frame_positions(tr, ctx, np.array([r0]))
    p1 = attack_frame_positions(tr, ctx, np.array([r1]))
    if did not in p0["def_id"][0] or did not in p1["def_id"][0]:
        return None
    k0 = int(np.flatnonzero(p0["def_id"][0] == did)[0])
    k1 = int(np.flatnonzero(p1["def_id"][0] == did)[0])
    x0, x1, b0 = p0["def_xy"][0][k0], p1["def_xy"][0][k1], p0["ball"][0, :2]
    f0, f1 = int(tr.frame[r0]), int(tr.frame[r1])
    man0, man1 = assigned(mlook, did, f0), assigned(mlook, did, f1)
    if man0 >= 0 and man0 == int(ctx.handler_id[r0]):
        cause = "guarding the ball"
    elif man0 >= 0 and man1 >= 0 and man0 != man1:
        cause = "switch"
    elif np.linalg.norm(x0 - b0) - np.linalg.norm(x1 - b0) >= help_ft:
        cause = "helped toward the ball"
    elif np.linalg.norm(x1 - x0) < still_ft:
        cause = "stood still"
    else:
        cause = "moved elsewhere"
    return cause, p0, p1, k0, k1


def _trusted_rows(gf, rows):
    pos = attack_frame_positions(gf.tr, gf.ctx, np.asarray(rows))
    n_extrap = 10 - pos["off_det"].sum(1) - pos["def_det"].sum(1)
    pe = (pos["off_pe"].mean(1) + pos["def_pe"].mean(1)) / 2
    return (n_extrap <= 2) & (pe <= 4.0)


def attribute_holes(gf: GameField, holes: pd.DataFrame, lookback_s=1.0):
    """Attribute each hole (not born after a gap) to the defender nearest its birthplace lookback_s earlier."""
    tr, ctx = gf.tr, gf.ctx
    row_of = tr.row_of_frame()
    mlook = matchup_lookup(gf.ev)
    lb = int(round(lookback_s * FPS))
    recs = []
    hg = holes[(holes.game == gf.g) & (~holes.after_gap)]
    poss = gf.ev["possessions"]
    for _, h in hg.iterrows():
        f1 = int(h["birth_frame"])
        f0 = f1 - lb
        if f0 < 0 or f0 >= len(row_of) or row_of[f0] < 0 or row_of[f1] < 0:
            continue
        r0, r1 = int(row_of[f0]), int(row_of[f1])
        if ctx.chance_idx[r0] != h["chance"] or not _trusted_rows(gf, [r0, r1]).all():
            continue
        c = np.array([h["birth_x"], h["birth_y"]])
        p0 = attack_frame_positions(tr, ctx, np.array([r0]))
        d0 = np.linalg.norm(p0["def_xy"][0] - c, axis=1)
        did = int(p0["def_id"][0][int(d0.argmin())])
        out = classify_second(tr, ctx, mlook, did, r0, r1)
        if out is None:
            continue
        cause, p0, p1, k0, k1 = out
        def_team = int(poss["defTeamId"].values[ctx.possession_idx[r0]]) if ctx.possession_idx[r0] >= 0 else -1
        recs.append(dict(game=gf.g, period=int(tr.period[r1]), birth_frame=f1, chance=int(h["chance"]), x=c[0], y=c[1],
                         def_id=did, def_team=def_team, cause=cause, dist_before=float(d0.min()),
                         dist_after=float(np.linalg.norm(p1["def_xy"][0][k1] - c)),
                         moved=float(np.linalg.norm(p1["def_xy"][0][k1] - p0["def_xy"][0][k0])),
                         mass=h["max_mass"], lifetime_s=h["lifetime_s"], used=bool(h["used"])))
    return pd.DataFrame(recs)


def base_rate_seconds(gf: GameField, n=1500, seed=0, lookback_s=1.0):
    """The same classification for random (defender, second) windows on trusted half-court samples: the base rate."""
    tr, ctx = gf.tr, gf.ctx
    row_of = tr.row_of_frame()
    mlook = matchup_lookup(gf.ev)
    rng = np.random.default_rng(seed + gf.g)
    lb = int(round(lookback_s * FPS))
    recs = []
    for r1 in rng.choice(gf.rows, size=min(n, len(gf.rows)), replace=False):
        f0 = int(tr.frame[r1]) - lb
        if f0 < 0 or row_of[f0] < 0:
            continue
        r0 = int(row_of[f0])
        if ctx.chance_idx[r0] != ctx.chance_idx[r1] or ctx.chance_idx[r0] < 0 or not _trusted_rows(gf, [r0, r1]).all():
            continue
        p0 = attack_frame_positions(tr, ctx, np.array([r0]))
        did = int(p0["def_id"][0][int(rng.integers(5))])
        out = classify_second(tr, ctx, mlook, did, r0, int(r1))
        if out is not None:
            recs.append(dict(game=gf.g, cause=out[0]))
    return pd.DataFrame(recs)


def defender_exposure(gf: GameField):
    """Half-court 5 Hz samples each defender was on the floor for (denominator for rates)."""
    pos = attack_frame_positions(gf.tr, gf.ctx, gf.rows)
    half = np.repeat((gf.tr.period[gf.rows] >= 3).astype(int), 5)
    d = pd.DataFrame({"def_id": pos["def_id"].ravel(), "half": half})
    return d.groupby(["def_id", "half"]).size().rename("samples").reset_index()


# ---------------------------------------------------------------- Q3 shots
def shot_table(gf: GameField):
    s = gf.ev["shots"]
    recs = []
    for _, r in s.iterrows():
        i = gf.sample_at(int(r["startFrame"]) - 5, tol=5)  # 0.2 s before release: the space the shooter had
        if i < 0:
            continue
        pos = gf.positions(i)
        ids = pos["off_id"][0]
        if r["shooterId"] not in ids:
            continue
        k = int(np.flatnonzero(ids == r["shooterId"])[0])
        O = gf.openness(i, pos["off_xy"][0][[k]])[0]
        recs.append(dict(game=gf.g, shot_id=r["id"], made=r["outcome"] == True, three=bool(r["three"]),  # noqa: E712
                         shot_quality=r["shotQuality"], contest=r["contestLevel"], closest_def=r["closestDefDist"],
                         O_shooter=O, A_pre=gf.pf["prob_emp_A_tau0.5"].values[i]))
    return pd.DataFrame(recs)
