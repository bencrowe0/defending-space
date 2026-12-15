"""Player roles from tracking: Hadi Sotudeh's position maps, read per match and per state (out of possession, each
SkillCorner phase of play).

Method from Hadi Sotudeh, "Positional Player Scouting with Tracking Data" (SkillCorner x PySport Analytics Cup 1.0,
research track, 2025; https://github.com/hadisotudeh/analytics_cup_research, MIT licence). It is reimplemented here
after Ben's own viewer `pitchside` (`football/positions.py`), which reimplemented it first; nothing is imported from
either. Per in-play frame and team, goalkeeper left out:

- a 5 x 5 grid is laid over the team's ten outfield players, from its deepest to its highest player and from its widest
  on the right to its widest on the left. Depth rows are weighted 0.5 / 1 / 1 / 1 / 0.5 (B, D, M, A, F), so one player
  far out of line can't stretch the middle rows; width is five equal lanes;
- the cell a player is in names his place in the shape at that moment (`CELL`);
- a position map is the share of a player's frames in each cell, per match and state: `all`, `out` (his team without
  the ball), `in`, and each SkillCorner phase (the team's own: its in-possession phase when the phase is its
  possession, its out-of-possession phase otherwise);
- templates: the pooled map of every player-match with the same SkillCorner starting role and at least
  `MIN_TEMPLATE_FRAMES` in that state;
- a player-match takes the nearest template's role by Hellinger distance.

Changes from the original (as pitchside, 16 Nov 2026): smoothed positions; maps keep their seen share; templates can
be built leaving a match out (`out_of_sample`). SkillCorner's role labels are tagged by hand by the video supplier
(Sotudeh's talk), so agreement with them is a sanity check, not accuracy.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import cleaning, data

VERSION = "1"
CACHE = Path(__file__).resolve().parents[2] / ".cache" / "derived" / f"roles_v{VERSION}"

V_WEIGHTS = np.array([0.5, 1.0, 1.0, 1.0, 0.5])
V_EDGES = np.concatenate(([0.0], np.cumsum(V_WEIGHTS) / V_WEIGHTS.sum()))
V_LEVELS = ["B", "D", "M", "A", "F"]
# CELL[v][h]: rows deep -> high, lanes right -> left (facing the opponent's goal, +y is left)
CELL = [["RB", "RCB", "CB", "LCB", "LB"],
        ["RWB", "RDM", "DM", "LDM", "LWB"],
        ["RM", "RCM", "CM", "LCM", "LM"],
        ["RW", "RAM", "AM", "LAM", "LW"],
        ["RF", "RCF", "CF", "LCF", "LF"]]
CELLS = [c for row in CELL for c in row]
CELL_ROW = {c: v for v, row in enumerate(CELL) for c in row}

MIN_TEMPLATE_FRAMES = 3000     # 5 minutes in that state, for a player-match to shape a template
TEMPLATE_EXCLUDE = {"SUB", "GK"}
SLOT_LABEL = {"LM": "LCM", "RM": "RCM"}   # SkillCorner's LM/RM are central midfielders
OUT_PHASES = ["high_block", "medium_block", "low_block", "defending_direct", "defending_quick_break",
              "defending_transition", "chaotic", "defending_set_play"]
BLOCKS = ["high_block", "medium_block", "low_block"]


# -- frame level ----------------------------------------------------------------------------------------------------
def grid_cells(rel_x: np.ndarray, rel_y: np.ndarray) -> np.ndarray:
    """Cell names for positions scaled 0-1 within the team (0 = deepest / rightmost)."""
    v = np.clip(np.searchsorted(V_EDGES, rel_x, side="right") - 1, 0, 4)
    h = np.clip((rel_y * 5).astype(int), 0, 4)
    return np.asarray(CELLS, dtype=object)[v * 5 + h]


def lineup(meta: dict) -> pd.DataFrame:
    """match.json's players: id, team, SkillCorner role acronym, goalkeeper flag, start frame (NaN = didn't play)."""
    rows = []
    for p in meta["players"]:
        role = p.get("player_role") or {}
        total = (p.get("playing_time") or {}).get("total") or {}
        rows.append({"player_id": int(p["id"]), "team_id": int(p["team_id"]), "role_sc": role.get("acronym"),
                     "is_gk": role.get("name") == "Goalkeeper", "start_frame": total.get("start_frame"),
                     "end_frame": total.get("end_frame")})
    return pd.DataFrame(rows)


def directions(meta: dict) -> dict[tuple[int, int], int]:
    """(team_id, period) -> +1 when the team attacks towards +x, else -1."""
    home, away = int(meta["home_team"]["id"]), int(meta["away_team"]["id"])
    sides = list(meta.get("home_team_side") or [None, None]) + [None, None]
    out = {}
    for period, side in ((1, sides[0]), (2, sides[1])):
        d = 1 if side == "left_to_right" else -1
        out[(home, period)], out[(away, period)] = d, -d
    return out


def frame_phases(frames: np.ndarray, phases: pd.DataFrame) -> pd.DataFrame:
    """For each frame, the SkillCorner phase containing it (the latest starting at or before it, if it hasn't ended):
    phase index, team in possession and both phase types (NaN outside every phase)."""
    ph = phases.sort_values("frame_start").reset_index(drop=True)
    i = np.searchsorted(ph.frame_start.to_numpy(), frames, side="right") - 1
    ok = (i >= 0) & (frames <= ph.frame_end.to_numpy()[np.clip(i, 0, None)])
    j = np.clip(i, 0, None)
    out = pd.DataFrame({
        "phase_id": np.where(ok, ph["index"].to_numpy()[j], np.nan),
        "phase_team": np.where(ok, ph.team_in_possession_id.to_numpy()[j], np.nan),
        "phase_in": np.where(ok, ph.team_in_possession_phase_type.to_numpy()[j].astype(object), None),
        "phase_out": np.where(ok, ph.team_out_of_possession_phase_type.to_numpy()[j].astype(object), None)})
    return out


def match_frames(match_id: int, m: cleaning.Match | None = None) -> pd.DataFrame:
    """Every outfield player in every in-play frame (SkillCorner's possession group set), in his team's attacking frame:
    frame, period, player_id, team_id, x, y, detected, in_poss, phase (the team's own), rx, ry (0-1 within the team at
    that frame), cell."""
    m = m or cleaning.load_clean(match_id)
    meta = m.meta
    home, away = int(meta["home_team"]["id"]), int(meta["away_team"]["id"])
    lu = lineup(meta)
    fr = m.frames[["frame", "possession_group"]].copy()
    fr["poss_team"] = fr.possession_group.map({"home team": home, "away team": away})
    fr = fr[fr.poss_team.notna()]
    ph = frame_phases(fr.frame.to_numpy(), data.phases_of_play(match_id))
    fr = pd.concat([fr.reset_index(drop=True), ph], axis=1)
    p = m.players[["frame", "period", "player_id", "x_s", "y_s", "is_detected"]].dropna(subset=["x_s", "y_s"])
    p = p.merge(lu[~lu.is_gk][["player_id", "team_id"]], on="player_id", how="inner")
    p = p.merge(fr, on="frame", how="inner")
    dirs = directions(meta)
    d = np.array([dirs[(t, per)] for t, per in zip(p.team_id, p.period)])
    p["x"], p["y"] = p.x_s.to_numpy() * d, p.y_s.to_numpy() * d
    p["detected"] = p.is_detected.astype(bool)
    p["in_poss"] = p.poss_team.to_numpy() == p.team_id.to_numpy()
    own = p.phase_team.to_numpy() == p.team_id.to_numpy()
    p["phase"] = np.where(p.phase_id.isna(), None, np.where(own, p.phase_in, p.phase_out))
    g = p.groupby(["frame", "team_id"])
    lo_x, hi_x = g.x.transform("min"), g.x.transform("max")
    lo_y, hi_y = g.y.transform("min"), g.y.transform("max")
    p["rx"] = (p.x - lo_x) / (hi_x - lo_x + 1e-9)
    p["ry"] = (p.y - lo_y) / (hi_y - lo_y + 1e-9)
    p["cell"] = grid_cells(p.rx.to_numpy(), p.ry.to_numpy())
    p["match_id"] = int(match_id)
    return p[["match_id", "frame", "period", "player_id", "team_id", "x", "y", "detected", "in_poss", "phase",
              "phase_id", "poss_team", "rx", "ry", "cell"]]


# -- cached tables --------------------------------------------------------------------------------------------------
def _build_counts() -> tuple[pd.DataFrame, pd.DataFrame]:
    cells, lus = [], []
    for mid in data.matches().match_id:
        m = cleaning.load_clean(int(mid))
        f = match_frames(int(mid), m)
        f["phase"] = f.phase.fillna("none")
        f["seen"] = f.detected.astype(int)
        cells.append(f.groupby(["match_id", "team_id", "player_id", "in_poss", "phase", "cell"], observed=True)
                     .agg(n=("frame", "size"), seen=("seen", "sum")).reset_index())
        lus.append(lineup(m.meta).assign(match_id=int(mid)))
    return pd.concat(cells, ignore_index=True), pd.concat(lus, ignore_index=True)


def cell_counts() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(frames per match, team, player, in possession, phase, cell with seen frames; lineups of every match), built
    once and cached in `.cache/derived/`."""
    cp, lp = CACHE / "cells.parquet", CACHE / "lineups.parquet"
    if not (cp.exists() and lp.exists()):
        CACHE.mkdir(parents=True, exist_ok=True)
        c, lu = _build_counts()
        c.to_parquet(cp, index=False)
        lu.to_parquet(lp, index=False)
    return pd.read_parquet(cp), pd.read_parquet(lp)


# -- maps, templates, assignment ------------------------------------------------------------------------------------
def state_maps(cells: pd.DataFrame, keys=("match_id", "team_id", "player_id")) -> pd.DataFrame:
    """Frames per cell for every `keys` group and state ('all', 'in', 'out', each phase): one row per (keys, state),
    a column per cell, plus `n` (frames) and `seen`."""
    keys = list(keys)
    parts = [cells.assign(state="all"),
             cells.assign(state=np.where(cells.in_poss, "in", "out")),
             cells[cells.phase != "none"].assign(state=cells.phase)]
    long = pd.concat(parts, ignore_index=True)
    g = long.groupby(keys + ["state", "cell"], observed=True)[["n", "seen"]].sum().reset_index()
    wide = g.pivot_table(index=keys + ["state"], columns="cell", values="n", fill_value=0, aggfunc="sum")
    wide = wide.reindex(columns=CELLS, fill_value=0)
    tot = g.groupby(keys + ["state"])[["n", "seen"]].sum()
    return wide.join(tot).reset_index()


def shares(maps: pd.DataFrame) -> np.ndarray:
    a = maps[CELLS].to_numpy(dtype=float)
    return a / np.clip(a.sum(axis=1, keepdims=True), 1, None)


def hellinger(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hellinger distance between each row of p (n x 25) and each row of q (k x 25): 0 identical, 1 disjoint."""
    s = np.sqrt(p) @ np.sqrt(q).T
    return np.sqrt(np.clip(1.0 - s, 0.0, None))


def player_match_maps() -> pd.DataFrame:
    """`state_maps` per player-match, with his SkillCorner starting role (players who played only)."""
    cells, lu = cell_counts()
    maps = state_maps(cells)
    lu = lu[lu.start_frame.notna()][["match_id", "player_id", "role_sc"]].rename(columns={"role_sc": "role"})
    return maps.merge(lu, on=["match_id", "player_id"], how="left")


def templates(pmm: pd.DataFrame, exclude_match: int | None = None) -> pd.DataFrame:
    """Pooled map per (state, SkillCorner role) over player-matches with that role and enough frames in the state."""
    t = pmm[~pmm.role.isin(TEMPLATE_EXCLUDE) & pmm.role.notna() & (pmm.n >= MIN_TEMPLATE_FRAMES)]
    if exclude_match is not None:
        t = t[t.match_id != exclude_match]
    g = t.groupby(["state", "role"])
    out = g[CELLS].sum()
    out[CELLS] = shares(out)
    out["players"] = g.size()
    return out.reset_index()


def assign(maps: pd.DataFrame, tmpl: pd.DataFrame) -> pd.DataFrame:
    """Each row of `maps` gets the nearest template role of its state (`best`, `dist`) and the runner-up."""
    out = []
    for state, part in maps.groupby("state"):
        t = tmpl[tmpl.state == state]
        if t.empty:
            continue
        d = hellinger(shares(part), t[CELLS].to_numpy(dtype=float))
        order = np.argsort(d, axis=1)
        roles = t.role.to_numpy()
        rows = np.arange(len(part))
        out.append(pd.DataFrame({"best": roles[order[:, 0]], "dist": d[rows, order[:, 0]],
                                 "second": roles[order[:, 1]] if d.shape[1] > 1 else None,
                                 "dist2": d[rows, order[:, 1]] if d.shape[1] > 1 else np.nan}, index=part.index))
    return maps.join(pd.concat(out)) if out else maps.assign(best=None, dist=np.nan, second=None, dist2=np.nan)


def assigned() -> pd.DataFrame:
    """Every player-match map in every state with its role (templates from all matches), relabelled (LM -> LCM)."""
    p = CACHE / "assigned.parquet"
    if not p.exists():
        pmm = player_match_maps()
        a = assign(pmm, templates(pmm))
        a.to_parquet(p, index=False)
    a = pd.read_parquet(p)
    a["role_used"] = a.best.map(lambda r: SLOT_LABEL.get(r, r) if isinstance(r, str) else r)
    return a


def out_of_sample(states=("all", "out") + tuple(BLOCKS)) -> pd.DataFrame:
    """Per state: how often a player-match's role with templates built without his match equals his in-sample role
    (player-matches with at least MIN_TEMPLATE_FRAMES in the state)."""
    pmm = player_match_maps()
    pmm = pmm[pmm.state.isin(states)]
    full = assign(pmm, templates(pmm))
    oos = pd.concat(assign(part, templates(pmm, exclude_match=int(mid))) for mid, part in pmm.groupby("match_id"))
    j = full[["match_id", "player_id", "state", "n", "best"]].merge(
        oos[["match_id", "player_id", "state", "best"]], on=["match_id", "player_id", "state"], suffixes=("", "_oos"))
    j = j[j.n >= MIN_TEMPLATE_FRAMES]
    return j.groupby("state").apply(lambda g: pd.Series({"player_matches": len(g),
                                                          "same_role": (g.best == g.best_oos).mean()}),
                                    include_groups=False).reset_index()


# -- the roles used for lines -----------------------------------------------------------------------------------------
PHASE_MIN_FRAMES = 3000        # a block-phase role needs 5 minutes in that phase
OUT_MIN_FRAMES = 1200          # an out-of-possession role needs 2 minutes without the ball
DEEP_ROWS = [c for c in CELLS if CELL_ROW[c] <= 2]     # grid rows B, D, M


def role_table() -> pd.DataFrame:
    """Per player-match and state ('out' and each block phase): the role to use there and the share of his frames in
    grid rows B, D or M (`deep_share`). The fallback order is the block phase's own role (>= PHASE_MIN_FRAMES), else
    the out-of-possession role (>= OUT_MIN_FRAMES), else the whole-match role. `source` says which was used."""
    a = assigned()
    a = a[a.best.notna()].copy()
    a["deep_share"] = a[DEEP_ROWS].sum(axis=1) / a.n.clip(lower=1)
    keep = ["match_id", "team_id", "player_id", "role_used", "n", "deep_share"]
    by = {s: a[a.state == s][keep].set_index(["match_id", "team_id", "player_id"]) for s in ["all", "out"] + BLOCKS}
    base = by["all"].index
    rows = []
    for state in ["out"] + BLOCKS:
        t = pd.DataFrame(index=base)
        own = by[state].reindex(base)
        out = by["out"].reindex(base)
        alls = by["all"].reindex(base)
        use_own = own.n >= (PHASE_MIN_FRAMES if state != "out" else OUT_MIN_FRAMES)
        use_out = ~use_own & (out.n >= OUT_MIN_FRAMES)
        t["role"] = np.where(use_own, own.role_used, np.where(use_out, out.role_used, alls.role_used))
        t["deep_share"] = np.where(use_own, own.deep_share, np.where(use_out, out.deep_share, alls.deep_share))
        t["source"] = np.where(use_own, state, np.where(use_out, "out", "all"))
        t["frames_in_state"] = own.n.fillna(0).astype(int)
        rows.append(t.reset_index().assign(state=state))
    return pd.concat(rows, ignore_index=True)
