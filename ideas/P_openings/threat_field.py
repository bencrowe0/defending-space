"""Idea P, threat model: the success field P(pass succeeds) per 2 m cell for every 2 fps moment with an attacking
carrier (plan docs/plans/2026-11-27-threat-model.md, Task 5; design D1, D2). Moments: the second pass's frames
(`output/sp_frames.parquet`). Same code for design and test matches; which matches is the caller's choice, and the
fitted parts (`threat_C_coef.json`, `threat_S_coef.json`) come from the design matches only.

Credits: Spearman 2018 (structure, arrival times); Laurie Shaw's LaurieOnTracking (arrival times). Only data loaded
through ac2.data / ac2.cleaning.

    python ideas/P_openings/threat_field.py design      (the 6 design matches)
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from ac2 import cleaning, roles, threat

OUT = Path(__file__).resolve().parent / "output"
FIELD = OUT / "field"
CELL = 2.0
CARRIER = 2.0            # m: an attacker this close to the ball has it (design D1)
OFFSIDE_TOL = 1.0
# Offside line also takes the halfway line (an attacker in his own half can't be offside). Added 10 Dec 2026 (Ben:
# "fix the offside and halfway line thing and leave the earlier settings"); results before then were built without
# it (it changes 12 of 14,442 design moments, plan Findings 10 Dec) and the settings picked on them stand.
HALFWAY = os.environ.get("AC2_HALFWAY", "1") != "0"   # AC2_HALFWAY=0 rebuilds the design-side fields as frozen
                                                      # (scripts/run_entry.py); worker processes inherit it
# v1.1 added the reach guard (plan Q5); v1, whose fields v3 is built on, had none. AC2_REACH_GUARD=0 rebuilds
# v1's fields as stored (scripts/run_entry.py).
REACH_GUARD = os.environ.get("AC2_REACH_GUARD", "1") != "0"
FROZEN = "## Frozen settings v1.1"      # the test build needs this version's block (plan R4)


def cells_for(length: float) -> np.ndarray:
    """2 m cells in the defending team's frame (h from its goal line, y across): its half plus 10 m."""
    hs = np.arange(CELL / 2, length / 2 + 10, CELL)
    ys = np.arange(-34 + CELL / 2, 34, CELL)
    gh, gy = np.meshgrid(hs, ys)
    return np.column_stack([gh.ravel(), gy.ravel()])


def onside_of(x_da, line, ball_da, halfway=HALFWAY):
    """Onside mask for attackers at x_da (raw x times the attacking direction, so larger = nearer the goal they
    attack): level with or behind max(second-last defender `line`, the ball, and with `halfway` the halfway line at
    x = 0), with OFFSIDE_TOL. Shared by `moments` and v3 positioning's per-shape recompute."""
    return x_da <= max(line, ball_da, 0.0 if halfway else -np.inf) + OFFSIDE_TOL


def moments(mid, frames):
    """The scored moments of a match (design D1): an attacker within CARRIER m of the ball, >= 8 defenders and
    >= 3 outfield attackers, at least one onside receiver. Yields per moment: frame, the defending team's direction
    `dd`, the ball, defenders' and onside receivers' positions and velocities (raw pitch coordinates), and the
    match's cells in raw coordinates. Shared by v1/v1.1 (`match_field`) and v2 (`threat2_field.py`)."""
    m = cleaning.load_clean(mid)
    meta = m.meta
    length = float(meta["pitch_length"])
    dirs = roles.directions(meta)
    lu = roles.lineup(meta)
    gk = set(lu[lu.is_gk].player_id)
    pl = m.players[["frame", "player_id", "x_s", "y_s", "vx", "vy"]].dropna(subset=["x_s", "y_s"]) \
        .merge(lu[["player_id", "team_id"]], on="player_id")
    pl = pl[pl.frame.isin(set(frames.frame))]
    by = {f: g for f, g in pl.groupby("frame")}
    balls = m.frames.set_index("frame")[["ball_x", "ball_y"]]
    cells = cells_for(length)
    for r in frames.itertuples():
        fr, team, att, per = int(r.frame), int(r.team_id), int(r.att_id), int(r.period)
        g = by.get(fr)
        if g is None or fr not in balls.index or pd.isna(balls.at[fr, "ball_x"]):
            continue
        ball = np.array([balls.at[fr, "ball_x"], balls.at[fr, "ball_y"]])
        de = g[g.team_id == team]
        at = g[(g.team_id == att) & ~g.player_id.isin(gk)]
        if len(de) < 8 or len(at) < 3:
            continue
        PA = at[["x_s", "y_s"]].to_numpy(float)
        dball = np.hypot(PA[:, 0] - ball[0], PA[:, 1] - ball[1])
        if dball.min() > CARRIER:
            continue
        da = dirs[(att, per)]
        line = np.sort(de.x_s.to_numpy() * da)[-2]
        onside = onside_of(PA[:, 0] * da, line, ball[0] * da)
        onside[np.argmin(dball)] = False                   # the carrier doesn't pass to himself
        if not onside.any():
            continue
        dd = dirs[(team, per)]
        raw = np.column_stack([(cells[:, 0] - length / 2) * dd, cells[:, 1] * dd])
        yield {"frame": fr, "dd": dd, "ball": ball, "length": length, "width": float(meta["pitch_width"]),
               "cells": cells, "raw": raw,
               "def_ids": de.player_id.to_numpy(), "period": per, "team_id": team,
               "P_def": de[["x_s", "y_s"]].to_numpy(float), "V_def": np.nan_to_num(de[["vx", "vy"]].to_numpy(float)),
               "P_att": PA[onside], "V_att": np.nan_to_num(at[["vx", "vy"]].to_numpy(float))[onside],
               "P_car": PA[np.argmin(dball)],                   # the carrier (v2 carry layer, plan Q10)
               "V_car": np.nan_to_num(at[["vx", "vy"]].to_numpy(float))[np.argmin(dball)],
               # every outfield attacker, for recomputing onside when defenders move (v3 positioning, 5 Dec)
               "PA_all": PA, "VA_all": np.nan_to_num(at[["vx", "vy"]].to_numpy(float)),
               "car_i": int(np.argmin(dball)), "da": da}


def match_field(args):
    mid, frames = args
    t0 = time.time()
    coef_c = json.loads((OUT / "threat_C_coef.json").read_text(encoding="utf-8"))
    coef_s = json.loads((OUT / "threat_S_coef.json").read_text(encoding="utf-8"))
    keep, S, cells, length = [], [], None, None
    for mo in moments(mid, frames):
        s = threat.success_field(mo["P_def"], mo["V_def"], mo["P_att"], mo["V_att"], mo["ball"], mo["raw"],
                                 coef_c, coef_s,
                                 reach_slack=threat.REACH_SLACK if REACH_GUARD else None)   # v1.1 guard (plan Q5)
        keep.append(mo["frame"])
        S.append(s.astype(np.float16))
        cells, length = mo["cells"], mo["length"]
    if cells is None:                                      # no scored moment: the file still records the match's grid
        from ac2 import data
        length = float(data.metadata(mid)["pitch_length"])
        cells = cells_for(length)
    FIELD.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FIELD / f"{mid}.npz", frame=np.array(keep), S=np.array(S), cells=cells, length=length)
    return mid, len(keep), len(frames), time.time() - t0


def build(ids):
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    args = [(m, fr[fr.match_id == m][["frame", "team_id", "att_id", "period"]]) for m in ids]
    with Pool(min(4, len(ids))) as pool:
        for mid, n, tot, sec in pool.imap_unordered(match_field, args):
            print(f"{mid}: {n} of {tot} moments with a carrier scored, {sec:.0f} s", flush=True)


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "design":
        build(threat.design_ids())
    elif which == "test":
        threat.require_frozen(FROZEN)
        build(threat.test_ids())
