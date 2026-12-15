"""Idea J, first pass: how the back line responds when a run in behind starts (definitions: exploration.md).

One row per run in behind (idea A's run table, `ideas/A_runs_behind/output/cache/*_runs.pkl`, built by A's
`build_moments.py`): the context at the run's start (t0) from that table, the back line's response over the next
second, and what followed (track xG in the next 10 s, the run received).

The back line is A's role-based one (role templates after Sotudeh's position maps, `ac2.roles`; credits in
CREDITS.md), rebuilt here exactly as A's `build_moments.match_tables` does so the same players are followed through
the window. Only data loaded through ac2.data / ac2.cleaning (competition rule).

    python ideas/J_step_or_drop/build_responses.py [match_id ...]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ac2 import cleaning, data, roles, xg
from ac2 import lines as L

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
A_CACHE = HERE.parent / "A_runs_behind" / "output" / "cache"

FPS = 10
W_MAIN = 10            # frames: the 1.0 s response window (t0 .. t0 + 10, 11 frames)
W_SENS = (5, 20)       # 0.5 s and 2.0 s
XG_FRAMES = 100        # 10 s
DROP, STEP_UP = -0.5, 0.5   # m/s: response classes
PRESSED = 4.0          # m: nearest defender to the carrier
CARRIER_MAX = 3.0      # m: ball within this of the nearest attacker = he has it (A's rule)
BLOCKS = ("high_block", "medium_block", "low_block")


def a_runs() -> pd.DataFrame:
    """A's run table, every match (the newest cache file per match)."""
    files = sorted(A_CACHE.glob("*_runs.pkl"))
    if not files:
        raise SystemExit("idea A's run cache is empty: run ideas/A_runs_behind/build_moments.py first")
    by_match = {}
    for f in files:                      # file names: <match>_<key>_runs.pkl; keep the newest per match
        mid = int(f.name.split("_")[0])
        if mid not in by_match or f.stat().st_mtime > by_match[mid].stat().st_mtime:
            by_match[mid] = f
    return pd.concat([pd.read_pickle(f) for f in by_match.values()], ignore_index=True)


def match_players(mid: int, rt: pd.DataFrame):
    """Every outfield player-frame in play with height from his own goal (h), forward velocity in his team's attacking
    direction (vx; + = up the pitch), the speed flag, and his line from the role in use (A's rule)."""
    m = cleaning.load_clean(mid)
    meta = m.meta
    length = float(meta["pitch_length"])
    dirs = roles.directions(meta)
    f = roles.match_frames(mid, m)
    v = m.players[["frame", "player_id", "vx", "vy", "qc_speed_high"]]
    f = f.merge(v, on=["frame", "player_id"], how="left")
    dsign = np.array([dirs[(int(t_), int(p_))] for t_, p_ in zip(f.team_id, f.period)])
    f["vx"], f["vy"] = f.vx.to_numpy() * dsign, f.vy.to_numpy() * dsign
    f["yy"] = f.y
    f["state"] = np.where(f.phase.isin(roles.BLOCKS), f.phase, "out")
    f = f.merge(rt, on=["match_id", "team_id", "player_id", "state"], how="left")
    f["line"] = [L.line_of(r, s) if isinstance(r, str) else None for r, s in zip(f.role, f.deep_share)]
    f["h"] = f.x + length / 2
    balls = m.frames.set_index("frame")[["ball_x", "ball_y", "period", "possession_group"]]
    period_end = m.frames.groupby("period").frame.max().to_dict()
    return f, balls, dirs, length, period_end, m


def responses(mid: int, runs: pd.DataFrame, rt: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    f, balls, dirs, length, period_end, _ = match_players(mid, rt)
    f = f.set_index(["frame", "player_id"]).sort_index()
    t0_rows = {k: g for k, g in f.reset_index().groupby(["frame", "team_id"])}
    sh = shots[shots.match_id == mid]
    out = []
    for r in runs.itertuples():
        t0, team, per = int(r.frame_start), int(r.team_id), int(r.period)
        row = {"event_id": r.event_id}
        g = t0_rows.get((t0, team))
        back = g[g.line == "back"] if g is not None else None
        row["j_b_n"] = 0 if back is None else len(back)
        if back is not None and len(back):
            ids = back.player_id.to_numpy()
            h0 = back.h.to_numpy()
            for w in (W_MAIN,) + W_SENS:
                idx = pd.MultiIndex.from_product([range(t0, t0 + w + 1), ids], names=["frame", "player_id"])
                win = f.reindex(idx)
                ok = win.vx.notna() & ~win.qc_speed_high.fillna(False).astype(bool)
                row[f"v_line_{w}"] = float(win.vx[ok].mean()) if ok.any() else np.nan
                row[f"v_n_{w}"] = int(ok.sum())
                if w == W_MAIN:
                    end = win.xs(t0 + w, level="frame").reindex(ids)
                    row["d_offside"] = (float(np.nanmin(end.h.to_numpy()) - h0.min())
                                        if end.h.notna().any() else np.nan)
                    row["d_mean_h"] = (float(np.nanmean(end.h.to_numpy()) - h0.mean())
                                       if end.h.notna().any() else np.nan)
            # the ball at t0 + 1 s against the t0 line (pass already beat it)
            fb = t0 + W_MAIN
            if fb in balls.index and pd.notna(balls.at[fb, "ball_x"]):
                bh = balls.at[fb, "ball_x"] * dirs[(team, per)] + length / 2
                row["ball_behind_1s"] = bool(bh < h0.mean())
            else:
                row["ball_behind_1s"] = np.nan
        # outcomes: the attacking team's shots in the next 10 s, same period, window inside the period
        row["xg_ok"] = bool(t0 + XG_FRAMES <= period_end.get(per, -1))
        s = sh[(sh.team_id == int(r.attacking_team_id)) & (sh.period == per)
               & (sh.frame_end > t0) & (sh.frame_end <= t0 + XG_FRAMES)]
        row["xg_10s"] = float(s.xg.sum())
        row["shot_10s"] = bool(len(s))
        out.append(row)
    return pd.DataFrame(out)


def classify(d: pd.DataFrame) -> pd.DataFrame:
    v = d[f"v_line_{W_MAIN}"]
    d["response"] = np.select([v <= DROP, v >= STEP_UP], ["drop", "step up"], "hold")
    d.loc[v.isna(), "response"] = None
    d["ball_state"] = np.select([d.carrier_ball > CARRIER_MAX, d.pressure < PRESSED], ["no carrier", "pressured"],
                                "open")
    d.loc[d.carrier_ball.isna() | d.pressure.isna(), "ball_state"] = None
    d["follows_principle"] = (((d.ball_state == "open") & (d.response == "drop"))
                              | ((d.ball_state == "pressured") & d.response.isin(["hold", "step up"])))
    d["primary"] = (d.phase.isin(BLOCKS) & d.b_n.isin([4, 5]) & (d.ball_to_back > 0) & d.response.notna()
                    & d.xg_ok)
    return d


def main(ids=None):
    t_start = time.time()
    runs = a_runs()
    if ids:
        runs = runs[runs.match_id.isin(ids)]
    rt = roles.role_table()[["match_id", "team_id", "player_id", "state", "role", "deep_share", "source"]]
    shots = xg.shots_with_xg()           # track model (v3), fitted on the 20 matches' own shots
    shots = shots.astype({"match_id": "int64", "team_id": "int64", "frame_end": "int64", "period": "int64"})
    parts = []
    for mid, g in runs.groupby("match_id"):
        t = time.time()
        parts.append(g.merge(responses(int(mid), g, rt, shots), on="event_id", how="left", validate="one_to_one"))
        print(f"{mid}: {len(g)} runs, {time.time() - t:.0f} s", flush=True)
    d = classify(pd.concat(parts, ignore_index=True))
    OUT.mkdir(parents=True, exist_ok=True)
    name = "responses.parquet" if not ids else "responses_test.parquet"
    d.to_parquet(OUT / name, index=False)
    log = {
        "runs in behind (A's table)": len(d),
        "back line found at t0 (same count as A's b_n)": int((d.j_b_n == d.b_n).sum()),
        "settled block": int(d.phase.isin(BLOCKS).sum()),
        "and back 4 or 5": int((d.phase.isin(BLOCKS) & d.b_n.isin([4, 5])).sum()),
        "and ball in front of the line": int((d.phase.isin(BLOCKS) & d.b_n.isin([4, 5]) & (d.ball_to_back > 0)).sum()),
        "primary (also a response and the 10 s window inside the period)": int(d.primary.sum()),
        "data version": data.REF,
        "seconds": round(time.time() - t_start),
    }
    text = "\n".join(f"{k}: {v}" for k, v in log.items())
    (OUT / ("build_log.txt" if not ids else "build_log_test.txt")).write_text(text + "\n", encoding="utf-8",
                                                                             newline="\n")
    print(text)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or None)
