"""Idea P, second pass: exploitable space while a defending block changes structure (definitions fixed before results:
exploration.md, "Second pass definitions").

Ben's question (27 Nov): where do gaps open while a team moves between structures (a block-stage change, a player
moving between lines), which of them can the attack exploit, and how should they be mitigated (next pass).

- Value grid: Gaussian-kernel mean of the track xG (v3) in the 10 s after every reception in the 20 matches, at the
  reception's location; leave-one-match-out.
- Reach: time to intercept with a reaction time and a top speed, after Spearman (2018) "Beyond expected goals" and
  the simple model in Friends of Tracking's LaurieOnTracking (Laurie Shaw); both numbers are stated assumptions.
- Exploitable value (EV) of a frame: value summed over the cells an attacker reaches first.
- Lines: idea A's role-based ones (role templates after Sotudeh's position maps, `ac2.roles`), via J's
  `match_players`. Credits in CREDITS.md.
Only data loaded through ac2.data / ac2.cleaning (competition rule).

    python ideas/P_openings/second_pass.py receptions     (value-grid inputs, all matches)
    python ideas/P_openings/second_pass.py build [match_id ...]
    python ideas/P_openings/second_pass.py analyse
Writes output/sp_*.parquet, output/sp_maps_<match>.npz, output/sp_summary.txt and figures.
"""
from __future__ import annotations

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "J_step_or_drop"))
from build_responses import match_players                       # noqa: E402
from ac2 import cleaning, data, roles, shape, xg                 # noqa: E402
from ac2 import lines as L                                       # noqa: E402

OUT = HERE / "output"
FPS, STEP = 10, 5                       # sample every 5th frame: 2 fps
CELL, H_MAX, Y_HALF = 2.0, 106.0, 34.0
BW = 5.0                                # m: value kernel bandwidth
REACT, VMAX = 0.7, 5.0                  # s, m/s: reach assumptions
OFFSIDE_TOL = 1.0
WIDE_Y = 20.0
BLOCKS = ("high_block", "medium_block", "low_block")
BOX_DEPTH, BOX_HALF = 16.5, 20.16
OUT_WIN, NEXT_WIN = 100, 30             # frames: 10 s danger, 3 s next reception
T1_PRE, T1_POST = 30, 60                # frames kept clear of T1 for "settled"; curves -3 .. +6 s
T2_PRE, T2_POST = 20, 60
WINDOW = 30                             # frames: the 0-3 s transition window
MID_BAND, SPAN_PAD, STEP_UP = 3.0, 5.0, 8.0
COVER = 5.0
WIDE_ROLES = {"LW", "RW"}

HS = np.arange(CELL / 2, H_MAX, CELL)
YS = np.arange(-Y_HALF + CELL / 2, Y_HALF, CELL)
GH, GY = np.meshgrid(HS, YS, indexing="xy")              # (ny, nx)
CELLS = np.column_stack([GH.ravel(), GY.ravel()])        # (n, 2): h, y


def cell_index(h, y):
    i = np.clip(((np.asarray(h) - 0) / CELL).astype(int), 0, len(HS) - 1)
    j = np.clip(((np.asarray(y) + Y_HALF) / CELL).astype(int), 0, len(YS) - 1)
    return j * len(HS) + i


def ball_zone(h, y):
    return int(np.clip(h // 10, 0, 10)) * 5 + int(np.clip((y + Y_HALF) // 13.6, 0, 4))


# ------------------------------------------------------------------------------------------------ value grid
def match_receptions(args):
    mid, shots = args
    m = cleaning.load_clean(mid)
    meta = m.meta
    home, away = int(meta["home_team"]["id"]), int(meta["away_team"]["id"])
    rec = shape.receptions(m, {home: away, away: home}, roles.directions(meta), float(meta["pitch_length"]),
                           shots[shots.match_id == mid])
    rec["match_id"] = mid
    return rec[["match_id", "event_id", "frame_start", "period", "team_id", "def_team", "rh", "ry", "xg10"]]


def build_receptions():
    shots = xg.shots_with_xg().astype({"match_id": "int64", "team_id": "int64", "frame_end": "int64",
                                       "period": "int64"})
    ids = [int(x) for x in data.matches().match_id]
    with Pool(4) as pool:
        parts = pool.map(match_receptions, [(i, shots) for i in ids])
    rec = pd.concat(parts, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rec.to_parquet(OUT / "sp_receptions.parquet", index=False)
    print(f"{len(rec):,} receptions; mean xg10 {rec.xg10.mean():.4f}")


def value_grids() -> dict[int, np.ndarray]:
    """Leave-one-match-out kernel value grids (flattened like CELLS), one per match."""
    rec = pd.read_parquet(OUT / "sp_receptions.parquet").dropna(subset=["rh", "ry"])
    sw, sx = {}, {}
    for mid, g in rec.groupby("match_id"):
        d2 = (CELLS[:, None, 0] - g.rh.to_numpy()[None]) ** 2 + (CELLS[:, None, 1] - g.ry.to_numpy()[None]) ** 2
        w = np.exp(-d2 / (2 * BW ** 2))
        sw[mid], sx[mid] = w.sum(1), w @ g.xg10.to_numpy()
    tw, tx = sum(sw.values()), sum(sx.values())
    return {int(mid): (tx - sx[mid]) / np.maximum(tw - sw[mid], 1e-9) for mid in sw}


# ------------------------------------------------------------------------------------------------ events
def t1_changes(mid: int, other: dict) -> pd.DataFrame:
    ph = data.phases_of_play(mid).sort_values(["period", "frame_start"]).reset_index(drop=True)
    rows = []
    for (_, a), (_, b) in zip(ph.iloc[:-1].iterrows(), ph.iloc[1:].iterrows()):
        if (a.period == b.period and a.team_in_possession_id == b.team_in_possession_id
                and abs(b.frame_start - a.frame_end) <= 5
                and a.team_out_of_possession_phase_type in BLOCKS and b.team_out_of_possession_phase_type in BLOCKS
                and a.team_out_of_possession_phase_type != b.team_out_of_possession_phase_type):
            rows.append({"match_id": mid, "team_id": other[int(a.team_in_possession_id)], "period": int(b.period),
                         "t": int(b.frame_start), "kind": f"{a.team_out_of_possession_phase_type.split('_')[0]}->"
                                                          f"{b.team_out_of_possession_phase_type.split('_')[0]}"})
    return pd.DataFrame(rows)


def t2_moves(mid: int, f: pd.DataFrame) -> pd.DataFrame:
    """Players moving between lines, from sampled settled-block defending frames."""
    d = f[(~f.in_poss) & f.phase.isin(BLOCKS) & (f.frame % STEP == 0)].copy()
    back = d[d.line == "back"]
    bs = back.groupby(["frame", "team_id"]).agg(bh=("h", "mean"), bsum=("h", "sum"), bn=("h", "size"),
                                                ylo=("y", "min"), yhi=("y", "max")).reset_index()
    d = d.merge(bs, on=["frame", "team_id"], how="inner")
    in_band = ((d.h - d.bh).abs() <= MID_BAND) & (d.y >= d.ylo - SPAN_PAD) & (d.y <= d.yhi + SPAN_PAD)
    rest = (d.bsum - d.h) / (d.bn - 1).clip(lower=1)
    d["state"] = np.select([d.role.isin(WIDE_ROLES) & in_band,
                            (d.line == "mid") & ~d.role.isin(WIDE_ROLES) & in_band,
                            (d.line == "back") & (d.bn >= 3) & (d.h - rest >= STEP_UP)],
                           ["wide drop", "mid drop", "back step"], "")
    rows = []
    for (pid, per), g in d.sort_values("frame").groupby(["player_id", "period"]):
        fr, st = g.frame.to_numpy(), g.state.to_numpy()
        for k in range(4, len(fr) - 1):
            if st[k] and st[k + 1] == st[k] and fr[k + 1] - fr[k] == STEP and fr[k] - fr[k - 4] == 4 * STEP \
                    and not any(st[k - 4:k] == st[k]):
                rows.append({"match_id": mid, "team_id": int(g.team_id.iloc[0]), "period": int(per),
                             "t": int(fr[k]), "kind": st[k], "player_id": int(pid), "role": g.role.iloc[k]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ frames
def arrival(P: np.ndarray, V: np.ndarray) -> np.ndarray:
    """(n_cells, n_players) arrival times."""
    Q = P + V * REACT
    return REACT + np.hypot(CELLS[:, None, 0] - Q[None, :, 0], CELLS[:, None, 1] - Q[None, :, 1]) / VMAX


def match_frames_ev(args):
    mid, rt, shots, value = args
    f, balls, dirs, length, period_end, m = match_players(mid, rt)
    meta = m.meta
    home, away = int(meta["home_team"]["id"]), int(meta["away_team"]["id"])
    other = {home: away, away: home}
    on_pitch = CELLS[:, 0] <= length
    val = np.where(on_pitch, value, 0.0)
    t1 = t1_changes(mid, other)
    t2 = t2_moves(mid, f)
    # goalkeepers, in their own team's frame
    lu = roles.lineup(meta)
    gk = m.players.merge(lu[lu.is_gk][["player_id", "team_id"]], on="player_id")
    gk = gk[gk.frame % STEP == 0][["frame", "period", "player_id", "team_id", "x_s", "y_s", "vx", "vy", "is_detected"]]
    gk = gk.dropna(subset=["x_s", "y_s"])
    gk_by = {(int(r.frame), int(r.team_id)): r for r in gk.itertuples()}
    fs = f[f.frame % STEP == 0]
    by_frame = {k: g for k, g in fs.groupby("frame")}
    rec = pd.read_parquet(OUT / "sp_receptions.parquet", filters=[("match_id", "==", mid)])
    rec = rec.dropna(subset=["rh", "ry"]).astype({"frame_start": "int64", "team_id": "int64", "period": "int64"})
    sh = shots[shots.match_id == mid]
    # event windows per team
    ev_windows = {}
    for name, tab, pre, post in (("T1", t1, T1_PRE, T1_POST), ("T2", t2, T2_PRE, T2_POST)):
        for r in tab.itertuples() if len(tab) else []:
            ev_windows.setdefault(int(r.team_id), []).append((name, r.kind, int(r.period), int(r.t), pre, post))
    rows, owned_rows = [], []
    maps_sum, maps_n = {}, {}
    for fr, g in by_frame.items():
        teams = g.team_id.unique()
        if len(teams) != 2:
            continue
        att_rows = g[g.in_poss]
        if not len(att_rows):
            continue
        att = int(att_rows.team_id.iloc[0])
        team = other[att]
        de = g[g.team_id == team]
        if not len(de) or de.phase.iloc[0] not in BLOCKS:
            continue
        per = int(de.period.iloc[0])
        dsign = dirs[(team, per)]
        if fr not in balls.index or pd.isna(balls.at[fr, "ball_x"]):
            continue
        bh, by = balls.at[fr, "ball_x"] * dsign + length / 2, balls.at[fr, "ball_y"] * dsign
        P = de[["h", "y"]].to_numpy(float)
        V = np.nan_to_num(de[["vx", "vy"]].to_numpy(float))
        ids = de.player_id.to_numpy()
        k = gk_by.get((fr, team))
        if k is not None:
            P = np.vstack([P, [k.x_s * dsign + length / 2, k.y_s * dsign]])
            V = np.vstack([V, np.nan_to_num([k.vx * dsign, k.vy * dsign])])
            ids = np.append(ids, k.player_id)
        A = np.column_stack([length - att_rows.h.to_numpy(float), -att_rows.y.to_numpy(float)])
        AV = -np.nan_to_num(att_rows[["vx", "vy"]].to_numpy(float))
        deepest = de.h.min()
        onside = A[:, 0] >= min(bh, deepest) - OFFSIDE_TOL
        A, AV = A[onside], AV[onside]
        if not len(A):
            continue
        td, ta = arrival(P, V), arrival(A, AV)
        dmin, owner = td.min(1), td.argmin(1)
        own = (ta.min(1) < dmin) & on_pitch
        ev_c = val * own
        wide = np.abs(CELLS[:, 1]) > WIDE_Y
        row = {"match_id": mid, "frame": int(fr), "period": per, "team_id": team, "att_id": att,
               "phase": de.phase.iloc[0], "ball_h": float(bh), "ball_y": float(by), "bz": ball_zone(bh, by),
               "ev": float(ev_c.sum()), "ev_wide": float(ev_c[wide].sum()), "ev_central": float(ev_c[~wide].sum()),
               "own_area": float(own.sum() * CELL ** 2),
               "n_att_wide": int((np.abs(att_rows.y.to_numpy()) > WIDE_Y).sum()),
               "all_seen": bool(de.detected.all())}
        # transition labels
        lab, label = [], "other"
        near_t1 = near_t2 = False
        for name, kind, p_, t, pre, post in ev_windows.get(team, []):
            if p_ != per:
                continue
            if t - pre <= fr <= t + post:
                near_t1 |= name == "T1"
                near_t2 |= name == "T2"
            if 0 <= fr - t <= WINDOW:
                lab.append(f"{name}:{kind}")
        if lab:
            label = lab[-1]
        elif not (near_t1 or near_t2):
            label = f"S:{row['phase']}"
        row["group"] = label
        # outcomes
        row["xg_ok"] = bool(fr + OUT_WIN <= period_end.get(per, -1))
        s = sh[(sh.team_id == att) & (sh.period == per) & (sh.frame_end > fr) & (sh.frame_end <= fr + OUT_WIN)]
        row["xg_10s"], row["shot_10s"] = float(s.xg.sum()), bool(len(s))
        r_ = rec[(rec.team_id == att) & (rec.period == per) & (rec.frame_start > fr)]
        r10 = r_[r_.frame_start <= fr + OUT_WIN]
        row["box_10s"] = bool(((r10.rh <= BOX_DEPTH) & (r10.ry.abs() <= BOX_HALF)).any())
        r3 = r_[r_.frame_start <= fr + NEXT_WIN].sort_values("frame_start")
        if len(r3):
            ci = cell_index(r3.rh.iloc[0], r3.ry.iloc[0])
            top = np.quantile(val[own], 0.75) if own.any() else np.inf
            row["next_rec"], row["next_val"] = True, float(val[ci])
            row["used"] = bool(own[ci] and val[ci] >= top)
        else:
            row["next_rec"], row["next_val"], row["used"] = False, np.nan, False
        rows.append(row)
        # owned value per defender (T1 attribution) for frames near a T1 change
        if near_t1:
            ov = np.bincount(owner[~own & on_pitch], weights=val[~own & on_pitch], minlength=len(ids))
            for pid, v in zip(ids, ov):
                owned_rows.append((mid, int(fr), team, int(pid), float(v)))
        # maps
        key = (label, row["bz"])
        if label != "other":
            maps_sum[key] = maps_sum.get(key, 0) + own.astype(np.float32)
            maps_n[key] = maps_n.get(key, 0) + 1
    fr_df = pd.DataFrame(rows)
    # T2 cover and seen at the start
    if len(t2):
        fi = f.set_index(["frame", "player_id"])
        cov, seen_m, seen_c, vh, vy_ = [], [], [], [], []
        for r in t2.itertuples():
            try:
                h0, y0 = fi.loc[(r.t - 20, r.player_id), ["h", "y"]]
            except KeyError:
                cov.append(np.nan); seen_m.append(np.nan); seen_c.append(np.nan); vh.append(np.nan); vy_.append(np.nan)
                continue
            g = f[(f.frame == r.t) & (f.team_id == r.team_id) & (f.player_id != r.player_id)]
            dd = np.hypot(g.h - h0, g.y - y0)
            cov.append(bool((dd <= COVER).any()) if len(g) else np.nan)
            seen_c.append(bool(g.detected.iloc[int(np.argmin(dd.to_numpy()))]) if len(g) else np.nan)
            me = f[(f.frame == r.t) & (f.player_id == r.player_id)]
            seen_m.append(bool(me.detected.iloc[0]) if len(me) else np.nan)
            vh.append(float(h0)); vy_.append(float(y0))
        t2 = t2.assign(covered=cov, seen_mover=seen_m, seen_cover=seen_c, vac_h=vh, vac_y=vy_)
    np.savez_compressed(OUT / f"sp_maps_{mid}.npz",
                        keys=np.array([f"{k[0]}|{k[1]}" for k in maps_sum]),
                        sums=np.array(list(maps_sum.values())) if maps_sum else np.zeros((0, len(CELLS))),
                        n=np.array(list(maps_n.values())))
    owned = pd.DataFrame(owned_rows, columns=["match_id", "frame", "team_id", "player_id", "owned"])
    return fr_df, t1, t2, owned


def build(ids=None):
    t0 = time.time()
    rt = roles.role_table()[["match_id", "team_id", "player_id", "state", "role", "deep_share", "source"]]
    shots = xg.shots_with_xg().astype({"match_id": "int64", "team_id": "int64", "frame_end": "int64",
                                       "period": "int64"})
    grids = value_grids()
    mids = ids or [int(x) for x in data.matches().match_id]
    with Pool(min(4, len(mids))) as pool:
        parts = pool.map(match_frames_ev, [(m_, rt, shots, grids[m_]) for m_ in mids])
    tag = "" if not ids else "_test"
    names = ("frames", "t1", "t2", "owned")
    for i, nm in enumerate(names):
        pd.concat([p[i] for p in parts], ignore_index=True).to_parquet(OUT / f"sp_{nm}{tag}.parquet", index=False)
    fr = pd.concat([p[0] for p in parts])
    log = {"frames": len(fr), "groups": fr.group.str.split(":").str[0].value_counts().to_dict(),
           "T1 changes": int(sum(len(p[1]) for p in parts)), "T2 moves": int(sum(len(p[2]) for p in parts)),
           "data version": data.REF, "seconds": round(time.time() - t0)}
    text = "\n".join(f"{k}: {v}" for k, v in log.items())
    (OUT / f"sp_build_log{tag}.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    ids = [int(a) for a in sys.argv[2:]] or None
    if cmd == "receptions":
        build_receptions()
    elif cmd == "build":
        build(ids)
    elif cmd == "analyse":
        import second_pass_analyse
        second_pass_analyse.main()
    elif cmd == "checks":
        import second_pass_analyse
        second_pass_analyse.checks()
    elif cmd == "maps":
        import second_pass_analyse
        second_pass_analyse.maps_only()
