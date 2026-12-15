"""Stage-2 diagnosis of the SkillCorner open data, per notes/data-cleaning.md and the cut-offs in qc/expectations.md.

Reads raw files only (tracking via data.tracking_raw, which keeps `is_detected`). Changes nothing.

Run from the project folder:  python scripts/diagnose.py
Writes qc/checksums.csv, qc/diagnosis_raw_by_match.csv, qc/diagnosis_raw.md (committed) and
output/backline_moments.csv (per-moment detail, gitignored).
"""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ac2 import data

ROOT = Path(__file__).resolve().parents[1]
QC, OUT = ROOT / "qc", ROOT / "output"
FPS = 10
SPEED_SOFT, SPEED_HARD = 10.0, 12.0  # m/s, unsmoothed step speed
PITCH_SOFT, PITCH_HARD = 2.0, 5.0  # m beyond touchline / goal line
SYNC_SOFT, SYNC_HARD = 3.0, 10.0  # m, event start vs tracked player position
SWAP_RADIUS = 1.5  # m
SPELL_SOFT_S = 10.0  # s unseen
WINDOW = 10  # frames either side (±1 s) for the back-line window check
DEFENDER_GROUPS = {"Central Defender", "Full Back"}


def to_md(df: pd.DataFrame) -> str:
    """Markdown table without the tabulate dependency."""
    df = df.reset_index()
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def roster(meta: dict) -> pd.DataFrame:
    return pd.DataFrame({
        "player_id": [p["id"] for p in meta["players"]],
        "trackable_object": [p["trackable_object"] for p in meta["players"]],
        "team_id": [p["team_id"] for p in meta["players"]],
        "group": [p["player_role"]["position_group"] for p in meta["players"]],
        "role": [p["player_role"]["name"] for p in meta["players"]],
        "goal": [p["goal"] for p in meta["players"]],
        "own_goal": [p["own_goal"] for p in meta["players"]],
    })


def add_steps(players: pd.DataFrame) -> pd.DataFrame:
    """Per player: step speed to the previous frame (if consecutive) and seconds since last seen in the current
    contiguous run of frames (a broadcast cut breaks the run: unknown before it)."""
    p = players.sort_values(["player_id", "frame"]).reset_index(drop=True)
    same = (p.player_id == p.player_id.shift()) & (p.frame - p.frame.shift() == 1)
    step = np.hypot(p.x - p.x.shift(), p.y - p.y.shift())
    p["speed"] = np.where(same, step * FPS, np.nan)
    p["px"], p["py"] = p.x.shift().where(same), p.y.shift().where(same)
    run = (~same).cumsum()  # contiguous run id
    seen_frame = p.frame.where(p.is_detected)
    last_seen = seen_frame.groupby(run).ffill()
    p["unseen_s"] = np.where(p.is_detected, 0.0, (p.frame - last_seen) / FPS)  # NaN: not seen since the run began
    # spell id for consecutive unseen frames within a run
    new_spell = p.is_detected | ~same
    p["spell"] = new_spell.cumsum()
    return p


def unseen_spells(p: pd.DataFrame) -> pd.Series:
    u = p[~p.is_detected]
    return u.groupby("spell").size() / FPS  # seconds per spell


def id_swaps(p: pd.DataFrame, team_of: dict) -> int:
    fast = p[p.speed > SPEED_HARD].copy()
    fast["team"] = fast.player_id.map(team_of)
    n = 0
    for (_, _), g in fast.groupby(["frame", "team"]):
        if len(g) < 2:
            continue
        rows = g[["x", "y", "px", "py"]].to_numpy()
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                a, b = rows[i], rows[j]
                if np.hypot(a[0] - b[2], a[1] - b[3]) < SWAP_RADIUS and np.hypot(b[0] - a[2], b[1] - a[3]) < SWAP_RADIUS:
                    n += 1
    return n


def backline(mid: int, ev: pd.DataFrame, p: pd.DataFrame, frames: pd.DataFrame, ros: pd.DataFrame,
             half_len: float) -> pd.DataFrame:
    """One row per moment (see qc/expectations.md): how many of the defending back four are seen."""
    team_of = dict(zip(ros.player_id, ros.team_id))
    group_of = dict(zip(ros.player_id, ros.group))
    gk = set(ros.player_id[ros.role == "Goalkeeper"])
    teams = set(ros.team_id)
    keep = ["event_id", "event_type", "event_subtype", "team_id", "attacking_side", "frame_start", "frame_end",
            "last_line_break", "second_last_line_break", "fully_extrapolated"]
    ev = ev[keep]
    pp = ev[ev.event_type == "player_possession"]
    moments = pd.concat([
        pp[pp.last_line_break == True].assign(kind="pass_breaks_last_line", moment_frame=lambda d: d.frame_end),  # noqa: E712
        pp[pp.second_last_line_break == True].assign(kind="pass_breaks_second_last_line", moment_frame=lambda d: d.frame_end),  # noqa: E712
        ev[(ev.event_type == "off_ball_run") & (ev.event_subtype == "behind")].assign(kind="run_in_behind", moment_frame=lambda d: d.frame_start),
    ])
    p = p.sort_values(["frame", "player_id"]).reset_index(drop=True)
    by_frame = {f: g for f, g in p.groupby("frame")}
    ball = frames.set_index("frame")[["ball_x", "ball_y"]]
    rows = []
    for _, m in moments.iterrows():
        f = int(m.moment_frame)
        attack = m.team_id
        defend = (teams - {attack}).pop()
        g = by_frame.get(f)
        base = {"match_id": mid, "event_id": m.event_id, "kind": m.kind, "frame": f}
        if g is None:
            rows.append({**base, "tracked": False})
            continue
        d = g[g.player_id.map(team_of).eq(defend) & ~g.player_id.isin(gk)].copy()
        sign = 1 if m.attacking_side == "left_to_right" else -1  # defending goal at +x when attack goes left to right
        d["depth"] = d.x * sign
        four = d.nlargest(4, "depth")
        role_defs = set(d.player_id[d.player_id.map(group_of).isin(DEFENDER_GROUPS)])
        by = ball.ball_y.get(f, np.nan)
        wide = four.sort_values("y")
        near, far = (wide.iloc[-1], wide.iloc[0]) if (by >= 0) else (wide.iloc[0], wide.iloc[-1])
        ids = set(four.player_id)
        win = [by_frame.get(k) for k in range(f - WINDOW, f + WINDOW + 1)]
        if all(w is not None for w in win):
            ww = pd.concat(win)
            ww = ww[ww.player_id.isin(ids)]
            win_ok = int(len(ww) == len(ids) * (2 * WINDOW + 1) and ww.is_detected.all())
        else:
            win_ok = np.nan
        unseen = four[~four.is_detected]
        rows.append({**base, "tracked": True, "n_seen": int(four.is_detected.sum()),
                     "window_all_seen": win_ok,
                     "near_wide_seen": bool(near.is_detected), "far_wide_seen": bool(far.is_detected),
                     "roles_agree": (len(role_defs) == 4) and (ids == role_defs),
                     "role_four_back": len(role_defs) == 4,
                     "unseen_s_max": unseen.unseen_s.max() if len(unseen) else 0.0,
                     "line_height_from_goal": half_len - four.depth.max() if len(four) else np.nan,
                     "fully_extrapolated": m.get("fully_extrapolated")})
    return pd.DataFrame(rows)


def _inside(px, py, c) -> np.ndarray:
    """Points inside the convex quadrilateral c (columns of data.CORNERS, perimeter order)."""
    xs = [c["x_top_left"], c["x_top_right"], c["x_bottom_right"], c["x_bottom_left"]]
    ys = [c["y_top_left"], c["y_top_right"], c["y_bottom_right"], c["y_bottom_left"]]
    signs = []
    for i in range(4):
        ax, ay, bx, by = xs[i], ys[i], xs[(i + 1) % 4], ys[(i + 1) % 4]
        signs.append(((bx - ax) * (py - ay) - (by - ay) * (px - ax)).to_numpy())
    s = np.vstack(signs)
    return (s >= 0).all(axis=0) | (s <= 0).all(axis=0)


def extra_checks(mid, meta, frames, p, ev, ros) -> dict:
    """Checks added after the football data-quality search (12 Nov 2026)."""
    from ac2 import cleaning

    out = {}
    # 1. is_detected vs the camera's projected view (every 5th frame with corners)
    fc = frames[frames.x_top_left.notna() & (frames.frame % 5 == 0)]
    j = p[["frame", "x", "y", "is_detected"]].merge(fc, on="frame")
    j["in_view"] = _inside(j.x, j.y, j)
    out["camera"] = j.groupby(["is_detected", "in_view"]).size().rename("n").reset_index()
    # 2. step at re-detection, by how long the player had been unseen (p sorted by player, frame)
    prev_unseen = p.unseen_s.shift()
    same = p.player_id.eq(p.player_id.shift()) & p.frame.diff().eq(1)
    step = np.hypot(p.x - p.px, p.y - p.py)
    prev_det = p.is_detected.shift(fill_value=True).astype(bool)
    redet = same & p.is_detected & ~prev_det
    normal = same & p.is_detected & prev_det
    bins = pd.cut(prev_unseen[redet], [0, 1, 5, 10, 30, 1e9], labels=["a <1 s", "b 1-5 s", "c 5-10 s", "d 10-30 s", "e >30 s"])
    out["redetect"] = pd.concat([pd.DataFrame({"unseen": bins.astype(str), "step": step[redet]}),
                                 pd.DataFrame({"unseen": "f seen before (normal step)", "step": step[normal]})])
    # 3. detection by distance to the ball and by role (missingness mechanism)
    b = frames[["frame", "ball_x", "ball_y"]]
    k = p[["frame", "player_id", "x", "y", "is_detected"]].merge(b, on="frame")
    k["dist"] = pd.cut(np.hypot(k.x - k.ball_x, k.y - k.ball_y), [0, 10, 20, 30, 40, 60, 200],
                       labels=["0-10", "10-20", "20-30", "30-40", "40-60", "60+"])
    grp = dict(zip(ros.player_id, np.where(ros.role == "Goalkeeper", "Goalkeeper", ros.group)))
    k["group"] = k.player_id.map(grp)
    out["by_dist"] = k.groupby("dist", observed=True).is_detected.agg(["sum", "size"]).reset_index()
    out["by_group"] = k.groupby("group").is_detected.agg(["sum", "size"]).reset_index()
    # 4. what fully_extrapolated means: against the tracked detection of the event's player during the event
    m = cleaning.Match(mid, meta, frames, p[["frame", "player_id", "is_detected"]].sort_values(["player_id", "frame"]),
                       ev.copy())
    cleaning.event_player_seen(m)
    e = m.events[m.events.fully_extrapolated.notna()]
    seen = pd.cut(e.player_seen_share, [-0.01, 0, 0.999, 1], labels=["never seen", "partly seen", "always seen"])
    out["fully_extrap"] = pd.crosstab(e.fully_extrapolated, seen).stack().rename("n").reset_index()
    # 5. SkillCorner's own matching flags (player possessions)
    pp = ev[ev.event_type == "player_possession"]
    cols = [c for c in ev.columns if c.startswith("is_") and c.endswith("_matched")]
    out["matched"] = pd.DataFrame({"column": cols, "true": [int((pp[c] == True).sum()) for c in cols],  # noqa: E712
                                   "false": [int((pp[c] == False).sum()) for c in cols],  # noqa: E712
                                   "missing": [int(pp[c].isna().sum()) for c in cols]})
    withp = frames[frames.n_players > 0]
    out["scalars"] = {"ball_detected_pct": 100 * (withp.ball_detected == True).mean(),  # noqa: E712
                      "ball_missing_pct": 100 * withp.ball_x.isna().mean(),
                      "frames_with_camera_view_pct": 100 * withp.x_top_left.notna().mean()}
    return out


def diagnose_match(mid: int) -> tuple[dict, pd.Series, pd.DataFrame, pd.DataFrame]:
    meta = data.metadata(mid)
    ros = roster(meta)
    team_of = dict(zip(ros.player_id, ros.team_id))
    frames, players = data.tracking_raw(mid)
    ev = data.dynamic_events(mid)
    p = add_steps(players)

    # structure: clock and frame continuity within each period
    fr = frames.sort_values("frame")
    same_period = fr.period == fr.period.shift()
    dframe = fr.frame.diff().where(same_period)
    dclock = fr.clock.diff().where(same_period)
    clock_bad = int(((dclock - dframe / FPS).abs() > 0.051).sum())
    p1_end = fr.clock[fr.period == 1].max()
    p2_start = fr.clock[fr.period == 2].min()

    hl, hw = meta["pitch_length"] / 2, meta["pitch_width"] / 2
    over = np.maximum(p.x.abs() - hl, p.y.abs() - hw)

    spells = unseen_spells(p)
    unseen_frames = (~p.is_detected).sum()
    long_share = spells[spells > SPELL_SOFT_S].sum() * FPS / max(unseen_frames, 1)

    # event-tracking sync for player possessions
    # Event coordinates are normalised so the team in possession attacks left to right; tracking isn't. Flip back.
    pp = ev[ev.event_type == "player_possession"][["event_id", "frame_start", "player_id", "x_start", "y_start",
                                                   "attacking_side"]].copy()
    flip = np.where(pp.attacking_side == "right_to_left", -1, 1)
    pp["x_start"], pp["y_start"] = pp.x_start * flip, pp.y_start * flip
    j = pp.merge(p[["frame", "player_id", "x", "y", "is_detected"]], left_on=["frame_start", "player_id"],
                 right_on=["frame", "player_id"], how="left")
    sync = np.hypot(j.x_start - j.x, j.y_start - j.y)

    # goals: metadata line-ups vs final score
    home, away = meta["home_team"]["id"], meta["away_team"]["id"]
    g = ros.groupby("team_id")[["goal", "own_goal"]].sum()
    goals_ok = (g.goal.get(home, 0) + g.own_goal.get(away, 0) == meta["home_team_score"]
                and g.goal.get(away, 0) + g.own_goal.get(home, 0) == meta["away_team_score"])

    row = {
        "match_id": mid,
        "pitch": f"{meta['pitch_length']}x{meta['pitch_width']}",
        "frame_gaps_in_period": int((dframe > 1).sum()),
        "clock_steps_off": clock_bad,
        "clock_p1_end_s": p1_end, "clock_p2_start_s": p2_start,
        "ids_match_metadata_id": bool(set(players.player_id) <= set(ros.player_id)),
        "ids_match_trackable_object": bool(set(players.player_id) <= set(ros.trackable_object)),
        "empty_frames_pct": 100 * (frames.n_players == 0).mean(),
        "players_detected_pct": 100 * p.is_detected.mean(),
        "off_pitch_soft": int((over > PITCH_SOFT).sum()), "off_pitch_hard": int((over > PITCH_HARD).sum()),
        "off_pitch_hard_unseen_pct": 100 * (~p.is_detected[over > PITCH_HARD]).mean() if (over > PITCH_HARD).any() else np.nan,
        "speed_soft": int((p.speed > SPEED_SOFT).sum()), "speed_hard": int((p.speed > SPEED_HARD).sum()),
        "speed_hard_unseen_pct": 100 * (~p.is_detected[p.speed > SPEED_HARD]).mean() if (p.speed > SPEED_HARD).any() else np.nan,
        "id_swaps": id_swaps(p, team_of),
        "duplicate_player_frame": int(players.duplicated(["frame", "player_id"]).sum()),
        "duplicate_event_id": int(ev.event_id.duplicated().sum()),
        "unseen_spells": len(spells),
        "unseen_spell_median_s": spells.median(), "unseen_spell_p90_s": spells.quantile(0.9),
        "unseen_frames_in_spells_over_10s_pct": 100 * long_share,
        "sync_n": int(sync.notna().sum()), "sync_no_tracking": int(sync.isna().sum()),
        "sync_median_m": sync.median(), "sync_soft": int((sync > SYNC_SOFT).sum()), "sync_hard": int((sync > SYNC_HARD).sum()),
        "sync_median_seen_m": sync[j.is_detected == True].median(),  # noqa: E712
        "sync_median_unseen_m": sync[j.is_detected == False].median(),  # noqa: E712
        "goals_reconcile": goals_ok,
        "fully_extrapolated_true": int((ev.fully_extrapolated == True).sum()),  # noqa: E712
        "fully_extrapolated_missing": int(ev.fully_extrapolated.isna().sum()),
    }
    extra = extra_checks(mid, meta, frames, p, ev, ros)
    fe = ev.groupby("event_type").fully_extrapolated.agg(
        true=lambda s: (s == True).sum(), false=lambda s: (s == False).sum(), missing=lambda s: s.isna().sum())  # noqa: E712
    fe["match_id"] = mid
    groups = ros.group.value_counts()
    row.update(extra["scalars"])
    return row, groups, fe.reset_index(), backline(mid, ev, p, frames, ros, hl), extra


def main():
    QC.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    mids = data.matches().match_id.tolist()

    sums = []
    for mid in mids:
        for rel in (f"matches/{mid}/{mid}_match.json", f"matches/{mid}/{mid}_tracking_extrapolated.jsonl",
                    f"matches/{mid}/{mid}_dynamic_events.csv", f"matches/{mid}/{mid}_phases_of_play.csv"):
            sums.append({"file": rel, "sha256": sha256(data.fetch(rel))})
    pd.DataFrame(sums).to_csv(QC / "checksums.csv", index=False)

    rows, groups, fes, bls, extras = [], Counter(), [], [], []
    for mid in mids:
        print(f"match {mid}", flush=True)
        r, gr, fe, bl, ex = diagnose_match(mid)
        extras.append(ex)
        rows.append(r)
        groups.update(gr.to_dict())
        fes.append(fe)
        bls.append(bl)
    q = pd.DataFrame(rows)
    q.to_csv(QC / "diagnosis_raw_by_match.csv", index=False)
    fe = pd.concat(fes).groupby("event_type")[["true", "false", "missing"]].sum()
    bl = pd.concat(bls, ignore_index=True)
    bl.to_csv(OUT / "backline_moments.csv", index=False)

    t = bl[bl.tracked == True]  # noqa: E712
    by_kind = t.groupby("kind").agg(
        moments=("n_seen", "size"),
        all4_seen_pct=("n_seen", lambda s: 100 * (s == 4).mean()),
        three_seen_pct=("n_seen", lambda s: 100 * (s == 3).mean()),
        two_or_less_pct=("n_seen", lambda s: 100 * (s <= 2).mean()),
        window_all_seen_pct=("window_all_seen", lambda s: 100 * s.mean()),
        near_wide_seen_pct=("near_wide_seen", lambda s: 100 * s.mean()),
        far_wide_seen_pct=("far_wide_seen", lambda s: 100 * s.mean()),
        roles_agree_pct=("roles_agree", lambda s: 100 * s.mean()),
        four_back_by_role_pct=("role_four_back", lambda s: 100 * s.mean()),
    ).round(1)
    untracked = bl.groupby("kind").tracked.apply(lambda s: int((~s.astype(bool)).sum()))
    by_kind["no_tracking_at_frame"] = untracked
    unseen_time = t[t.n_seen < 4].unseen_s_max.describe(percentiles=[0.5, 0.9]).round(1)
    per_match = t.groupby("match_id").n_seen.apply(lambda s: 100 * (s == 4).mean()).round(1)

    def cat(key):
        return pd.concat([e[key] for e in extras], ignore_index=True)

    cam = cat("camera").groupby(["is_detected", "in_view"]).n.sum().unstack()
    cam = (100 * cam.div(cam.sum(axis=1), axis=0)).round(1)
    cam.index = cam.index.map({True: "detected", False: "estimated"})
    cam.columns = cam.columns.map({True: "inside view %", False: "outside view %"})
    red = cat("redetect").groupby("unseen").step.agg(["size", "median", lambda s: s.quantile(0.9)]).round(2)
    red.columns = ["n", "median step m", "p90 step m"]
    by_dist = cat("by_dist").groupby("dist", observed=True)[["sum", "size"]].sum()
    by_dist = (100 * by_dist["sum"] / by_dist["size"]).round(1).to_frame("detected %")
    by_group = cat("by_group").groupby("group")[["sum", "size"]].sum()
    by_group = (100 * by_group["sum"] / by_group["size"]).round(1).sort_values().to_frame("detected %")
    fx = cat("fully_extrap").groupby(["fully_extrapolated", "player_seen_share"], observed=True).n.sum().unstack()
    matched = cat("matched").groupby("column")[["true", "false", "missing"]].sum()
    sel = t.assign(all4=t.n_seen == 4).groupby(["kind", "all4"]).line_height_from_goal.median().unstack().round(1)
    sel.columns = sel.columns.map({True: "all four seen", False: "not all seen"})

    num = q.select_dtypes("number").drop(columns="match_id")
    md = ["# Diagnosis of the raw data", "",
          "Written by `scripts/diagnose.py` (raw data, nothing changed). Cut-offs: `qc/expectations.md`. "
          "Per-match detail: `qc/diagnosis_raw_by_match.csv`.", "",
          "## Per match (min / median / max over 20 matches)", "",
          to_md(num.agg(["min", "median", "max"]).T.round(2)), "",
          "Booleans: " + ", ".join(f"{c}: {int(q[c].sum())}/20 true" for c in
                                    ["ids_match_metadata_id", "ids_match_trackable_object", "goals_reconcile"]), "",
          "Pitch sizes: " + ", ".join(f"{k}: {v}" for k, v in q.pitch.value_counts().items()), "",
          "Position groups in line-ups: " + ", ".join(f"{k}: {v}" for k, v in groups.most_common()), "",
          "## `fully_extrapolated` by event type (dynamic events, all matches)", "", to_md(fe), "",
          "## Back-line detection check (idea A)", "", to_md(by_kind), "",
          "Seconds the longest-unseen back-four player had been unseen, at moments with fewer than four seen "
          "(NaN = unseen since a broadcast cut):", "", to_md(unseen_time.to_frame("unseen_s")), "",
          "All four seen, % of moments, per match: " + ", ".join(f"{k}: {v}" for k, v in per_match.items()), "",
          "**Selection check:** median line height (m from own goal, deepest outfielder, all positions) in moments "
          "with all four seen vs the rest:", "", to_md(sel), "",
          "## Detection and the camera's view (every 5th frame)", "", to_md(cam), "",
          "## Detection by distance to the ball (m)", "", to_md(by_dist), "",
          "## Detection by role (line-up position group; goalkeepers split out)", "", to_md(by_group), "",
          "## Step at re-detection, by how long the player had been unseen", "",
          "If estimates drifted from the truth, the step when a player is seen again would grow with time unseen.",
          "", to_md(red), "",
          "## What `fully_extrapolated` means", "",
          "Rows: SkillCorner's flag. Columns: how much of the event the event's player was seen in the tracking.", "",
          to_md(fx), "",
          "## SkillCorner matching flags (player possessions)", "", to_md(matched), ""]
    (QC / "diagnosis_raw.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
