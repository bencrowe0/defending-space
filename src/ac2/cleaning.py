"""Cleaning rules for the SkillCorner open data.

Method: notes/data-cleaning.md in bencrowe0/football-analytics. Diagnosis and the reasoning behind each rule:
qc/diagnosis_raw.md and qc/diagnosis_notes.md. Rules agreed with Ben on 12 Nov 2026.
Smoothing: Savitzky & Golay 1964 (Analytical Chemistry 36(8)), via scipy's `savgol_filter`. Full credits: CREDITS.md.

How it works:
- Raw files are never changed. Each match is read raw (data.tracking_raw keeps `is_detected`), every registered rule
  runs in order, and the result is written to data/clean/<match_id>_{frames,players,events}.parquet (gitignored).
- Rules only add columns (`qc_*` flags, or new derived columns). No row is dropped and no raw value is overwritten.
- Each rule writes one row per match to qc/cleaning_log.csv (schema in the standard) through `rule()`, so the log
  can't drift from the code. qc/cleaning_rules.md is generated from the same registry.

Adding a rule: write a function `f(m: Match) -> int` (returns rows affected), decorate it with `@rule(...)`, and
place it where it belongs in the order. Then run `python scripts/clean.py` and `python scripts/diagnose_clean.py`.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from ac2 import data

ROOT = Path(__file__).resolve().parents[2]
CLEAN_DIR = ROOT / "data" / "clean"
QC_DIR = ROOT / "qc"
FPS = 10

# Cut-offs: qc/expectations.md (written before the diagnosis)
OFF_PITCH_HARD = 5.0  # m beyond touchline / goal line
SPEED_HARD = 12.0  # m/s
SYNC_HARD = 10.0  # m between event start and the tracked player
SG_WINDOW, SG_ORDER = 7, 2  # Savitzky-Golay at 10 fps (~0.7 s), as used by 1.0 entries and databallpy users


@dataclass
class Match:
    match_id: int
    meta: dict
    frames: pd.DataFrame
    players: pd.DataFrame
    events: pd.DataFrame


@dataclass
class Rule:
    step: int
    name: str
    dataset: str
    text: str
    reason: str
    treatment: str
    columns: list[str]
    fn: Callable[[Match], int] = field(repr=False)


RULES: list[Rule] = []


def rule(dataset: str, text: str, reason: str, treatment: str, columns: list[str]):
    """Register a cleaning step. Steps run in the order they're defined in this file."""
    def deco(fn):
        RULES.append(Rule(len(RULES) + 1, fn.__name__, dataset, text, reason, treatment, columns, fn))
        return fn
    return deco


# ---------------------------------------------------------------- helpers

def _runs(players: pd.DataFrame) -> pd.Series:
    """Contiguous run id per player: consecutive frames of one player; a broadcast cut starts a new run.
    Expects players sorted by player_id, frame."""
    same = (players.player_id == players.player_id.shift()) & (players.frame - players.frame.shift() == 1)
    return (~same).cumsum()


def _savgol(s: pd.Series, deriv: int = 0) -> np.ndarray:
    v = s.to_numpy(dtype=float)
    if len(v) < SG_WINDOW:  # too short to smooth: keep raw positions, no velocity
        return v if deriv == 0 else np.full(len(v), np.nan)
    return savgol_filter(v, SG_WINDOW, SG_ORDER, deriv=deriv, delta=1 / FPS)


# ---------------------------------------------------------------- rules: frames

@rule("frames", "pitch_length, pitch_width from match.json on every frame",
      "pitch size differs by match (104/105/106 x 68); distances from goal must use the match's own size",
      "fix", ["pitch_length", "pitch_width"])
def pitch_size(m: Match) -> int:
    m.frames["pitch_length"] = m.meta["pitch_length"]
    m.frames["pitch_width"] = m.meta["pitch_width"]
    return len(m.frames) if (m.meta["pitch_length"], m.meta["pitch_width"]) != (105, 68) else 0


@rule("frames", "period_time_s = (frame - first frame of the period) / 10",
      "the clock column is the match clock (period 2 restarts at 45:00 after stoppage time); use frames for durations",
      "fix", ["period_time_s"])
def period_time(m: Match) -> int:
    first = m.frames.groupby("period").frame.transform("min")
    m.frames["period_time_s"] = (m.frames.frame - first) / FPS
    return len(m.frames)


@rule("frames", "frames with no players (broadcast replays and close-ups) stay in frames; players has no rows for them",
      "no pitch to track; nothing to recover. Flagged so frame-level shares can exclude them",
      "flag", ["qc_empty_frame"])
def empty_frames(m: Match) -> int:
    m.frames["qc_empty_frame"] = m.frames.n_players == 0
    return int(m.frames.qc_empty_frame.sum())


# ---------------------------------------------------------------- rules: players

@rule("players", "qc_estimated = not is_detected; unseen_s = seconds since the player was last seen in this run "
      "(NaN if unseen since a broadcast cut)",
      "estimated positions are SkillCorner's off-camera estimates with no error range; error grows with time unseen",
      "flag", ["qc_estimated", "unseen_s"])
def seen_flags(m: Match) -> int:
    p = m.players
    run = _runs(p)
    last_seen = p.frame.where(p.is_detected).groupby(run).ffill()
    p["qc_estimated"] = ~p.is_detected
    p["unseen_s"] = np.where(p.is_detected, 0.0, (p.frame - last_seen) / FPS)
    return int(p.qc_estimated.sum())


@rule("players", f"qc_off_pitch: more than {OFF_PITCH_HARD:g} m beyond a touchline or goal line (match's pitch size)",
      "hard cut-off; mostly estimated players drifting (extrapolation error), a few seen players off the pitch "
      "(treatment, substitutions)", "flag", ["qc_off_pitch"])
def off_pitch(m: Match) -> int:
    p = m.players
    over = np.maximum(p.x.abs() - m.meta["pitch_length"] / 2, p.y.abs() - m.meta["pitch_width"] / 2)
    p["qc_off_pitch"] = over > OFF_PITCH_HARD
    return int(p.qc_off_pitch.sum())


@rule("players", f"qc_speed_jump: unsmoothed step between consecutive frames over {SPEED_HARD:g} m/s",
      "hard cut-off: faster than any footballer, so a tracking error in the raw position", "flag", ["qc_speed_jump"])
def speed_jump(m: Match) -> int:
    p = m.players
    run = _runs(p)
    same = run == run.shift()
    step = np.hypot(p.x.diff(), p.y.diff()) * FPS
    p["qc_speed_jump"] = same & (step > SPEED_HARD)
    return int(p.qc_speed_jump.sum())


@rule("players", f"x_s, y_s, vx, vy, speed: Savitzky-Golay (window {SG_WINDOW}, order {SG_ORDER}) within each "
      "contiguous run; runs shorter than the window keep raw positions and no velocity",
      "SkillCorner: 'some speed or acceleration smoothing and control should be applied'; derivatives of raw "
      "positions amplify noise", "smooth", ["x_s", "y_s", "vx", "vy", "speed"])
def smooth(m: Match) -> int:
    p = m.players
    g = p.groupby(_runs(p), sort=False)
    p["x_s"] = g.x.transform(_savgol)
    p["y_s"] = g.y.transform(_savgol)
    p["vx"] = g.x.transform(lambda s: _savgol(s, 1))
    p["vy"] = g.y.transform(lambda s: _savgol(s, 1))
    p["speed"] = np.hypot(p.vx, p.vy)
    return int(p.speed.notna().sum())


@rule("players", f"qc_speed_high: smoothed speed over {SPEED_HARD:g} m/s",
      "errors that survive smoothing; exclude these rows from speed-based measures", "flag", ["qc_speed_high"])
def speed_high(m: Match) -> int:
    m.players["qc_speed_high"] = m.players.speed > SPEED_HARD
    return int(m.players.qc_speed_high.sum())


# ---------------------------------------------------------------- rules: events

@rule("events", "x_start_trk, y_start_trk, x_end_trk, y_end_trk: event x/y with both signs flipped when "
      "attacking_side is right_to_left",
      "dynamic-event coordinates are normalised so the team in possession attacks left to right; tracking isn't. "
      "Other x columns (e.g. last_defensive_line_x_start) stay in the attacking frame",
      "fix", ["x_start_trk", "y_start_trk", "x_end_trk", "y_end_trk"])
def events_to_tracking_frame(m: Match) -> int:
    e = m.events
    flip = np.where(e.attacking_side == "right_to_left", -1, 1)
    for c in ("x_start", "y_start", "x_end", "y_end"):
        e[f"{c}_trk"] = e[c] * flip
    return int((flip == -1).sum())


@rule("events", "qc_no_tracking: frame_start falls in an empty frame or outside the tracking",
      "no positions to join for that event", "flag", ["qc_no_tracking"])
def event_no_tracking(m: Match) -> int:
    tracked = set(m.frames.frame[m.frames.n_players > 0])
    m.events["qc_no_tracking"] = ~m.events.frame_start.isin(tracked)
    return int(m.events.qc_no_tracking.sum())


@rule("events", f"sync_m: distance from event start to the event player's tracked position at frame_start; "
      f"qc_sync_far: over {SYNC_HARD:g} m", "hard cut-off for an event/tracking sync error", "flag",
      ["sync_m", "qc_sync_far"])
def event_sync(m: Match) -> int:
    e = m.events
    pos = m.players[["frame", "player_id", "x", "y"]]
    j = e[["frame_start", "player_id"]].merge(pos, left_on=["frame_start", "player_id"],
                                              right_on=["frame", "player_id"], how="left")
    e["sync_m"] = np.hypot(e.x_start_trk.to_numpy() - j.x.to_numpy(), e.y_start_trk.to_numpy() - j.y.to_numpy())
    e["qc_sync_far"] = e.sync_m > SYNC_HARD
    return int(e.qc_sync_far.sum())


@rule("events", "player_seen_share: share of the event's frames (frame_start..frame_end) in which the event's "
      "player was seen; qc_player_never_seen: share is 0",
      "how much of an event rests on estimated positions; complements SkillCorner's undocumented fully_extrapolated",
      "flag", ["player_seen_share", "qc_player_never_seen"])
def event_player_seen(m: Match) -> int:
    e = m.events
    share = np.full(len(e), np.nan)
    p = m.players.sort_values(["player_id", "frame"])
    index = {pid: (g.frame.to_numpy(), np.concatenate([[0], np.cumsum(g.is_detected.to_numpy())]))
             for pid, g in p.groupby("player_id")}
    for i, (pid, fs, fe) in enumerate(zip(e.player_id, e.frame_start, e.frame_end)):
        if pd.isna(pid) or pid not in index:
            continue
        frames, cum = index[pid]
        lo, hi = np.searchsorted(frames, fs), np.searchsorted(frames, fe, side="right")
        if hi > lo:
            share[i] = (cum[hi] - cum[lo]) / (hi - lo)
    e["player_seen_share"] = share
    e["qc_player_never_seen"] = e.player_seen_share == 0
    return int(e.qc_player_never_seen.sum())


@rule("events", "missing values in event columns that apply only to some event types or situations are left missing",
      "missing by design (e.g. line-break fields only when the defence is organised); filling them would invent data",
      "leave", [])
def event_gaps_by_design(m: Match) -> int:
    return 0


# ---------------------------------------------------------------- running

def _commit() -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=ROOT, capture_output=True, text=True).stdout
        return h + ("-dirty" if dirty.strip() else "")
    except OSError:
        return "unknown"


def load_raw(match_id: int) -> Match:
    frames, players = data.tracking_raw(match_id)
    players = players.sort_values(["player_id", "frame"], ignore_index=True)
    return Match(match_id, data.metadata(match_id), frames, players, data.dynamic_events(match_id))


def clean_match(match_id: int, log: list[dict] | None = None) -> Match:
    m = load_raw(match_id)
    commit, now = _commit(), datetime.now(timezone.utc).isoformat(timespec="seconds")
    for r in RULES:
        table = getattr(m, r.dataset)
        rows_in = len(table)
        affected = r.fn(m)
        if log is not None:
            log.append({"step": f"{r.step:02d}", "name": r.name, "dataset": f"{r.dataset}/{match_id}", "rule": r.text,
                        "reason": r.reason, "treatment": r.treatment, "rows_in": rows_in, "rows_affected": affected,
                        "rows_out": len(getattr(m, r.dataset)), "columns": " ".join(r.columns),
                        "code": f"src/ac2/cleaning.py::{r.name}", "commit": commit, "run_at": now})
    return m


def write_rules_table(path: Path = QC_DIR / "cleaning_rules.md") -> None:
    lines = ["# Cleaning rules", "", "Generated from `src/ac2/cleaning.py` (the registry); don't edit by hand.", "",
             "| Step | Rule | Dataset | What | Why | Treatment | Columns |", "|---|---|---|---|---|---|---|"]
    for r in RULES:
        lines.append(f"| {r.step:02d} | `{r.name}` | {r.dataset} | {r.text} | {r.reason} | {r.treatment} | "
                     f"{', '.join(f'`{c}`' for c in r.columns)} |")
    lines += ["", "## Body pose (matches 1925299, 1996435; `run_pose()`, log `qc/cleaning_log_pose.csv`)", "",
              "| Step | Rule | Dataset | What | Why | Treatment | Columns |", "|---|---|---|---|---|---|---|"]
    for r in POSE_RULES:
        lines.append(f"| P{r.step:02d} | `{r.name}` | {r.dataset} | {r.text} | {r.reason} | {r.treatment} | "
                     f"{', '.join(f'`{c}`' for c in r.columns)} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(match_ids: list[int] | None = None) -> pd.DataFrame:
    """Clean every match (or those given), write parquet files, the log and the rules table. Returns the log."""
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    QC_DIR.mkdir(exist_ok=True)
    log: list[dict] = []
    for mid in match_ids or data.matches().match_id.tolist():
        print(f"cleaning {mid}", flush=True)
        m = clean_match(mid, log)
        for name in ("frames", "players", "events"):
            getattr(m, name).to_parquet(CLEAN_DIR / f"{mid}_{name}.parquet", index=False)
    out = pd.DataFrame(log)
    path = QC_DIR / "cleaning_log.csv"
    if match_ids is None or not path.exists():  # a full run replaces the log (earlier runs are in git history)
        out.to_csv(path, index=False)
    else:  # a partial rebuild appends
        out.to_csv(path, mode="a", header=False, index=False)
    write_rules_table()
    return out


def load_clean(match_id: int) -> Match:
    """The cleaned match, building it first if needed."""
    paths = {n: CLEAN_DIR / f"{match_id}_{n}.parquet" for n in ("frames", "players", "events")}
    if not all(p.exists() for p in paths.values()):
        run([match_id])
    return Match(match_id, data.metadata(match_id), *(pd.read_parquet(paths[n]) for n in ("frames", "players", "events")))


# ================================================================ body pose (2 matches)
# Diagnosis and reasoning: qc/diagnosis_bodypose.md, qc/diagnosis_notes.md ("Body pose"). Rules agreed with Ben on
# 13 Nov 2026. Same principles: raw parse (data.pose_raw) never changed, rules only add columns, one log row per rule
# per match (qc/cleaning_log_pose.csv). Needs the cleaned tracking of the match first.

POSE_FPS = data.POSE_FPS
POSE_XY_HARD = 1.0  # m, pose x/y vs tracking x/y at the same moment
JOINT_ERR_HARD = 40.0  # cm, p90_mae_cm
SHOULDER_ERR_GATE = 15.0  # cm, SkillCorner's gate, shoulders only (heels never go below 15.05)
SHOULDER_W = (0.15, 0.60)  # m, SkillCorner's plausible shoulder width
BONE_HARD = (0.20, 0.70)  # m, thigh and shin
BRIDGE_MAX = 2  # pose frames: the ~30 s processing chunks leave 1-2 frame gaps
FACING_WINDOW, FACING_ORDER = 9, 2  # Savitzky-Golay on unwrapped facing at 25 fps (~0.36 s)


@dataclass
class PoseMatch:
    match_id: int
    meta: dict
    pose_frames: pd.DataFrame
    pose_players: pd.DataFrame
    pose_joints: pd.DataFrame
    trk_frames: pd.DataFrame  # cleaned tracking, read only
    trk_players: pd.DataFrame
    facing: pd.DataFrame = field(default_factory=pd.DataFrame)  # built by the last rule: 10 fps facing


POSE_RULES: list[Rule] = []


def pose_rule(dataset: str, text: str, reason: str, treatment: str, columns: list[str]):
    def deco(fn):
        POSE_RULES.append(Rule(len(POSE_RULES) + 1, fn.__name__, dataset, text, reason, treatment, columns, fn))
        return fn
    return deco


def _heading(lx, ly, rx, ry) -> np.ndarray:
    """SkillCorner's convention (opendata src/features/pose_orientation.py): forward = the left->right axis rotated
    +90 degrees; 0 = +x, counter-clockwise, (-180, 180]."""
    return np.degrees(np.arctan2(np.asarray(rx) - lx, -(np.asarray(ry) - ly)))


def _trk_at(m: PoseMatch, pose_frame: pd.Series, player_id: pd.Series) -> pd.DataFrame:
    """Tracking x/y (and is_detected of the earlier frame) at each pose moment, interpolated between the two
    tracking frames either side (pose frame = 2.5 x tracking frame)."""
    tf = pose_frame.to_numpy() / 2.5
    f0 = np.floor(tf).astype(int)
    w = tf - f0
    pos = m.trk_players[["frame", "player_id", "x", "y", "is_detected"]]
    key = pd.DataFrame({"frame": f0, "player_id": player_id.to_numpy()})
    a = key.merge(pos, on=["frame", "player_id"], how="left")
    b = key.assign(frame=f0 + 1).merge(pos, on=["frame", "player_id"], how="left")
    bx = np.where(w > 0, b.x, a.x)
    by = np.where(w > 0, b.y, a.y)
    return pd.DataFrame({"x": (1 - w) * a.x + w * bx, "y": (1 - w) * a.y + w * by, "is_detected": a.is_detected})


@pose_rule("pose_players", "tracking_frame = frame / 2.5 (pose frame on the 10 fps tracking clock; whole for every "
           "5th pose frame)", "pose runs at 25 fps, tracking, events and phases at 10 fps; the mapping was tested "
           "(offset 0 fits best)", "fix", ["tracking_frame"])
def pose_tracking_frame(m: PoseMatch) -> int:
    m.pose_players["tracking_frame"] = m.pose_players.frame / 2.5
    m.pose_frames["tracking_frame"] = m.pose_frames.frame / 2.5
    return int((m.pose_players.frame % 5 == 0).sum())


@pose_rule("pose_players", "qc_not_on_pitch: the player is outside his span in the tracking (substitutes before "
           "coming on or after going off)", "the pose file lists the whole squad in every frame, off-pitch players at "
           "frozen placeholder positions; analyses drop these rows", "flag", ["qc_not_on_pitch"])
def pose_not_on_pitch(m: PoseMatch) -> int:
    span = m.trk_players.groupby("player_id").frame.agg(["min", "max"])
    p = m.pose_players
    lo = p.player_id.map(span["min"])
    hi = p.player_id.map(span["max"])
    p["qc_not_on_pitch"] = lo.isna() | (p.tracking_frame < lo - 1) | (p.tracking_frame > hi + 1)
    return int(p.qc_not_on_pitch.sum())


@pose_rule("pose_players", "qc_cut: the nearest tracking frame is empty (broadcast cut); also on pose_frames",
           "the pose file fills cuts with positions the tracking doesn't have; no joints there", "flag", ["qc_cut"])
def pose_cut(m: PoseMatch) -> int:
    empty = set(m.trk_frames.frame[m.trk_frames.qc_empty_frame])
    nearest = np.floor(m.pose_frames.frame * 0.4 + 0.5).astype(int)  # SkillCorner's fold_to_tracking_frame
    m.pose_frames["qc_cut"] = nearest.isin(empty).to_numpy()
    cut = dict(zip(m.pose_frames.frame, m.pose_frames.qc_cut))
    m.pose_players["qc_cut"] = m.pose_players.frame.map(cut).fillna(False).astype(bool)
    return int(m.pose_players.qc_cut.sum())


@pose_rule("pose_players", f"pose_trk_gap_m: distance between the pose x/y and the tracking x/y at the same moment "
           f"(tracking interpolated between frames); qc_pose_xy_far: over {POSE_XY_HARD:g} m",
           "the two are generated separately: median 0.2 m when seen, up to 10-13 m (p99) when estimated. Use the "
           "tracking for position, the pose for body geometry", "flag", ["pose_trk_gap_m", "qc_pose_xy_far"])
def pose_xy_gap(m: PoseMatch) -> int:
    p = m.pose_players
    t = _trk_at(m, p.frame, p.player_id)
    p["pose_trk_gap_m"] = np.hypot(p.x.to_numpy() - t.x.to_numpy(), p.y.to_numpy() - t.y.to_numpy())
    p["qc_pose_xy_far"] = p.pose_trk_gap_m > POSE_XY_HARD
    return int(p.qc_pose_xy_far.sum())


@pose_rule("pose_players", "qc_pose_undetected: joints present on a player the pose file marks undetected",
           "minor misalignment between pose and detection (SkillCorner's README)", "flag", ["qc_pose_undetected"])
def pose_undetected(m: PoseMatch) -> int:
    p = m.pose_players
    p["qc_pose_undetected"] = (p.n_joints > 0) & ~p.is_detected.fillna(False).astype(bool)
    return int(p.qc_pose_undetected.sum())


@pose_rule("pose_joints", f"n_joints_err_high: joints with p90_mae_cm over {JOINT_ERR_HARD:g} cm in the row",
           "hard cut-off: a joint known only to +/-40 cm can't support a direction; the error is a modelled level per "
           "joint, so SkillCorner's 15 cm gate is kept for shoulders only", "flag", ["n_joints_err_high"])
def pose_joint_err(m: PoseMatch) -> int:
    err = m.pose_joints[[f"{j}_err" for j in data.JOINTS]]
    m.pose_joints["n_joints_err_high"] = (err > JOINT_ERR_HARD).sum(axis=1).astype("int8")
    return int((m.pose_joints.n_joints_err_high > 0).sum())


@pose_rule("pose_joints", f"qc_bone_implausible: shoulder width outside {SHOULDER_W[0]}-{SHOULDER_W[1]} m, or a "
           f"thigh or shin outside {BONE_HARD[0]}-{BONE_HARD[1]} m", "hard cut-offs: a collapsed or stretched pose",
           "flag", ["shoulder_width_m", "qc_bone_implausible"])
def pose_bones(m: PoseMatch) -> int:
    j = m.pose_joints

    def bone(a, b):
        return np.sqrt(sum((j[f"{a}_{k}"].astype(float) - j[f"{b}_{k}"].astype(float)) ** 2 for k in "xyz"))
    j["shoulder_width_m"] = np.hypot(j.lShoulder_x - j.rShoulder_x, j.lShoulder_y - j.rShoulder_y).astype("float32")
    bad = (j.shoulder_width_m < SHOULDER_W[0]) | (j.shoulder_width_m > SHOULDER_W[1])
    for a, b in (("lHip", "lKnee"), ("rHip", "rKnee"), ("lKnee", "lAnkle"), ("rKnee", "rAnkle")):
        L = bone(a, b)
        bad |= (L < BONE_HARD[0]) | (L > BONE_HARD[1])
    j["qc_bone_implausible"] = bad
    return int(bad.sum())


@pose_rule("pose_joints", "facing_deg (shoulders), hip_facing_deg (hips), qc_facing_reliable: SkillCorner's "
           f"shoulder gates (both present, width {SHOULDER_W[0]}-{SHOULDER_W[1]} m, worse shoulder error <= "
           f"{SHOULDER_ERR_GATE:g} cm)", "derived feature; validated against movement direction (median gap 14-15 "
           "deg when running) and no left/right swaps found", "derive", ["facing_deg", "hip_facing_deg",
                                                                         "qc_facing_reliable"])
def pose_facing(m: PoseMatch) -> int:
    j = m.pose_joints
    j["facing_deg"] = _heading(j.lShoulder_x, j.lShoulder_y, j.rShoulder_x, j.rShoulder_y).astype("float32")
    j["hip_facing_deg"] = _heading(j.lHip_x, j.lHip_y, j.rHip_x, j.rHip_y).astype("float32")
    worse = np.fmax(j.lShoulder_err, j.rShoulder_err)
    j["qc_facing_reliable"] = (j.lShoulder_x.notna() & j.rShoulder_x.notna()
                               & j.shoulder_width_m.between(*SHOULDER_W) & (worse <= SHOULDER_ERR_GATE))
    return int((~j.qc_facing_reliable).sum())


@pose_rule("pose_joints", f"facing_s_deg: facing smoothed (Savitzky-Golay, window {FACING_WINDOW}, order "
           f"{FACING_ORDER}, on the unwrapped angle) within spells of reliable facing, bridging gaps of up to "
           f"{BRIDGE_MAX} pose frames; spells shorter than the window keep the raw angle",
           "frame-to-frame jitter (median 2.6 deg at 25 fps) would dominate turn rates; the 1-2 frame gaps are a "
           "processing artefact (pose run in ~30 s chunks)", "smooth", ["facing_s_deg"])
def pose_facing_smooth(m: PoseMatch) -> int:
    j = m.pose_joints
    j["facing_s_deg"] = np.float32(np.nan)
    r = j.loc[j.qc_facing_reliable, ["player_id", "frame", "facing_deg"]].sort_values(["player_id", "frame"])
    new = (r.player_id != r.player_id.shift()) | (r.frame - r.frame.shift() > BRIDGE_MAX + 1)
    out = []
    for _, g in r.groupby(new.cumsum(), sort=False):
        full = np.arange(g.frame.iat[0], g.frame.iat[-1] + 1)
        a = np.interp(full, g.frame.to_numpy(), np.unwrap(np.radians(g.facing_deg.to_numpy(dtype=float))))
        if len(a) >= FACING_WINDOW:
            a = savgol_filter(a, FACING_WINDOW, FACING_ORDER)
        deg = (np.degrees(a) + 180) % 360 - 180
        out.append(pd.DataFrame({"player_id": g.player_id.iat[0], "frame": full, "facing_s_deg": deg,
                                 "bridged": ~np.isin(full, g.frame.to_numpy())}))
    s = pd.concat(out, ignore_index=True)
    m._facing_series = s  # used by the next rule
    k = j[["player_id", "frame"]].merge(s, on=["player_id", "frame"], how="left")
    j["facing_s_deg"] = k.facing_s_deg.to_numpy(dtype="float32")
    return int(s.bridged.sum())


@pose_rule("facing", "facing table at 10 fps: facing_deg for every tracking frame with reliable pose (even frames "
           "read the pose frame on them; odd frames the circular mean of the two either side); qc_bridged: built "
           "from a bridged pose frame", "joins pose to tracking, events and phases on their own clock",
           "derive", ["frame", "player_id", "facing_deg", "qc_bridged"])
def pose_facing_10fps(m: PoseMatch) -> int:
    s = m._facing_series
    even = s[s.frame % 5 == 0].assign(tframe=lambda d: d.frame // 5 * 2)
    lo = s[s.frame % 5 == 2]
    hi = s[s.frame % 5 == 3].assign(frame=lambda d: d.frame - 1)
    odd = lo.merge(hi, on=["player_id", "frame"], suffixes=("", "_b"))
    rad, radb = np.radians(odd.facing_s_deg), np.radians(odd.facing_s_deg_b)
    odd = odd.assign(facing_s_deg=np.degrees(np.arctan2(np.sin(rad) + np.sin(radb), np.cos(rad) + np.cos(radb))),
                     bridged=odd.bridged | odd.bridged_b, tframe=(odd.frame + 3) // 5 * 2 - 1)
    f = pd.concat([even, odd])[["tframe", "player_id", "facing_s_deg", "bridged"]]
    m.facing = (f.rename(columns={"tframe": "frame", "facing_s_deg": "facing_deg", "bridged": "qc_bridged"})
                .astype({"frame": "int64", "facing_deg": "float32"}).sort_values(["player_id", "frame"],
                                                                                 ignore_index=True))
    return len(m.facing)


def load_pose_raw(match_id: int) -> PoseMatch:
    paths = data.pose_raw(match_id)
    c = load_clean(match_id)
    return PoseMatch(match_id, c.meta, pd.read_parquet(paths["frames"]),
                     pd.read_parquet(paths["players"]).sort_values(["player_id", "frame"], ignore_index=True),
                     pd.read_parquet(paths["joints"]), c.frames[["frame", "qc_empty_frame"]],
                     c.players[["frame", "player_id", "x", "y", "is_detected"]])


POSE_TABLES = ("pose_frames", "pose_players", "pose_joints", "facing")


def run_pose(match_ids: list[int] | None = None) -> pd.DataFrame:
    """Clean the body pose of both matches (or those given): data/clean/<id>_{pose_frames,pose_players,pose_joints,
    facing}.parquet, qc/cleaning_log_pose.csv (a full run replaces it) and the rules table."""
    log: list[dict] = []
    ids = match_ids or sorted(data.POSE_FILES)
    for mid in ids:
        print(f"cleaning pose {mid}", flush=True)
        m = load_pose_raw(mid)
        commit, now = _commit(), datetime.now(timezone.utc).isoformat(timespec="seconds")
        for r in POSE_RULES:
            rows_in = len(getattr(m, r.dataset))
            affected = r.fn(m)
            log.append({"step": f"P{r.step:02d}", "name": r.name, "dataset": f"{r.dataset}/{mid}", "rule": r.text,
                        "reason": r.reason, "treatment": r.treatment, "rows_in": rows_in, "rows_affected": affected,
                        "rows_out": len(getattr(m, r.dataset)), "columns": " ".join(r.columns),
                        "code": f"src/ac2/cleaning.py::{r.name}", "commit": commit, "run_at": now})
        for name in POSE_TABLES:
            getattr(m, name).to_parquet(CLEAN_DIR / f"{mid}_{name}.parquet", index=False)
    out = pd.DataFrame(log)
    path = QC_DIR / "cleaning_log_pose.csv"
    if match_ids is None or not path.exists():
        out.to_csv(path, index=False)
    else:
        out.to_csv(path, mode="a", header=False, index=False)
    write_rules_table()
    return out


def load_pose(match_id: int) -> dict[str, pd.DataFrame]:
    """The cleaned body pose of one match (1925299 or 1996435): pose_frames, pose_players, pose_joints (25 fps) and
    facing (10 fps, joins the tracking on frame and player_id). Builds it first if needed."""
    paths = {n: CLEAN_DIR / f"{match_id}_{n}.parquet" for n in POSE_TABLES}
    if not all(p.exists() for p in paths.values()):
        run_pose([match_id])
    return {n: pd.read_parquet(p) for n, p in paths.items()}
