"""Idea P's threat model (plan docs/plans/2026-11-27-threat-model.md; design 2026-11-27-threat-model-design.md).

Per cell: threat = P(a pass there succeeds)^a x V^b, where V is the chance of a shot or box reception in the 10 s after
receiving there and P(success) is a calibration layer over control (the attack wins the ball there, judged when the
ball arrives) and access (a ground or lofted pass gets there uncut). The structure follows Spearman 2018, "Beyond
Expected Goals" (MIT SSAC), whose off-ball scoring opportunity multiplies control, transition and scoring; the parts
here are this entry's own, fitted only on the 6 design matches of `ideas/P_openings/split.json`.

v2 (below "v2: pass mechanism") replaces control, access and the success layer with a pass simulation: accessible-space
(Bischofberger & Baca, MIT licence; its two-point motion model from Renkin et al. 2022), in the line of Spearman et
al. 2017 ("Physics-based modeling of pass probabilities in soccer", MIT SSAC), every parameter refitted here.

Everything that is fitted goes through `require_design`, so no test match can inform a fit (plan R1).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

SPLIT = Path(__file__).resolve().parents[2] / "ideas" / "P_openings" / "split.json"
CELL = 1.0
GH = np.arange(CELL / 2, 106.0, CELL)            # depth from the defending goal line (m), cell centres
GY = np.arange(-34.0 + CELL / 2, 34.0, CELL)     # across (m)
BOX_DEPTH, BOX_HALF = 16.5, 20.16
WINDOW = 100                                     # frames: 10 s


def _split() -> dict:
    return json.loads(SPLIT.read_text(encoding="utf-8"))


def design_ids() -> list[int]:
    """The 6 design matches (drawn once, seed 20261127)."""
    return [int(m) for m in _split()["design"]]


def test_ids() -> list[int]:
    """The 14 test matches: scored once, never fitted on."""
    return [int(m) for m in _split()["test"]]


def require_design(match_ids) -> None:
    """Raise if any match id isn't a design match (plan R1)."""
    bad = sorted(set(int(m) for m in match_ids) - set(design_ids()))
    if bad:
        raise ValueError(f"fit refused: {bad} are not design matches (plan R1)")


DESIGN_DOC = Path(__file__).resolve().parents[2] / "ideas" / "P_openings" / "frozen_settings.md"
_HASHED = r"`([^`]+)` sha256 `([0-9a-f]{64})`"


def require_frozen(block: str, strict: bool = True, doc: Path = DESIGN_DOC) -> dict[str, str]:
    """A test build runs only once the design doc holds `block` (e.g. "## Frozen settings v3"; plan R4). Lines in the
    block of the form `path` sha256 `hex` (path from the project folder) pin the fitted files: each must still hash
    the same, so nothing frozen can change before or during the test. strict=False (a rebuild from scratch, where a
    refit pickle needn't be byte-identical) returns the mismatches instead of raising. Returns {path: problem}."""
    import hashlib
    import re
    text = doc.read_text(encoding="utf-8")
    heads = [m.start() for m in re.finditer(rf"^{re.escape(block)}\s*$", text, flags=re.M)]
    if len(heads) != 1:
        raise SystemExit(f"refused: the design doc has {len(heads)} '{block}' blocks, needs exactly 1 (plan R4)")
    body = text[heads[0] + len(block):]
    nxt = re.search(r"^## ", body, flags=re.M)
    body = body[:nxt.start()] if nxt else body
    root = doc.resolve().parents[2]
    problems = {}
    for rel, want in re.findall(_HASHED, body):
        p = root / rel
        if not p.exists():
            problems[rel] = "missing"
        elif hashlib.sha256(p.read_bytes()).hexdigest() != want:
            problems[rel] = "changed since the freeze"
    if problems and strict and os.environ.get("AC2_REBUILD") != "1":
        raise SystemExit(f"refused: frozen files differ from '{block}': {problems} (plan R4)")
    if problems:
        # AC2_REBUILD=1 (scripts/run_entry.py): a rebuild from the public data refits every frozen file, and a
        # pickle needn't be byte-identical; the run script compares the refitted values with the frozen ones instead
        print(f"rebuild: frozen files not byte-identical to '{block}' (values compared by scripts/run_entry.py): "
              f"{problems}")
    return problems


# ------------------------------------------------------------------------------------------------ value V
def reception_outcomes(match_id: int) -> pd.DataFrame:
    """Every reception in a match, in the defending team's frame (rh = depth from its goal, ry), with y = 1 if the
    receiving team has a shot, or another reception in the defending team's box, in the 10 s after it (design D2a)."""
    from ac2 import cleaning, roles, shape, xg
    m = cleaning.load_clean(match_id)
    meta = m.meta
    home, away = int(meta["home_team"]["id"]), int(meta["away_team"]["id"])
    shots = xg.shots_with_xg()
    shots = shots[shots.match_id == match_id].astype({"team_id": "int64", "frame_end": "int64", "period": "int64"})
    rec = shape.receptions(m, {home: away, away: home}, roles.directions(meta), float(meta["pitch_length"]), shots)
    rec = rec.dropna(subset=["rh", "ry"]).reset_index(drop=True)
    in_box = (rec.rh <= BOX_DEPTH) & (rec.ry.abs() <= BOX_HALF)
    y = np.zeros(len(rec), int)
    for i, r in enumerate(rec.itertuples()):
        later = (rec.team_id == r.team_id) & (rec.period == r.period) & (rec.frame_start > r.frame_start) \
            & (rec.frame_start <= r.frame_start + WINDOW)
        s = (shots.team_id == r.team_id) & (shots.period == r.period) & (shots.frame_end > r.frame_start) \
            & (shots.frame_end <= r.frame_start + WINDOW)
        y[i] = int(bool((later & in_box).any() or s.any()))
    return pd.DataFrame({"match_id": match_id, "frame": rec.frame_start, "period": rec.period,
                         "team_id": rec.team_id, "rh": rec.rh, "ry": rec.ry, "y": y})


def value_grid(rec: pd.DataFrame, bandwidth: float) -> np.ndarray:
    """V on the (GY, GH) grid: Gaussian-kernel mean of the outcome y around each cell (Nadaraya-Watson). Refuses any
    reception from a test match (plan R1)."""
    require_design(rec.match_id.unique())
    num = np.zeros((len(GY), len(GH)))
    den = np.zeros((len(GY), len(GH)))
    gh, gy = np.meshgrid(GH, GY)
    for i in range(0, len(rec), 500):
        r = rec.iloc[i:i + 500]
        w = np.exp(-((gh[..., None] - r.rh.to_numpy()) ** 2 + (gy[..., None] - r.ry.to_numpy()) ** 2)
                   / (2 * bandwidth ** 2))
        num += w @ r.y.to_numpy(float)
        den += w.sum(-1)
    return num / np.maximum(den, 1e-12)


def arrival(P: np.ndarray, V: np.ndarray, pts: np.ndarray, react: float, vmax: float,
            accel: float | None = None) -> np.ndarray:
    """(n_pts, n_players) arrival times. Each player carries on with his current velocity for the reaction time
    (Spearman 2018's time to intercept, as in Laurie Shaw's LaurieOnTracking), then runs straight at the point.
    Without `accel`: at top speed at once. With `accel` (Ben, 27 Nov, plan Q1 option B): from his speed towards the
    point (clipped to 0..vmax), accelerating at `accel` m/s² until top speed, so short runs aren't taken at top speed."""
    Q = P + V * react
    dx, dy = pts[:, None, 0] - Q[None, :, 0], pts[:, None, 1] - Q[None, :, 1]
    d = np.hypot(dx, dy)
    if accel is None:
        return react + d / vmax
    with np.errstate(invalid="ignore", divide="ignore"):
        u = np.clip((V[None, :, 0] * dx + V[None, :, 1] * dy) / np.where(d > 0, d, 1.0), 0.0, vmax)
    t1 = (vmax - u) / accel                                   # time to reach top speed
    d1 = u * t1 + 0.5 * accel * t1 ** 2                        # distance covered meanwhile
    t_short = (-u + np.sqrt(u ** 2 + 2 * accel * d)) / accel   # point reached while still accelerating
    return react + np.where(d <= d1, t_short, t1 + (d - d1) / vmax)


def control(P_def, V_def, P_att, V_att, pts, t_ball, prm: dict) -> np.ndarray:
    """Attack's chance of winning the ball at each point, judged when the ball arrives (design D2e): each side's
    effective time = max(its fastest arrival, the ball's arrival), compared through a logistic with spread
    prm['spread'] (s). Both there before the ball = an even contest."""
    td = arrival(P_def, V_def, pts, prm["react"], prm["vmax"], prm.get("accel")).min(1)
    ta = arrival(P_att, V_att, pts, prm["react"], prm["vmax"], prm.get("accel")).min(1)
    tb = np.broadcast_to(np.asarray(t_ball, float), td.shape)
    return 1 / (1 + np.exp(-(np.maximum(td, tb) - np.maximum(ta, tb)) / prm["spread"]))


CONTROL_FEATURES = ["log_d_att", "log_d_def", "s_att", "s_def", "t_ball"]


def _nearest(P, V, pts):
    d = np.hypot(pts[:, None, 0] - P[None, :, 0], pts[:, None, 1] - P[None, :, 1])
    j = d.argmin(1)
    dj = d[np.arange(len(pts)), j]
    ux = (pts[:, 0] - P[j, 0]) / np.where(dj > 0, dj, 1.0)
    uy = (pts[:, 1] - P[j, 1]) / np.where(dj > 0, dj, 1.0)
    return dj, V[j, 0] * ux + V[j, 1] * uy


def control_features(P_def, V_def, P_att, V_att, pts, ball, speed) -> np.ndarray:
    """What decides who wins the ball at each point, from what's visible (Ben, 27 Nov, plan Q2 option D): the
    nearest attacker's and nearest defender's distance to it (log(1 + m)), their speed towards it (m/s; negative =
    moving away) and the ball's flight time from `ball` at `speed` (s). Columns as CONTROL_FEATURES."""
    da, sa = _nearest(P_att, V_att, pts)
    dd, sd = _nearest(P_def, V_def, pts)
    tb = np.hypot(pts[:, 0] - ball[0], pts[:, 1] - ball[1]) / speed
    return np.column_stack([np.log1p(da), np.log1p(dd), sa, sd, tb])


def control_fitted(F: np.ndarray, coef: dict) -> np.ndarray:
    """Attack's chance of winning the ball, a logistic on control_features fitted on the design matches."""
    z = coef["const"] + F @ np.array([coef[c] for c in CONTROL_FEATURES])
    return 1 / (1 + np.exp(-z))


# realistic movement for interceptions and reach (stated assumptions, not fitted): reaction, top speed, acceleration
MOVE = {"react": 0.5, "vmax": 7.0, "accel": 5.0}
PATH_STEP = 2.0          # m between sampled points on a pass's path
TARGET_ZONE = 2.0        # m: the last part of the path belongs to control at the target, not to access
LOFT_ZONE = 3.0          # m: a lofted pass can only be cut out this close to the passer


def access_margin(P_def, V_def, ball, pts, speed, lofted: bool, move: dict = MOVE) -> np.ndarray:
    """For a pass from `ball` to each point: the smallest (defender's arrival - ball's arrival) over sampled points
    on the path (s). Negative = some defender gets to the line before the ball. Ground passes: the whole path except
    the last TARGET_ZONE m; lofted: only the first LOFT_ZONE m (design D2c)."""
    vec = pts - ball
    L = np.hypot(vec[:, 0], vec[:, 1])
    out = np.full(len(pts), 10.0)
    max_l = L.max() if len(L) else 0.0
    steps = np.arange(PATH_STEP / 2, max_l, PATH_STEP)
    for l in steps:
        ok = (l <= (LOFT_ZONE if lofted else L - TARGET_ZONE)) & (L > 0)
        if not ok.any():
            continue
        q = ball + vec[ok] * (l / L[ok])[:, None]
        t_def = arrival(P_def, V_def, q, move["react"], move["vmax"], move["accel"]).min(1)
        out[ok] = np.minimum(out[ok], t_def - l / speed)
    return out


SPEED = {False: 11.2, True: 13.5}      # m/s: ground / lofted pass speeds (design medians, plan Task 1 A4)
MARGIN_CLIP = (-2.0, 3.0)


REACH_SLACK = 1.0       # s: reach guard (plan Q5 fix, v1.1), set before measuring


def success_field(P_def, V_def, P_att, V_att, ball, cells, coef_c: dict, coef_s: dict,
                  reach_slack: float | None = None) -> np.ndarray:
    """P(a pass to each cell succeeds): the success layer over control and access, the better of a ground and a
    lofted pass (design D2c, D2e; plan Task 4). With `reach_slack` (v1.1 guard, plan Q5): 0 for cells no onside
    attacker reaches (realistic movement, MOVE) within the ground ball's arrival + reach_slack seconds."""
    best = np.zeros(len(cells))
    if reach_slack is not None:
        t_att = arrival(P_att, V_att, cells, MOVE["react"], MOVE["vmax"], MOVE["accel"]).min(1)
        t_ball = np.hypot(cells[:, 0] - ball[0], cells[:, 1] - ball[1]) / SPEED[False]
        reach = t_att <= t_ball + reach_slack
    else:
        reach = np.ones(len(cells), bool)
    for lofted in (False, True):
        F = control_features(P_def, V_def, P_att, V_att, cells, ball, SPEED[lofted])
        c = np.clip(control_fitted(F, coef_c), 1e-6, 1 - 1e-6)
        m = np.clip(access_margin(P_def, V_def, ball, cells, SPEED[lofted], lofted), *MARGIN_CLIP)
        z = (coef_s["const"] + coef_s["logit_c"] * np.log(c / (1 - c)) + coef_s["lofted"] * float(lofted)
             + (coef_s["margin_lofted"] if lofted else coef_s["margin_ground"]) * m)
        best = np.maximum(best, 1 / (1 + np.exp(-z)))
    return np.where(reach, best, 0.0)


def moment_score(t: np.ndarray, how: str, temp: float = 0.05) -> float:
    """One number per moment from the cells' threat t (design D3): 'max' = the best option; 'softmax' = temp x
    log-sum-exp(t / temp), the best option plus a little for close runners-up; 'sum' = total."""
    if how == "max":
        return float(t.max())
    if how == "sum":
        return float(t.sum())
    m = t.max()
    return float(m + temp * np.log(np.exp((t - m) / temp).sum()))


def value_at(grid: np.ndarray, h, y) -> np.ndarray:
    """Look up V at depth h and width y (nearest cell)."""
    i = np.clip(((np.asarray(h) - GH[0]) / CELL + 0.5).astype(int), 0, len(GH) - 1)
    j = np.clip(((np.asarray(y) - GY[0]) / CELL + 0.5).astype(int), 0, len(GY) - 1)
    return grid[j, i]


# ------------------------------------------------------------------------------------------------ v2: pass mechanism
# v2 (plan Q6; design doc "v2 design", Ben 28 Nov "accept all"). v1 and v1.1 fitted a classifier on locations chosen
# by the pass or its outcome; v2 replaces it with a mechanism whose few numbers are fitted: the ball travels along the
# pass's direction at its speed, players move (their current velocity for `inertial_seconds`, then straight at the
# point, up to `v_max`; Renkin et al. 2022's two-point motion as implemented in accessible-space), and who reaches the
# ball first is integrated along the path. Ground passes use accessible-space's simulation (Bischofberger & Baca,
# "Dangerous Accessible Space", MIT licence; in the line of Spearman et al. 2017's physics-based pass probabilities).
# Every model parameter is set here, fitted on the design matches or a stated setting: no package default (fitted
# on other data) enters (guard: tests/test_threat.py::test_pass_kwargs_cover_every_model_parameter).
PASS_FIXED = {"radial_gridsize": 2.0, "use_max": True, "keep_inertial_velocity": True, "use_approx_two_point": True,
              "tol_distance": None, "use_efficient_sigmoid": False, "normalize": False,
              "v0_prob_aggregation_mode": "mean"}     # settings, not fitted to outcomes (plan decision log, 28 Nov)
PASS_BOUNDS = {"inertial_seconds": (0.2, 1.0), "v_max": (6.0, 9.0), "a_max": (3.0, 7.0), "b0": (-10.0, 10.0),
               "b1": (-100.0, -0.5), "log_factor": (-3.0, 4.0), "factor2": (0.0, 2.0),
               "time_offset_ball": (-0.5, 0.5), "pass_start_location_offset": (-2.0, 2.0)}
PASS_START = {"inertial_seconds": 0.5, "v_max": 7.5, "a_max": 5.0, "b0": 0.0, "b1": -5.0, "log_factor": 0.0,
              "factor2": 0.0, "time_offset_ball": 0.0, "pass_start_location_offset": 0.0}
SLOTS = 12              # player slots per team in the packed arrays; empty slots are NaN (the package never lets them win)
_SIM_INPUTS = {"PLAYER_POS", "BALL_POS", "phi_grid", "v0_grid", "passer_teams", "player_teams", "players", "passers",
               "exclude_passer", "playing_direction", "respect_offside", "fields_to_return", "x_pitch_min",
               "x_pitch_max", "y_pitch_min", "y_pitch_max", "use_float32"}


def pass_kwargs(prm: dict) -> dict:
    """Every model parameter of accessible_space.core.simulate_passes, from `prm` (keys PASS_BOUNDS) and PASS_FIXED.
    `player_velocity` is unused with use_max, keep_inertial_velocity and no tol_distance; it's set to v_max so that no
    package default is passed."""
    missing = set(PASS_BOUNDS) - set(prm)
    if missing:
        raise ValueError(f"pass parameters missing: {sorted(missing)}")
    kw = dict(PASS_FIXED)
    kw.update({k: float(prm[k]) for k in PASS_BOUNDS if k != "log_factor"})
    kw["factor"] = float(np.exp(prm["log_factor"]))
    kw["player_velocity"] = float(prm["v_max"])
    return kw


def pack_players(att: list, deff: list) -> tuple[np.ndarray, np.ndarray]:
    """Per frame, attackers' and defenders' (n, 4) arrays [x, y, vx, vy] into an (F, 2*SLOTS, 4) array (attack in the
    first SLOTS) and the slots' teams (0 = attack, 1 = defence)."""
    F = len(att)
    pos = np.full((F, 2 * SLOTS, 4), np.nan)
    for i, (a, d) in enumerate(zip(att, deff)):
        if len(a) > SLOTS or len(d) > SLOTS:
            raise ValueError(f"frame {i}: {len(a)} attackers / {len(d)} defenders, more than {SLOTS} slots")
        pos[i, :len(a)] = a
        pos[i, SLOTS:SLOTS + len(d)] = d
    teams = np.r_[np.zeros(SLOTS), np.ones(SLOTS)]
    return pos, teams


def simulate_ground(pos, teams, ball, phi, v0, prm: dict, pitch: tuple[float, float],
                    fields=("attack_cum_prob",), chunk: int = 16):
    """Ground passes from `ball` (F, 2) in directions `phi` (F, PHI) at speeds `v0` (F, V0), raw pitch coordinates,
    with the attack in slots 0..SLOTS-1. Returns accessible-space's SimulationResult clipped to the pitch
    (length, width): a ball leaving the pitch is nobody's, so it counts against the attack."""
    import warnings
    from accessible_space import core
    L, W = pitch
    kw = pass_kwargs(prm)
    out = {}
    for s in range(0, len(pos), chunk):
        sl = slice(s, s + chunk)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # exp overflow -> 0/1, handled by the package
            r = core.simulate_passes(pos[sl], ball[sl], phi[sl], v0[sl], np.zeros(len(pos[sl])), teams,
                                     fields_to_return=tuple(fields), x_pitch_min=-L / 2, x_pitch_max=L / 2,
                                     y_pitch_min=-W / 2, y_pitch_max=W / 2, use_float32=True, **kw)
            r = core.clip_simulation_result_to_pitch(r, -L / 2, L / 2, -W / 2, W / 2)
        for f in list(fields) + ["x_grid", "y_grid"]:
            out.setdefault(f, []).append(getattr(r, f))
        out["r_grid"] = r.r_grid
    return {k: (np.concatenate(v) if k != "r_grid" else v) for k, v in out.items()}


def tta(P: np.ndarray, V: np.ndarray, pts: np.ndarray, prm: dict) -> np.ndarray:
    """(n_pts, n_players) times to arrive with the same two-point motion and fitted numbers as the ground model."""
    from accessible_space.motion_models import approx_two_point_time_to_arrive
    if not len(P):
        return np.full((len(pts), 0), np.inf)
    return approx_two_point_time_to_arrive(
        x=P[None, :, 0], y=P[None, :, 1], vx=V[None, :, 0], vy=V[None, :, 1],
        x_target=pts[:, None, 0], y_target=pts[:, None, 1], use_max=True, velocity=float(prm["v_max"]),
        keep_inertial_velocity=True, v_max=float(prm["v_max"]), a_max=float(prm["a_max"]),
        inertial_seconds=float(prm["inertial_seconds"]), tol_distance=None)


def loft_delta(P_def, V_def, P_att, V_att, ball, pts, prm: dict) -> np.ndarray:
    """For a lofted pass landing at each point (design V2-3): the ball can't be reached in flight; at the landing,
    (defence's effective time - attack's), each side's effective time = max(its fastest arrival, the ball's flight
    time). Positive = the attack gets there first; 0 = both there before the ball (an even contest)."""
    tb = np.hypot(pts[:, 0] - ball[0], pts[:, 1] - ball[1]) / SPEED[True]
    td = tta(P_def, V_def, pts, prm).min(1, initial=np.inf)
    ta = tta(P_att, V_att, pts, prm).min(1, initial=np.inf)
    with np.errstate(invalid="ignore"):
        d = np.maximum(td, tb) - np.maximum(ta, tb)
    return np.nan_to_num(d, nan=0.0, posinf=MARGIN_CLIP[1], neginf=MARGIN_CLIP[0])


def loft_reach(P_att, V_att, ball, pts, prm: dict, slack: float = REACH_SLACK) -> np.ndarray:
    """Landed-ball rule (plan decision log, Q8, 30 Nov): True where the fastest attacker reaches the landing point
    within the lofted ball's flight time + `slack` seconds (a landed ball keeps going; it doesn't wait)."""
    tb = np.hypot(pts[:, 0] - ball[0], pts[:, 1] - ball[1]) / SPEED[True]
    ta = tta(P_att, V_att, pts, prm).min(1, initial=np.inf)
    return ta <= tb + slack


def loft_p(delta: np.ndarray, coef: dict, log_d_def: np.ndarray | None = None,
           reach: np.ndarray | None = None) -> np.ndarray:
    """P(the attack wins a lofted pass at its landing point): logistic in loft_delta and, from revision 1 (plan
    decision log, 30 Nov; coef key "log_d_def"), log(1 + the nearest defender's distance to the landing point);
    fitted on design lofted passes. A model fitted with the landed-ball rule (coef "landed": true) needs `reach`
    (loft_reach) and gives 0 where it is False."""
    z = coef["const"] + coef["slope"] * np.clip(delta, *MARGIN_CLIP)
    if "log_d_def" in coef:
        if log_d_def is None:
            raise ValueError("this lofted model needs log_d_def (revision 1)")
        z = z + coef["log_d_def"] * log_d_def
    p = 1 / (1 + np.exp(-z))
    if coef.get("landed"):
        if reach is None:
            raise ValueError("this lofted model needs reach (landed-ball rule)")
        p = np.where(reach, p, 0.0)
    return p


def log_nearest(P: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """log(1 + the distance from each point to the nearest of P), in m; nobody in P gives log(1 + 100 m)."""
    if not len(P):
        return np.full(len(pts), np.log1p(100.0))
    return np.log1p(np.hypot(pts[:, None, 0] - P[None, :, 0], pts[:, None, 1] - P[None, :, 1]).min(1))


def run_open(P_def, V_def, P_att, V_att, pts, prm: dict, slope: float) -> tuple[np.ndarray, np.ndarray]:
    """Run layer (design V2-4): per point, P(an attacker gets there before every defender), no ball, an S-curve in
    (defender's - attacker's arrival) with the lofted part's slope and no intercept (equal arrival = even); and the
    attack's arrival time, for the horizon h."""
    ta = tta(P_att, V_att, pts, prm).min(1, initial=np.inf)
    td = tta(P_def, V_def, pts, prm).min(1, initial=np.inf)
    d = np.clip(np.nan_to_num(td - ta, nan=0.0, posinf=MARGIN_CLIP[1], neginf=MARGIN_CLIP[0]), *MARGIN_CLIP)
    return 1 / (1 + np.exp(-slope * d)), ta


def calibrate_rays(cum: np.ndarray, cal: dict) -> np.ndarray:
    """The ground model's pre-listed calibration (logit p' = a + b logit p, fitted on design passes' completion, plan
    decision log 28 Nov) applied along each ray: the attack's cumulative chance is scaled so its end value (the pass's
    completion) is the calibrated one, keeping where along the ray it is gained."""
    p = np.clip(cum[..., -1], 1e-6, 1 - 1e-6)
    q = 1 / (1 + np.exp(-(cal["a"] + cal["b"] * np.log(p / (1 - p)))))
    return cum * (q / p)[..., None]


def ray_values(cum, xg, yg, dd, length, grid):
    """D[phi] = sum over the ray's steps of (the attack's chance gained in the step) x V at the step's end point."""
    gain = np.diff(cum, axis=-1, prepend=0.0)
    h, y = xg * dd + length / 2, yg * dd             # raw -> the defending team's frame
    return (gain * value_at(grid, h, y)).sum(-1)


def ray_reach(cum, xg, yg, dd, length, grid, r_grid):
    """Where along each ray a ground pass's value is earned (drawing; plan 30 Nov): the mean distance from the ball,
    weighted by (the attack's chance gained in the step) x V there; NaN for a ray that earns nothing."""
    gain = np.diff(cum, axis=-1, prepend=0.0)
    w = gain * value_at(grid, xg * dd + length / 2, yg * dd)
    tot = w.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, (w * np.asarray(r_grid, float)).sum(-1) / tot, np.nan)


def _interp_rows(rows, r_grid, rq):
    """Row i of `rows` (n, T) linearly interpolated at distance rq[i] on the equally spaced r_grid, ends held."""
    t = np.clip((rq - r_grid[0]) / (r_grid[1] - r_grid[0]), 0, len(r_grid) - 1)
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, len(r_grid) - 1)
    f = t - i0
    a = np.arange(len(rows))
    return rows[a, i0] * (1 - f) + rows[a, i1] * f


def ray_collect(cum, r_grid, phis, ball, raw, window: float):
    """G[cell]: the attack's chance of collecting a pass played through the cell within `window` m of it, read off the
    two nearest rays (linear in angle) by interpolation in distance."""
    vec = raw - ball
    r = np.hypot(vec[:, 0], vec[:, 1])
    step = 2 * np.pi / len(phis)
    ang = np.mod(np.arctan2(vec[:, 1], vec[:, 0]) - phis[0], 2 * np.pi)
    k0 = np.floor(ang / step).astype(int) % len(phis)
    k1 = (k0 + 1) % len(phis)
    w = ang / step - np.floor(ang / step)

    def band(k):
        rows = cum[k]
        return _interp_rows(rows, r_grid, r + window) - _interp_rows(rows, r_grid, r - window)
    return (1 - w) * band(k0) + w * band(k1)


# ------------------------------------------------------------------------------------------------ v2: carry layer
# Plan Q10 (Ben, 1 Dec: "Accept, build"; design doc V2-9; settings in the plan's decision log before any fit). The
# carrier runs a straight line with the ball; at each CARRY_STEP he can lose it, with a chance that depends on how
# much sooner than the defence he gets to the step's end point (margin = defence's earliest arrival - his, the same
# two-point motion as the ground model). S(r) = the chance he still has it after r m: a discrete-time survival model
# whose two numbers (b0, b1) are fitted on design carries, censored at the release. Prior work: Fernández, Bornn &
# Cervone 2021 (EPV) model a 1-s "ball drive" with a classifier on features; this is a path mechanism instead.
CARRY_STEP = 2.0        # m between the points where the carrier can lose the ball
CARRY_CAP = 5.0         # s: cells the carrier reaches within this (the 90th percentile of carry duration, 4.9 s)
CARRY_MOTION_BOUNDS = {"v_max": (3.0, 9.0), "a_max": (1.0, 9.0)}


def carry_points(start: np.ndarray, u: np.ndarray, n_steps: int) -> np.ndarray:
    """(n_dirs, n_steps, 2) end points of each step along unit directions `u` (n_dirs, 2) from `start` (2,)."""
    r = CARRY_STEP * np.arange(1, n_steps + 1)
    return start[None, None, :] + u[:, None, :] * r[None, :, None]


def carry_margin(P_car, V_car, P_def, V_def, pts, prm_def: dict, prm_car: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per point (n, 2): (the defence's earliest arrival - the carrier's, clipped to MARGIN_CLIP; the carrier's
    arrival). The defence moves with the ground model's numbers, the carrier with `prm_car`."""
    tc = tta(np.asarray(P_car, float)[None], np.asarray(V_car, float)[None], pts, prm_car)[:, 0]
    td = tta(P_def, V_def, pts, prm_def).min(1, initial=np.inf)
    m = np.clip(np.nan_to_num(td - tc, nan=0.0, posinf=MARGIN_CLIP[1], neginf=MARGIN_CLIP[0]), *MARGIN_CLIP)
    return m, tc


def carry_hazard(margin: np.ndarray, coef: dict, log_d_def: np.ndarray | None = None) -> np.ndarray:
    """Chance of losing the ball in a step: logistic(b0 + b1 x margin), plus, for the pre-listed revision (coef key
    "log_d_def"), the nearest defender's log distance to the step's end point."""
    z = coef["b0"] + coef["b1"] * np.asarray(margin, float)
    if "log_d_def" in coef:
        if log_d_def is None:
            raise ValueError("this carry model needs log_d_def (revision)")
        z = z + coef["log_d_def"] * log_d_def
    return 1 / (1 + np.exp(-z))


def carry_survival(margin: np.ndarray, coef: dict, log_d_def: np.ndarray | None = None) -> np.ndarray:
    """S after each step along the last axis: the running product of (1 - hazard)."""
    return np.cumprod(1 - carry_hazard(margin, coef, log_d_def), axis=-1)


def carry_cells(S: np.ndarray, phis: np.ndarray, start: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """S (n_phi, n_steps) along rays from `start` read at cells `raw` (n, 2): linear in distance between step ends
    (S = 1 at the start), linear in angle between the two nearest rays; beyond the last step, the last value."""
    vec = raw - start
    r = np.hypot(vec[:, 0], vec[:, 1])
    rows = np.concatenate([np.ones((len(S), 1)), S], axis=1)
    r_grid = CARRY_STEP * np.arange(rows.shape[1])
    step = 2 * np.pi / len(phis)
    ang = np.mod(np.arctan2(vec[:, 1], vec[:, 0]) - phis[0], 2 * np.pi)
    k0 = np.floor(ang / step).astype(int) % len(phis)
    k1 = (k0 + 1) % len(phis)
    w = ang / step - np.floor(ang / step)
    return (1 - w) * _interp_rows(rows[k0], r_grid, r) + w * _interp_rows(rows[k1], r_grid, r)


# Carry revision 2 (plan decision log, Q12, Ben 1 Dec "Accept, bar (ii)"; design doc "V2-9 revision 2"). The
# exploration (carry_explore.py) showed a loss is a defender getting onto the carrier: the hazard per 0.5 s falls from
# 10.8% within 1 m to 0.4% beyond 5 m, and doesn't pile up with distance. So the hazard is per time step, from the
# pursuit gap: how close any defender can be to the carrier at that moment, closing at a fitted pursuit speed.
CARRY_DT = 0.5                      # s per step
CARRY_GAP_OFFSET = 0.5              # m: log(gap + this)
RESTART_STARTS = ("recovery", "pass_interception", "keep_possession")
NEAR_GOAL = 30.0                    # m from the goal attacked
CARRY_S_GRID = np.arange(0.0, 40.25, 0.25)


def carry_path_times(P_car, V_car, u: np.ndarray, prm: dict) -> np.ndarray:
    """(n_dirs, len(CARRY_S_GRID)) the carrier's arrival time at each distance along each unit direction `u` (two-point
    motion with `prm`), 0 at the start, made non-decreasing."""
    P_car, V_car = np.asarray(P_car, float), np.asarray(V_car, float)
    pts = P_car[None, None, :] + u[:, None, :] * CARRY_S_GRID[None, :, None]
    t = tta(P_car[None], V_car[None], pts.reshape(-1, 2), prm)[:, 0].reshape(len(u), len(CARRY_S_GRID))
    t[:, 0] = 0.0
    return np.maximum.accumulate(t, axis=1)


def carry_distance(t_along: np.ndarray, times: np.ndarray, cap=None) -> np.ndarray:
    """(n_dirs, K) distance along each direction at `times`, from carry_path_times; optionally capped per direction."""
    s = np.array([np.interp(times, t_along[i], CARRY_S_GRID) for i in range(len(t_along))])
    if cap is not None:
        s = np.minimum(s, np.asarray(cap, float).reshape(-1, 1))
    return s


def pursuit_gap(P_def, V_def, pos: np.ndarray, times: np.ndarray, u: np.ndarray, tau: float, v_p: float,
                front: float = 1.0) -> np.ndarray:
    """(n_dirs, K) the smallest distance any defender can be from the carrier's position `pos` (n_dirs, K, 2) at
    `times` (K,): each keeps his velocity for `tau` s, then closes at `v_p`. `front` (pre-listed revision) multiplies
    the gap of defenders ahead of the run (cos > 0.5 to the direction `u`)."""
    if not len(P_def):
        return np.full(pos.shape[:2], 50.0)
    tk = np.asarray(times, float)
    Pd = np.asarray(P_def, float)[None, None] + np.asarray(V_def, float)[None, None] * np.minimum(tk, tau)[None, :, None, None]
    rel = Pd - pos[:, :, None, :]                                      # (n_dirs, K, J, 2)
    dist = np.hypot(rel[..., 0], rel[..., 1])
    g = np.maximum(0.0, dist - v_p * np.maximum(0.0, tk - tau)[None, :, None])
    if front != 1.0:
        cosb = (rel * u[:, None, None, :]).sum(-1) / np.maximum(dist, 1e-6)
        g = np.where(cosb > 0.5, g * front, g)
    return g.min(-1)


def carry_hazard2(gap: np.ndarray, coef: dict, restart=0.0, near_goal=0.0) -> np.ndarray:
    """Chance of losing the ball in a 0.5 s step (revision 2)."""
    z = coef["b0"] + coef["b1"] * np.log(np.asarray(gap, float) + CARRY_GAP_OFFSET) \
        + coef.get("c_restart", 0.0) * restart + coef.get("c_near_goal", 0.0) * near_goal
    return 1 / (1 + np.exp(-z))


def carry_cells_var(S: np.ndarray, s: np.ndarray, phis: np.ndarray, start: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """S (n_phi, K) at distances s (n_phi, K) along rays from `start`, read at cells `raw`: linear in distance per ray
    (S = 1 at the start, the last value beyond the last step), linear in angle between the two nearest rays."""
    vec = raw - start
    r = np.hypot(vec[:, 0], vec[:, 1])
    vals = np.array([np.interp(r, np.r_[0.0, s[k]], np.r_[1.0, S[k]]) for k in range(len(phis))])
    step = 2 * np.pi / len(phis)
    ang = np.mod(np.arctan2(vec[:, 1], vec[:, 0]) - phis[0], 2 * np.pi)
    k0 = np.floor(ang / step).astype(int) % len(phis)
    k1 = (k0 + 1) % len(phis)
    w = ang / step - np.floor(ang / step)
    idx = np.arange(len(raw))
    return (1 - w) * vals[k0, idx] + w * vals[k1, idx]


# Carry revision 3 (plan decision log Q14, Ben 1 Dec "Accept, build"; design doc "V2-9 revision 3"). The second
# exploration (carry_explore2.py): defenders close at about 1 m/s, and keeping their current velocity predicts the
# nearest distance best (0.4 m median error at 1 s); no loss in the first 0.5 s; every gap prediction fades after
# 2 s. So: defenders keep their velocity (+ a closing speed fitted on the tracking, if it earns its place), the
# carrier runs at carry speeds, the hazard has step terms for the time since the start, and the horizon is 2 s.
CARRY_H3 = 2.0                                          # s: revision 3's horizon
CARRY_SPEEDS3 = (1.23, 2.15, 2.92, 3.75, 5.16)          # m/s: design carries' average speed, 10/30/50/70/90%


def cv_gap(P_def, V_def, pos: np.ndarray, times: np.ndarray, tau: float, close: float = 0.0) -> np.ndarray:
    """(..., K) the smallest distance from any defender to the carrier's position `pos` (..., K, 2) at `times` (K,):
    each defender keeps his current velocity, closing by `close` m/s after `tau` s."""
    if not len(P_def):
        return np.full(pos.shape[:-1], 50.0)
    tk = np.asarray(times, float)
    Pd = np.asarray(P_def, float) + np.asarray(V_def, float) * tk.reshape((-1, 1, 1))   # (K, J, 2)
    rel = Pd - pos[..., None, :]                                                        # (..., K, J, 2)
    d = np.hypot(rel[..., 0], rel[..., 1]) - close * np.maximum(0.0, tk - tau)[:, None]
    return np.maximum(0.0, d).min(-1)


def carry_hazard3(gap: np.ndarray, coef: dict, t_end: np.ndarray, restart=0.0, near_goal=0.0) -> np.ndarray:
    """Chance of losing the ball in a 0.5 s step (revision 3); `t_end` = each step's end in s since the possession
    started (NaN = unknown: no step term)."""
    t_end = np.asarray(t_end, float)
    e1 = np.nan_to_num((t_end <= 0.5 + 1e-9).astype(float) * np.isfinite(t_end))
    e2 = np.nan_to_num(((t_end > 0.5 + 1e-9) & (t_end <= 1.0 + 1e-9)).astype(float) * np.isfinite(t_end))
    z = coef["b0"] + coef["b1"] * np.log(np.asarray(gap, float) + CARRY_GAP_OFFSET) + coef["e1"] * e1 \
        + coef["e2"] * e2 + coef["c_restart"] * restart + coef["c_near_goal"] * near_goal
    return 1 / (1 + np.exp(-z))


def carry_field3(P_car, P_def, V_def, phis, raw, coef: dict, t0: float = np.nan, restart=0.0, near_goal=0.0,
                 speeds=CARRY_SPEEDS3, horizon: float = CARRY_H3) -> np.ndarray:
    """Per cell: the chance the carrier gets there with the ball within `horizon` s, averaged over `speeds` (straight
    runs along rays from him at each speed; 0 for a cell he can't reach in time at that speed). `t0` = s since his
    possession started (NaN = unknown)."""
    P_car = np.asarray(P_car, float)
    u = np.column_stack([np.cos(phis), np.sin(phis)])
    times = CARRY_DT * np.arange(1, int(round(horizon / CARRY_DT)) + 1)
    r = np.hypot(*(raw - P_car).T)
    out = np.zeros(len(raw))
    for v in speeds:
        s = v * times                                                       # (K,)
        pos = P_car[None, None, :] + u[:, None, :] * s[None, :, None]       # (n_phi, K, 2)
        gap = cv_gap(P_def, V_def, pos, times, coef["tau"], coef.get("close", 0.0))
        S = np.cumprod(1 - carry_hazard3(gap, coef, t0 + times, restart, near_goal), axis=1)
        if coef.get("cal"):
            q = np.clip(1 - S, 1e-6, 1 - 1e-6)
            S = 1 - 1 / (1 + np.exp(-(coef["cal"]["a"] + coef["cal"]["b"] * np.log(q / (1 - q)))))
        out += carry_cells_var(S, np.tile(s, (len(phis), 1)), phis, P_car, raw) * (r <= v * horizon + 1e-9)
    return out / len(speeds)
