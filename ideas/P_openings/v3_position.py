"""Idea P, threat model v3, Task 13: positioning on a 9-moment design slice (plan docs/plans/2026-11-27-threat-model.md,
decision log 4 Dec "Task 13 rules", set before any result; design doc V3-5). DESIGN matches only.

At a moment, every outfield defender may move as far as defenders actually move in 0.7 s (R1, the reaction time);
the goalkeeper, attackers and ball stay. The objective is the v3 danger model's linear predictor
(`output/v3/v3_danger_model.pkl`): the v3 score is recomputed for the moved shape (velocities held; who is onside is
recomputed for each shape, 5 Dec, so a defender who drops plays attackers onside, and the reach guard follows the
onside set), "open so far" = min(new score, held lags), and the
defender-position terms are recomputed with the third pass's definitions (goal-side count, block length, pressure,
attackers at the line, runners). Avoidable danger = predicted chance actual - best.

Solver and constraints: idea E's `optimise_moment` (COBYLA from the actual shape and random feasible starts; spacing,
width/length band, line, no retreat, same outline), with reach set to the 0.7 s value measured here. Credit: moving
defenders within reach to optimise an objective follows Amar Shah's Analytics Cup 1.0 winner (via idea E); CREDITS.md.

    python ideas/P_openings/v3_position.py          -> output/v3/v3_position.txt, .parquet, _arrays.npz, figures
    python ideas/P_openings/v3_position.py open     -> the same with the retreat and line rules off (*_open.*)
    python ideas/P_openings/v3_position.py figure --show all --dist 1.0 --share 0.10 [--variant open]
                                                       redraw the full-optimum look with other highlight thresholds
"""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ac2 import roles, threat

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
V1 = OUT / "v1"
V3 = OUT / "v3"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "J_step_or_drop"))
import threat_field as tfd                                       # noqa: E402
import threat_select as ts                                       # noqa: E402
import v3_danger as vd                                           # noqa: E402
import v3_select as v3s                                          # noqa: E402
from build_responses import match_players                       # noqa: E402

RT_COLS = ["match_id", "team_id", "player_id", "state", "role", "deep_share", "source"]
RUN_BACK, RUNNER_V, NEAR_LINE, OFFSIDE_TOL = 2.0, 3.0, 5.0, 1.0   # third_pass.py's definitions
REACT = 7                       # frames: 0.7 s at 10 fps (R1)
N_PER_PHASE, SEED = 3, 0
PHASES = ("high_block", "medium_block", "low_block")
ON_P, ON_V = 0.75, 0.088        # a "threatening" cell (Task 7 definition), for the figure only
MOVER = 0.5                     # m: a defender counted as moved
TERMS = ["lscore", "persist", "block_len", "l_press"]     # what a move may change (decision log 4 Dec)
COUNTS = ["n_goalside", "att_near_line", "att_runners"]   # held at actual in the objective; reported only
CHECKED = TERMS + COUNTS + ["back_h"]                      # recomputed at the actual shape vs stored (back_h: B)


def low_priority():
    """Below-normal CPU priority for long runs (Ben, 9 Dec: the runs were slowing the machine). The handle and
    argument types are set: untyped, ctypes passed GetCurrentProcess's pseudo-handle as a 32-bit int, the call
    returned 0 and the priority never changed (found 10 Dec). Raises if the class didn't take."""
    import ctypes
    import os
    if os.name != "nt":
        return
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k.GetPriorityClass.argtypes = [ctypes.c_void_p]
    h = k.GetCurrentProcess()
    if not k.SetPriorityClass(h, 0x4000) or k.GetPriorityClass(h) != 0x4000:
        raise OSError(ctypes.get_last_error(), "could not set below-normal priority")


def load_e():
    """Idea E's optimiser, loaded by path under its own name (two idea folders have a third_pass.py)."""
    path = HERE.parent / "E_between_lines" / "optimise_shape.py"
    spec = importlib.util.spec_from_file_location("e_optimise_shape", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["e_optimise_shape"] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ features
def position_features(P, line_back, ball, A, length):
    """The defender-position terms of the danger model for outfield defenders at P (team frame: h from own goal, y),
    `line_back` flags the back line; ball (h, y); attackers A = rows (h in their own frame, vx forward) as in
    third_pass.match_features."""
    h, y = P[:, 0], P[:, 1]
    deepest = h.min()
    back_h = h[line_back].mean() if line_back.any() else np.nan
    hd = length - A[:, 0]
    onside = hd >= deepest - OFFSIDE_TOL
    return {"n_goalside": int((h < ball[0]).sum()), "block_len": float(np.ptp(h)), "back_h": float(back_h),
            "l_press": float(np.log1p(np.hypot(h - ball[0], y - ball[1]).min())),
            "att_near_line": int(((hd <= back_h + NEAR_LINE) & onside).sum()),
            "att_runners": int(((A[:, 1] > RUNNER_V) & (hd < ball[0]) & onside).sum())}


def success_parts(P_def, V_def, P_att, V_att, ball, cells, coef_c, coef_s, speeds=None):
    """Ground and lofted success at each cell (v1's coefficients), as v1_checks.match_split builds them.

    `speeds` = (s_att, s_def) per cell from the actual shape: when given, control's two speed columns are held at
    those values, so a moved shape changes only distances (Ben, 7 Dec: speed is context in the score, not a lever;
    v1's s_def is +0.158, the "pass is on" signal, and a move would otherwise swap whose run counts at a cell)."""
    per = []
    for lofted in (False, True):
        F = threat.control_features(P_def, V_def, P_att, V_att, cells, ball, threat.SPEED[lofted])
        if speeds is not None:
            F[:, 2], F[:, 3] = speeds
        c = np.clip(threat.control_fitted(F, coef_c), 1e-6, 1 - 1e-6)
        mg = np.clip(threat.access_margin(P_def, V_def, ball, cells, threat.SPEED[lofted], lofted), *threat.MARGIN_CLIP)
        z = (coef_s["const"] + coef_s["logit_c"] * np.log(c / (1 - c)) + coef_s["lofted"] * float(lofted)
             + (coef_s["margin_lofted"] if lofted else coef_s["margin_ground"]) * mg)
        per.append(1 / (1 + np.exp(-z)))
    return per


# ------------------------------------------------------------------------------------------------ data
def design_frame():
    """Design moments with the v3 score (V from all 6), its lags and the groups, as the danger model was fitted."""
    pk = vd.pick()
    guarded, _ = v3s.load()
    grid = threat.value_grid(ts.tf.design_receptions(), ts.BW)
    for m in guarded:
        j, S, _ = guarded[m]
        cells = np.load(V1 / "field" / f"{m}.npz")["cells"]
        guarded[m] = (j, S, threat.value_at(grid, cells[:, 0], cells[:, 1]))
    return vd.frame(guarded, pk), grid, pk


def pick_slice(d):
    rows = []
    for ph in PHASES:
        x = d[d.phase == ph]
        x = x[x.lscore > x.lscore.median()]
        rows.append(x.sample(n=N_PER_PHASE, random_state=SEED))
    return pd.concat(rows, ignore_index=True)


# Display slice (Ben, 10 Dec: "let's not address [the back line set by role] for now. We'll just pick moments where
# this issue isn't so clear"): a slice moment whose back line (by role) spans more than this from deepest to highest is
# replaced by the next draw from the same phase pool (same seed, same order). The back line is still set by role.
MAX_LINE_SPREAD = 10.0     # m
# 10 Dec (with C): only 15 medium- and few high-block candidates pass the advice line, and the first three high-block
# ones were frames 0.5 s apart of one moment; display moments of a match must be at least this far apart
MIN_GAP = 100              # frames (10 s)


def slice_candidates(d):
    """Per phase, every moment of pick_slice's pool (v3 score above the phase median) in seed-SEED order; the first
    N_PER_PHASE are pick_slice's moments."""
    out = []
    for ph in PHASES:
        x = d[d.phase == ph]
        x = x[x.lscore > x.lscore.median()]
        order = x.sample(frac=1, random_state=SEED)
        assert set(order.index[:N_PER_PHASE]) == set(x.sample(n=N_PER_PHASE, random_state=SEED).index)
        out.append(order)
    return out


def reach_survey(ids, d, rt, window=REACT):
    """75th percentile of outfield defenders' actual displacement over `window` frames (0.7 s by default; Ben, 11 Dec:
    a longer window as the "within reason" limit, `--reach-window`) at the design moments."""
    disp = []
    for m in ids:
        f, *_ = match_players(m, rt)
        f = f[["frame", "player_id", "team_id", "h", "y"]]
        k = d[d.match_id == m][["frame", "team_id"]]
        a = f.merge(k, on=["frame", "team_id"])
        b = f.assign(frame=f.frame - window)[["frame", "player_id", "h", "y"]]
        ab = a.merge(b, on=["frame", "player_id"], suffixes=("", "_7"))
        disp.append(np.hypot(ab.h_7 - ab.h, ab.y_7 - ab.y).to_numpy())
    disp = np.concatenate(disp)
    return float(np.percentile(disp, 75)), len(disp), float(np.median(disp))


# "Within reason" set per moment (Ben, 11 Dec: "Yes, send B", then anchored at the reception, decision log 11 Dec):
# t = time since the carrier's current possession began, clipped to [BALL_T_MIN, BALL_T_MAX]; the defenders start where
# they were t seconds before the moment, and each may end up within max(reach(t), his real distance) of that start,
# reach(t) = the 75th percentile of design defenders' displacement over t seconds (the same rule as the 0.7 s reach).
BALL_T_MIN = 0.7           # s: R1, the reaction time
BALL_T_MAX = 2.3           # s: p75 of t over the 14,271 design moments with a possession (measured 11 Dec)
_POSS = {}


def possessions(match_id):
    """The match's `player_possession` events (team, period, frames), cached."""
    if match_id not in _POSS:
        from ac2 import data
        ev = data.dynamic_events(int(match_id))
        _POSS[match_id] = ev[ev.event_type == "player_possession"][["team_id", "period", "frame_start", "frame_end"]]
    return _POSS[match_id]


def ball_time_at(pp, att_id, period, frame):
    """Seconds since the attacking team's player possession containing `frame` began (same period); NaN if none."""
    c = pp[(pp.team_id == att_id) & (pp.period == period) & (pp.frame_start <= frame) & (pp.frame_end >= frame)]
    return (frame - c.frame_start.max()) / 10 if len(c) else np.nan


def ball_time(d):
    """ball_time_at per design moment (NaN if no possession contains the frame)."""
    out = pd.Series(np.nan, index=d.index)
    for m, g in d.groupby("match_id"):
        pp = possessions(int(m))
        for i, r in g.iterrows():
            out[i] = ball_time_at(pp, r.att_id, r.period, r.frame)
    return out


def start_time(t_ball):
    """Seconds before the moment the defenders start from: the time on the ball clipped to [BALL_T_MIN, BALL_T_MAX]
    (no possession under way: BALL_T_MIN; over BALL_T_MAX: BALL_T_MAX, decision log 11 Dec). A possession can't span
    two periods, so the start frame is always in the moment's period unless the period began under t s earlier (the
    caller skips such a moment: no defenders at the start frame)."""
    return BALL_T_MIN if not np.isfinite(t_ball) else float(np.clip(t_ball, BALL_T_MIN, BALL_T_MAX))


def reach_table(ids, d, rt, windows):
    """reach_survey for several windows (frames) in one pass over the matches: {window: (p75, n, median)}."""
    disp = {w: [] for w in windows}
    for m in ids:
        f, *_ = match_players(m, rt)
        f = f[["frame", "player_id", "team_id", "h", "y"]]
        k = d[d.match_id == m][["frame", "team_id"]]
        a = f.merge(k, on=["frame", "team_id"])
        for w in windows:
            b = f.assign(frame=f.frame - w)[["frame", "player_id", "h", "y"]]
            ab = a.merge(b, on=["frame", "player_id"], suffixes=("", "_w"))
            disp[w].append(np.hypot(ab.h_w - ab.h, ab.y_w - ab.y).to_numpy())
    return {w: (float(np.percentile(np.concatenate(v), 75)), int(sum(map(len, v))),
                float(np.median(np.concatenate(v)))) for w, v in disp.items()}


REACH_TABLE = V3 / "v3_reach_table.json"


def typical_reach(d, rt):
    """{window in frames: p75 displacement} for BALL_T_MIN..BALL_T_MAX in 0.1 s steps on the design moments, cached in
    output/v3 (it reads every design match's tracking). The cache is keyed by the design moment count, so a changed
    design frame rebuilds it."""
    ws = list(range(int(round(BALL_T_MIN * 10)), int(round(BALL_T_MAX * 10)) + 1))
    if REACH_TABLE.exists():
        c = json.loads(REACH_TABLE.read_text(encoding="utf-8"))
        if c["n_moments"] == len(d) and c["windows"] == ws:
            return {int(w): v for w, v in c["p75"].items()}
    tab = reach_table(threat.design_ids(), d, rt, ws)
    out = {w: v[0] for w, v in tab.items()}
    REACH_TABLE.write_text(json.dumps({"n_moments": len(d), "windows": ws, "p75": out,
                                       "n": {w: v[1] for w, v in tab.items()},
                                       "median": {w: v[2] for w, v in tab.items()}}, indent=1),
                           encoding="utf-8", newline="\n")
    return out


def anchor_start(r, f, ob, tab):
    """The anchored start for one moment (decision log 11 Dec): time on the ball, the start used, the start frame, the
    defenders there (same players and order as ob["P0"]), the typical reach for that time, each defender's real
    distance and his reach max(typical, real). None if a defender is missing at the start frame. f = match_players'
    frame table; tab = typical_reach's {frames: metres}."""
    tb = ball_time_at(possessions(int(r.match_id)), r.att_id, r.period, r.frame)
    tu = start_time(tb)
    sf = int(r.frame - round(10 * tu))
    de = f[(f.frame == sf) & (f.period == r.period) & (f.team_id == r.team_id)].set_index("player_id")
    if not set(ob["ids"]) <= set(de.index):
        return None
    S0 = de.loc[ob["ids"], ["h", "y"]].to_numpy(float)
    typ = tab[int(round(10 * tu))]
    went = np.hypot(*(ob["P0"] - S0).T)
    return {"t_ball": tb, "t_used": tu, "start_frame": sf, "S0": S0, "typ": typ, "went": went,
            "reach_i": np.maximum(typ, went)}


def anchored_runs(E, ob, a, extra, variant, rng, reach=None, info=None):
    """The optimiser's 10 runs under the anchored reach (as main): E's own reach set so it never binds, the anchored
    reach an extra constraint beside the back line as a unit, starts pulled into the discs, COBYLA's step limit grown
    with the typical reach. Returns (context, runs, evaluations)."""
    reach = float(json.loads(REACH_TABLE.read_text(encoding="utf-8"))["p75"][str(REACT)]) if reach is None else reach
    c = E.context(ob["P0"], ob["ball"], reach=1e3, extra=anchor_constraint(a["S0"], a["reach_i"], extra),
                  **VARIANTS[variant])
    assert E.feasible(ob["P0"], c), "the real shape must be legal under the anchored reach"
    runs_, n_eval = restart_runs(E, ob, c, rng, radius=0.5 * a["typ"], info=info,
                                 maxiter=int(round(400 * max(1.0, a["typ"] / reach))),
                                 project=anchor_project(a["S0"], a["reach_i"]))
    return c, runs_, n_eval


def anchor_project(S0, reach_i, inside=0.999):
    """A shape pulled into the anchored discs (each defender at most inside x reach_i from his start); the discs are
    convex and hold the real shape, so restart_runs' halving towards it stays inside them."""
    def proj(P):
        dv = P - S0
        n = np.hypot(*dv.T)
        return S0 + dv * np.minimum(1.0, inside * reach_i / np.maximum(n, 1e-12))[:, None]
    return proj


def anchor_constraint(S0, reach_i, extra=None):
    """Anchored reach (decision log 11 Dec) as E's `extra` constraint, g >= 0: each defender within reach_i of his
    start S0; `extra` (the back line as a unit) is kept alongside. E's own reach is set so it never binds."""
    def g(P):
        own = reach_i - np.hypot(*(P - S0).T)
        return own if extra is None else np.r_[own, extra(P)]
    return g


# ------------------------------------------------------------------------------------------------ one moment
def moment_objective(r, mo, fm, model, grid, pk, coef_c, coef_s, rise_lo=None, objective="danger", ahead=0.0,
                     regain=None):
    """Objective for one moment: change in the danger model's linear predictor from moving the outfield defenders
    (team frame) away from P0, over the terms a move may change (TERMS; the counts are held, decision log 4 Dec);
    plus what's needed to draw it. objective="score" (Ben, 9 Dec): the change in the v3 threat score itself (log of
    the soft max, uncapped) instead; `danger` always gives the danger model's change for reporting.
    ahead > 0 (9 Dec, "attackers carry on their runs"): attackers, the carrier and the ball are moved on along their
    current velocities by `ahead` seconds before scoring, so a shape is judged against where the attack will be when
    the defenders get there (P0 = defenders standing still), not against a frozen attack.
    objective="regain" (option B, decision log 10 Dec): danger conceded minus what the shape gives away in regains,
    both in chance units, O = [p_d(P) - p_d(P0)] - V_reg [p_r(P) - p_r(P0)], with p_d from the danger model's
    lscore coefficient on the uncapped score and p_r from the regain model (`regain` = v3_regain.load()); divided by
    p_d(P0), a positive constant per moment, so the best shape is unchanged and the size matches the log objectives
    the solver settings were set on."""
    dd, length = mo["dd"], mo["length"]
    if ahead:
        mo = dict(mo, PA_all=mo["PA_all"] + mo["VA_all"] * ahead, P_car=mo["P_car"] + mo["V_car"] * ahead,
                  ball=mo["ball"] + mo["V_car"] * ahead)
    de = fm[fm.team_id == r.team_id]
    at = fm[fm.team_id == r.att_id]
    ids = [p for p in de.player_id if p in set(mo["def_ids"])]
    de = de.set_index("player_id").loc[ids]
    P0 = de[["h", "y"]].to_numpy(float)
    back = (de.line == "back").to_numpy()
    A = at[["h", "vx"]].to_numpy(float)
    rowpos = {p: i for i, p in enumerate(mo["def_ids"])}
    ri = np.array([rowpos[p] for p in ids])
    raw0 = mo["P_def"].copy()
    # the two sources must agree: team frame = raw x dd (+ L/2 for h)
    chk = np.c_[raw0[ri, 0] * dd + length / 2, raw0[ri, 1] * dd]
    assert np.abs(chk - P0).max() < 0.05, "team-frame and raw positions disagree"
    ball = np.array([r.ball_h, r.ball_y], float)
    if ahead:                                   # team frame: h = x dd + L/2, y = y dd
        ball = ball + mo["V_car"] * dd * ahead
    v = threat.value_at(grid, mo["cells"][:, 0], mo["cells"][:, 1])
    TB = np.hypot(mo["raw"][:, 0] - mo["ball"][0], mo["raw"][:, 1] - mo["ball"][1]) / threat.SPEED[False]
    PA_all, VA_all, da = mo["PA_all"], mo["VA_all"], mo["da"]
    lags = np.array([r.lag5, r.lag10], float)
    coef = model.params

    def to_raw(P):
        raw = raw0.copy()
        raw[ri] = raw0[ri] + (P - P0) * dd
        return raw

    def onside(raw):
        """Receivers onside for this defending shape: threat_field.moments' rule (second-last defender, keeper
        included, or the ball; OFFSIDE_TOL), recomputed per shape so a defender who drops plays attackers onside."""
        line = np.sort(raw[:, 0] * da)[-2]
        on = tfd.onside_of(PA_all[:, 0] * da, line, mo["ball"][0] * da)       # halfway rule since 10 Dec
        on[mo["car_i"]] = False
        return on

    on0 = onside(raw0)
    assert ahead or np.allclose(PA_all[on0], mo["P_att"]), "onside recompute disagrees with the stored receivers"
    guard_cache = {}

    def reach_of(on):
        """The reach guard for an onside set (it depends only on attackers, so cache by set)."""
        k = on.tobytes()
        if k not in guard_cache:
            PA = np.vstack([PA_all[on], mo["P_car"][None, :]])
            VA = np.vstack([VA_all[on], mo["V_car"][None, :]])
            TA = threat.arrival(PA, VA, mo["raw"], threat.MOVE["react"], threat.MOVE["vmax"],
                                threat.MOVE["accel"]).min(1)
            guard_cache[k] = TA <= TB + threat.REACH_SLACK
        return guard_cache[k]

    reach_ok = reach_of(on0)
    F0 = threat.control_features(raw0, mo["V_def"], PA_all[on0], VA_all[on0], mo["raw"], mo["ball"],
                                 threat.SPEED[False])
    speeds0 = (F0[:, 2].copy(), F0[:, 3].copy())        # held: speed is context, not a lever (7 Dec)

    def success(P):
        """max(ground, lofted) success at every cell, before the reach guard; receivers = onside for this shape;
        control's speed columns held at the actual shape's values."""
        raw = to_raw(P)
        on = onside(raw)
        if not on.any():
            return np.zeros(len(mo["raw"]))
        G, L = success_parts(raw, mo["V_def"], PA_all[on], VA_all[on], mo["ball"], mo["raw"], coef_c, coef_s,
                             speeds=speeds0)
        return np.maximum(G, L)

    def reach(P):
        return reach_of(onside(to_raw(P)))

    def n_onside(P):
        return int(onside(to_raw(P)).sum())

    has_lag = bool(np.isfinite(lags).any())
    before = float(np.nanmin(lags)) if has_lag else np.nan

    def raw_lscore(P):
        S = np.where(reach(P), success(P), 0.0)
        return float(np.log(max(ts.scores(S[None, :], v, pk["a"], pk["b"], pk["how"], pk["temp"])[0], 1e-9)))

    ls_actual = raw_lscore(P0)
    # extrapolation cap (Ben, 8 Dec: "go ahead"): a move gets no credit for a score below the lower of the actual
    # score and open-before + rise_lo (the 5th percentile of score now - open before on the design moments), so the
    # model is never asked about a fall bigger than the data shows. No lags: open-before moves with the score, no cap.
    floor = min(ls_actual, before + rise_lo) if (has_lag and rise_lo is not None) else -np.inf

    def feats(P, capped=True):
        ls_raw = raw_lscore(P)
        ls = max(ls_raw, floor) if capped else ls_raw
        # "open before now" (7 Dec, v3_danger.frame): the lags only, held at actual; the score now if neither exists
        f = {"lscore": ls, "lscore_raw": ls_raw, "persist": before if has_lag else ls}
        f.update(position_features(P, back, ball, A, length))
        return f

    f0 = feats(P0)

    def score_uncapped(P):
        f = feats(P, capped=False)
        return float(sum(coef[t] * (f[t] - f0[t]) for t in TERMS))

    def danger(P):
        f = feats(P)
        return float(sum(coef[t] * (f[t] - f0[t]) for t in TERMS)), f

    if objective == "regain":
        import v3_regain as vr
        assert regain is not None, "objective 'regain' needs the regain model (v3_regain.load())"
        pd0 = float(model.predict(pd.DataFrame([r._asdict()])).iloc[0])
        eta_d0 = np.log(pd0 / (1 - pd0))
        pd0 = 1 / (1 + np.exp(-eta_d0))          # the same chance, from eta, so O(P0) is exactly 0
        eta_r0 = vr.eta(regain["params"], r)
        pr0 = 1 / (1 + np.exp(-eta_r0))
        beta = {t: regain["params"][t] for t in vr.SHAPE}

    def regain_parts(P):
        """(danger change, regain change x V_reg), chance units, for objective "regain"."""
        f = feats(P)
        p_d = 1 / (1 + np.exp(-(eta_d0 + coef["lscore"] * (f["lscore_raw"] - f0["lscore_raw"]))))
        p_r = 1 / (1 + np.exp(-(eta_r0 + sum(beta[t] * (f[t] - f0[t]) for t in beta))))
        return float(p_d - pd0), float(regain["v_reg"] * (p_r - pr0)), f

    def score(P):
        if objective == "score":
            f = feats(P)
            return float(f["lscore_raw"] - f0["lscore_raw"]), f
        if objective == "regain":
            dd_, dr_, f = regain_parts(P)
            return (dd_ - dr_) / pd0, f
        return danger(P)

    assert objective != "regain" or abs(score(P0)[0]) < 1e-12, "regain objective must be 0 at the actual shape"
    return {"P0": P0, "ball": ball, "score": score, "danger": danger, "f0": f0, "success": success, "reach_ok": reach_ok, "v": v,
            "reach": reach, "n_onside": n_onside, "score_uncapped": score_uncapped, "floor_binds": floor > -np.inf,
            "ids": ids, "A": A, "att_y": -at.y.to_numpy(float),     # attackers' own frame is mirrored
            "back": back, "length": length, "width": mo["width"], "cells_xy": mo["cells"],
            "regain_parts": regain_parts if objective == "regain" else None}


def solo_saves(ob, P1, O1, units=None):
    """Each unit's move on its own (everyone else at actual): its change in log-odds and its share of the moment's
    whole drop O1 (< 0), one row per defender (a unit's members share its row). Units default to single defenders;
    the back line can be one unit (7 Dec). Shares don't add to 1 (moves interact)."""
    units = units or [[i] for i in range(len(P1))]
    out = np.zeros((len(P1), 2))
    for u in units:
        P = ob["P0"].copy()
        P[u] = P1[u]
        o, _ = ob["score"](P)
        out[u] = (o, o / O1 if O1 < 0 else 0.0)
    return out


# key-move levels (Ben, 8 Dec: threshold adjustable, can be turned off): (min move m, min share of the drop alone).
# "off" makes every move (the full optimum); "default" is the 4 Dec display rule
LEVELS = {"off": (0.0, -np.inf), "low": (0.5, 0.05), "default": (1.0, 0.10), "high": (1.5, 0.20)}
WEAK_CUT = 0.10    # weak display option: a cell's weight in the score cut by at least this share (7 Dec)
UNIT_TOL = 0.5     # m: each back-line defender's depth change within this of the line's mean change (7 Dec)


def line_unit(P0, back, tol=UNIT_TOL):
    """Back line as a unit (Ben, 5-7 Dec: two back-line defenders dropping on their own "disregards the fundamentals";
    the whole line may drop or step up): each back-line defender's change in depth stays within `tol` of the line's
    mean change. Each player's total move is still capped by reach. None if fewer than two back-line defenders."""
    idx = np.where(back)[0]
    if len(idx) < 2:
        return None

    def g(P):
        dh = P[idx, 0] - P0[idx, 0]
        r = dh - dh.mean()
        return np.r_[tol - r, tol + r]
    return g


# The move rule (Ben, 10 Dec: "Yes, fix 2%"; decision log 10 Dec; tested in v3_move_tests.py on 30 design moments).
# Fixed for the 1,000 design moments and the test matches; only Ben changes it.
RULE = {"runs": 10, "near": 0.9, "loo": 0.02, "cos": 0.8}


SHRINKS = 10        # restart fix (11 Dec): a random start is halved towards the real shape up to this many times


def restart_runs(E, ob, c, rng, runs=RULE["runs"], radius=None, extra_starts=(), info=None, maxiter=400,
                 project=None):
    """The optimiser run `runs` times, one start each: the actual shape, then random feasible starts drawn as idea E's
    optimise_moment draws them (within `radius`, default half the reach, of the actual shape). Returns the feasible
    runs [{"P", "O1"}], best first, and the number of score evaluations. The actual shape (O1 = 0) is kept as the best
    if no run beats it.
    Restart fix (decision log 11 Dec): if 200 random draws leave fewer than `runs` starts (at larger reaches they never
    met the shape rules, so 1 run of 10 ran), further draws are halved towards the actual shape until legal, up to
    SHRINKS times. The first loop is unchanged, so runs that got their starts before are reproduced exactly.
    extra_starts: more starts, run if legal (the warm start that keeps a larger reach at least as good as a smaller
    one: Ben, 11 Dec). info (dict): filled with the starts made. maxiter: COBYLA's step limit. project: maps a drawn
    shape into a convex set holding the actual shape (the anchored reach's discs), applied before the halving, so a
    defender on the edge of his disc isn't pushed out (11 Dec: with 10 of 10 defenders on their edge, 3 runs of 10)."""
    from scipy.optimize import minimize
    P0 = ob["P0"]
    score = lambda P: ob["score"](P)[0]
    radius = c["reach"] * 0.5 if radius is None else radius
    starts, tries = [P0.copy()], 0

    def draw():
        ang = rng.uniform(0, 2 * np.pi, len(P0))
        rad = radius * np.sqrt(rng.uniform(0, 1, len(P0)))
        return np.c_[rad * np.cos(ang), rad * np.sin(ang)]
    while len(starts) < runs and tries < 200:
        tries += 1
        S = P0 + draw()
        if E.feasible(S, c):
            starts.append(S)
    n_random = len(starts) - 1
    while len(starts) < runs and tries < 400:
        tries += 1
        off = draw() if project is None else project(P0 + draw()) - P0
        for j in range(1, SHRINKS + 1):
            if E.feasible(P0 + off * 0.5 ** j, c):
                starts.append(P0 + off * 0.5 ** j)
                break
    starts += [np.asarray(S, float).copy() for S in extra_starts if E.feasible(np.asarray(S, float), c)]
    if info is not None:
        info.update({"starts": len(starts), "random": n_random, "shrunk": len(starts) - 1 - n_random
                     - sum(E.feasible(np.asarray(S, float), c) for S in extra_starts)})
    res, n_eval = [], 0
    for S in starts:
        m_ = minimize(lambda z: score(z.reshape(-1, 2)), S.ravel(), method="COBYLA",
                      constraints=[{"type": "ineq", "fun": lambda z: E.constraint_values(z.reshape(-1, 2), c)}],
                      options={"rhobeg": 1.0, "maxiter": maxiter, "tol": 1e-4})
        n_eval += int(m_.nfev)
        P = m_.x.reshape(-1, 2)
        if E.feasible(P, c):
            res.append({"P": P, "O1": score(P)})
    for S in extra_starts:              # a warm start counts as a result itself: never worse than where it began
        S = np.asarray(S, float)
        if E.feasible(S, c):
            res.append({"P": S.copy(), "O1": score(S)})
    res.sort(key=lambda x: x["O1"])
    if not res or res[0]["O1"] > 0:
        res.insert(0, {"P": P0.copy(), "O1": 0.0})
    return res, n_eval


def move_units(P0, back, extra):
    """The units the rule judges: the back line as one when it moves as a unit, every other defender on his own."""
    bk = list(np.where(back)[0])
    return ([bk] if extra else [[i] for i in bk]) + [[i] for i in range(len(P0)) if i not in bk]


def move_rule(E, ob, c, res, units, rule=RULE):
    """Which of the best run's moves are made (decision log 10 Dec). Per unit: loo = share of the drop lost when it
    alone is put back (everyone else at the best run); forced = putting it back breaks a constraint; cos = mean cosine
    of its move in the near-optimal runs (>= rule["near"] of the best drop) against the best run's (NaN if none).
    made = loo >= rule["loo"] and cos >= rule["cos"]. If the made moves alone break a constraint, forced moves are
    added back, fewest needed ("keeps the shape"). Returns per-defender masks made / keeps, the shape P_rule, whether
    it is feasible, and the per-unit table."""
    score = lambda P: ob["score"](P)[0]
    P0, P1, O1 = ob["P0"], res[0]["P"], res[0]["O1"]
    near = [x["P"] for x in res[1:] if x["O1"] <= rule["near"] * O1] if O1 < 0 else []
    made, forced = np.zeros(len(P0), bool), np.zeros(len(P0), bool)
    rows = []
    for u in units:
        d = P1[u] - P0[u]
        Pl = P1.copy()
        Pl[u] = P0[u]
        f = not E.feasible(Pl, c)
        loo = (score(Pl) - O1) / -O1 if O1 < 0 else 0.0
        cs = []
        for Pj in near:
            dj = Pj[u] - P0[u]
            n1, n2 = np.linalg.norm(d), np.linalg.norm(dj)
            cs.append(float((d * dj).sum() / (n1 * n2)) if n1 > 1e-6 and n2 > 1e-6 else 0.0)
        cos = float(np.mean(cs)) if cs else np.nan
        ok = bool(loo >= rule["loo"] and cos >= rule["cos"])
        made[u], forced[u] = ok, f
        rows.append({"unit": "back line" if len(u) > 1 else f"d{u[0]}", "members": list(u),
                     "move": float(np.hypot(*d.T).max()), "loo": loo, "forced": f, "cos": cos, "n_near": len(near),
                     "made": ok})
    keeps = np.zeros(len(P0), bool)

    def shape(m):
        P = P0.copy()
        P[m] = P1[m]
        return P
    if not E.feasible(shape(made), c):
        cand = [u for u in units if forced[u[0]] and not made[u[0]]]
        for u in cand:                        # add forced moves until the shape is legal ...
            keeps[u] = True
            if E.feasible(shape(made | keeps), c):
                break
        for u in cand:                        # ... then drop any it doesn't need
            if keeps[u[0]]:
                keeps[u] = False
                if not E.feasible(shape(made | keeps), c):
                    keeps[u] = True
    P_rule = shape(made | keeps)
    for r_ in rows:
        r_["keeps"] = bool(keeps[r_["members"][0]])
    return {"made": made, "keeps": keeps, "P": P_rule, "feasible": bool(E.feasible(P_rule, c)),
            "units": pd.DataFrame(rows), "n_near": len(near)}


# "open": retreat and line rules off (Ben 5 Dec); "unit": the same with the back line moving as a unit (Ben 7 Dec)
VARIANTS = {"rules": {}, "open": {"no_retreat": 0.0, "line": 1e3}, "unit": {"no_retreat": 0.0, "line": 1e3},
            "score": {"no_retreat": 0.0, "line": 1e3}, "score_run": {"no_retreat": 0.0, "line": 1e3},
            "score_run_regain": {"no_retreat": 0.0, "line": 1e3}, "score_regain": {"no_retreat": 0.0, "line": 1e3},
            "score_regain_anchor": {"no_retreat": 0.0, "line": 1e3}}
# "score" (Ben, 9 Dec): the unit variant's constraints, but the optimiser minimises the v3 threat score itself
# "score_run_regain" (option B, 10 Dec): score_run's attack and constraints, objective danger minus regains given away
# "score_regain" (Ben, 11 Dec: "simply moving players to where they should be"): B's objective with the attack NOT
# carried on, so the attackers stay where they are and the figure has two panels (now | advised). An option beside B.
# "score_regain_anchor" (decision log 11 Dec, task 18): score_regain's objective and constraints, with each defender's
# reach anchored where he was when the carrier got the ball (start_time) and the figure in three real panels
UNIT_VARIANTS = ("unit", "score", "score_run", "score_run_regain", "score_regain", "score_regain_anchor")
ANCHOR_VARIANTS = ("score_regain_anchor",)
AHEAD = 0.7     # s: score_run moves the attack on by the defenders' reaction time (R1)


def objective_of(variant):
    return {"score": "score", "score_run": "score", "score_run_regain": "regain", "score_regain": "regain",
            "score_regain_anchor": "regain"}.get(variant, "danger")


def ahead_of(variant):
    return AHEAD if variant in ("score_run", "score_run_regain") else 0.0


def regain_of(variant):
    """The regain model for a variant that needs it, else None."""
    if objective_of(variant) != "regain":
        return None
    import v3_regain as vr
    return vr.load()


# option C (decision log 10 Dec): advice only where the moment's threat score is at or above this quantile of the
# design moments' (all phases); below it the advice is "hold your shape"
ADVISE_Q = 0.75


# C dropped as a filter (Ben, 10 Dec: "we'll go with B and drop C"; B alone matched real back lines in quiet moments,
# and C gave advice in 0.1% of high-block moments). Rows still carry the `advise` flag; add a variant here to filter.
ADVISE_VARIANTS = ()


def advise_cut(d):
    return float(d.lscore.quantile(ADVISE_Q))


def tag(variant, name=""):
    """File tag: the variant, plus `name` for a run on named moments (main's `only`)."""
    return ("" if variant == "rules" else f"_{variant}") + (f"_{name}" if name else "")


def main(variant="rules", cap=True, only=None, name="", reach_window=None):
    """The display slice for `variant`. only = [(match_id, frame, team_id), ...] runs those design moments instead of
    the slice (same checks, same rule), written under tag(variant, name); name is required with only, so a named run
    never overwrites the slice's files (10 Dec: the moment where B holds the line, for the video)."""
    assert (only is None) == (not name), "only and name go together"
    t0 = time.time()
    low_priority()
    E = load_e()
    with open(V3 / "v3_danger_model.pkl", "rb") as fh:
        fit = pickle.load(fh)
    model = fit["model"]
    coef_c = json.loads((V1 / "threat_C_coef.json").read_text(encoding="utf-8"))
    coef_s = json.loads((V1 / "threat_S_coef.json").read_text(encoding="utf-8"))
    d, grid, pk = design_frame()
    d = d[~d[["lscore"] + fit["extra"]].isna().any(axis=1)].reset_index(drop=True)
    regain = regain_of(variant)
    cut = advise_cut(d)
    rt = roles.role_table()[RT_COLS]
    window = REACT if reach_window is None else int(round(reach_window * 10))
    reach, n_disp, med = reach_survey(threat.design_ids(), d, rt, window)
    out = [f"TASK 13 positioning slice (decision log 4 Dec rules; counts held, no cap on movers), DESIGN only; "
           f"v3 pick {pk}",
           f"variant {variant}: constraints {VARIANTS[variant] or 'E default (no retreat, deepest defender within 1 m)'}"
           f"; onside recomputed for every moved shape (5 Dec)",
           f"objective terms (moves may change): {TERMS}; held at actual: {COUNTS}",
           f"reach (75th percentile of outfield defenders' {window / 10:g} s displacement at {n_disp:,} defender-moments): "
           f"{reach:.2f} m (median {med:.2f} m); E's 1 s value was {E.REACH} m"]
    anchor = variant in ANCHOR_VARIANTS
    if anchor:
        assert window == REACT, "the anchored reach sets its own window per moment"
        tab = typical_reach(d, rt)
        assert abs(tab[REACT] - reach) < 1e-9, "the reach table's 0.7 s value must equal the survey's"
        out.append(f"anchored reach (decision log 11 Dec): defenders start t s before the moment, t = the carrier's "
                   f"time on the ball clipped to [{BALL_T_MIN}, {BALL_T_MAX}] s; each may end up within max(typical, "
                   f"his real distance) of his start; typical = p75 of design displacement over t: "
                   + ", ".join(f"{w / 10:.1f} s {v:.2f} m" for w, v in tab.items() if w % 4 == 3))
    rise = (d.lscore - d.persist).to_numpy()
    out.append(f"score now - open before (design moments, log units): SD {rise.std():.3f}; 5th-95th percentile "
               f"{np.percentile(rise, 5):+.3f} to {np.percentile(rise, 95):+.3f} (a move's change in the score should "
               f"sit inside this range)")
    rise_lo = float(np.percentile(rise, 5)) if cap else None
    out.append(f"extrapolation cap: {'on, ' + format(rise_lo, '+.3f') + ' (5th percentile)' if cap else 'off'}: a move "
               f"gets no credit below min(actual score, open before + cap) (Ben, 8 Dec)")
    rows, arrays, skipped = [], {}, []

    def accepted():
        """The display slice: pick_slice's moments in order, a moment failing MAX_LINE_SPREAD, below C's advice
        cut-off (ADVISE_VARIANTS only), within MIN_GAP of a chosen moment of its match or no longer a moment
        replaced by the next candidate of its phase."""
        k, chosen = 0, []
        if only is None:
            orders = slice_candidates(d)
        else:
            keyed = d.set_index(["match_id", "frame", "team_id"])
            missing = [m for m in only if m not in keyed.index]
            assert not missing, f"not design moments with a full row: {missing}"
            orders = [keyed.loc[list(only)].reset_index()]
        for order in orders:
            n_ok = 0
            for r in order.itertuples():
                if n_ok == N_PER_PHASE and only is None:
                    break
                if variant in ADVISE_VARIANTS and r.lscore < cut:
                    skipped.append(("threat below the advice line", f"{r.phase} m{r.match_id} f{r.frame}"))
                    continue
                if any(m_ == r.match_id and abs(f_ - r.frame) < MIN_GAP for m_, f_ in chosen):
                    skipped.append((f"within {MIN_GAP / 10:g} s of a chosen moment", f"{r.phase} m{r.match_id} f{r.frame}"))
                    continue
                frames = pd.DataFrame([{"frame": r.frame, "team_id": r.team_id, "att_id": r.att_id,
                                        "period": r.period}])
                mo = next(tfd.moments(int(r.match_id), frames), None)
                if mo is None:
                    skipped.append(("no longer a moment", f"{r.phase} m{r.match_id} f{r.frame}"))
                    continue
                f, bl, *_ = match_players(int(r.match_id), rt)
                fm = f[f.frame == r.frame]
                ob = moment_objective(r, mo, fm, model, grid, pk, coef_c, coef_s, rise_lo=rise_lo,
                                      objective=objective_of(variant), ahead=ahead_of(variant), regain=regain)
                spread = float(np.ptp(ob["P0"][ob["back"], 0])) if ob["back"].any() else 0.0
                if spread > MAX_LINE_SPREAD:
                    skipped.append(("back line spread", f"{r.phase} m{r.match_id} f{r.frame} ({spread:.1f} m)"))
                    continue
                anc = start_of(r, mo, f, bl, ob) if anchor else None
                if anchor and anc is None:
                    skipped.append(("a defender missing at the start frame", f"{r.phase} m{r.match_id} f{r.frame}"))
                    continue
                yield k, r, mo, fm, ob, anc
                chosen.append((r.match_id, r.frame))
                k += 1
                n_ok += 1

    def start_of(r, mo, f, b, ob):
        """The anchored start (decision log 11 Dec): t, the start frame, the defenders there (same players and order
        as P0), the typical and per-defender reach, and the start frame's players, ball and (if it is a moment)
        threat field for the figure's first panel. None if a defender is missing at the start frame."""
        a = anchor_start(r, f, ob, tab)
        if a is None:
            return None
        sf = a["start_frame"]
        at = f[(f.frame == sf) & (f.period == r.period) & (f.team_id == r.att_id)]
        tfb = lambda fr: (b.loc[fr, ["ball_x", "ball_y"]].to_numpy(float) * mo["dd"] + [mo["length"] / 2, 0]
                          if fr in b.index else np.full(2, np.nan))
        assert np.allclose(tfb(r.frame), [r.ball_h, r.ball_y], atol=0.05), "ball frames disagree"
        out_ = dict(a, A=np.c_[mo["length"] - at.h.to_numpy(float), -at.y.to_numpy(float)], ball=tfb(sf), map=None)
        mo_s = next(tfd.moments(int(r.match_id), pd.DataFrame([{"frame": sf, "team_id": r.team_id, "att_id": r.att_id,
                                                                "period": r.period}])), None)
        if mo_s is not None:
            r_s = r._replace(frame=sf, ball_h=mo_s["ball"][0] * mo_s["dd"] + mo_s["length"] / 2,
                             ball_y=mo_s["ball"][1] * mo_s["dd"])
            ob_s = moment_objective(r_s, mo_s, f[f.frame == sf], model, grid, pk, coef_c, coef_s, objective="score")
            out_["map"] = {"S": ob_s["success"](ob_s["P0"]), "reach": ob_s["reach_ok"], "v": ob_s["v"],
                           "cells": ob_s["cells_xy"]}
        return out_

    for k, r, mo, fm, ob, anc in accepted():
        t1 = time.time()
        unit = variant in UNIT_VARIANTS
        extra = line_unit(ob["P0"], ob["back"]) if unit else None
        # 10 single-start runs (10 Dec, the move rule; was E's optimise_moment, best of 4 starts)
        info = {}
        if anchor:
            c, runs_, n_eval = anchored_runs(E, ob, anc, extra, variant, np.random.default_rng([SEED, k]), reach, info)
        else:
            c = E.context(ob["P0"], ob["ball"], reach=reach, extra=extra, **VARIANTS[variant])
            runs_, n_eval = restart_runs(E, ob, c, np.random.default_rng([SEED, k]), info=info)
        res = {"P": runs_[0]["P"], "O1": runs_[0]["O1"], "n_eval": n_eval}
        mr = move_rule(E, ob, c, runs_, move_units(ob["P0"], ob["back"], extra))
        bk = list(np.where(ob["back"])[0])
        units = ([bk] + [[i] for i in range(len(ob["P0"])) if i not in bk]) if unit and extra else None
        pr = float(model.predict(pd.DataFrame([r._asdict()])).iloc[0])
        eta0 = float(np.log(pr / (1 - pr)))
        dz = lambda P: ob["danger"](P)[0]                       # danger model's change (= objective for "danger")
        p0, p1 = 1 / (1 + np.exp(-eta0)), 1 / (1 + np.exp(-(eta0 + dz(res["P"]))))
        ls0 = ob["f0"]["lscore_raw"]
        sc = lambda P: float(np.exp(ob["score"](P)[1]["lscore_raw"] - ls0))   # threat score relative to actual
        mv = np.hypot(*(res["P"] - ob["P0"]).T)
        solo = solo_saves(ob, res["P"], res["O1"], units)

        def key_at(dist, share):
            """Key moves at a level: a unit is key if any member moves >= dist and it saves >= share alone."""
            h = (mv >= dist) & (solo[:, 1] >= share) & (mv > 0)
            for u in units or []:
                h[u] = (mv[u].max() >= dist) & (solo[u[0], 1] >= share) & (mv[u].max() > 0)
            Pk = ob["P0"].copy()
            Pk[h] = res["P"][h]
            return h, Pk, 1 / (1 + np.exp(-(eta0 + dz(Pk))))
        lev = {name: key_at(*th) for name, th in LEVELS.items()}
        lev["rule"] = (mr["made"] | mr["keeps"], mr["P"], 1 / (1 + np.exp(-(eta0 + dz(mr["P"])))))
        hi, P_key, p_key = lev["default"]
        p1_uncapped = 1 / (1 + np.exp(-(eta0 + ob["score_uncapped"](res["P"]))))
        f1 = ob["danger"](res["P"])[1]
        row = {"match_id": r.match_id, "frame": r.frame, "team_id": r.team_id, "phase": r.phase,
               "runs_made": info["starts"], "runs_shrunk": info["shrunk"],
               "ball_h": r.ball_h, "ball_y": r.ball_y, "y": r.y, "p_actual": p0, "p_best": p1,
               "avoidable": p0 - p1, "rel": (p0 - p1) / p0, "movers": int((mv > MOVER).sum()),
               "max_move": float(mv.max()), "n_def": len(mv), "n_eval": res["n_eval"], "secs": time.time() - t1,
               "top_share": float(solo[:, 1].max()), "n_share10": int(hi.sum()), "p_key": p_key,
               "key_share": (p0 - p_key) / (p0 - p1) if p0 > p1 else np.nan,
               "deepest_0": float(ob["P0"][:, 0].min()), "deepest_1": float(res["P"][:, 0].min()),
               "onside_0": ob["n_onside"](ob["P0"]), "onside_1": ob["n_onside"](res["P"]),
               "onside_key": ob["n_onside"](P_key),
               "line_shift": float((res["P"][ob["back"], 0] - ob["P0"][ob["back"], 0]).mean()) if ob["back"].any()
               else np.nan, "line_key": bool(units and hi[units[0]].all()), "p_best_uncapped": p1_uncapped,
               "cap_binds": bool(f1["lscore"] > f1["lscore_raw"] + 1e-9),
               "score_best": sc(res["P"]), "score_key": sc(P_key)}
        row.update({f"score_key_{n}": sc(lev[n][1]) for n in lev})
        row.update({f"p_key_{n}": lev[n][2] for n in lev})
        row.update({f"n_key_{n}": int(lev[n][0].sum()) for n in lev})
        mu = mr["units"]
        row.update({"rule_made": "; ".join(f"{u.unit} ({u.loo:.0%}, {u.cos:.2f})" for u in mu[mu.made].itertuples()),
                    "rule_keeps": ", ".join(mu[mu.keeps].unit), "rule_n_made": int(mu.made.sum()),
                    "rule_n_keeps": int(mu.keeps.sum()), "rule_n_near": mr["n_near"],
                    "rule_feasible": mr["feasible"], "rule_line": bool(mu[mu.unit == "back line"].made.any())})
        row.update({f"{t}_0": ob["f0"][t] for t in CHECKED})
        row.update({f"{t}_stored": getattr(r, t) for t in CHECKED})
        row.update({f"{t}_1": f1[t] for t in CHECKED})
        row["advise"] = bool(r.lscore >= cut)
        if anchor:                       # task 18: the start, the reach, and the back line's depth change from the start
            bk_ = ob["back"]
            row.update({"t_ball": anc["t_ball"], "t_used": anc["t_used"], "start_frame": anc["start_frame"],
                        "reach_m": anc["typ"], "n_past_typ": int((anc["went"] > anc["typ"]).sum()),
                        "max_went": float(anc["went"].max()), "start_map": anc["map"] is not None,
                        "line_real": float((ob["P0"][bk_, 0] - anc["S0"][bk_, 0]).mean()) if bk_.any() else np.nan,
                        "line_rule": float((mr["P"][bk_, 0] - anc["S0"][bk_, 0]).mean()) if bk_.any() else np.nan,
                        "line_best": float((res["P"][bk_, 0] - anc["S0"][bk_, 0]).mean()) if bk_.any() else np.nan})
        if ob["regain_parts"]:           # option B: danger and regain sides at the best and the rule's shapes
            for nm, P_ in (("best", res["P"]), ("rule", mr["P"])):
                row[f"o_danger_{nm}"], row[f"o_regain_{nm}"], _ = ob["regain_parts"](P_)
        rows.append(row)
        key = f"m{k}"
        arrays.update({f"{key}_P0": ob["P0"], f"{key}_P1": res["P"], f"{key}_S0": ob["success"](ob["P0"]),
                       f"{key}_S1": ob["success"](res["P"]), f"{key}_reach": ob["reach_ok"], f"{key}_v": ob["v"],
                       f"{key}_reach1": ob["reach"](res["P"]), f"{key}_Pkey": P_key,
                       f"{key}_Skey": ob["success"](P_key), f"{key}_reachkey": ob["reach"](P_key),
                       f"{key}_cells": ob["cells_xy"], f"{key}_A": ob["A"], f"{key}_atty": ob["att_y"],
                       f"{key}_ball": ob["ball"], f"{key}_LW": np.array([ob["length"], ob["width"]]),
                       f"{key}_solo": solo, f"{key}_key": hi, f"{key}_back": ob["back"],
                       f"{key}_unit": np.array([bool(units)]), f"{key}_mv": mv})
        for n in lev:
            if n != "default":
                h, Pk, _ = lev[n]
                arrays.update({f"{key}_key_{n}": h, f"{key}_Pkey_{n}": Pk, f"{key}_Skey_{n}": ob["success"](Pk),
                               f"{key}_reachkey_{n}": ob["reach"](Pk)})
        arrays[f"{key}_keeps_rule"] = mr["keeps"]
        if anchor:
            arrays.update({f"{key}_Pstart": anc["S0"], f"{key}_reachi": anc["reach_i"], f"{key}_went": anc["went"],
                           f"{key}_Astart": anc["A"], f"{key}_ballstart": anc["ball"]})
            if anc["map"] is not None:
                arrays.update({f"{key}_{n}start_map": v_ for n, v_ in anc["map"].items()})
        if ahead_of(variant):         # attackers now and in `ahead` s, defending team's frame (h = x dd + L/2, y dd)
            tf = lambda raw: np.c_[raw[:, 0] * mo["dd"] + mo["length"] / 2, raw[:, 1] * mo["dd"]]
            arrays[f"{key}_Anow"] = tf(mo["PA_all"])
            # the left panel shows the moment as it is (Ben, 10 Dec: attackers "in their original position for the
            # left-hand side"): space scored against the attack now, defenders as they are
            ob_now = moment_objective(r, mo, fm, model, grid, pk, coef_c, coef_s, rise_lo=rise_lo,
                                      objective=objective_of(variant), ahead=0.0, regain=regain)
            arrays[f"{key}_S0now"] = ob_now["success"](ob_now["P0"])
            arrays[f"{key}_reachnow"] = ob_now["reach_ok"]
            arrays[f"{key}_ballnow"] = ob_now["ball"]
            rows[-1].update({f"{t}_now": ob_now["f0"][t] for t in CHECKED})
            arrays[f"{key}_Afut"] = tf(mo["PA_all"] + mo["VA_all"] * ahead_of(variant))
        print(f"{k + 1} {r.phase} m{r.match_id} f{r.frame}: {p0:.3f} -> {p1:.3f} (rule {lev['rule'][2]:.3f}, "
              f"{row['rule_n_made']} made), runs {info['starts']} ({info['shrunk']} shrunk), movers {row['movers']}, "
              f"top solo share {row['top_share']:.0%}, {row['secs']:.0f} s", flush=True)
    t = pd.DataFrame(rows)
    t.to_parquet(V3 / f"v3_position{tag(variant, name)}.parquet", index=False)
    np.savez_compressed(V3 / f"v3_position_arrays{tag(variant, name)}.npz", reach=reach, reach_window=window / 10,
                        **arrays)
    sk = pd.DataFrame(skipped, columns=["why", "moment"]) if skipped else pd.DataFrame(columns=["why", "moment"])
    out.append("\nreplaced in the display slice, by reason (back line deeper than "
               f"{MAX_LINE_SPREAD:g} m by role, Ben 10 Dec; C's advice line; {MIN_GAP / 10:g} s apart): "
               + ("; ".join(f"{w} {len(g)}" + (": " + ", ".join(g.moment) if len(g) <= 6 else
                                                f" (by phase {g.moment.str.split(' ').str[0].value_counts().to_dict()})")
                            for w, g in sk.groupby("why", sort=False)) if len(sk) else "none"))
    out.append(f"\n9 moments (3 per phase, v3 score above the phase median, seed {SEED}):")
    cols = ["phase", "match_id", "frame", "y", "p_actual", "p_best", "avoidable", "rel", "movers", "max_move",
            "top_share", "n_share10"]
    out.append(t[cols].round(3).to_string(index=False))
    out.append("\nkey moves only (the highlighted moves, every other defender at actual) and onside receivers "
               "(recomputed for each shape: actual, best, key moves only):")
    out.append(t[["phase", "p_actual", "p_key", "p_best", "key_share", "deepest_0", "deepest_1", "onside_0",
                  "onside_1", "onside_key"]].round(3).to_string(index=False))
    out.append("back line's mean change in depth (m; - = deeper), best shape: "
               + ", ".join(f"{v:+.2f}" for v in t.line_shift) + (f"; back line a key unit in {int(t.line_key.sum())}"
                                                                  f" of {len(t)}" if variant in UNIT_VARIANTS
                                                                  else ""))
    out.append("threat score at the best shape / key moves only, relative to actual: "
               + ", ".join(f"{a:.2f}/{b:.2f}" for a, b in zip(t.score_best, t.score_key))
               + f"; median {t.score_best.median():.2f} / {t.score_key.median():.2f}"
               + (" (the objective)" if variant == "score" else ""))
    out.append("\nkey-move levels (min move, min share alone): " + "; ".join(
        f"{n} {d_:g} m / {max(s_, 0):.0%}: median {t[f'n_key_{n}'].median():.0f} defenders, median danger "
        f"{t[f'p_key_{n}'].median():.3f}" for n, (d_, s_) in LEVELS.items()))
    out.append(f"\nthe move rule (decision log 10 Dec): made = leave-one-out >= {RULE['loo']:.0%} of the drop and "
               f"near-optimal runs (>= {RULE['near']:.0%} of the best drop, of {RULE['runs']}) agree, mean cosine >= "
               f"{RULE['cos']}; 'keeps the shape' = forced moves added back so the made moves stay legal. Per moment, "
               f"made units (leave-one-out share, cosine):")
    out.append(t[["phase", "rule_made", "rule_keeps", "rule_n_near", "rule_feasible"]].to_string(index=False))
    out.append(f"rule: median {t.rule_n_made.median():.0f} units made (back line made in {int(t.rule_line.sum())} of "
               f"{len(t)}), {int(t.rule_n_keeps.sum())} 'keeps the shape' moves in all; threat score at the rule's "
               f"shape relative to actual, median {t.score_key_rule.median():.2f} (all moves "
               f"{t.score_best.median():.2f}); illegal rule shapes {int((~t.rule_feasible).sum())}")
    out.append(f"extrapolation cap binds at the best shape in {int(t.cap_binds.sum())} of {len(t)}; best danger capped vs "
               f"uncapped (same shape): " + ", ".join(f"{a:.3f}/{b:.3f}" for a, b in zip(t.p_best, t.p_best_uncapped)))
    out.append(f"median share of the whole drop the key moves get alone: {t.key_share.median():.0%}; moments where "
               f"the best shape changes how many are onside: {int((t.onside_1 != t.onside_0).sum())} of {len(t)}; "
               f"median deepest-defender change {(t.deepest_1 - t.deepest_0).median():+.2f} m "
               f"(range {(t.deepest_1 - t.deepest_0).min():+.2f} to {(t.deepest_1 - t.deepest_0).max():+.2f})")
    co = model.params
    con = pd.DataFrame({tm: co[tm] * (t[f"{tm}_1"] - t[f"{tm}_0"]) for tm in TERMS})
    con["score + open so far"] = con.lscore + con.persist
    con = con.drop(columns=["lscore", "persist"])
    con["total"] = con.sum(1)
    out.append("\nwhere the drop comes from: coefficient x change in log-odds, per moment (negative = safer):")
    out.append(pd.concat([t.phase, con], axis=1).round(3).to_string(index=False))
    out.append("share of the total drop by term: " + ", ".join(
        f"{c} {con[c].sum() / con.total.sum():.0%}" for c in con.columns if c != "total"))
    out.append("held counts as they would have moved (not in the objective): " + ", ".join(
        f"{c} {(t[f'{c}_1'] - t[f'{c}_0']).abs().sum():g} steps" for c in COUNTS))
    sane = {tm: round(float((t[f"{tm}_0"] - t[f"{tm}_stored"]).abs().max()), 4) for tm in CHECKED}
    out.append(f"\nrecomputed at the actual shape vs the stored features, max |difference|: {sane}")
    if f"{CHECKED[0]}_now" in t:
        out.append("the same at the moment as it is (attack not moved on; the line above differs where a measure "
                   "uses the ball or the attackers, which score_run moves on 0.7 s): "
                   + str({tm: round(float((t[f"{tm}_now"] - t[f"{tm}_stored"]).abs().max()), 4) for tm in CHECKED}))
    if "o_regain_rule" in t:
        sh_ = (t.o_regain_rule.abs() / (t.o_danger_rule.abs() + t.o_regain_rule.abs())).replace([np.inf], np.nan)
        out.append(f"\noption B: at the rule's shape, danger change (chance) median {t.o_danger_rule.median():+.5f}, "
                   f"regain given away x V_reg median {t.o_regain_rule.median():+.6f}; regain side's share of the two, "
                   f"median {sh_.median():.1%} (max {sh_.max():.1%})")
    out.append(f"\noptimiser runs per moment (restart fix, 11 Dec): {', '.join(map(str, t.runs_made))} "
               f"(of which shrunk towards the real shape: {', '.join(map(str, t.runs_shrunk))})")
    if anchor:
        out.append("anchored start per moment: time on the ball " + ", ".join(
            "none" if not np.isfinite(x) else f"{x:.1f}" for x in t.t_ball) + " s; start used "
            + ", ".join(f"{x:.1f}" for x in t.t_used) + " s before; typical reach "
            + ", ".join(f"{x:.2f}" for x in t.reach_m) + " m; defenders who really went further than typical "
            + ", ".join(map(str, t.n_past_typ)) + f" (of {int(t.n_def.iloc[0])}); start frame scored as a moment "
            + f"(map in the first panel) {int(t.start_map.sum())} of {len(t)}")
        out.append("back line's mean depth change from the start (m; - = deeper): real "
                   + ", ".join(f"{x:+.2f}" for x in t.line_real) + "; advised (rule) "
                   + ", ".join(f"{x:+.2f}" for x in t.line_rule) + "; all moves "
                   + ", ".join(f"{x:+.2f}" for x in t.line_best))
    out.append(f"option C: advice line = threat score >= {cut:.3f} (design {ADVISE_Q:.0%} quantile); "
               f"{int(t.advise.sum())} of {len(t)} slice moments at or above it")
    out.append(f"\nmedian avoidable {t.avoidable.median():.4f} ({t.rel.median():.1%} of the actual chance); "
               f"median movers {t.movers.median():.0f} of {t.n_def.median():.0f}; defenders highlighted at the "
               f"default thresholds (>= 1 m and >= 10% of the drop alone): median {t.n_share10.median():.0f}; "
               f"run time {time.time() - t0:.0f} s")
    text = "\n".join(out)
    (V3 / f"v3_position{tag(variant, name)}.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    if anchor:                    # task 18: three real panels; first panel with and without its map, three reds
        for red in RED_STYLES:
            for sm in (True, False):
                figure_anchor(name=name, variant=variant, red=red, start_map=sm)
        return
    figure(variant=variant, level="rule", name=name)  # the adopted move rule (10 Dec); the levels stay as options
    figure(variant=variant, name=name)
    figure(variant=variant, show="all", name=name)
    figure(variant=variant, weak=True, name=name)
    figure(variant=variant, level="off", name=name)
    if variant in UNIT_VARIANTS:
        figure(variant=variant, line=False, name=name)


ATT_STYLES = ("arrow", "ghost", "lead")


def figure(dist=1.0, share=0.10, variant="rules", show="key", weak=False, level="default", line=True,
           att_style="ghost", name=""):
    """Per phase, one figure: each moment's actual shape (left) and recommended shape (right), side by side, with
    the predicted danger. A key move is >= dist m and saves >= share of the moment's drop on its own (decision log
    4 Dec). show="key" (default, 5 Dec): the right panel applies only the key moves (fixed at the run's defaults,
    1 m and 10%), every other defender stays at actual, and its danger and space are for that shape. show="all": the
    full optimum, key moves highlighted at dist/share and the rest drawn pale (the 4 Dec look).
    att_style, for variants that carry the attack on 0.7 s (Ben, 10 Dec: "The arrow for attackers isn't clear enough
    to show where they were before"): "arrow" = right panel, attacker at 0.7 s with a thin arrow from now (the 10 Dec
    look); "ghost" = right panel, a faded X where he is now joined by a dashed line to the solid X at 0.7 s; "lead" =
    left panel, a bold arrow from where he is now to where he will be, right panel the X there, no arrow. Ben chose
    "ghost" (10 Dec: "the hollow crosses are a better representation"); the others stay as options.
    Variants that carry the attack on get three panels (Ben, 10 Dec, agreed): now | 0.7 s on with the defenders
    standing still (the only panel showing the attackers' movement) | 0.7 s on with the moves (attackers where they
    are, defenders' moves as hollow circle, dashed line, filled spot). Close/open on the right compare with the
    middle, so each change between panels has one cause."""
    assert att_style in ATT_STYLES, att_style
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from mplsoccer import Pitch
    t = pd.read_parquet(V3 / f"v3_position{tag(variant, name)}.parquet")
    z = np.load(V3 / f"v3_position_arrays{tag(variant, name)}.npz")
    reach = float(z["reach"])
    reach_s = float(z["reach_window"]) if "reach_window" in z else REACT / 10
    RED, GREY, BLUE, PALE, GREEN, ORANGE = "#e03131", "#adb5bd", "#1c7ed6", "#a5d8ff", "#2f9e44", "#f08c00"
    KEEP = "#74c0fc"            # level "rule": a move made only to keep the shape legal
    LIGHT = "#ffc9c9"           # weak=True: still threatening, but the moves cut its weight in the score by >= WEAK_CUT
    for ph in PHASES:
        ks = [k for k in range(len(t)) if t.phase.iloc[k] == ph]
        if not ks:                  # a run on named moments may not cover every phase
            assert name, f"slice has no {ph} moment"
            continue
        three = bool(ahead_of(variant))
        fig, axes = plt.subplots(len(ks), 3 if three else 2, figsize=(19 if three else 13, 4.0 * len(ks) + 1.7),
                                 squeeze=False)      # 2-D even when C leaves a phase one moment (10 Dec)
        for row_ax, k in zip(axes, ks):
            g = lambda n: z[f"m{k}_{n}"]
            L, W = g("LW")
            P0, v, reach_ok, cells = g("P0"), g("v"), g("reach"), g("cells")
            unit = bool(z[f"m{k}_unit"][0]) if f"m{k}_unit" in z else False
            back = g("back") if f"m{k}_back" in z else np.zeros(len(P0), bool)
            sfx = "" if level == "default" else f"_{level}"
            if show == "key":
                P1, S1, reach1 = g(f"Pkey{sfx}"), g(f"Skey{sfx}"), g(f"reachkey{sfx}")
                p1 = t[f"p_key_{level}"].iloc[k] if f"p_key_{level}" in t else t.p_key.iloc[k]
                hi = g(f"key{sfx}") if f"m{k}_key{sfx}" in z else np.hypot(*(P1 - P0).T) > 0
                keeps = g("keeps_rule") if level == "rule" else np.zeros(len(P0), bool)
            else:
                keeps = np.zeros(len(P0), bool)
                P1, S1, reach1, p1 = g("P1"), g("S1"), g("reach1"), t.p_best.iloc[k]
                hi = (np.hypot(*(P1 - P0).T) >= dist) & (g("solo")[:, 1] >= share)
            threat0 = (g("S0") >= ON_P) & (v >= ON_V) & reach_ok        # keep the threatening space in view
            pts = np.vstack([P0, P1, g("ball")[None, :], cells[threat0]])
            x0, x1 = max(pts[:, 0].min() - 14, -2), min(pts[:, 0].max() + 14, L + 2)
            y0, y1 = max(pts[:, 1].min() - 12 + W / 2, -2), min(pts[:, 1].max() + 12 + W / 2, W + 2)
            as_is = f"m{k}_S0now" in z    # score_run: the left panel is the moment as it is (Ben, 10 Dec)
            left = (g("S0now"), g("reachnow")) if as_is else (g("S0"), reach_ok)
            panels = [("now", row_ax[0], left[0], t.p_actual.iloc[k], left[1])]
            if three:
                panels.append(("still", row_ax[1], g("S0"), np.nan, reach_ok))
            panels.append(("moves", row_ax[-1], S1, p1, reach1))
            for role, ax, S, p, rk in panels:
                side = int(role == "moves")
                Pitch(pitch_type="custom", pitch_length=L, pitch_width=W, line_color="#888",
                      linewidth=0.8).draw(ax=ax)
                open_ = (S >= ON_P) & (v >= ON_V)
                was = (g("S0") >= ON_P) & (v >= ON_V) & reach_ok             # threatening at the actual shape
                now = open_ & rk
                new = now & ~was if side == 1 else np.zeros_like(open_)
                ax.scatter(cells[open_ & ~rk, 0], cells[open_ & ~rk, 1] + W / 2, marker="s", s=22,
                           color=GREY, alpha=0.5, lw=0)
                # weak option (7 Dec): a cell that stays threatening but whose weight in the score (S^a x V^b, the
                # v3 pick) fell by >= WEAK_CUT is drawn light, so a drop with no closed cells shows where it came from
                pkw = json.loads((V3 / "v3_pick.json").read_text(encoding="utf-8"))
                wt = lambda S_, r_: np.where(r_, S_, 0) ** pkw["a"] * v ** pkw["b"]
                weaker = (now & was & (wt(S, rk) <= (1 - WEAK_CUT) * wt(g("S0"), reach_ok))
                          if weak and side == 1 else np.zeros_like(open_))
                ax.scatter(cells[now & ~new & ~weaker, 0], cells[now & ~new & ~weaker, 1] + W / 2,
                           marker="s", s=22, color=RED, alpha=0.55, lw=0)
                ax.scatter(cells[weaker, 0], cells[weaker, 1] + W / 2, marker="s", s=22, color=LIGHT, alpha=0.9,
                           lw=0)
                if side == 1:                                 # threat the moves take away, and threat they open
                    gone = was & ~now
                    ax.scatter(cells[gone, 0], cells[gone, 1] + W / 2, marker="s", s=22, color=GREEN, alpha=0.8,
                               lw=0)
                    ax.scatter(cells[new, 0], cells[new, 1] + W / 2, marker="s", s=22, color=ORANGE, alpha=0.9,
                               lw=0)
                if three and role == "moves":                  # attackers where they are, no movement drawn
                    ax.scatter(g("Afut")[:, 0], g("Afut")[:, 1] + W / 2, s=60, color="#c92a2a", marker="X",
                               edgecolor="white", lw=0.6, zorder=4)
                elif f"m{k}_Afut" in z and role == "now" and as_is:  # left: attackers where they are now
                    An, Af = g("Anow"), g("Afut")
                    if att_style == "lead":                    # bold arrow to where he'll be in 0.7 s
                        for a, b in zip(An, Af):
                            if np.hypot(*(b - a)) > 0.3:
                                ax.annotate("", xy=(b[0], b[1] + W / 2), xytext=(a[0], a[1] + W / 2),
                                            arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3",
                                                            color="#c92a2a", lw=1.8, shrinkA=3, shrinkB=0),
                                            zorder=5)
                    ax.scatter(An[:, 0], An[:, 1] + W / 2, s=60, color="#c92a2a", marker="X",
                               edgecolor="white", lw=0.6, zorder=4)
                elif f"m{k}_Afut" in z and att_style in ("ghost", "lead"):
                    An, Af = g("Anow"), g("Afut")
                    if att_style == "ghost":                   # faded X now, dashed line to the X in 0.7 s
                        for a, b in zip(An, Af):
                            ax.plot([a[0], b[0]], [a[1] + W / 2, b[1] + W / 2], color="#c92a2a", lw=1.1, ls=(0, (2, 1.5)),
                                    alpha=0.8, zorder=3)
                        ax.scatter(An[:, 0], An[:, 1] + W / 2, s=55, facecolor="none", edgecolor="#c92a2a",
                                   marker="X", lw=0.9, alpha=0.6, zorder=3)
                    ax.scatter(Af[:, 0], Af[:, 1] + W / 2, s=60, color="#c92a2a", marker="X", edgecolor="white",
                               lw=0.6, zorder=4)
                elif f"m{k}_Afut" in z:
                    # score_run (Ben, 10 Dec): attackers drawn where they are in 0.7 s if they keep going (what the
                    # space is scored against), with an arrow from where they are at the moment; no marker there
                    An, Af = g("Anow"), g("Afut")
                    for a, b in zip(An, Af):
                        if np.hypot(*(b - a)) > 0.3:
                            ax.annotate("", xy=(b[0], b[1] + W / 2), xytext=(a[0], a[1] + W / 2),
                                        arrowprops=dict(arrowstyle="-|>", color="#c92a2a", lw=0.9, alpha=0.7,
                                                        shrinkA=0, shrinkB=4), zorder=4)
                    ax.scatter(Af[:, 0], Af[:, 1] + W / 2, s=60, color="#c92a2a", marker="X", edgecolor="white",
                               lw=0.6, zorder=4)
                else:
                    ax.scatter(L - g("A")[:, 0], g("atty") + W / 2, s=60, color="#c92a2a", marker="X",
                               edgecolor="white", lw=0.6, zorder=4)
                bl = g("ballnow") if as_is and role == "now" else g("ball")
                ax.scatter(*(bl + [0, W / 2]), s=30, color="black", zorder=6)
                if line and unit and back.sum() >= 2:           # back line drawn as a line (sorted across)
                    o = np.where(back)[0][np.argsort(P0[back, 1])]
                    ax.plot(P0[o, 0], P0[o, 1] + W / 2, color=BLUE, lw=0.8, ls="--" if side else "-", alpha=0.35,
                            zorder=3)
                    if side == 1:
                        o1 = np.where(back)[0][np.argsort(P1[back, 1])]
                        ax.plot(P1[o1, 0], P1[o1, 1] + W / 2, color=BLUE, lw=1.2, alpha=0.5, zorder=3)
                if role == "still":
                    ax.scatter(P0[:, 0], P0[:, 1] + W / 2, s=70, color=BLUE, edgecolor="white", zorder=5)
                    lsx = lambda S_, r_: float(np.log(max(ts.scores(np.where(r_, S_, 0)[None, :], v, pkw["a"],
                                                                     pkw["b"], pkw["how"], pkw["temp"])[0], 1e-9)))
                    ch = np.exp(lsx(S, rk) - lsx(left[0], left[1])) - 1
                    ax.set_title(f"0.7 s ON, ATTACKERS CARRY ON, DEFENDERS STAND STILL\nthreat score {int(round(100 * ch)):+d}% "
                                 f"vs now", fontsize=8.5, loc="left")
                elif side == 0:
                    ax.scatter(P0[:, 0], P0[:, 1] + W / 2, s=70, color=BLUE, edgecolor="white", zorder=5)
                    ax.set_title(f"{'NOW' if three else 'ACTUAL'} · predicted danger {p:.1%}", fontsize=10, loc="left")
                else:
                    ax.scatter(P0[hi, 0], P0[hi, 1] + W / 2, s=70, facecolor="none", edgecolor=BLUE, lw=1,
                               ls="--", zorder=4)
                    # rule figures (Ben, 10 Dec): no arrows for defenders, just the hollow circle where he was and
                    # the filled one where he goes; the older looks keep their arrows
                    for i in (np.where(hi)[0] if level == "rule" else []):   # ghost (Ben, 10 Dec): dashed line
                        ax.plot([P0[i, 0], P1[i, 0]], [P0[i, 1] + W / 2, P1[i, 1] + W / 2], color=KEEP if keeps[i]
                                else BLUE, lw=1.1, ls=(0, (2, 1.5)), alpha=0.8, zorder=4)
                    for i in (np.where(hi)[0] if level != "rule" else []):   # "keeps the shape": dashed, lighter
                        a, b = P0[i], P1[i]
                        ax.annotate("", xy=(b[0], b[1] + W / 2), xytext=(a[0], a[1] + W / 2),
                                    arrowprops=dict(arrowstyle="-|>", color=KEEP if keeps[i] else BLUE,
                                                    lw=1.2 if keeps[i] else 1.6, ls="--" if keeps[i] else "-",
                                                    shrinkA=4, shrinkB=5), zorder=6)
                    ax.scatter(P1[~hi, 0], P1[~hi, 1] + W / 2, s=70, color=PALE if show == "all" else BLUE,
                               edgecolor="white", zorder=5)
                    # see-through (8 Dec: a marker hid the green cell under it); level "off": size by distance moved
                    size = (40 + 70 * np.clip(np.hypot(*(P1 - P0).T) / 2.35, 0, 1))[hi] if level == "off" else 70
                    mk = hi & ~keeps
                    ax.scatter(P1[mk, 0], P1[mk, 1] + W / 2, s=size if np.isscalar(size) else size[mk[hi]],
                               color=BLUE, edgecolor="black", lw=1.2, alpha=0.7, zorder=7)
                    ax.scatter(P1[keeps, 0], P1[keeps, 1] + W / 2, s=70, color=KEEP, edgecolor="black", lw=0.8,
                               alpha=0.7, zorder=7)
                    extra = (f" · all moving {t.p_best.iloc[k]:.1%}" if show == "key" else
                             f" · {int(hi.sum())} key move(s)")
                    line_key = unit and back.sum() >= 2 and mk[back].all()
                    if level == "rule":
                        n_o = int(mk[~back].sum()) if line_key else int(mk.sum())
                        n_lab = ((f"BACK LINE + {n_o} MORE" if n_o else "BACK LINE") if line_key
                                 else f"{n_o} PLAYER{'' if n_o == 1 else 'S'}") + " MOVED"
                        n_lab += f", {int(keeps.sum())} TO KEEP THE SHAPE" if keeps.any() else ""
                        n_lab = "NO MOVE PASSES THE RULE" if not hi.any() else n_lab
                    else:
                        n_lab = ("ALL MOVES MADE" if level == "off" else
                                 (f"BACK LINE + {int(mk[~back].sum())}" if line_key else f"{int(mk.sum())}")
                                 + " KEY MOVE(S)")
                    scol = (f"score_key_{level}" if show == "key" else "score_best")
                    s_txt = (f"threat score {100 * (t[scol].iloc[k] - 1):+.0f}%{' vs still' if three else ''} · "
                             if scol in t else "")
                    sep = "\n" if level == "rule" else " · "      # rule: two lines, so the title fits the panel
                    head = n_lab + ('' if level in ('off', 'rule') else ' ONLY') if show == 'key' else 'ALL MOVES'
                    dang = (f"{s_txt}danger {p:.1%} ({100 * (p - t.p_actual.iloc[k]):+.1f} pts"
                            ")")
                    # rule: two lines, the "all moving" note on the first so the second fits a three-panel figure
                    ax.set_title(f"{head}{extra}\n{dang}" if level == "rule" else f"{head}{sep}{dang}{extra}",
                                 fontsize=8.5, loc="left")
                ax.set_xlim(x0, x1)
                ax.set_ylim(y0, y1)
            row_ax[0].text(0, 1.10, f"{ph.replace('_', ' ')} · match {t.match_id.iloc[k]} · frame "
                           f"{t.frame.iloc[k]}" + (" · shot or box entry followed" if t.y.iloc[k] else ""),
                           transform=row_ax[0].transAxes, fontsize=11, fontweight="bold")
        mw = "move made" if level == "rule" else "key move"
        handles = [Line2D([], [], marker="o", ls="", color=BLUE, mec="white", ms=9, label="defender (actual)"),
                   Line2D([], [], marker="o", ls="", color=BLUE, mec="black", ms=9, label=f"{mw}: recommended spot"),
                   Line2D([], [], marker="o", ls=(0, (2, 1.5)) if level == "rule" else "", mfc="none", mec=BLUE,
                          color=BLUE, ms=9, label=f"{mw}: where he was" + (", dashed to his spot" if level == "rule"
                                                                           else "")),
                   *([Line2D([], [], marker="o", ls="", color=KEEP, mec="black", ms=9,
                             label="keeps the shape (needed so the moves made stay within the rules)")]
                     if level == "rule" else []),
                   *([Line2D([], [], marker="o", ls="", color=PALE, mec="white", ms=9,
                             label="small adjustment (not highlighted)")] if show == "all" else []),
                   Line2D([], [], marker="X", ls="", color="#c92a2a", ms=9,
                          label=({"arrow": "attacker (right: in 0.7 s if he keeps going, arrow from where he is now)",
                                  "ghost": ("attacker (middle and right: in 0.7 s if he keeps going)" if three
                                            else "attacker (right: in 0.7 s if he keeps going)"),
                                  "lead": "attacker (left: now, arrow to where he is in 0.7 s; right: there)"}[att_style]
                                 if ahead_of(variant) else "attacker")),
                   *([Line2D([], [], marker="X", ls=(0, (2, 1.5)), color="#c92a2a", mfc="none", alpha=0.7, ms=8,
                             label="attacker now (hollow), dashed to 0.7 s on" + (" (middle)" if three else ""))]
                     if ahead_of(variant) and att_style == "ghost" else []),
                   Line2D([], [], marker="o", ls="", color="black", ms=6, label="ball"),
                   Patch(color=RED, alpha=0.55, label="threatening space an attacker or the carrier can reach in time"),
                   Patch(color=GREY, alpha=0.5, label="open, but nobody can reach it in time (not counted)"),
                   Patch(color=GREEN, alpha=0.8, label="threatening space the moves close"),
                   Patch(color=ORANGE, alpha=0.9, label="threatening space the moves open")]
        if weak:
            handles.append(Patch(color=LIGHT, alpha=0.9, label=f"still threatening, weight cut >= {WEAK_CUT:.0%}"))
        if variant in UNIT_VARIANTS:
            handles.append(Line2D([], [], color=BLUE, lw=2, label="back line: recommended (dashed: actual)"))
        fig.legend(handles=handles, loc="lower center", ncol=3 if len(handles) <= 11 else 4, frameon=False,
                   fontsize=9 if len(handles) <= 11 else 8)
        rules = {"open": "retreat and line rules off", "unit": "retreat allowed, back line moves as a unit (±0.5 m)",
                 "score": "moves minimise the threat score; retreat allowed, back line moves as a unit (±0.5 m)",
                 "score_run": "moves minimise the threat score with attackers carrying on their runs 0.7 s; back line a unit",
                 "score_run_regain": "moves weigh danger conceded against regains given away, attackers carrying on "
                                     "0.7 s; back line a unit",
                 "score_regain": "moves weigh danger conceded against regains given away, attackers where they are; "
                                 "back line a unit"
                 }.get(variant, "no retreat, deepest defender within 1 m")
        rule_txt = (f"Move made = putting him back loses at least {RULE['loo']:.0%} of the drop, and the solver moves him "
                    f"the same way from other starts" if level == "rule" else
                    f"Key move = at least {1 if show == 'key' else dist:g} m and saves at least "
                    f"{0.1 if show == 'key' else share:.0%} of the drop on its own")
        fig.suptitle(f"v3 positioning, {ph.replace('_', ' ')} (design matches), own goal on the left; {rules}\n"
                     + ("Left: now; middle: 0.7 s on, attackers carry on, defenders stand still; right: 0.7 s on "
                        "with the moves (close/open compared with the middle). " if three else "")
                     + f"Every defender may move up to {reach:.1f} m ({reach_s:g} s, 75th percentile of design displacement)."
                     + f"{chr(10) if level == 'rule' else ' '}"
                     f"{rule_txt}"
                     + ("; only those moves are made on the right" if show == "key" else ""), fontsize=11)
        H = fig.get_figheight()            # legend and title bands fixed in inches, whatever the row count
        fig.tight_layout(rect=(0, 1.05 / H, 1, 1 - (0.65 if level == "rule" else 0.42) / H))
        fig.savefig(V3 / f"fig_v3_position_{ph}{tag(variant, name)}{'' if show == 'key' else '_all'}"
                         f"{'_weak' if weak else ''}{'' if level == 'default' else '_' + level}"
                         f"{'' if line else '_noline'}{'' if att_style == 'ghost' else '_att' + att_style}.png",
                    dpi=110)
        plt.close(fig)


# threatening cells' red (Ben, 11 Dec: "can we just show the red cells a bit lighter?"): the current shade kept beside
# a paler colour and a more see-through one, picked by eye
RED_STYLES = {"current": ("#e03131", 0.55), "pale": ("#ff8787", 0.45), "clear": ("#e03131", 0.30)}


LINKS = ("faint", "solid", "arrow")   # real spot -> advised spot (Ben, 11 Dec: "hard to tell which hollow circle the
#                                       player is related to"): the first look, a firmer line, a line with an arrowhead.
#                                       Ben chose solid ("A firmer, solid line is just what I need"; "Don't zoom in")


def figure_anchor(name="", variant="score_regain_anchor", red="pale", start_map=True, dist_key=False, link="solid",
                  view="wide"):
    """Task 18's figure (decision log 11 Dec), per phase, one row per moment, three real panels: the start (the
    defenders t s before the moment, where they could have gone from; its threat map if start_map and the frame is a
    moment) | what happened (the real moment, its map and danger) | the advice (the move rule's shape against the same
    attack: a hollow circle where each moved defender really ended up, a faint dashed line to where he should have).
    Close/open on the right compare with the middle. dist_key: numbered moved defenders and a key of "real / advised /
    max" metres from his start in the advice panel's corner (off since Ben, 11 Dec: "I also don't want that text in
    the bottom right"; kept as an option)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from mplsoccer import Pitch
    assert variant in ANCHOR_VARIANTS and red in RED_STYLES and link in LINKS, (variant, red, link)
    LINK = "#1864ab"            # darker than the defenders' blue, so the link reads over the back line
    t = pd.read_parquet(V3 / f"v3_position{tag(variant, name)}.parquet")
    z = np.load(V3 / f"v3_position_arrays{tag(variant, name)}.npz")
    RED, RA = RED_STYLES[red]
    GREY, BLUE, GREEN, ORANGE, KEEP, ATT = "#adb5bd", "#1c7ed6", "#2f9e44", "#f08c00", "#74c0fc", "#c92a2a"

    def cells_layer(ax, cells, S, v, rk, W, was=None):
        """Threatening (red) and open-but-unreachable (grey) cells; with `was` (the real moment's threatening cells),
        also the ones the moves close (green) and open (orange)."""
        open_ = (S >= ON_P) & (v >= ON_V)
        now = open_ & rk
        ax.scatter(cells[open_ & ~rk, 0], cells[open_ & ~rk, 1] + W / 2, marker="s", s=22, color=GREY, alpha=0.5, lw=0)
        new = now & ~was if was is not None else np.zeros_like(now)
        ax.scatter(cells[now & ~new, 0], cells[now & ~new, 1] + W / 2, marker="s", s=22, color=RED, alpha=RA, lw=0)
        if was is not None:
            for m_, col, al in ((was & ~now, GREEN, 0.8), (new, ORANGE, 0.9)):
                ax.scatter(cells[m_, 0], cells[m_, 1] + W / 2, marker="s", s=22, color=col, alpha=al, lw=0)

    def players(ax, D, A, ball, W, **kw):
        ax.scatter(D[:, 0], D[:, 1] + W / 2, s=70, color=BLUE, edgecolor="white", zorder=5, **kw)
        ax.scatter(A[:, 0], A[:, 1] + W / 2, s=60, color=ATT, marker="X", edgecolor="white", lw=0.6, zorder=4)
        if np.isfinite(ball).all():
            ax.scatter(ball[0], ball[1] + W / 2, s=30, color="black", zorder=6)

    for ph in PHASES:
        ks = [k for k in range(len(t)) if t.phase.iloc[k] == ph]
        if not ks:
            assert name, f"slice has no {ph} moment"
            continue
        fig, axes = plt.subplots(len(ks), 3, figsize=(16.5, 5.1 * len(ks) + 2.6), squeeze=False)
        for row_ax, k in zip(axes, ks):
            g = lambda n: z[f"m{k}_{n}"]
            L, W = g("LW")
            P0, v, cells, back = g("P0"), g("v"), g("cells"), g("back")
            Ps, P1, hi, keeps = g("Pstart"), g("Pkey_rule"), g("key_rule"), g("keeps_rule")
            A = np.c_[L - g("A")[:, 0], g("atty")]
            was = (g("S0") >= ON_P) & (v >= ON_V) & g("reach")
            has_map = start_map and f"m{k}_Sstart_map" in z
            # wide: every player and the threatening space in view; tight (Ben, 11 Dec, telling the moves apart):
            # the defenders and the ball only, so a 1-3 m move is bigger on the page
            pts = np.vstack([Ps, P0, P1, g("ball")[None, :]] + ([cells[was]] if view == "wide" else []))
            mx, my = (12, 10) if view == "wide" else (5, 5)
            x0, x1 = max(pts[:, 0].min() - mx, -2), min(pts[:, 0].max() + mx, L + 2)
            y0, y1 = max(pts[:, 1].min() - my + W / 2, -2), min(pts[:, 1].max() + my + W / 2, W + 2)
            for ax in row_ax:
                Pitch(pitch_type="custom", pitch_length=L, pitch_width=W, line_color="#888", linewidth=0.8).draw(ax=ax)
            # 1: the start
            ax = row_ax[0]
            if has_map:
                cells_layer(ax, g("cellsstart_map"), g("Sstart_map"), g("vstart_map"), g("reachstart_map"), W)
            players(ax, Ps, g("Astart"), g("ballstart"), W)
            tb, tu = t.t_ball.iloc[k], t.t_used.iloc[k]
            why = ("when he got the ball" if np.isfinite(tb) and BALL_T_MIN <= tb <= BALL_T_MAX else
                   f"he'd had the ball {tb:.1f} s; at least the {BALL_T_MIN:g} s reaction time" if np.isfinite(tb)
                   and tb < BALL_T_MIN else f"he'd had the ball {tb:.1f} s; capped at {BALL_T_MAX:g} s"
                   if np.isfinite(tb) else "no possession under way")
            ax.set_title(f"START · {tu:.1f} s EARLIER ({why})\neach defender may end up within "
                         f"{t.reach_m.iloc[k]:.1f} m of here, or as far as he really went"
                         + ("" if has_map or not start_map else "\nno map: the frame isn't a scored moment"),
                         fontsize=8, loc="left")
            # 2: what happened
            ax = row_ax[1]
            cells_layer(ax, cells, g("S0"), v, g("reach"), W)
            players(ax, P0, A, g("ball"), W)
            ax.set_title(f"WHAT HAPPENED\npredicted danger {t.p_actual.iloc[k]:.1%}", fontsize=9, loc="left")
            # 3: the advice
            ax = row_ax[2]
            cells_layer(ax, cells, g("Skey_rule"), v, g("reachkey_rule"), W, was=was)
            if back.sum() >= 2:                       # back line: real (faint) and advised
                for P_, ls, al in ((P0, "--", 0.3), (P1, "-", 0.5)):
                    o = np.where(back)[0][np.argsort(P_[back, 1])]
                    ax.plot(P_[o, 0], P_[o, 1] + W / 2, color=BLUE, lw=1.0, ls=ls, alpha=al, zorder=3)
            ax.scatter(P0[hi, 0], P0[hi, 1] + W / 2, s=70, facecolor="none", edgecolor=BLUE, lw=1, ls="--", zorder=4)
            key_txt = []
            for n_, i in enumerate(np.where(hi)[0], 1):   # line, real spot -> advised spot (Ben, 11 Dec)
                col = KEEP if keeps[i] else (BLUE if link == "faint" else LINK)
                a_, b_ = (P0[i, 0], P0[i, 1] + W / 2), (P1[i, 0], P1[i, 1] + W / 2)
                if link == "arrow":
                    ax.annotate("", xy=b_, xytext=a_, zorder=6, arrowprops=dict(
                        arrowstyle="-|>,head_length=0.4,head_width=0.2", color=col, lw=1.3, shrinkA=4, shrinkB=5))
                else:
                    ax.plot(*zip(a_, b_), color=col, zorder=6 if link == "solid" else 4,
                            **({"lw": 1.0, "ls": (0, (2, 1.5)), "alpha": 0.45} if link == "faint" else
                               {"lw": 1.5, "alpha": 0.9}))
                if dist_key:
                    ax.annotate(str(n_), (P1[i, 0], P1[i, 1] + W / 2), xytext=(5, 4), textcoords="offset points",
                                fontsize=7, fontweight="bold", color="#1864ab", zorder=8)
                    key_txt.append(f"{n_}: real {g('went')[i]:.1f}, advised {np.hypot(*(P1[i] - Ps[i])):.1f}, "
                                   f"max {g('reachi')[i]:.1f}")
            if key_txt:                               # metres from his start (option: dist_key)
                ax.text(0.99, 0.01, "metres from his start\n" + "\n".join(key_txt), transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=6.5, color="#1864ab", zorder=9,
                        bbox=dict(facecolor="white", alpha=0.85, lw=0, pad=2))
            ax.scatter(P1[~hi, 0], P1[~hi, 1] + W / 2, s=70, color=BLUE, edgecolor="white", zorder=5)
            mk = hi & ~keeps
            ax.scatter(P1[mk, 0], P1[mk, 1] + W / 2, s=70, color=BLUE, edgecolor="black", lw=1.2, alpha=0.7, zorder=7)
            ax.scatter(P1[keeps, 0], P1[keeps, 1] + W / 2, s=70, color=KEEP, edgecolor="black", lw=0.8, alpha=0.7,
                       zorder=7)
            players(ax, np.empty((0, 2)), A, g("ball"), W)
            line_key = back.sum() >= 2 and mk[back].all()
            n_o = int(mk[~back].sum()) if line_key else int(mk.sum())
            n_lab = ("NO MOVE PASSES THE RULE" if not hi.any() else
                     ((f"BACK LINE + {n_o} MORE" if n_o else "BACK LINE") if line_key
                      else f"{n_o} PLAYER{'' if n_o == 1 else 'S'}") + " MOVED"
                     + (f", {int(keeps.sum())} TO KEEP THE SHAPE" if keeps.any() else ""))
            p, pa = t.p_key_rule.iloc[k], t.p_actual.iloc[k]
            ax.set_title(f"WHERE THEY SHOULD HAVE ENDED UP\npredicted danger {p:.1%} ({100 * (p - pa):+.1f} pts)\n"
                         f"{n_lab} · all moves {t.p_best.iloc[k]:.1%}", fontsize=8, loc="left")
            for ax in row_ax:
                ax.set_xlim(x0, x1)
                ax.set_ylim(y0, y1)
            row_ax[0].text(0, 1.17, f"{ph.replace('_', ' ')} · match {t.match_id.iloc[k]} · frame {t.frame.iloc[k]}"
                           + (" · shot or box entry followed" if t.y.iloc[k] else ""),
                           transform=row_ax[0].transAxes, fontsize=11, fontweight="bold")
        handles = [Line2D([], [], marker="o", ls="", color=BLUE, mec="white", ms=9, label="defender"),
                   Line2D([], [], marker="o", ls="", color=BLUE, mec="black", ms=9, label="move made: where he should be"),
                   Line2D([], [], marker="o", ls=(0, (2, 1.5)) if link == "faint" else "-", mfc="none", mec=BLUE, color=BLUE if link == "faint" else LINK, alpha=0.6 if link == "faint" else 0.9, ms=9,
                          label="where he really ended up, " + {"faint": "faint line", "solid": "line",
                                                                 "arrow": "arrow"}[link] + " to his spot"),
                   Line2D([], [], marker="o", ls="", color=KEEP, mec="black", ms=9,
                          label="keeps the shape (needed so the moves made stay within the rules)"),
                   Line2D([], [], marker="X", ls="", color=ATT, ms=9, label="attacker (where he really was)"),
                   Line2D([], [], marker="o", ls="", color="black", ms=6, label="ball"),
                   Patch(color=RED, alpha=RA, label="threatening space an attacker or the carrier can reach in time"),
                   Patch(color=GREY, alpha=0.5, label="open, but nobody can reach it in time (not counted)"),
                   Patch(color=GREEN, alpha=0.8, label="threatening space the moves close"),
                   Patch(color=ORANGE, alpha=0.9, label="threatening space the moves open"),
                   Line2D([], [], color=BLUE, lw=2, label="back line: advised (dashed: real)")]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
        fig.suptitle(f"v3 positioning, {ph.replace('_', ' ')} (design matches), own goal on the left. Moves weigh danger "
                     f"conceded against regains given away; the attack is as it really was; back line a unit (±0.5 m)."
                     f"\nEach defender starts where he was when the carrier got the ball (0.7-2.3 s before) and may end "
                     f"up as far from there as defenders typically get in that time (75th percentile) or as he really "
                     f"went.\nMove made = putting him back loses at least {RULE['loo']:.0%} of the drop, and the solver "
                     f"moves him the same way from other starts", fontsize=9.5)
        H = fig.get_figheight()
        fig.tight_layout(rect=(0, 1.15 / H, 1, 1 - 0.8 / H), h_pad=3.0)
        fig.savefig(V3 / f"fig_v3_position_{ph}{tag(variant, name)}{'' if start_map else '_nostartmap'}"
                         f"{'' if red == 'current' else '_red' + red}{'_distkey' if dist_key else ''}{'' if link == 'solid' else '_link' + link}{'' if view == 'wide' else '_' + view}.png", dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1:2] == ["figure_anchor"]:
        a = sys.argv[2:]
        kw = {k.lstrip("-"): v for k, v in zip(a[::2], a[1::2])}
        kw["start_map"] = kw.get("start_map", "1") != "0"
        kw["dist_key"] = kw.get("dist_key", "0") != "0"
        figure_anchor(**kw)
    elif sys.argv[1:2] == ["figure"]:
        a = sys.argv[2:]
        kw = {k.lstrip("-"): (v if k.lstrip("-") in ("variant", "show", "level", "name", "att_style") else float(v))
              for k, v in zip(a[::2], a[1::2])}
        kw["weak"] = bool(kw.get("weak", 0))
        kw["line"] = bool(kw.get("line", 1))
        figure(**kw)
    else:
        a = sys.argv[1:]
        only = ([tuple(int(v) for v in m.split(":")) for m in a[a.index("--moments") + 1].split(",")]
                if "--moments" in a else None)       # match:frame:team,...
        main(a[0] if a and not a[0].startswith("--") else "rules", cap="--no-cap" not in a, only=only,
             name=a[a.index("--name") + 1] if "--name" in a else "",
             reach_window=float(a[a.index("--reach-window") + 1]) if "--reach-window" in a else None)
