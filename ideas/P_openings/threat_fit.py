"""Idea P, threat model: fits and checks on the 6 design matches (plan docs/plans/2026-11-27-threat-model.md, Tasks
1-5). Every fit goes through `ac2.threat.require_design` (plan R1). Only data loaded through ac2.data / ac2.cleaning.

    python ideas/P_openings/threat_fit.py assumptions      (Task 1: A1, A2, A4)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ac2 import cleaning, threat

OUT = Path(__file__).resolve().parent / "output"


def passes(mid: int) -> pd.DataFrame:
    """Every pass by either team in a match: release (possession end), target, outcome, `high_pass`, and the next
    player possession (who started it, when, where). Event coordinates: each event's attacking frame, on halfway."""
    m = cleaning.load_clean(mid)
    ev = m.events
    pp = ev[ev.event_type == "player_possession"].sort_values("frame_start").reset_index(drop=True)
    p = pp[(pp.end_type == "pass") & pp.frame_end.notna()].copy()
    nxt = pp[["frame_start", "team_id", "player_id", "x_start", "y_start"]].rename(
        columns=lambda c: f"next_{c}")
    i = np.searchsorted(pp.frame_start.to_numpy(), p.frame_end.to_numpy(), side="left")
    ok = i < len(pp)
    p = p[ok].copy()
    p[nxt.columns] = nxt.iloc[i[ok]].to_numpy()
    p["match_id"] = mid
    return p


def assumptions():
    ids = threat.design_ids()
    threat.require_design(ids)
    p = pd.concat([passes(m) for m in ids], ignore_index=True)
    out = [f"Design passes: {len(p):,}"]
    for c in ("player_targeted_x_pass", "player_targeted_x_reception", "high_pass", "pass_outcome"):
        out.append(f"A1 {c}: filled {p[c].notna().mean():.3f}")
    out.append(f"A1 outcomes: {p.pass_outcome.value_counts(dropna=False).to_dict()}")
    out.append(f"A1 high_pass: {p.high_pass.value_counts(dropna=False).to_dict()}")
    same = p.next_team_id.astype(float) == p.team_id.astype(float)
    tgt = p.next_player_id.astype(float) == p.player_targeted_id.astype(float)
    out.append(f"A1 successful passes whose next possession is the targeted player's: "
               f"{(tgt[p.pass_outcome == 'successful']).mean():.3f}")
    un = p.pass_outcome == "unsuccessful"
    # next possession's start in the passing team's frame: the other team's frame flips both axes
    nx = np.where(same, p.next_x_start, -p.next_x_start.astype(float))
    ny = np.where(same, p.next_y_start, -p.next_y_start.astype(float))
    d = np.hypot(nx - p.player_targeted_x_pass, ny - p.player_targeted_y_pass)
    out.append(f"A2 unsuccessful passes: {int(un.sum())}; next possession by the other team "
               f"{(~same[un]).mean():.3f}; of those, started within 5 m of the target {(d[un & ~same] <= 5).mean():.3f}, "
               f"within 10 m {(d[un & ~same] <= 10).mean():.3f}")
    s = p[(p.pass_outcome == "successful") & tgt].copy()
    s["dur"] = (s.next_frame_start.astype(float) - s.frame_end.astype(float)) / 10
    s["dist"] = np.hypot(s.player_targeted_x_pass - s.x_end, s.player_targeted_y_pass - s.y_end)
    s = s[(s.dur > 0) & (s.dist > 5)]
    s["speed"] = s.dist / s.dur
    for hp, g in s.groupby(s.high_pass.astype(str)):
        out.append(f"A4 high_pass={hp}: n {len(g)}, speed median {g.speed.median():.1f} m/s (IQR "
                   f"{g.speed.quantile(.25):.1f}-{g.speed.quantile(.75):.1f}); distance median {g.dist.median():.1f} m")
    text = "\n".join(out)
    (OUT / "threat_assumptions.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


BANDWIDTHS = (3.0, 5.0, 7.0, 10.0)


def design_receptions() -> pd.DataFrame:
    path = OUT / "threat_rec_design.parquet"
    if path.exists():
        return pd.read_parquet(path)
    ids = threat.design_ids()
    rec = pd.concat([threat.reception_outcomes(m) for m in ids], ignore_index=True)
    rec.to_parquet(path, index=False)
    return rec


def calib_deciles(p: np.ndarray, y: np.ndarray) -> tuple[pd.DataFrame, int]:
    """Observed rate per predicted decile with a 95% Wilson interval; how many deciles' mean prediction is inside."""
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    rows = []
    for k in np.unique(q):
        pk, yk = p[q == k], y[q == k]
        n, o = len(yk), yk.mean()
        z = 1.96
        c = (o + z * z / (2 * n)) / (1 + z * z / n)
        h = z * np.sqrt(o * (1 - o) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        rows.append({"decile": int(k), "n": n, "pred": pk.mean(), "obs": o, "lo": c - h, "hi": c + h})
    t = pd.DataFrame(rows)
    return t, int(((t.pred >= t.lo) & (t.pred <= t.hi)).sum())


def value():
    """Task 2: V's bandwidth by leave-one-design-match-out log loss, decile calibration, the final grid and a map."""
    import matplotlib.pyplot as plt
    rec = design_receptions()
    ids = threat.design_ids()
    out = [f"Design receptions {len(rec):,}; outcome rate (shot or later box reception in 10 s) {rec.y.mean():.3f}"]
    best, best_ll, preds = None, np.inf, {}
    for bw in BANDWIDTHS:
        p_all = np.zeros(len(rec))
        for m in ids:
            g = threat.value_grid(rec[rec.match_id != m], bw)
            te = rec.match_id == m
            p_all[te] = threat.value_at(g, rec.rh[te], rec.ry[te])
        p_c = np.clip(p_all, 1e-4, 1 - 1e-4)
        ll = -np.mean(rec.y * np.log(p_c) + (1 - rec.y) * np.log(1 - p_c))
        out.append(f"bandwidth {bw:.0f} m: held-out log loss {ll:.4f}")
        preds[bw] = p_all
        if ll < best_ll:
            best, best_ll = bw, ll
    t, inside = calib_deciles(preds[best], rec.y.to_numpy())
    out.append(f"chosen bandwidth {best:.0f} m; decile calibration: {inside}/10 inside the 95% interval (bar >= 8)")
    out.append(t.round(4).to_string(index=False))
    grid = threat.value_grid(rec, best)
    np.save(OUT / "threat_V.npy", grid)
    (OUT / "threat_V_bandwidth.txt").write_text(f"{best}\n", encoding="utf-8", newline="\n")
    text = "\n".join(out)
    (OUT / "threat_v_calib.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=150)
    ax = axes[0]
    im = ax.imshow(grid, extent=(0, 106, -34, 34), origin="lower", cmap="Reds", vmin=0, aspect="equal")
    ax.set_xlim(0, 60)
    ax.set_title("V: chance of a shot or box reception in 10 s after receiving here", loc="left", fontsize=9)
    ax.set_xlabel("m from the defending goal line", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax = axes[1]
    ax.errorbar(t.pred, t.obs, yerr=[t.obs - t.lo, t.hi - t.obs], fmt="o", color="#2a78d6", capsize=2)
    lim = max(t.hi.max(), t.pred.max()) * 1.05
    ax.plot([0, lim], [0, lim], color="#9e9d97", lw=1)
    ax.set_xlabel("Predicted (held-out design match)", fontsize=8)
    ax.set_ylabel("Observed", fontsize=8)
    ax.set_title(f"Calibration by decile: {inside}/10 inside", loc="left", fontsize=9)
    ax.set_axisbelow(True)
    ax.grid(color="#e4e3df", lw=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "threat_fig_V.png")


SPEED = {True: 13.5, False: 11.2}          # m/s: lofted / ground pass medians (Task 1, A4); refined in Task 4
LIT = {"react": 0.7, "vmax": 5.0, "spread": 0.45}
OFFSIDE_TOL = 1.0


def match_situations(mid: int) -> list[dict]:
    """Each pass's situation at release, in raw pitch coordinates: defenders (incl. keeper) and onside attackers
    other than the passer, with velocities; ball; target; lofted flag; completed."""
    from ac2 import roles
    m = cleaning.load_clean(mid)
    meta = m.meta
    dirs = roles.directions(meta)
    lu = roles.lineup(meta)[["player_id", "team_id"]]
    pl = m.players[["frame", "player_id", "x_s", "y_s", "vx", "vy"]].dropna(subset=["x_s", "y_s"]).merge(lu,
                                                                                                         on="player_id")
    by = {f: g for f, g in pl.groupby("frame")}
    balls = m.frames.set_index("frame")[["ball_x", "ball_y", "ball_z"]]
    p = passes(mid)
    p = p[(p.pass_outcome != "offside") & p.player_targeted_x_pass.notna()]
    out = []
    for e in p.itertuples():
        fr, team, per = int(e.frame_end), int(e.team_id), int(e.period)
        g = by.get(fr)
        if g is None or fr not in balls.index or pd.isna(balls.at[fr, "ball_x"]):
            continue
        d = dirs[(team, per)]
        ball = np.array([balls.at[fr, "ball_x"], balls.at[fr, "ball_y"]])
        tgt = np.array([e.player_targeted_x_pass * d, e.player_targeted_y_pass * d])
        de = g[g.team_id != team]
        at = g[(g.team_id == team) & (g.player_id != e.player_id)]
        if len(de) < 8 or len(at) < 3:
            continue
        line = np.sort(de.x_s.to_numpy() * d)[-2]          # second-last defender (keeper included), towards goal
        onside = at.x_s.to_numpy() * d <= max(line, ball[0] * d) + OFFSIDE_TOL
        at = at[onside]
        if not len(at):
            continue
        out.append({"match_id": mid, "frame": fr, "team_id": team, "ball": ball, "target": tgt,
                    "P_def": de[["x_s", "y_s"]].to_numpy(float), "V_def": np.nan_to_num(de[["vx", "vy"]].to_numpy(float)),
                    "P_att": at[["x_s", "y_s"]].to_numpy(float), "V_att": np.nan_to_num(at[["vx", "vy"]].to_numpy(float)),
                    "flag": bool(e.high_pass) if pd.notna(e.high_pass) else None,
                    "zmax": float(balls.ball_z.reindex(range(fr, int(min(fr + 30, e.next_frame_start
                                  if pd.notna(e.next_frame_start) else fr + 30)) + 1)).max()),
                    "end": end_point(balls, fr, e.next_frame_start),
                    "completed": int(e.pass_outcome == "successful")})
    return out


END_WITHIN = 50                  # frames: the next touch must come within 5 s of the release (plan, Q5 fix)
WHERE = os.environ.get("AC2_PASS_POINT", "end")   # v1.1 fits control and success at the pass's actual end point;
                                                  # v1 (and so v3, the entry) used "target": scripts/run_entry.py sets
                                                  # AC2_PASS_POINT=target to rebuild v1's coefficients


def end_point(balls, fr, next_start):
    """Where the pass actually ended (raw coordinates): the ball when the next player touched it (the reception, or
    the interception). None when nobody touched it within END_WITHIN frames or the ball isn't tracked then."""
    if pd.isna(next_start) or next_start - fr > END_WITHIN or int(next_start) not in balls.index:
        return None
    b = balls.loc[int(next_start), ["ball_x", "ball_y"]].to_numpy(float)
    return b if np.isfinite(b).all() else None


LOFT_Z = None                    # m: set by lofted_threshold() on the design matches


def lofted_threshold(S) -> float:
    """Ball-height threshold for "lofted": the one that best agrees with SkillCorner's high_pass on successful
    passes (the flag is missing for unsuccessful ones; plan Findings, Task 4)."""
    f = [(s["zmax"], s["flag"]) for s in S if s["flag"] is not None and np.isfinite(s["zmax"])]
    z = np.array([a for a, _ in f]); hp = np.array([b for _, b in f])
    best = max(np.arange(0.5, 4.01, 0.25), key=lambda th: ((z > th) == hp).mean())
    return float(best)


def situations() -> list[dict]:
    path = OUT / "threat_pass_situations.pkl"
    if path.exists():
        S = pd.read_pickle(path)
    else:
        ids = threat.design_ids()
        threat.require_design(ids)
        S = [x for m in ids for x in match_situations(m)]
        pd.to_pickle(S, path)
    th = lofted_threshold(S)
    for s in S:
        s["lofted"] = bool(np.isfinite(s["zmax"]) and s["zmax"] > th)
    if WHERE == "end":
        kept = [s for s in S if s["end"] is not None]
        assert len(kept) >= 0.9 * len(S), f"only {len(kept)} of {len(S)} passes have an end point"
        return kept
    return S


def t_ball(s, speed=SPEED):
    return float(np.hypot(*(s["target"] - s["ball"])) / speed[bool(s["lofted"])])


def c_at_target(s, prm):
    return float(threat.control(s["P_def"], s["V_def"], s["P_att"], s["V_att"], s["target"][None], t_ball(s), prm)[0])


def calib_slope(p, y):
    import statsmodels.api as sm
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    f = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
    return float(f.params[1]), f.conf_int()[1]


def control():
    """Task 3: fit (react, vmax, spread) on contested design targets by held-out log loss; calibration slope."""
    import itertools
    S = situations()
    ids = threat.design_ids()
    lit_ta = np.array([threat.arrival(s["P_att"], s["V_att"], s["target"][None], 0.7, 5.0).min() for s in S])
    lit_td = np.array([threat.arrival(s["P_def"], s["V_def"], s["target"][None], 0.7, 5.0).min() for s in S])
    contested = np.abs(lit_ta - lit_td) <= 1.0
    Sc = [s for s, c in zip(S, contested) if c]
    y = np.array([s["completed"] for s in Sc])
    mids = np.array([s["match_id"] for s in Sc])
    out = [f"Design pass situations {len(S):,}; contested targets (fastest attacker and defender within 1 s, "
           f"literature numbers) {len(Sc):,}; completed {y.mean():.3f}"]
    # Ben, 27 Nov (plan Q1, option B): acceleration added, numbers kept in realistic ranges
    grid = list(itertools.product((0.3, 0.5, 0.7, 0.9), (6.0, 7.0, 8.0, 9.0), (3.0, 4.0, 5.0, 7.0),
                                  (0.3, 0.45, 0.6, 0.8, 1.2)))
    P = {g: np.array([c_at_target(s, dict(react=g[0], vmax=g[1], accel=g[2], spread=g[3])) for s in Sc])
         for g in grid}

    def ll(p, yy):
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return -np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p))
    held = np.zeros(len(Sc))
    for m in ids:
        tr, te = mids != m, mids == m
        g = min(grid, key=lambda g_: ll(P[g_][tr], y[tr]))
        held[te] = P[g][te]
    best = min(grid, key=lambda g_: ll(P[g_], y))
    slope, ci = calib_slope(held, y)
    lit = np.array([c_at_target(s, LIT) for s in Sc])
    lit_slope, lit_ci = calib_slope(lit, y)
    from sklearn.metrics import roc_auc_score
    out.append(f"chosen on all 6 (for later use): react {best[0]}, vmax {best[1]}, accel {best[2]}, spread "
               f"{best[3]}; log loss {ll(P[best], y):.4f} (literature, no acceleration {ll(lit, y):.4f})")
    out.append(f"held-out (fit on 5, scored on 1): calibration slope {slope:.2f} ({ci[0]:.2f}-{ci[1]:.2f}), bar 0.8-1.2; "
               f"AUC {roc_auc_score(y, held):.3f}")
    out.append(f"literature numbers, no fit: slope {lit_slope:.2f} ({lit_ci[0]:.2f}-{lit_ci[1]:.2f}); "
               f"AUC {roc_auc_score(y, lit):.3f}")
    text = "\n".join(out)
    (OUT / "threat_c_fit.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    (OUT / "threat_C_params.json").write_text(
        __import__("json").dumps({"react": best[0], "vmax": best[1], "accel": best[2], "spread": best[3]}) + "\n", encoding="utf-8",
        newline="\n")
    print(text)


def control_d():
    """Task 3, option D (Ben, 27 Nov: "Build D"): control as a logistic on what's visible, fitted on the contested
    design targets; held-out (fit on 5, scored on 1) calibration slope and AUC; final coefficients from all 6."""
    import json
    import statsmodels.api as sm
    from sklearn.metrics import roc_auc_score
    S = situations()
    ids = threat.design_ids()
    threat.require_design({s["match_id"] for s in S})
    lit_ta = np.array([threat.arrival(s["P_att"], s["V_att"], s[WHERE][None], 0.7, 5.0).min() for s in S])
    lit_td = np.array([threat.arrival(s["P_def"], s["V_def"], s[WHERE][None], 0.7, 5.0).min() for s in S])
    Sc = [s for s, c in zip(S, np.abs(lit_ta - lit_td) <= 1.0) if c]
    F = np.vstack([threat.control_features(s["P_def"], s["V_def"], s["P_att"], s["V_att"], s[WHERE][None],
                                           s["ball"], SPEED[bool(s["lofted"])]) for s in Sc])
    y = np.array([s["completed"] for s in Sc])
    mids = np.array([s["match_id"] for s in Sc])
    X = sm.add_constant(F)
    held = np.zeros(len(y))
    for m in ids:
        tr, te = mids != m, mids == m
        f = sm.GLM(y[tr], X[tr], family=sm.families.Binomial()).fit()
        held[te] = f.predict(X[te])
    slope, ci = calib_slope(held, y)
    f = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    names = ["const"] + threat.CONTROL_FEATURES
    coef = {n: float(v) for n, v in zip(names, f.params)}
    cis = f.conf_int()
    t, inside = calib_deciles(held, y)
    out = [f"Contested design targets {len(y):,}; completed {y.mean():.3f}",
           f"held-out calibration slope {slope:.2f} ({ci[0]:.2f}-{ci[1]:.2f}), bar 0.8-1.2; AUC "
           f"{roc_auc_score(y, held):.3f}; deciles inside {inside}/10",
           "coefficients (all 6 design matches): " + "; ".join(
               f"{n} {v:+.3f} ({lo:+.3f} to {hi:+.3f})" for n, v, (lo, hi) in zip(names, f.params, cis))]
    text = "\n".join(out)
    (OUT / "threat_c_fit_d.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    (OUT / "threat_C_coef.json").write_text(json.dumps(coef) + "\n", encoding="utf-8", newline="\n")
    print(text)


MARGIN_CLIP = (-2.0, 3.0)        # s: the access margin's useful range


def success_features(s, coef_c, lofted: bool) -> np.ndarray:
    """[logit C at the target, access margin (clipped), lofted] for one pass situation as a given pass type."""
    sp_ = SPEED[lofted]
    F = threat.control_features(s["P_def"], s["V_def"], s["P_att"], s["V_att"], s[WHERE][None], s["ball"], sp_)
    c = float(np.clip(threat.control_fitted(F, coef_c)[0], 1e-6, 1 - 1e-6))
    m = float(threat.access_margin(s["P_def"], s["V_def"], s["ball"], s[WHERE][None], sp_, lofted)[0])
    return np.array([np.log(c / (1 - c)), np.clip(m, *MARGIN_CLIP), float(lofted)])


def success():
    """Task 4: the success layer, P(pass succeeds) = logistic(logit C, access margin by pass type, lofted), fitted on
    design passes with a known type; held-out (fit on 5, scored on 1) AUC and calibration slope against the bar."""
    import json
    import statsmodels.api as sm
    from sklearn.metrics import roc_auc_score
    S = situations()
    threat.require_design({s["match_id"] for s in S})
    coef_c = json.loads((OUT / "threat_C_coef.json").read_text(encoding="utf-8"))
    F = np.vstack([success_features(s, coef_c, bool(s["lofted"])) for s in S])
    lof = F[:, 2]
    X = sm.add_constant(np.column_stack([F[:, 0], F[:, 1] * (1 - lof), F[:, 1] * lof, lof]))
    names = ["const", "logit_c", "margin_ground", "margin_lofted", "lofted"]
    y = np.array([s["completed"] for s in S])
    mids = np.array([s["match_id"] for s in S])
    held = np.zeros(len(y))
    for m in threat.design_ids():
        tr, te = mids != m, mids == m
        held[te] = sm.GLM(y[tr], X[tr], family=sm.families.Binomial()).fit().predict(X[te])
    slope, ci = calib_slope(held, y)
    auc = roc_auc_score(y, held)
    t, inside = calib_deciles(held, y)
    f = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    cis = f.conf_int()
    base = np.zeros(len(y))
    for m in threat.design_ids():             # control alone, for comparison
        tr, te = mids != m, mids == m
        Xc = sm.add_constant(F[:, :1])
        base[te] = sm.GLM(y[tr], Xc[tr], family=sm.families.Binomial()).fit().predict(Xc[te])
    out = [f"Design passes: {len(y):,} (lofted by ball height {int(lof.sum())}, threshold {lofted_threshold(S)} m); "
           f"completed {y.mean():.3f}",
           f"held-out AUC {auc:.3f} (bar >= 0.75); calibration slope {slope:.2f} ({ci[0]:.2f}-{ci[1]:.2f}) (bar 0.8-1.2); "
           f"deciles inside {inside}/10",
           f"control alone, held-out AUC {roc_auc_score(y, base):.3f}",
           "coefficients (all 6): " + "; ".join(f"{n} {v:+.3f} ({lo:+.3f} to {hi:+.3f})"
                                                 for n, v, (lo, hi) in zip(names, f.params, cis))]
    text = "\n".join(out)
    (OUT / "threat_success_calib.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    (OUT / "threat_S_coef.json").write_text(json.dumps(dict(zip(names, map(float, f.params)))) + "\n",
                                            encoding="utf-8", newline="\n")
    print(text)


REACH_SLACK = 1.0                # s: a cell is reachable if an onside attacker gets there within the ground ball's
                                 # arrival + this (set 28 Nov before measuring; plan decision log, Q5 fix)
GUARD_LIMIT = 0.02               # the guard is added only if v1.1 marks more of the half than this as
                                 # threatening-but-unreachable (plan decision log, set before measuring)


def empty_check(n=300, seed=0):
    """Q5 fix: on n sampled design moments, the share of the defending half marked threatening (P >= 0.75 and
    V >= 0.088), and the share threatening but unreachable by any onside attacker in time, for v1 and v1.1."""
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parent))
    import threat_field as tfd
    from ac2 import roles
    V = np.load(OUT / "threat_V_final.npy")
    cv1 = json.loads((OUT / "v1" / "threat_C_coef.json").read_text(encoding="utf-8"))
    sv1 = json.loads((OUT / "v1" / "threat_S_coef.json").read_text(encoding="utf-8"))
    cv2 = json.loads((OUT / "threat_C_coef.json").read_text(encoding="utf-8"))
    sv2 = json.loads((OUT / "threat_S_coef.json").read_text(encoding="utf-8"))
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    rng = np.random.default_rng(seed)
    rows = []
    for m in threat.design_ids():
        z = np.load(OUT / "v1" / "field" / f"{m}.npz")
        keep = set(z["frame"].tolist())
        f = fr[(fr.match_id == m) & fr.frame.isin(keep)]
        f = f.iloc[rng.choice(len(f), min(n // 6, len(f)), replace=False)]
        cm = cleaning.load_clean(m)
        meta = cm.meta
        length = float(meta["pitch_length"])
        dirs = roles.directions(meta)
        lu = roles.lineup(meta)
        gk = set(lu[lu.is_gk].player_id)
        pl = cm.players[["frame", "player_id", "x_s", "y_s", "vx", "vy"]].dropna(subset=["x_s"]).merge(
            lu[["player_id", "team_id"]], on="player_id")
        balls = cm.frames.set_index("frame")[["ball_x", "ball_y"]]
        cells = tfd.cells_for(length)
        v = threat.value_at(V, cells[:, 0], cells[:, 1])
        for r in f.itertuples():
            g = pl[pl.frame == r.frame]
            ball = balls.loc[r.frame].to_numpy(float)
            de = g[g.team_id == r.team_id]
            at = g[(g.team_id == r.att_id) & ~g.player_id.isin(gk)]
            PA = at[["x_s", "y_s"]].to_numpy(float)
            VA = np.nan_to_num(at[["vx", "vy"]].to_numpy(float))
            da = dirs[(int(r.att_id), int(r.period))]
            line = np.sort(de.x_s.to_numpy() * da)[-2]
            on = PA[:, 0] * da <= max(line, ball[0] * da) + tfd.OFFSIDE_TOL
            on[np.argmin(np.hypot(PA[:, 0] - ball[0], PA[:, 1] - ball[1]))] = False
            dd = dirs[(int(r.team_id), int(r.period))]
            raw = np.column_stack([(cells[:, 0] - length / 2) * dd, cells[:, 1] * dd])
            PD, VD = de[["x_s", "y_s"]].to_numpy(float), np.nan_to_num(de[["vx", "vy"]].to_numpy(float))
            t_att = threat.arrival(PA[on], VA[on], raw, threat.MOVE["react"], threat.MOVE["vmax"],
                                   threat.MOVE["accel"]).min(1)
            t_ball = np.hypot(raw[:, 0] - ball[0], raw[:, 1] - ball[1]) / threat.SPEED[False]
            reach = t_att <= t_ball + REACH_SLACK
            row = {"match_id": m, "frame": r.frame}
            for tag, cc, ss in (("v1", cv1, sv1), ("v11", cv2, sv2)):
                S = threat.success_field(PD, VD, PA[on], VA[on], ball, raw, cc, ss)
                thr = (S >= 0.75) & (v >= 0.088)
                row[f"{tag}_thr"] = thr.mean()
                row[f"{tag}_unreach"] = (thr & ~reach).mean()
            rows.append(row)
    d = pd.DataFrame(rows)
    out = [f"{len(d)} design moments sampled; share of the defending half (+10 m)",
           f"v1:   threatening {d.v1_thr.mean():.3f}; threatening but unreachable {d.v1_unreach.mean():.3f}",
           f"v1.1: threatening {d.v11_thr.mean():.3f}; threatening but unreachable {d.v11_unreach.mean():.3f}",
           f"guard needed (v1.1 unreachable share > {GUARD_LIMIT}): {d.v11_unreach.mean() > GUARD_LIMIT}"]
    text = "\n".join(out)
    (OUT / "threat_empty_check.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    if sys.argv[1] == "empty_check":
        empty_check()
        sys.exit()
    {"assumptions": assumptions, "value": value, "control": control, "control_d": control_d,
     "success": success}[sys.argv[1]]()
