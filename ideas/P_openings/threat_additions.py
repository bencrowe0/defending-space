"""Idea P, threat model, Task 5.1 (plan docs/plans/2026-11-27-threat-model.md; Ben, 27 Nov: "go ahead"): add the
evidence-backed groups to the danger model one at a time on the design matches, keeping each only if it lowers the
held-out log loss (leave one design match out); and check the "where" metric (revised bar 1) on the design matches.

Groups (each from our own earlier findings; decision log 27 Nov):
  pressure   log(1 + nearest defender to the ball)           idea E (nearest defender to ball)
  arriving   attackers running at goal, attackers at the line   idea E (runners, attacker in the hole)
  open_so_far  the moment score's minimum over the last 1 s     fifth pass (gaps open long enough to reach)
  defence    defenders running back, back line's speed, block length, defenders goal-side   third pass
Movement features come from `third_pass.py` (`output/tp_features.parquet`, same frames).

    python ideas/P_openings/threat_additions.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ac2 import cleaning, roles, threat

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
sys.path.insert(0, str(HERE))
import threat_select as ts                                       # noqa: E402

GROUPS = {"pressure": ["l_press"], "arriving": ["att_runners", "att_near_line"], "open_so_far": ["persist"],
          "defence": ["n_running_back", "back_v", "block_len", "n_goalside"]}
NEXT_WIN = 30                    # frames: the next pass or run within 3 s (revised bar 1)
OFFSIDE_TOL = 1.0


def with_features(parts, pick):
    rows = []
    for m, (j, S, v) in parts.items():
        sc = ts.scores(S, v, pick["a"], pick["b"], pick["how"], pick["temp"])
        rows.append(with_persist(j.assign(lscore=np.log(np.maximum(sc, 1e-9))), "lscore"))
    return with_groups(pd.concat(rows, ignore_index=True))


def with_persist(j, col):
    """One match's moments: "open so far" = the minimum of `col` (a log moment score) now, 0.5 s and 1 s ago."""
    lag = j[["team_id", "period", "frame", col]]
    for k in (5, 10):
        j = j.merge(lag.assign(frame=lag.frame + k).rename(columns={col: f"lag{k}"}),
                    on=["team_id", "period", "frame"], how="left")
    j["persist"] = j[[col, "lag5", "lag10"]].min(axis=1)              # missing lags: the minimum of what exists
    return j


def with_groups(d):
    """The movement and pressure features (third pass, `tp_features.parquet`) joined to the moments."""
    d = d.merge(pd.read_parquet(OUT / "tp_features.parquet"), on=["match_id", "frame", "team_id"], how="left")
    d["l_press"] = np.log1p(d.press)
    return d


def held_out_ll(d, extra, scores=("lscore",), return_pred=False):
    """Leave-one-match-out AUC and log loss of ball position + phase + `scores` + `extra` (v2 passes its two layers'
    scores as `scores`)."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    form = FORM_BASE + "".join(f" + {c}" for c in list(scores) + list(extra))
    pred = np.zeros(len(d))
    for m in d.match_id.unique():
        tr, te = d.match_id != m, d.match_id == m
        f = smf.glm(form, d[tr], family=sm.families.Binomial()).fit()
        pred[te.to_numpy()] = f.predict(d[te])
    met = ts.metrics(d.y.to_numpy(), pred)
    return (*met, pred) if return_pred else met


def where_metric(parts, pick, ids):
    """Bar 1, fair version (Ben, 27 Nov, Q4), v1/v1.1: the threat T = S^a x V^b at the run's end cell and at each
    candidate teammate's nearest cell. Per-moment rows (see where_rows)."""
    out = []
    for m in ids:
        j, S, v = parts[m]
        z = np.load(OUT / "field" / f"{m}.npz")
        cells, length = z["cells"], float(z["length"])
        T = (S ** pick["a"]) * (v[None, :] ** pick["b"])

        def pass_value(i, Ac, ball, dd, T=T, cells=cells):
            cix = np.argmin(np.hypot(cells[:, None, 0] - Ac[None, :, 0], cells[:, None, 1] - Ac[None, :, 1]), axis=0)
            return T[i][cix]
        out.append(where_rows(m, j, cells, length, lambda i, T=T: T[i], pass_value))
    return pd.concat(out, ignore_index=True)


def where_rows(m, j, cells, length, run_score, pass_value):
    """Bar 1, fair version (Ben, 27 Nov, Q4) for one match's moments `j` (row i = the field's moment i). Runs: the run
    end's percentile rank among the moment's cells by `run_score(i)` (per cell) vs by nearness to the nearest onside
    teammate. Passes: the chosen teammate's percentile rank among the onside candidates by
    `pass_value(i, candidates, ball, dd)` (candidates and ball in the defending team's frame) vs by nearness to the
    ball. Per-moment rows."""
    out = []
    cm = cleaning.load_clean(m)
    meta = cm.meta
    dirs = roles.directions(meta)
    lu = roles.lineup(meta)
    gk = set(lu[lu.is_gk].player_id)
    pl = cm.players[["frame", "player_id", "x_s", "y_s"]].dropna().merge(lu[["player_id", "team_id"]], on="player_id")
    pl = pl[pl.frame.isin(set(j.frame)) & ~pl.player_id.isin(gk)]
    by = {f: g for f, g in pl.groupby("frame")}
    balls = cm.frames.set_index("frame")[["ball_x", "ball_y"]]
    ev = cm.events
    half = length / 2
    p_ = ev[(ev.event_type == "player_possession") & (ev.end_type == "pass") & ev.frame_end.notna()
            & ev.player_targeted_x_pass.notna()]
    r_ = ev[(ev.event_type == "off_ball_run") & ev.frame_start.notna() & ev.x_end.notna()]
    tg = pd.concat([pd.DataFrame({"team_id": p_.team_id, "t": p_.frame_end, "h": half - p_.player_targeted_x_pass,
                                  "y": -p_.player_targeted_y_pass, "kind": "pass", "pid": p_.player_targeted_id,
                                  "forward": p_.pass_direction == "forward",
                                  "breaks": p_.n_opponents_bypassed.fillna(0) > 0}),
                    pd.DataFrame({"team_id": r_.team_id, "t": r_.frame_start, "h": half - r_.x_end, "y": -r_.y_end,
                                  "kind": "run", "pid": np.nan, "forward": True, "breaks": False})]
                   ).dropna(subset=["t", "h", "y"]).sort_values("t")
    for i, r in enumerate(j.itertuples()):
        nxt = tg[(tg.team_id == r.att_id) & (tg.t > r.frame) & (tg.t <= r.frame + NEXT_WIN)]
        if not len(nxt):
            continue
        e = nxt.iloc[0]
        if e.h > cells[:, 0].max() + 1 or e.h < 0:
            continue
        ci = int(np.argmin(np.hypot(cells[:, 0] - e.h, cells[:, 1] - e.y)))
        g = by.get(r.frame)
        if g is None:
            continue
        at = g[g.team_id == r.att_id]
        de = g[g.team_id == r.team_id]
        if not len(at) or len(de) < 2:
            continue
        dd = dirs[(r.team_id, r.period)]
        ids_a = at.player_id.to_numpy()
        A = np.column_stack([(at.x_s.to_numpy() * dd) + half, at.y_s.to_numpy() * dd])   # defending frame
        D = np.column_stack([(de.x_s.to_numpy() * dd) + half, de.y_s.to_numpy() * dd])
        bh = balls.at[r.frame, "ball_x"] * dd + half if r.frame in balls.index else np.nan
        line = D[:, 0].min()                         # deepest outfielder, as the field's offside rule
        on = A[:, 0] >= min(line, bh if np.isfinite(bh) else 1e9) - OFFSIDE_TOL
        A, ids_a = A[on], ids_a[on]
        if not len(A):
            continue

        def prank(score, k):
            return float((score < score[k]).mean() + 0.5 * (score == score[k]).mean())
        row = {"match_id": m, "frame": r.frame, "kind": e.kind, "forward": bool(e.forward), "breaks": bool(e.breaks)}
        if e.kind == "run":
            near = -np.min(np.hypot(cells[:, None, 0] - A[None, :, 0], cells[:, None, 1] - A[None, :, 1]), axis=1)
            row.update(rank_threat=prank(np.asarray(run_score(i)), ci), rank_near=prank(near, ci))
        else:
            if not np.isfinite(bh):
                continue
            by_ = balls.at[r.frame, "ball_y"] * dd
            dball = np.hypot(A[:, 0] - bh, A[:, 1] - by_)
            cand = dball > 2.0                           # the carrier isn't a candidate
            if int(e.pid) not in set(ids_a[cand]) or cand.sum() < 2:
                continue
            Ac, idc, dc = A[cand], ids_a[cand], dball[cand]
            k = int(np.flatnonzero(idc == int(e.pid))[0])
            pv = np.asarray(pass_value(i, Ac, np.array([bh, by_]), dd))
            row.update(rank_threat=prank(pv, k), rank_near=prank(-dc, k), n_cand=int(cand.sum()))
        out.append(row)
    return pd.DataFrame(out)


def boot_mean(df, col, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    g = df.groupby("match_id")[col].agg(["sum", "size"])
    s, k = g["sum"].to_numpy(), g["size"].to_numpy()
    i = rng.integers(0, len(g), size=(n, len(g)))
    b = s[i].sum(1) / k[i].sum(1)
    return s.sum() / k.sum(), *np.percentile(b, [2.5, 97.5])


def main():
    pick = json.loads((OUT / "threat_pick.json").read_text(encoding="utf-8"))
    parts = ts.load_design()
    d = with_features(parts, pick)
    d["ay"] = d.ball_y.abs()
    need = sorted({c for g in GROUPS.values() for c in g})
    miss = d[need].isna().any(axis=1)
    d = d[~miss].copy()
    out = [f"Design moments with every feature: {len(d):,} (dropped {int(miss.sum())} without movement features)"]
    auc_b, ll_b = held_out_ll(d.assign(lscore=0.0), [])            # ball position + phase only
    auc0, ll0 = held_out_ll(d, [])
    out.append(f"baseline AUC {auc_b:.4f} ll {ll_b:.4f}; + threat score AUC {auc0:.4f} ll {ll0:.4f}")
    for gname, cols in GROUPS.items():
        a, l_ = held_out_ll(d, cols)
        out.append(f"  + {gname} alone: AUC {a:.4f} ll {l_:.4f} ({l_ - ll0:+.4f})")
    kept, cur_ll = [], ll0
    while True:
        trial = {g: held_out_ll(d, [c for k in kept + [g] for c in GROUPS[k]]) for g in GROUPS if g not in kept}
        if not trial:
            break
        g, (a, l_) = min(trial.items(), key=lambda kv: kv[1][1])
        if l_ >= cur_ll:
            break
        kept.append(g)
        cur_ll = l_
        out.append(f"forward step: keep {g}: AUC {a:.4f} ll {l_:.4f}")
    auc_k, ll_k = held_out_ll(d, [c for k in kept for c in GROUPS[k]])
    out.append(f"KEPT {kept}: held-out AUC {auc_k:.4f} (+{auc_k - auc_b:.4f} over the baseline), ll {ll_k:.4f}")
    w = where_metric(parts, pick, threat.design_ids())
    w["diff"] = w.rank_threat - w.rank_near
    mt, mn, md = boot_mean(w, "rank_threat"), boot_mean(w, "rank_near"), boot_mean(w, "diff")
    out.append(f"'where' on design ({len(w):,} moments with a next pass or run in 3 s): percentile rank by threat "
               f"{mt[0]:.3f}, by nearness to a teammate {mn[0]:.3f}; difference {md[0]:+.3f} ({md[1]:+.3f} to {md[2]:+.3f})")
    for k_, g in w.groupby("kind"):
        out.append(f"   {k_}: threat {g.rank_threat.mean():.3f}, nearness {g.rank_near.mean():.3f} (n {len(g)})")
    for lab, g in (("forward passes", w[(w.kind == "pass") & w.forward]),
                   ("passes bypassing an opponent", w[(w.kind == "pass") & w.breaks]),
                   ("other passes", w[(w.kind == "pass") & ~w.forward & ~w.breaks])):
        md_ = boot_mean(g, "diff") if len(g) else (np.nan, np.nan, np.nan)
        out.append(f"   {lab}: threat {g.rank_threat.mean():.3f}, nearness {g.rank_near.mean():.3f}, difference "
                   f"{md_[0]:+.3f} ({md_[1]:+.3f} to {md_[2]:+.3f}) (n {len(g)})")
    text = "\n".join(out)
    (OUT / "threat_additions.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    (OUT / "threat_kept.json").write_text(json.dumps({"kept": kept, "groups": {k: GROUPS[k] for k in kept}}) + "\n",
                                          encoding="utf-8", newline="\n")
    print(text)


FORM_BASE = ("y ~ bs(ball_h, df=4, lower_bound=-20, upper_bound=130) + bs(ay, df=3, lower_bound=0, upper_bound=45)"
             " + C(phase)")


def freeze():
    """Task 5.2: fit the danger models on all 6 design matches and save them for the one test (plan R4)."""
    import pickle
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    pick = json.loads((OUT / "threat_pick.json").read_text(encoding="utf-8"))
    kept = json.loads((OUT / "threat_kept.json").read_text(encoding="utf-8"))
    parts = ts.load_design()
    # V for the final model: all 6 design matches (not leave-one-out)
    rec = ts.tf.design_receptions()
    grid = threat.value_grid(rec, ts.BW)
    for m in parts:
        j, S, _ = parts[m]
        z = np.load(OUT / "field" / f"{m}.npz")
        parts[m] = (j, S, threat.value_at(grid, z["cells"][:, 0], z["cells"][:, 1]))
    d = with_features(parts, pick)
    d["ay"] = d.ball_y.abs()
    extra = [c for g in kept["kept"] for c in kept["groups"][g]]
    models = {"baseline": smf.glm(FORM_BASE, d, family=sm.families.Binomial()).fit(),
              "threat": smf.glm(FORM_BASE + " + lscore", d, family=sm.families.Binomial()).fit(),
              "full": smf.glm(FORM_BASE + " + lscore" + "".join(f" + {c}" for c in extra), d,
                              family=sm.families.Binomial()).fit()}
    with open(OUT / "threat_frozen_models.pkl", "wb") as fh:
        pickle.dump({"models": models, "extra": extra, "pick": pick, "lscore_sd": float(d.lscore.std())}, fh)
    np.save(OUT / "threat_V_final.npy", grid)
    print(f"frozen on {len(d):,} design moments; full model terms: lscore + {extra}")
    print(models["full"].summary().tables[1])


if __name__ == "__main__":
    {"select": main, "freeze": freeze}[sys.argv[1] if len(sys.argv) > 1 else "select"]()
