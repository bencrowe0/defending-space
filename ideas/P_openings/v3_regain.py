"""Idea P, v3 positioning, option B: the chance of winning the ball back and what a regain is worth (plan
docs/plans/2026-11-27-threat-model.md, decision log 10 Dec "B (regain value) + C", rules set before any result).
DESIGN matches only; the 14 test matches are not read.

Why: the positioning objective counted danger saved but nothing a move gives away, so the advice dropped the back
line about two times in three whatever the danger (Findings 10 Dec). B prices one thing a drop gives away: the chance
of winning the ball back soon, valued as the chance that a regain leads to a shot or box reception of our own.

- regain5: the defending team's next `player_possession` (any start type) starts within 5 s (50 frames) after the
  moment. From SkillCorner's dynamic events (`ac2.data.dynamic_events`).
- regain model: logit `regain5 ~ C(phase) + ball_h + back_h + l_press + block_len` on the danger model's design rows
  (statsmodels; match-clustered intervals reported). back_h, l_press and block_len are the same measures the
  positioning objective recomputes for a moved shape (`v3_position.position_features`; stored ones from
  `third_pass.py`), so a move's change in them moves the regain chance.
- V_reg: among design moments with a regain, the share where the regaining team has a shot (`ac2.xg.shots_with_xg`)
  or a box reception (`output/sp_receptions.parquet`, `second_pass.py`) within 10 s (100 frames) of the regain's
  first frame, the danger model's own outcome (`threat_select.py`). Moments whose window runs past the period's end
  (`match.json` `match_periods`) are left out.

No new method or library beyond statsmodels' logit; credits as the danger model's (CREDITS.md).

    python ideas/P_openings/v3_regain.py      -> output/v3/v3_regain.json (used by v3_position's regain objective),
                                                 output/v3/v3_regain.txt
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ac2 import data, threat, xg

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
V3 = OUT / "v3"
sys.path.insert(0, str(HERE))

REGAIN_WIN, OUT_WIN = 50, 100        # frames at 10 fps: regain within 5 s; then shot or box reception within 10 s
SHAPE = ["back_h", "l_press", "block_len"]
FORM = "regain5 ~ C(phase) + ball_h + " + " + ".join(SHAPE)
BASE = "regain5 ~ C(phase) + ball_h"


def label(d: pd.DataFrame) -> pd.DataFrame:
    """regain5, the regain's first frame and (for regains whose 10 s window fits in the period) whether the regaining
    team had a shot or box reception in it."""
    threat.require_design(set(d.match_id))
    shots = xg.shots_with_xg()
    rec = pd.read_parquet(OUT / "sp_receptions.parquet").dropna(subset=["rh", "ry"])
    out = []
    for m, g in d.groupby("match_id"):
        m = int(m)
        ev = data.dynamic_events(m)
        pp = ev[ev.event_type == "player_possession"].dropna(subset=["frame_start"])
        ends = {int(p["period"]): int(p["end_frame"]) for p in data.metadata(m)["match_periods"]}
        sh = shots[shots.match_id == m]
        rc = rec[rec.match_id == m]
        g = g.copy()
        rf = np.full(len(g), -1, np.int64)
        for t, gi in g.groupby("team_id"):
            own = np.sort(pp[pp.team_id == t].frame_start.to_numpy(np.int64))
            f = gi.frame.to_numpy(np.int64)
            i = np.searchsorted(own, f, side="right")           # first own possession strictly after the moment
            nxt = np.where(i < len(own), own[np.minimum(i, len(own) - 1)], -1)
            rf[g.index.get_indexer(gi.index)] = np.where((nxt > 0) & (nxt - f <= REGAIN_WIN), nxt, -1)
        g["regain5"] = (rf > 0).astype(int)
        g["regain_frame"] = rf
        fits, dang = [], []
        for r in g.itertuples():
            if r.regain5 == 0:
                fits.append(False)
                dang.append(np.nan)
                continue
            per, f0 = int(r.period), int(r.regain_frame)
            fits.append(f0 + OUT_WIN <= ends[per])
            s_ = sh[(sh.team_id == r.team_id) & (sh.period == per) & (sh.frame_end >= f0) & (sh.frame_end <= f0 + OUT_WIN)]
            r_ = rc[(rc.team_id == r.team_id) & (rc.period == per) & (rc.frame_start >= f0)
                    & (rc.frame_start <= f0 + OUT_WIN)]
            box = bool(((r_.rh <= threat.BOX_DEPTH) & (r_.ry.abs() <= threat.BOX_HALF)).any())
            dang.append(float(bool(len(s_)) or box))
        g["regain_window_ok"] = fits
        g["regain_danger"] = dang
        out.append(g)
    return pd.concat(out).sort_index()


def load() -> dict:
    """The fitted regain model and V_reg (run this script first)."""
    return json.loads((V3 / "v3_regain.json").read_text(encoding="utf-8"))


def eta(params: dict, row) -> float:
    """The regain model's linear predictor for a design row (attributes phase, ball_h and SHAPE). Fails on a term it
    doesn't know, so a changed formula can't be half-applied."""
    known = {"Intercept", "ball_h", *SHAPE}
    phase_keys = {k for k in params if k.startswith("C(phase)[T.")}
    assert set(params) == known | phase_keys, f"unknown regain terms: {set(params) - known - phase_keys}"
    z = params["Intercept"] + params.get(f"C(phase)[T.{row.phase}]", 0.0) + params["ball_h"] * row.ball_h
    return float(z + sum(params[t] * getattr(row, t) for t in SHAPE))


def lomo_logloss(d: pd.DataFrame, form: str) -> float:
    """Leave-one-match-out log loss (mean per moment)."""
    import statsmodels.formula.api as smf
    ll = []
    for m in sorted(d.match_id.unique()):
        tr, te = d[d.match_id != m], d[d.match_id == m]
        p = np.clip(smf.logit(form, tr).fit(disp=0).predict(te).to_numpy(), 1e-9, 1 - 1e-9)
        y = te.regain5.to_numpy()
        ll.append(-(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return float(np.concatenate(ll).mean())


def main():
    import statsmodels.formula.api as smf
    import v3_position as vp
    vp.low_priority()
    with open(V3 / "v3_danger_model.pkl", "rb") as fh:
        extra = pickle.load(fh)["extra"]
    d, _, _ = vp.design_frame()
    d = d[~d[["lscore"] + extra].isna().any(axis=1)].reset_index(drop=True)      # the danger model's rows
    n_rows = len(d)
    d = d[~d[["ball_h"] + SHAPE].isna().any(axis=1)].reset_index(drop=True)
    d = label(d)
    groups = d.match_id.astype("category").cat.codes
    full = smf.logit(FORM, d).fit(disp=0)
    cl = smf.logit(FORM, d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": groups})
    ci = cl.conf_int()
    p_fit = full.predict(d).to_numpy()
    mine = np.array([eta(dict(full.params), r) for r in d.itertuples()])
    assert np.allclose(mine, np.log(p_fit / (1 - p_fit)), atol=1e-8), "eta() disagrees with the fitted model"
    ll_full, ll_base = lomo_logloss(d, FORM), lomo_logloss(d, BASE)
    rg = d[(d.regain5 == 1) & d.regain_window_ok]
    v_reg = float(rg.regain_danger.mean())
    by_phase = rg.groupby("phase").regain_danger.agg(["mean", "size"])
    res = {"form": FORM, "params": {k: float(v) for k, v in full.params.items()}, "shape_terms": SHAPE,
           "v_reg": v_reg, "n_regains_valued": int(len(rg)), "n": int(len(d)), "regain_rate": float(d.regain5.mean()),
           "lomo_logloss": ll_full, "lomo_logloss_base": ll_base,
           "note": "design only; decision log 10 Dec (B); used by v3_position's score_run_regain objective"}
    (V3 / "v3_regain.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    out = [f"REGAIN MODEL (option B, decision log 10 Dec), DESIGN only; {len(d):,} moments "
           f"({n_rows - len(d)} of the danger model's {n_rows:,} rows dropped for a missing ball or shape measure)",
           f"regain within 5 s: {d.regain5.mean():.1%} ({int(d.regain5.sum()):,})",
           f"{FORM}, match-clustered 95% intervals:",
           pd.DataFrame({"coef": cl.params, "lo": ci[0], "hi": ci[1]}).round(4).to_string(),
           f"leave-one-match-out log loss: with the shape terms {ll_full:.4f}, phase + ball only {ll_base:.4f} "
           f"({'better' if ll_full < ll_base else 'not better'} with them)",
           f"V_reg (shot or box reception by the regaining team within 10 s of the regain; regains whose window fits "
           f"in the period, {len(rg):,} of {int(d.regain5.sum()):,}): {v_reg:.3f}",
           "by phase: " + ", ".join(f"{p} {r['mean']:.3f} (n {int(r['size'])})" for p, r in by_phase.iterrows()),
           "what 1 m deeper back line costs at the mean regain chance: "
           f"{full.params['back_h'] * d.regain5.mean() * (1 - d.regain5.mean()):.4f} in regain chance, x V_reg = "
           f"{full.params['back_h'] * d.regain5.mean() * (1 - d.regain5.mean()) * v_reg:.5f} in chance of a shot or "
           f"box entry for us"]
    text = "\n".join(out)
    (V3 / "v3_regain.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
