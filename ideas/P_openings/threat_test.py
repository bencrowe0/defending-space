"""Idea P, threat model, Task 6: the one test on the 14 test matches with every setting frozen (plan
docs/plans/2026-11-27-threat-model.md, Bars; design doc "Frozen settings"). Nothing is refitted on the test matches
except bar 2's association, which is a measurement, not a choice. Writes output/threat_test_result.txt once and
refuses to run again (plan R4).

    python ideas/P_openings/threat_test.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ac2 import threat

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
RESULT = OUT / "threat_test_result_v11.txt"     # v1's result stays in threat_test_result.txt
FROZEN = "## Frozen settings v1.1"
sys.path.insert(0, str(HERE))
import threat_additions as ta                                     # noqa: E402
import threat_select as ts                                        # noqa: E402


def load_test(V):
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    ids = threat.test_ids()
    fr = fr[fr.match_id.isin(ids) & fr.xg_ok].copy()
    fr["y"] = (fr.shot_10s | fr.box_10s).astype(int)
    parts = {}
    for m in ids:
        z = np.load(OUT / "field" / f"{m}.npz")
        cells = z["cells"]
        v = threat.value_at(V, cells[:, 0], cells[:, 1])
        f = pd.DataFrame({"frame": z["frame"]})
        f["i"] = np.arange(len(f))
        j = fr[fr.match_id == m].merge(f, on="frame")
        parts[m] = (j, z["S"][j.i.to_numpy()].astype(np.float32), v)
    return parts


def auc_gain_boot(d, p_full, p_base, n=2000, seed=0):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    mids = d.match_id.unique()
    idx = {m: np.flatnonzero(d.match_id.to_numpy() == m) for m in mids}
    y = d.y.to_numpy()
    gains = []
    for _ in range(n):
        take = np.concatenate([idx[m] for m in rng.choice(mids, len(mids))])
        if y[take].min() == y[take].max():
            continue
        gains.append(roc_auc_score(y[take], p_full[take]) - roc_auc_score(y[take], p_base[take]))
    return np.percentile(gains, [2.5, 97.5])


def main():
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    if RESULT.exists():
        raise SystemExit(f"refused: {RESULT} exists; the test runs once (plan R4)")
    if not (HERE / "frozen_settings.md").read_text(
            encoding="utf-8").count(FROZEN):
        raise SystemExit(f"refused: no '{FROZEN}' block (plan R4)")
    fz = pickle.load(open(OUT / "threat_frozen_models.pkl", "rb"))
    V = np.load(OUT / "threat_V_final.npy")
    parts = load_test(V)
    d = ta.with_features(parts, fz["pick"])
    d["ay"] = d.ball_y.abs()
    need = fz["extra"] + ["lscore"]
    miss = d[need].isna().any(axis=1)
    d = d[~miss].reset_index(drop=True)
    y = d.y.to_numpy()
    out = ["v1.1 RE-TEST, a second look at the 14 test matches after a structural fix found by drawing the map "
           "(plan Q5); v1's result is in threat_test_result.txt",
           f"TEST (14 matches, frozen settings): {len(d):,} moments with a carrier and the window inside the period "
           f"(dropped {int(miss.sum())} without features); danger rate {y.mean():.3f}"]
    p_base = fz["models"]["baseline"].predict(d).to_numpy()
    p_thr = fz["models"]["threat"].predict(d).to_numpy()
    p_full = fz["models"]["full"].predict(d).to_numpy()
    for lab, p in (("baseline (ball position + phase)", p_base), ("+ threat score", p_thr),
                   ("+ threat score + kept groups (full)", p_full)):
        auc, ll = ts.metrics(y, p)
        out.append(f"{lab}: AUC {auc:.4f}, log loss {ll:.4f}")

    # bar 2: odds per SD of log score with ball position + phase, on the test matches; calibration of the frozen model
    sd = d.lscore.std()
    g = smf.glm(ta.FORM_BASE + " + lscore", d, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": d.match_id.to_numpy()})
    ci = g.conf_int().loc["lscore"]
    odds, lo, hi = np.exp(g.params["lscore"] * sd), np.exp(ci[0] * sd), np.exp(ci[1] * sd)
    t, inside = __import__("threat_fit").calib_deciles(p_full, y)
    bar2 = (lo > 1) and (inside >= 8)
    out.append(f"BAR 2: odds per SD of log moment score, ball position + phase held: {odds:.2f} ({lo:.2f}-{hi:.2f}); "
               f"frozen full model calibrated in {inside}/10 deciles -> {'MET' if bar2 else 'NOT MET'}")
    out.append(t.round(4).to_string(index=False))

    # bar 1: where (fair version)
    w = ta.where_metric(parts, fz["pick"], threat.test_ids())
    w["diff"] = w.rank_threat - w.rank_near
    res1 = {}
    for kind in ("run", "pass"):
        x = w[w.kind == kind]
        mt, mn, md = ta.boot_mean(x, "rank_threat"), ta.boot_mean(x, "rank_near"), ta.boot_mean(x, "diff")
        res1[kind] = md[1] > 0
        out.append(f"BAR 1 {kind}s (n {len(x):,}): percentile rank by threat {mt[0]:.3f}, by the rival {mn[0]:.3f}; "
                   f"difference {md[0]:+.3f} ({md[1]:+.3f} to {md[2]:+.3f})")
    for lab, x in (("forward passes", w[(w.kind == "pass") & w.forward]),
                   ("passes bypassing an opponent", w[(w.kind == "pass") & w.breaks])):
        md = ta.boot_mean(x, "diff")
        out.append(f"   {lab} (n {len(x):,}): difference {md[0]:+.3f} ({md[1]:+.3f} to {md[2]:+.3f})")
    bar1 = all(res1.values())
    out.append(f"BAR 1 -> {'MET' if bar1 else 'NOT MET'} (runs {'yes' if res1['run'] else 'no'}, "
               f"passes {'yes' if res1['pass'] else 'no'})")

    # secondary: the original bar, AUC gain >= 0.02 with the match-bootstrap interval above 0, log loss better
    auc_f, ll_f = ts.metrics(y, p_full)
    auc_b, ll_b = ts.metrics(y, p_base)
    glo, ghi = auc_gain_boot(d, p_full, p_base)
    sec = (auc_f - auc_b >= 0.02) and glo > 0 and ll_f < ll_b
    out.append(f"SECONDARY (original bar): AUC gain {auc_f - auc_b:+.4f} ({glo:+.4f} to {ghi:+.4f}); log loss "
               f"{ll_f:.4f} vs {ll_b:.4f} -> {'MET' if sec else 'NOT MET'}")
    # robustness: seen-only
    so = d.all_seen.astype(bool).to_numpy()
    if so.sum() > 200 and y[so].min() != y[so].max():
        a1, _ = ts.metrics(y[so], p_full[so])
        a0, _ = ts.metrics(y[so], p_base[so])
        out.append(f"seen-only ({int(so.sum()):,} moments, every defending outfielder seen): AUC {a1:.4f} vs baseline "
                   f"{a0:.4f} ({a1 - a0:+.4f})")
    text = "\n".join(out)
    RESULT.write_text(text + "\n", encoding="utf-8", newline="\n")
    w.to_parquet(OUT / "threat_test_where.parquet", index=False)
    print(text)


if __name__ == "__main__":
    main()
