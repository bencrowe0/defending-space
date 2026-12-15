"""Idea P, threat model, Task 5: choose the weighting and the moment score on the 6 design matches (plan
docs/plans/2026-11-27-threat-model.md; design D2e, D3, D5). Everything is scored leave-one-design-match-out: the
held-out match's V comes from the other 5, and the danger link is fitted on the other 5.

Danger = shot or box reception in the next 10 s (design D4), moments with the window inside the period.
Model = ball-position baseline (smooth depth and width + phase) + log(moment score). Yardstick: boosted trees.

    python ideas/P_openings/threat_select.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ac2 import threat

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
sys.path.insert(0, str(HERE))
import threat_fit as tf                                          # noqa: E402

A_GRID = (1.0, 2.0, 3.0, 4.0)        # power on P(success); widened 27 Nov (edge)
B_GRID = (0.0, 0.25, 0.5, 1.0)       # power on V; widened 27 Nov (b = 0.5 was the edge)
AGG = [("max", None), ("softmax", 0.005), ("softmax", 0.02), ("softmax", 0.05), ("softmax", 0.1), ("softmax", 0.2),
       ("sum", None)]                   # temperatures widened 28 Nov (v1.1 picked 0.02, the old edge)
BW = float((OUT / "threat_V_bandwidth.txt").read_text().strip()) if (OUT / "threat_V_bandwidth.txt").exists() else 7.0


def load_design():
    ids = threat.design_ids()
    threat.require_design(ids)
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    fr = fr[fr.match_id.isin(ids) & fr.xg_ok].copy()
    fr["y"] = (fr.shot_10s | fr.box_10s).astype(int)
    rec = tf.design_receptions()
    parts = {}
    for m in ids:
        z = np.load(OUT / "field" / f"{m}.npz")
        cells = z["cells"]
        v = threat.value_at(threat.value_grid(rec[rec.match_id != m], BW), cells[:, 0], cells[:, 1])  # V without m
        f = pd.DataFrame({"frame": z["frame"]})
        f["i"] = np.arange(len(f))
        j = fr[fr.match_id == m].merge(f, on="frame")
        parts[m] = (j, z["S"][j.i.to_numpy()].astype(np.float32), v)
    return parts


def scores(S, v, a, b, how, temp):
    T = (S ** a) * (v[None, :] ** b)
    if how == "max":
        return T.max(1)
    if how == "sum":
        return T.sum(1)
    m = T.max(1, keepdims=True)
    return (m + temp * np.log(np.exp((T - m) / temp).sum(1, keepdims=True)))[:, 0]


def held_out(parts, col):
    """Leave-one-design-match-out predictions of y from the baseline (+ log score column `col` if given)."""
    import statsmodels.formula.api as smf
    import statsmodels.api as sm
    d = pd.concat([p[0] for p in parts.values()], ignore_index=True)
    d["ay"] = d.ball_y.abs()
    form = ("y ~ bs(ball_h, df=4, lower_bound=-20, upper_bound=130) + bs(ay, df=3, lower_bound=0, upper_bound=45)"
            " + C(phase)" + (f" + {col}" if col else ""))
    pred = np.zeros(len(d))
    for m in parts:
        tr, te = d.match_id != m, d.match_id == m
        f = smf.glm(form, d[tr], family=sm.families.Binomial()).fit()
        pred[te.to_numpy()] = f.predict(d[te])
    return d, pred


def metrics(y, p):
    from sklearn.metrics import roc_auc_score
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return roc_auc_score(y, p), -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def main():
    parts = load_design()
    n = sum(len(p[0]) for p in parts.values())
    out = [f"Design moments with a carrier and the window inside the period: {n:,}; danger rate "
           f"{np.mean(np.concatenate([p[0].y.to_numpy() for p in parts.values()])):.3f}"]
    d0, p0 = held_out(parts, None)
    auc0, ll0 = metrics(d0.y.to_numpy(), p0)
    out.append(f"baseline (ball position + phase): held-out AUC {auc0:.4f}, log loss {ll0:.4f}")
    rows = []
    for (a, b), (how, temp) in itertools.product(itertools.product(A_GRID, B_GRID), AGG):
        for m, (j, S, v) in parts.items():
            j["lscore"] = np.log(np.maximum(scores(S, v, a, b, how, temp), 1e-9))
        d, p = held_out(parts, "lscore")
        auc, ll = metrics(d.y.to_numpy(), p)
        rows.append({"a": a, "b": b, "how": how, "temp": temp, "auc": auc, "ll": ll, "plain": a == 1.0 and b == 1.0})
    t = pd.DataFrame(rows).sort_values("ll")
    best = t.iloc[0]
    plain = t[t.plain].iloc[0]
    out.append("best 8 by held-out log loss:\n" + t.head(8).round(4).to_string(index=False))
    out.append(f"best plain product (a = b = 1): {plain.how} {plain.temp}: AUC {plain.auc:.4f}, log loss {plain.ll:.4f}")
    # the rule (design D2e): weighted only if it predicts better than the plain product on the design matches
    pick = best if best.ll < plain.ll else plain
    out.append(f"PICK: a {pick.a}, b {pick.b}, {pick.how}, temp {pick.temp}: AUC {pick.auc:.4f} (+{pick.auc - auc0:.4f} "
               f"over the baseline), log loss {pick.ll:.4f} ({pick.ll - ll0:+.4f})")
    # yardstick: boosted trees on the parts plus context
    from sklearn.ensemble import HistGradientBoostingClassifier
    feats = []
    for m, (j, S, v) in parts.items():
        T = S * v[None, :]
        k = T.argmax(1)
        j = j.assign(t_max=T.max(1), t_sum=T.sum(1), s_max=S.max(1), v_at=v[k], s_at=S[np.arange(len(S)), k],
                     ay=j.ball_y.abs(), ph=j.phase.astype("category").cat.codes)
        feats.append(j)
    F = pd.concat(feats, ignore_index=True)
    cols = ["ball_h", "ay", "ph", "t_max", "t_sum", "s_max", "v_at", "s_at"]
    pb = np.zeros(len(F))
    for m in parts:
        tr, te = F.match_id != m, F.match_id == m
        g = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0)
        g.fit(F.loc[tr, cols], F.loc[tr, "y"])
        pb[te.to_numpy()] = g.predict_proba(F.loc[te, cols])[:, 1]
    aucb, llb = metrics(F.y.to_numpy(), pb)
    out.append(f"yardstick (boosted trees on the parts + context): AUC {aucb:.4f}, log loss {llb:.4f}")
    text = "\n".join(out)
    (OUT / "threat_select.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    t.to_csv(OUT / "threat_select_grid.csv", index=False)
    (OUT / "threat_pick.json").write_text(json.dumps({"a": float(pick.a), "b": float(pick.b), "how": pick.how,
                                                      "temp": None if pd.isna(pick.temp) else float(pick.temp)}) + "\n",
                                          encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
