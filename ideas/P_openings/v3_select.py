"""Idea P, threat model v3, Task 11: re-run v1's selection grid on the guarded field (design V3-2, Ben 4 Dec: "do B
for D2"). DESIGN matches only; the 14 test matches are not read.

v3's success field = v1's (the better of ground and lofted, v1's fitted coefficients) with the 1 s reach guard: a cell
is 0 if no onside attacker and not the carrier reaches it (threat.MOVE) within the ground ball's arrival + 1 s
(threat.REACH_SLACK). Built from `output/v1/field_split/<mid>.npz` (v1_checks.py field: G, L, TA = earliest arrival of
receivers + carrier, TB = ground ball's time), which reproduces v1's stored field exactly.

Same grid, held-out log loss (leave one design match out) and pick rule as threat_select.py (design D2e: weighted only
if it predicts better than the plain product a = b = 1). v1's own setting (a 4, b 1, max), unguarded, is scored on the
same rows for comparison.

    python ideas/P_openings/v3_select.py          # grid and pick
    python ideas/P_openings/v3_select.py fine     # finer grid around the pick (decision log 4 Dec)
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ac2 import threat

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
V1 = OUT / "v1"
V3 = OUT / "v3"
sys.path.insert(0, str(HERE))
import threat_fit as tf                                          # noqa: E402
import threat_select as ts                                       # noqa: E402

# The first run (4 Dec, threat_select's grid) picked a 4, b 0.5, softmax 0.05: at the edge in a. As v1 did on 27 Nov
# (threat_select: "widened 27 Nov (edge)"), the grid is widened at that edge and the pick re-made on the wider grid.
A_GRID = ts.A_GRID + (6.0, 8.0)


def guard(G, L, TA, TB, slack=threat.REACH_SLACK):
    """v3's field: max(ground, lofted), 0 where no attacker or the carrier arrives within the ball's time + slack."""
    return np.where(TA <= TB + slack, np.maximum(G, L), 0.0).astype(np.float32)


def load():
    ids = threat.design_ids()
    threat.require_design(ids)
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    fr = fr[fr.match_id.isin(ids) & fr.xg_ok].copy()
    fr["y"] = (fr.shot_10s | fr.box_10s).astype(int)
    rec = tf.design_receptions()
    guarded, plain = {}, {}
    for m in ids:
        z = np.load(V1 / "field_split" / f"{m}.npz")
        cells = np.load(V1 / "field" / f"{m}.npz")["cells"]
        v = threat.value_at(threat.value_grid(rec[rec.match_id != m], ts.BW), cells[:, 0], cells[:, 1])
        f = pd.DataFrame({"frame": z["frame"], "i": np.arange(len(z["frame"]))})
        j = fr[fr.match_id == m].merge(f, on="frame")
        i = j.i.to_numpy()
        G, L = z["G"][i].astype(np.float32), z["L"][i].astype(np.float32)
        TA, TB = z["TA"][i].astype(np.float32), z["TB"][i].astype(np.float32)
        guarded[m] = (j, guard(G, L, TA, TB), v)
        plain[m] = (j.copy(), np.maximum(G, L), v)
    return guarded, plain


def run(parts, a, b, how, temp):
    for m, (j, S, v) in parts.items():
        j["lscore"] = np.log(np.maximum(ts.scores(S, v, a, b, how, temp), 1e-9))
    d, p = ts.held_out(parts, "lscore")
    return ts.metrics(d.y.to_numpy(), p)


def per_match(parts, a, b, how, temp):
    """Held-out log loss per design match, and pooled AUC and log loss."""
    for m, (j, S, v) in parts.items():
        j["lscore"] = np.log(np.maximum(ts.scores(S, v, a, b, how, temp), 1e-9))
    d, p = ts.held_out(parts, "lscore")
    y, q = d.y.to_numpy(), np.clip(p, 1e-5, 1 - 1e-5)
    ll = -(y * np.log(q) + (1 - y) * np.log(1 - q))
    auc, pooled = ts.metrics(y, p)
    return pd.Series(ll).groupby(d.match_id.to_numpy()).mean(), auc, pooled


FINE_A = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0)
FINE_B = (0.25, 0.375, 0.5, 0.625, 0.75)
FINE_T = (0.02, 0.03, 0.05, 0.07, 0.1)


def fine():
    """Finer grid around the pick (decision log 4 Dec, rule set first): a finer setting replaces the pick only if it
    is better pooled and its mean per-match gain over the pick exceeds one paired standard error over the 6 matches."""
    t0 = time.time()
    guarded, _ = load()
    pick = json.loads((V3 / "v3_pick.json").read_text())
    base, _, ll_pick = per_match(guarded, pick["a"], pick["b"], pick["how"], pick["temp"])
    rows = []
    for a, b, temp in itertools.product(FINE_A, FINE_B, FINE_T):
        pm, auc, ll = per_match(guarded, a, b, "softmax", temp)
        diff = base - pm                                         # > 0: this setting beats the pick in that match
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        rows.append({"a": a, "b": b, "temp": temp, "auc": auc, "ll": ll, "gain_vs_pick": diff.mean(), "se": se,
                     "wins": int((diff > 0).sum()), "replaces": bool(ll < ll_pick and diff.mean() > se and se > 0)})
    t = pd.DataFrame(rows).sort_values("ll")
    out = [f"v3 finer grid (decision log 4 Dec), DESIGN only; {len(t)} settings, soft max; a {FINE_A}, b {FINE_B}, "
           f"temp {FINE_T}",
           f"pick (a {pick['a']:g}, b {pick['b']:g}, {pick['how']} {pick['temp']}): held-out log loss {ll_pick:.5f}",
           "best 12 by held-out log loss (gain_vs_pick = mean per-match log-loss gain over the pick; se = paired SE "
           "over 6 matches; wins = matches where it beats the pick):",
           t.head(12).round(6).to_string(index=False),
           f"spread of the best 20: log loss {t.ll.iloc[0]:.5f} to {t.ll.iloc[19]:.5f}",
           f"settings that would replace the pick under the rule: {int(t.replaces.sum())}"]
    if t.replaces.any():
        r = t[t.replaces].iloc[0]
        out.append(f"NEW PICK: a {r.a:g}, b {r.b:g}, softmax {r.temp:g}: log loss {r.ll:.5f}")
        (V3 / "v3_pick.json").write_text(json.dumps({"a": float(r.a), "b": float(r.b), "how": "softmax",
                                                     "temp": float(r.temp), "reach_slack": threat.REACH_SLACK})
                                         + "\n", encoding="utf-8", newline="\n")
    else:
        out.append("PICK STANDS: no finer setting beats it by more than its match-to-match noise")
    # how big is noise next to the gap the guard and re-pick bought
    pm_v1g, _, _ = per_match(guarded, 4.0, 1.0, "max", None)
    d1 = pm_v1g - base
    out.append(f"for scale: pick vs v1's setting on the guarded field, mean per-match gain {d1.mean():.5f} "
               f"(SE {d1.std(ddof=1) / np.sqrt(len(d1)):.5f}, pick better in {int((d1 > 0).sum())} of 6)")
    out.append(f"run time {time.time() - t0:.0f} s")
    text = "\n".join(out)
    (V3 / "v3_select_fine.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    t.to_csv(V3 / "v3_select_fine_grid.csv", index=False)
    print(text)


def main():
    t0 = time.time()
    V3.mkdir(exist_ok=True)
    guarded, plain = load()
    n = sum(len(p[0]) for p in guarded.values())
    d0, p0 = ts.held_out(guarded, None)
    auc0, ll0 = ts.metrics(d0.y.to_numpy(), p0)
    out = [f"v3 selection (Task 11, design V3-2), DESIGN only, {n:,} moments; danger rate {d0.y.mean():.3f}; "
           f"guard slack {threat.REACH_SLACK:g} s; test matches not read",
           f"baseline (ball position + phase): held-out AUC {auc0:.4f}, log loss {ll0:.5f}"]
    a1, l1 = run(plain, 4.0, 1.0, "max", None)
    out.append(f"v1 as tested (a 4, b 1, max, no guard), same rows: AUC {a1:.4f}, log loss {l1:.5f} ({l1 - ll0:+.5f})")
    rows = []
    for (a, b), (how, temp) in itertools.product(itertools.product(A_GRID, ts.B_GRID), ts.AGG):
        auc, ll = run(guarded, a, b, how, temp)
        rows.append({"a": a, "b": b, "how": how, "temp": temp, "auc": auc, "ll": ll, "plain": a == 1.0 and b == 1.0})
    t = pd.DataFrame(rows).sort_values("ll")
    best, plain_best = t.iloc[0], t[t.plain].iloc[0]
    out.append(f"grid: a {A_GRID}, b {ts.B_GRID}, aggregation {ts.AGG} ({len(t)} settings)")
    out.append("best 10 by held-out log loss (guarded):\n" + t.head(10).round(5).to_string(index=False))
    v1set = t[(t.a == 4.0) & (t.b == 1.0) & (t.how == "max")].iloc[0]
    out.append(f"v1's setting on the guarded field (a 4, b 1, max): AUC {v1set.auc:.4f}, log loss {v1set.ll:.5f}; "
               f"rank {int((t.ll < v1set.ll).sum()) + 1} of {len(t)}")
    out.append(f"best plain product (a = b = 1): {plain_best.how} {plain_best.temp}: AUC {plain_best.auc:.4f}, "
               f"log loss {plain_best.ll:.5f}")
    pick = best if best.ll < plain_best.ll else plain_best
    edge = [k for k, g in (("a", A_GRID), ("b", ts.B_GRID)) if pick[k] in (min(g), max(g)) and len(g) > 1]
    out.append(f"PICK: a {pick.a:g}, b {pick.b:g}, {pick.how}, temp {pick.temp}: AUC {pick.auc:.4f} "
               f"(+{pick.auc - auc0:.4f} over the baseline), log loss {pick.ll:.5f} ({pick.ll - ll0:+.5f}; v1 "
               f"{l1 - ll0:+.5f})" + (f"; at the grid edge in {', '.join(edge)}" if edge else ""))
    flat = t[t.ll <= best.ll + 0.0001]
    out.append(f"settings within 0.0001 of the best: {len(flat)}")
    out.append(f"run time {time.time() - t0:.0f} s")
    text = "\n".join(out)
    (V3 / "v3_select.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    t.to_csv(V3 / "v3_select_grid.csv", index=False)
    (V3 / "v3_pick.json").write_text(json.dumps({"a": float(pick.a), "b": float(pick.b), "how": pick.how,
                                                 "temp": None if pd.isna(pick.temp) else float(pick.temp),
                                                 "reach_slack": threat.REACH_SLACK}) + "\n",
                                     encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    fine() if sys.argv[1:] == ["fine"] else main()
