"""Idea P, threat model v1, re-checked under fairer ball-position baselines (plan docs/plans/2026-11-27-threat-model.md,
decision log 4 Dec, written before any result). Design matches only, descriptive: the test matches are not read and
v1's frozen test result (output/threat_test_result.txt) stands whatever this shows.

v1's score as frozen: a 4, b 1, max over cells of P(success)^a * V^b, from the stored v1 field (output/v1/field/),
with V built without the match (as threat_select.py did). Baseline forms as Task 6.11's follow-up (layer_explore.py).

    python ideas/P_openings/v1_recheck.py      -> output/v1/v1_recheck.txt, output/v1/fig_v1_recheck.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ac2 import threat

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
V1 = OUT / "v1"
sys.path.insert(0, str(HERE))
import threat_additions as ta                                    # noqa: E402
import threat_fit as tf                                          # noqa: E402
import threat_select as ts                                       # noqa: E402

FORM_2D = ("y ~ bs(ball_h, df=4, lower_bound=-20, upper_bound=130) * bs(ay, df=3, lower_bound=0, upper_bound=45)"
           " + C(phase)")
FORM_PH = ta.FORM_BASE + " + lowb:h10 + lowb:I(h10 ** 2)"
FORMS = [("ball position + phase (bar 2's form)", ta.FORM_BASE),
         ("+ log V(ball)", ta.FORM_BASE + " + lvb"),
         ("depth x width", FORM_2D),
         ("+ low block's own depth curve", FORM_PH)]


def load():
    ids = threat.design_ids()
    threat.require_design(ids)
    pick = json.loads((V1 / "threat_pick.json").read_text(encoding="utf-8"))
    groups = json.loads((V1 / "threat_kept.json").read_text(encoding="utf-8"))
    extra = [c for g in groups["kept"] for c in groups["groups"][g]]
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    fr = fr[fr.match_id.isin(ids) & fr.xg_ok].copy()
    fr["y"] = (fr.shot_10s | fr.box_10s).astype(int)
    rec = tf.design_receptions()
    parts, lvb = {}, []
    for m in ids:
        z = np.load(V1 / "field" / f"{m}.npz")
        cells = z["cells"]
        grid = threat.value_grid(rec[rec.match_id != m], ts.BW)               # V without m
        v = threat.value_at(grid, cells[:, 0], cells[:, 1])
        f = pd.DataFrame({"frame": z["frame"]})
        f["i"] = np.arange(len(f))
        j = fr[fr.match_id == m].merge(f, on="frame")
        parts[m] = (j, z["S"][j.i.to_numpy()].astype(np.float32), v)
        lvb.append(pd.DataFrame({"match_id": m, "frame": j.frame.to_numpy(), "team_id": j.team_id.to_numpy(),
                                 "lvb": np.log(threat.value_at(grid, j.ball_h.to_numpy(float),
                                                               j.ball_y.to_numpy(float)))}))
    d = ta.with_features(parts, pick)
    d = d.merge(pd.concat(lvb, ignore_index=True), on=["match_id", "frame", "team_id"], how="left")
    d["ay"] = d.ball_y.abs()
    d["lowb"] = (d.phase == "low_block").astype(int)
    d["h10"] = d.ball_h / 10
    d = d[~d[["y", "ball_h", "ay", "phase", "lscore", "lvb"] + extra].isna().any(axis=1)].reset_index(drop=True)
    return d, pick, extra


def fit_odds(d, form, cols, key="lscore"):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    g = smf.glm(form + "".join(f" + {c}" for c in [key] + list(cols)), d, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": d.match_id.to_numpy()})
    sd = d[key].std()
    return (np.exp(g.params[key] * sd), *np.exp(g.conf_int().loc[key].to_numpy() * sd))


def held(d, form, cols):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    f_ = form + "".join(f" + {c}" for c in cols)
    pred = np.zeros(len(d))
    for m in d.match_id.unique():
        tr, te = d.match_id != m, d.match_id == m
        pred[te.to_numpy()] = smf.glm(f_, d[tr], family=sm.families.Binomial()).fit().predict(d[te])
    return ts.metrics(d.y.to_numpy(), pred)


def fmt(o):
    return f"{o[0]:.2f} ({o[1]:.2f}-{o[2]:.2f})"


def main():
    import matplotlib.pyplot as plt
    d, pick, extra = load()
    out = [f"v1 RE-CHECK under fairer baselines (decision log 4 Dec), DESIGN matches only, {len(d):,} moments, "
           f"danger {d.y.mean():.3f}; pick {pick}; test matches not read",
           f"corr(log score, log V(ball)) {np.corrcoef(d.lscore, d.lvb)[0, 1]:.2f}"]
    rows = []
    for lab, form in FORMS:
        a0, l0 = held(d, form, [])
        a1, l1 = held(d, form, ["lscore"])
        alone, withg = fit_odds(d, form, []), fit_odds(d, form, extra)
        rows.append((lab, alone, withg, a1 - a0, l1 - l0))
        out.append(f"\n-- {lab}: odds per SD alone {fmt(alone)}; with v1's kept groups {fmt(withg)}")
        out.append(f"   held-out: baseline AUC {a0:.4f} ll {l0:.4f}; + score AUC {a1:.4f} ({a1 - a0:+.4f}), "
                   f"ll {l1:.4f} ({l1 - l0:+.5f})")
    out.append("\nwithin phase (ball position only):")
    fph = ta.FORM_BASE.replace(" + C(phase)", "")
    sub = []
    for ph, x in d.groupby("phase"):
        if x.y.sum() < 30:
            out.append(f"  {ph}: {len(x):,} moments, {int(x.y.sum())} dangerous: too few, skipped")
            continue
        o = fit_odds(x, fph, [])
        sub.append((f"{ph.replace('_', ' ')} only (danger {x.y.mean():.2f})", o))
        out.append(f"  {ph}: {len(x):,} moments, danger {x.y.mean():.3f}; odds {fmt(o)}")
    out.append("within depth band (bar 2's form):")
    for lo, hi in [(0, 30), (30, 105)]:
        x = d[(d.ball_h >= lo) & (d.ball_h < hi)]
        o = fit_odds(x, ta.FORM_BASE, [])
        sub.append((f"ball {lo}-{hi} m from goal (danger {x.y.mean():.2f})", o))
        out.append(f"  ball {lo}-{hi} m from goal: {len(x):,} moments, danger {x.y.mean():.3f}; odds {fmt(o)}")

    ref = np.log(rows[0][1][0])
    holds = all(r[1][1] > 1 for r in rows) and all(r[4] < 0 for r in rows)
    shrinks = any(np.log(r[1][0]) < ref / 2 for r in rows)
    verdict = "FAILS" if not all(r[1][1] > 1 for r in rows) else ("SHRINKS" if shrinks else
                                                                   ("HOLDS" if holds else "MIXED (ll)"))
    out.append(f"\nREADING (rule fixed 4 Dec): {verdict}")
    (V1 / "v1_recheck.txt").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))

    from matplotlib.ticker import FixedLocator, FuncFormatter
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#ddd")
    n = len(rows) + len(sub) + 1                                        # one blank row between the two groups
    ys = np.arange(n)[::-1]
    labels = []
    for k, r in enumerate(rows):
        y_ = ys[k]
        for off, o, c, lab in ((0.14, r[1], "#1f4e79", "score alone"), (-0.14, r[2], "#8fb3d9",
                                                                       "score with v1's kept groups")):
            ax.plot([o[1], o[2]], [y_ + off] * 2, color=c, lw=2.5)
            ax.plot(o[0], y_ + off, "o", color=c, label=lab if k == 0 else None)
        labels.append((y_, f"{r[0]}  [held-out log loss {r[4]:+.4f}]"))
    for k, (lab, o) in enumerate(sub):
        y_ = ys[len(rows) + 1 + k]
        ax.plot([o[1], o[2]], [y_] * 2, color="#1f4e79", lw=2.5)
        ax.plot(o[0], y_, "o", color="#1f4e79")
        labels.append((y_, lab))
    ax.axhline(ys[len(rows)], color="#bbb", lw=0.8, ls=":")
    ax.axvline(1, color="#888", lw=1)
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(0.8, 70)
    ax.set_yticks([l[0] for l in labels], [l[1] for l in labels], fontsize=8.5)
    ax.text(0.85, ys[len(rows)], "  within one zone (score alone):", va="center", fontsize=8, color="#555")
    ax.set_xlabel("odds of danger (shot or box entry in 10 s) per SD of v1's log threat score\n"
                  "95% CI, clustered by match; ball position held in every row")
    ax.set_title(f"Threat model v1, 6 design matches, fairer baselines: {verdict.lower()} "
                 f"(test matches not read)", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(V1 / "fig_v1_recheck.png", dpi=150)


if __name__ == "__main__":
    main()
