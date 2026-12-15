"""Idea P, threat model v2, Task 6.11 (plan docs/plans/2026-11-27-threat-model.md, decision log 2 Dec): the pass and
run layers explored as the carry layer was. Design matches only, descriptive; nothing here changes the model.

Questions and variants were set in the decision log before any result:
  E1 overlap: correlations of the layer scores and log V(ball); each layer alone vs together; log V(ball) beyond the
     ball-position splines.
  E2 absolute vs gain, per layer: (a) as now; (b) ratio, log score - log V(ball); (c) gain, log(max(score - V(ball), 0)
     + 0.01); (d) the best cell beyond 5 m of the ball.
  E3 run layer: (d); (e) only cells ahead of the ball; (f) h 0.5-3 s with (e); max vs sum over the cells "on".
  E4 pass layer: (d), (e), the count of cells "on" beyond 5 m; ground and lofted apart.
Each variant: odds per SD with ball position + phase held, alone and with the other two layers (as now) in,
clustered by match; held-out AUC and log loss (one design match out at a time) of ball position + phase + it.
Scores that can be 0 (d, e, sums) take log(x + 0.01), as (c); the current scores keep select's log(max(x, 1e-9)).

Fields: the stored v2 fields (threat2_field.py, threat2_carry.py field3 rev3) with V built without the match
(as threat2_select.py select uses). Only data loaded through ac2.data / ac2.cleaning.

    python ideas/P_openings/layer_explore.py [followup | run_where]      -> output/v2/layer_explore.txt, layer_explore.csv,
                                                     fig_v2_layer_explore.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ac2 import threat

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
V2 = OUT / "v2"
sys.path.insert(0, str(HERE))
import threat2_select as t2                                      # noqa: E402
import threat_additions as ta                                    # noqa: E402
import threat_fit as tf                                          # noqa: E402
import threat_select as ts                                       # noqa: E402

FAR = 5.0               # m: (d) "away from the ball"
OFF = 0.01              # log offset for scores that can be 0 (decision log, E2 (c))
H_RUN = (0.5, 1.0, 2.0, 3.0)
THR_P, THR_V = t2.THR_P, t2.THR_V


def lg(x):
    return np.log(np.asarray(x, float) + OFF)


def lcur(x):
    return np.log(np.maximum(np.asarray(x, float), 1e-9))


def variants(parts, pick):
    """Per moment, every variant score (columns), keyed by match_id, frame, team_id."""
    rec = tf.design_receptions()
    rows = []
    for m, (j, F, v, z) in parts.items():
        grid = threat.value_grid(rec[rec.match_id != m], ts.BW)          # V without the match, as load('lomo')
        cells = z["cells"]
        bh, by = j.ball_h.to_numpy(float), j.ball_y.to_numpy(float)
        vb = threat.value_at(grid, bh, by)
        dist = np.hypot(cells[None, :, 0] - bh[:, None], cells[None, :, 1] - by[:, None])
        far, ahead = dist > FAR, cells[None, :, 0] < bh[:, None]
        V = v[None, :]
        ground_c, loft_c = F["G"] * V, F["L"] * V
        pass_c = np.maximum(F["G"], F["L"]) * V
        carry_c = F["KS"] * V
        pass_s = t2.pass_score(F, v)
        run_s = t2.run_score(F, v, pick["h"], pick["how"], pick["temp"])
        carry_s = t2.carry_score(F, v)
        r = pd.DataFrame({"match_id": m, "frame": j.frame.to_numpy(), "team_id": j.team_id.to_numpy(),
                          "lvb": np.log(vb)})
        for name, s in (("pass", pass_s), ("run", run_s), ("carry", carry_s)):
            r[f"{name}_a"] = lcur(s)
            r[f"{name}_b"] = lcur(s) - np.log(vb)
            r[f"{name}_c"] = lg(np.maximum(s - vb, 0))
        run_c = {h: F["O"] * V * (F["TA"] <= h) for h in H_RUN}
        r["pass_d"] = lg((pass_c * far).max(1))
        r["run_d"] = lg((run_c[pick["h"]] * far).max(1))
        r["carry_d"] = lg((carry_c * far).max(1))
        r["pass_e"] = lg((pass_c * ahead).max(1))
        for h in H_RUN:
            r[f"run_e_h{int(h * 10):02d}"] = lg((run_c[h] * ahead).max(1))
        on_run = (F["O"] >= THR_P) & (F["TA"] <= pick["h"]) & (V >= THR_V)
        r["run_sum_on"] = lg((F["O"] * V * on_run).sum(1))
        r["run_max_on"] = lg((F["O"] * V * on_run).max(1))
        on_pass = (np.maximum(F["G"], F["L"]) >= THR_P) & (V >= THR_V)
        r["pass_sum_on"] = lg((pass_c * on_pass).sum(1))
        r["pass_count_far"] = np.log1p((on_pass & far).sum(1))
        r["ground_dir"] = lcur(F["D"].max(1))                 # the current ground part (per direction)
        r["ground_cell_d"] = lg((ground_c * far).max(1))
        r["loft_a"] = lcur(loft_c.max(1))
        r["loft_d"] = lg((loft_c * far).max(1))
        r["zero_pass_d"] = (pass_c * far).max(1) == 0
        r["zero_run_d"] = (run_c[pick["h"]] * far).max(1) == 0
        r["zero_run_e"] = (run_c[pick["h"]] * ahead).max(1) == 0
        rows.append(r)
    return pd.concat(rows, ignore_index=True)


def odds(d, cols):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    g = smf.glm(ta.FORM_BASE + "".join(f" + {c}" for c in cols), d, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": d.match_id.to_numpy()})
    res = {}
    for c in cols:
        sd, ci = d[c].std(), g.conf_int().loc[c]
        res[c] = (np.exp(g.params[c] * sd), np.exp(ci[0] * sd), np.exp(ci[1] * sd))
    return res


CUR = ["pass_a", "run_a", "carry_a"]
FORM_2D = ("y ~ bs(ball_h, df=4, lower_bound=-20, upper_bound=130) * bs(ay, df=3, lower_bound=0, upper_bound=45)"
           " + C(phase)")                       # follow-up: ball position with depth x width interaction
FORM_PH = ta.FORM_BASE + " + lowb:h10 + lowb:I(h10 ** 2)"   # follow-up 2: the low block's own depth curve
# (a spline per phase was singular: the high block has ~30 dangerous moments on design, and the low block's balls
# never pass 48 m, so a shared-knot spline's interaction columns are empty; a quadratic offset is stable)


def build():
    pick = __import__("json").loads((V2 / "threat2_pick_carry.json").read_text(encoding="utf-8"))
    parts = t2.load("design", "lomo", carry=True)
    base = t2.frame(parts, pick)
    var = variants(parts, pick)
    assert not var.duplicated(["match_id", "frame", "team_id"]).any()
    d = base.merge(var, on=["match_id", "frame", "team_id"], how="inner")
    d = d[~d[["y", "ball_h", "ay", "phase"] + CUR].isna().any(axis=1)].reset_index(drop=True)
    assert np.allclose(d.pass_a, d.lpass) and np.allclose(d.run_a, d.lrun) and np.allclose(d.carry_a, d.lcarry)
    d["lowb"] = (d.phase == "low_block").astype(int)
    d["h10"] = d.ball_h / 10
    return d, pick


def fit_odds(d, form, cols):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    g = smf.glm(form + "".join(f" + {c}" for c in cols), d, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": d.match_id.to_numpy()})
    return {c: (np.exp(g.params[c] * d[c].std()), *np.exp(g.conf_int().loc[c].to_numpy() * d[c].std())) for c in cols}


def held(d, form, cols):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    f_ = form + "".join(f" + {c}" for c in cols)
    pred = np.zeros(len(d))
    for m in d.match_id.unique():
        tr, te = d.match_id != m, d.match_id == m
        pred[te.to_numpy()] = smf.glm(f_, d[tr], family=sm.families.Binomial()).fit().predict(d[te])
    return ts.metrics(d.y.to_numpy(), pred)


def followup():
    """Added after the first results (plan Findings, 2 Dec): log V(ball) beyond the splines pointed the wrong way
    (0.29 per SD) and every layer score correlates 0.67-0.82 with it, so: (F1) the layers with log V(ball) held as
    well; (F2) where the baseline misses, by V(ball) decile; (F3) the layers with a depth x width ball-position term
    instead. Descriptive, design only."""
    import matplotlib.pyplot as plt
    d, _ = build()
    out = ["v2 pass and run exploration, FOLLOW-UP (added after the first results), design matches, "
           f"{len(d):,} moments"]
    G = t2.GROUPS
    for lab, form in (("ball position + phase (as now)", ta.FORM_BASE),
                      ("+ log V(ball) held (F1)", ta.FORM_BASE + " + lvb"),
                      ("depth x width ball position (F3)", FORM_2D),
                      ("depth curve per phase (F4, added after F1-F3)", FORM_PH)):
        a0, l0 = held(d, form, [])
        a3, l3 = held(d, form, CUR)
        out.append(f"\n-- {lab}: held-out AUC {a0:.4f}, log loss {l0:.4f}; + all three layers AUC {a3:.4f} "
                   f"({a3 - a0:+.4f}), log loss {l3:.4f} ({l3 - l0:+.5f})")
        o3 = fit_odds(d, form, CUR)
        out.append("   together (bar 2 form): " + "; ".join(f"{k} {v[0]:.2f} ({v[1]:.2f}-{v[2]:.2f})"
                                                           for k, v in o3.items()))
        out.append("   alone: " + "; ".join(f"{k} {fit_odds(d, form, [k])[k][0]:.2f} "
                                            f"({fit_odds(d, form, [k])[k][1]:.2f}-{fit_odds(d, form, [k])[k][2]:.2f})"
                                            for k in CUR))
        og = fit_odds(d, form, CUR + G)
        out.append("   with v1's four groups too: " + "; ".join(f"{k} {og[k][0]:.2f} ({og[k][1]:.2f}-{og[k][2]:.2f})"
                                                              for k in CUR))
        if form == FORM_2D:
            ov = fit_odds(d, form, ["lvb"])["lvb"]
            out.append(f"   log V(ball) beyond depth x width: {ov[0]:.2f} ({ov[1]:.2f}-{ov[2]:.2f})")
    out.append("\nF5 within each phase and depth band (each its own ball-position term; added after F1-F4):")
    fph = ta.FORM_BASE.replace(" + C(phase)", "")
    for ph, x in d.groupby("phase"):
        if x.y.sum() < 30:
            continue
        one = {k: fit_odds(x, fph, [k])[k] for k in CUR}
        tog = fit_odds(x, fph, CUR)
        out.append(f"phase {ph}: {len(x):,} moments, danger {x.y.mean():.3f}; alone " + "; ".join(
            f"{k} {v[0]:.2f} ({v[1]:.2f}-{v[2]:.2f})" for k, v in one.items()) + " | together " + "; ".join(
            f"{k} {v[0]:.2f} ({v[1]:.2f}-{v[2]:.2f})" for k, v in tog.items()))
    for lo, hi in [(0, 30), (30, 105)]:
        x = d[(d.ball_h >= lo) & (d.ball_h < hi)]
        tog = fit_odds(x, ta.FORM_BASE, CUR)
        out.append(f"ball {lo}-{hi} m: {len(x):,} moments, danger {x.y.mean():.3f}; together " + "; ".join(
            f"{k} {v[0]:.2f} ({v[1]:.2f}-{v[2]:.2f})" for k, v in tog.items()))
    # F2: observed minus baseline-predicted danger by V(ball) decile, within depth bands
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    p = smf.glm(ta.FORM_BASE, d, family=sm.families.Binomial()).fit().predict(d)
    d["res"] = d.y - p
    out.append("\nF2 observed - baseline-predicted danger by log V(ball) decile (1 = lowest), within depth bands:")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), dpi=150)
    for (lo, hi), colr in zip([(0, 25), (25, 45), (45, 70)], ("#a50f15", "#ef6548", "#fdae6b")):
        x = d[(d.ball_h >= lo) & (d.ball_h < hi)]
        q = pd.qcut(x.lvb.rank(method="first"), 10, labels=False)
        g = x.groupby(q).res.mean()
        out.append(f"ball {lo}-{hi} m: " + " ".join(f"{v_:+.3f}" for v_ in g.to_numpy()))
        axes[0].plot(np.arange(1, 11), g.to_numpy(), "-o", color=colr, ms=4, label=f"ball {lo}-{hi} m from goal")
        r = x.groupby(q).ay.mean()
        out.append(f"   mean |y| by decile: " + " ".join(f"{v_:.0f}" for v_ in r.to_numpy()))
    axes[0].axhline(0, color="#52514e", lw=0.8)
    axes[0].set_xlabel("V(ball) decile within the depth band")
    axes[0].set_ylabel("observed - predicted danger (baseline)")
    axes[0].set_title("where the ball-position baseline misses", loc="left", fontsize=10)
    axes[0].legend(fontsize=8, frameon=False)
    rows = []
    for lab, form in (("as now", ta.FORM_BASE), ("+ log V(ball)", ta.FORM_BASE + " + lvb"), ("depth x width", FORM_2D),
                      ("depth per phase", FORM_PH)):
        o3 = fit_odds(d, form, CUR)
        rows += [(lab, k, *o3[k]) for k in CUR]
    t = pd.DataFrame(rows, columns=["form", "layer", "o", "lo", "hi"])
    cols = {"as now": "#8a8984", "+ log V(ball)": "#a50f15", "depth x width": "#ef6548", "depth per phase": "#3b6fb6"}
    for i, k in enumerate(CUR):
        for jx, (lab, c) in enumerate(cols.items()):
            r = t[(t.form == lab) & (t.layer == k)].iloc[0]
            yv = i + (jx - 1.5) * 0.18
            axes[1].plot([r.lo, r.hi], [yv, yv], color=c, lw=2)
            axes[1].plot(r.o, yv, "o", color=c, ms=5, label=lab if i == 0 else None)
    axes[1].axvline(1, color="#52514e", lw=0.8)
    axes[1].set_xscale("log")
    axes[1].set_yticks(range(3), ["pass", "run", "carry"])
    axes[1].set_xlabel("odds per SD, all three layers together (95% interval, clustered on 6 matches)")
    axes[1].set_title("bar 2 form under four ball-position terms", loc="left", fontsize=10)
    axes[1].legend(fontsize=8, frameon=False)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(V2 / "fig_v2_layer_explore_followup.png")
    text = "\n".join(out)
    (V2 / "layer_explore_followup.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


def main():
    import matplotlib.pyplot as plt
    d, pick = build()
    cur = CUR
    out = [f"v2 pass and run exploration (Task 6.11), design matches, {len(d):,} moments, danger rate {d.y.mean():.3f}. "
           f"Run layer as picked: h {pick['h']} s, {pick['how']} {pick['temp']}. Descriptive; nothing changes the model."]
    a0, l0 = ta.held_out_ll(d, [], scores=())
    out.append(f"baseline (ball position + phase): held-out AUC {a0:.4f}, log loss {l0:.4f}")

    out.append("\nE1 OVERLAP")
    c = d[cur + ["lvb", "ball_h"]].corr().round(2)
    out.append("correlations:\n" + c.to_string())
    o_all = odds(d, cur)
    for k in cur:
        o1 = odds(d, [k])[k]
        out.append(f"{k}: odds per SD alone {o1[0]:.2f} ({o1[1]:.2f}-{o1[2]:.2f}); with the other two "
                   f"{o_all[k][0]:.2f} ({o_all[k][1]:.2f}-{o_all[k][2]:.2f})")
    for pair in (["pass_a", "run_a"], ["run_a", "carry_a"], ["pass_a", "carry_a"]):
        o2 = odds(d, pair)
        out.append(f"   {pair[0]} + {pair[1]} only: " + "; ".join(f"{k} {o2[k][0]:.2f} ({o2[k][1]:.2f}-{o2[k][2]:.2f})"
                                                              for k in pair))
    ov = odds(d, ["lvb"])["lvb"]
    av, lv = ta.held_out_ll(d, [], scores=("lvb",))
    out.append(f"log V(ball) beyond the splines: odds per SD {ov[0]:.2f} ({ov[1]:.2f}-{ov[2]:.2f}); held-out AUC "
               f"{av:.4f} ({av - a0:+.4f}), log loss {lv:.4f} ({lv - l0:+.4f})")

    rows = []
    groups = {"pass": ["pass_a", "pass_b", "pass_c", "pass_d", "pass_e", "pass_sum_on", "pass_count_far",
                       "ground_dir", "ground_cell_d", "loft_a", "loft_d"],
              "run": ["run_a", "run_b", "run_c", "run_d"] + [f"run_e_h{int(h * 10):02d}" for h in H_RUN]
                     + ["run_sum_on", "run_max_on"],
              "carry": ["carry_a", "carry_b", "carry_c", "carry_d"]}
    for layer, cols in groups.items():
        others = [x for x in cur if not x.startswith(layer)]
        for col in cols:
            o1 = odds(d, [col])[col]
            ow = odds(d, [col] + others)[col]
            a, l_ = ta.held_out_ll(d, [], scores=(col,))
            rows.append({"layer": layer, "variant": col, "odds_alone": o1[0], "lo_alone": o1[1], "hi_alone": o1[2],
                         "odds_with": ow[0], "lo_with": ow[1], "hi_with": ow[2], "auc": a, "d_auc": a - a0, "ll": l_,
                         "d_ll": l_ - l0, "corr_lvb": d[col].corr(d.lvb), "corr_ball_h": d[col].corr(d.ball_h)})
            print(layer, col, f"{o1[0]:.2f} / {ow[0]:.2f} / {a - a0:+.4f}", flush=True)
    t = pd.DataFrame(rows)
    out.append("\nE2-E4 VARIANTS: odds per SD alone (ball position + phase held) and with the other two layers as now; "
               "held-out AUC and log loss change over the baseline (negative log loss = better)")
    for layer in groups:
        x = t[t.layer == layer]
        out.append(f"-- {layer}")
        for r in x.itertuples():
            out.append(f"{r.variant:15s} alone {r.odds_alone:.2f} ({r.lo_alone:.2f}-{r.hi_alone:.2f}) | with others "
                       f"{r.odds_with:.2f} ({r.lo_with:.2f}-{r.hi_with:.2f}) | AUC {r.d_auc:+.4f} | log loss "
                       f"{r.d_ll:+.5f} | corr log V(ball) {r.corr_lvb:+.2f}")
    out.append(f"\nzero shares: pass (d) {d.zero_pass_d.mean():.3f}, run (d) {d.zero_run_d.mean():.3f}, "
               f"run (e) {d.zero_run_e.mean():.3f}")

    # E3: danger rate by run-score decile within ball-depth bands
    bands = [(0, 25), (25, 45), (45, 70)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150)
    for ax, (lab, col) in zip(axes, (("pass score (as now)", "pass_a"), ("run score (as now)", "run_a"),
                                     ("carry score (as now)", "carry_a"))):
        for (lo, hi), colr in zip(bands, ("#a50f15", "#ef6548", "#fdae6b")):
            x = d[(d.ball_h >= lo) & (d.ball_h < hi)]
            q = pd.qcut(x[col].rank(method="first"), 10, labels=False)
            g = x.groupby(q).y.mean()
            ax.plot(np.arange(1, 11), g.to_numpy(), "-o", color=colr, ms=4, label=f"ball {lo}-{hi} m from goal")
            out.append(f"{col} deciles, ball {lo}-{hi} m: " + " ".join(f"{v_:.3f}" for v_ in g.to_numpy()))
        ax.set_axisbelow(True)
        ax.grid(alpha=0.3)
        ax.set_title(lab, loc="left", fontsize=10)
        ax.set_xlabel("score decile within the depth band (1 = lowest)")
        ax.set_xticks(range(1, 11))
    axes[0].set_ylabel("danger rate (shot or box entry within 10 s)")
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("v2 layer scores on design moments: danger rate by score decile, ball depth held roughly fixed",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(V2 / "fig_v2_layer_explore.png")
    text = "\n".join(out)
    (V2 / "layer_explore.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    t.to_csv(V2 / "layer_explore.csv", index=False)
    print(text)


def run_where():
    """Added after the follow-up (plan Findings, 2 Dec): the run score points the wrong way alone (0.51 per SD) and
    with V(ball) or a depth x width term held, while cells ahead of the ball alone don't (h 0.5-1 s). Where is the run
    layer's best cell, and does the wrong way sit in one kind of moment? Descriptive, design only."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    d, pick = build()
    parts = t2.load("design", "lomo", carry=True)
    rows = []
    for m, (j, F, v, z) in parts.items():
        cells = z["cells"]
        R = t2.run_field(F, v, pick["h"])
        k = R.argmax(1)
        rows.append(pd.DataFrame({"match_id": m, "frame": j.frame.to_numpy(), "team_id": j.team_id.to_numpy(),
                                  "best_dh": cells[k, 0] - j.ball_h.to_numpy(), "best_y": cells[k, 1],
                                  "best_dist": np.hypot(cells[k, 0] - j.ball_h.to_numpy(),
                                                        cells[k, 1] - j.ball_y.to_numpy()),
                                  "best_v": v[k], "best_O": F["O"][np.arange(len(k)), k]}))
    w = d.merge(pd.concat(rows, ignore_index=True), on=["match_id", "frame", "team_id"])
    w["ahead"] = np.where(w.best_dh < -FAR, "ahead > 5 m", np.where(w.best_dh > FAR, "behind > 5 m", "level"))
    out = [f"v2 run layer: where its best cell sits (h {pick['h']} s), design, {len(w):,} moments"]
    out.append(f"best cell vs ball: depth difference median {w.best_dh.median():+.1f} m (negative = nearer goal), "
               f"distance median {w.best_dist.median():.1f} m; V there median {w.best_v.median():.3f} vs V(ball) "
               f"median {np.exp(w.lvb).median():.3f}")
    for lab, x in w.groupby("ahead"):
        o = fit_odds(x, ta.FORM_BASE, ["run_a"])["run_a"]
        out.append(f"{lab}: {len(x):,} moments ({len(x) / len(w):.0%}), danger {x.y.mean():.3f}, ball "
                   f"{x.ball_h.median():.0f} m out; run_a odds per SD within {o[0]:.2f} ({o[1]:.2f}-{o[2]:.2f})")
    for lab, x in w.groupby("phase"):
        if x.y.sum() < 30:
            continue
        o = fit_odds(x, ta.FORM_BASE.replace(" + C(phase)", ""), ["run_a"])["run_a"]
        out.append(f"phase {lab}: {len(x):,}, danger {x.y.mean():.3f}; run_a odds per SD {o[0]:.2f} "
                   f"({o[1]:.2f}-{o[2]:.2f})")
    w["v_gain"] = np.log(w.best_v) - w.lvb
    for c in ("v_gain", "best_dist", "best_dh"):
        o = fit_odds(w, ta.FORM_BASE, [c])[c]
        out.append(f"{c} alone (ball position + phase held): odds per SD {o[0]:.2f} ({o[1]:.2f}-{o[2]:.2f}); "
                   f"corr with run_a {w[c].corr(w.run_a):+.2f}")
    text = "\n".join(out)
    (V2 / "layer_explore_run_where.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    {"followup": followup, "run_where": run_where}.get((sys.argv[1:] or [""])[0], main)()
