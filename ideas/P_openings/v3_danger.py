"""Idea P, threat model v3, Task 12: the danger model on the v3 score (plan docs/plans/2026-11-27-threat-model.md,
decision log 4 Dec "Task 12 rule", set before any result). DESIGN matches only; the 14 test matches are not read.

Danger model = ball position + phase + v3 score (v3_pick.json: a 4, b 0.5, soft max 0.05, on the guarded field) +
v1's four kept groups, fixed (defence, arriving, open so far, pressure). "Open so far" is recomputed on the v3 score, from the lags only (7 Dec; see `frame`).
Side by side with v1 on the same rows under the four baseline forms (v1_recheck.FORMS).

    python ideas/P_openings/v3_danger.py          -> output/v3/v3_danger.txt, fig_v3_danger.png
    python ideas/P_openings/v3_danger.py fit      -> output/v3/v3_danger_model.pkl (all 6 design matches, for task 13)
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
V1 = OUT / "v1"
V3 = OUT / "v3"
sys.path.insert(0, str(HERE))
import threat_additions as ta                                    # noqa: E402
import threat_fit as tf                                          # noqa: E402
import threat_select as ts                                       # noqa: E402
import v1_recheck as v1                                          # noqa: E402
import v3_select as v3s                                          # noqa: E402

KEYS = ["match_id", "frame", "team_id"]


def pick():
    return json.loads((V3 / "v3_pick.json").read_text(encoding="utf-8"))


def frame(parts, pk):
    """Moments with the v3 log score, "open so far" on it, the groups and the baseline columns.

    "Open so far" is "open before now" from 7 Dec (Ben's OK, plan Findings 5 Dec): the minimum of the score 0.5 s and
    1 s ago, without the score now. With the current score inside the minimum, score and open-so-far were collinear
    and pulled opposite ways (odds per SD 6.25 vs 0.38), so a move got the score's full coefficient whenever the lags
    pinned the minimum. Moments with neither lag (sequence starts) fall back to the score now, as before."""
    d = ta.with_features(parts, pk)
    d["persist"] = d[["lag5", "lag10"]].min(axis=1).fillna(d.lscore)
    d["ay"] = d.ball_y.abs()
    d["lowb"] = (d.phase == "low_block").astype(int)
    d["h10"] = d.ball_h / 10
    return d


def load():
    """Design rows with both v1's and v3's scores and "open so far" (V without the held-out match in both)."""
    d1, _, extra = v1.load()
    guarded, _ = v3s.load()
    d3 = frame(guarded, pick())
    d3 = d3[KEYS + ["lscore", "persist"]].rename(columns={"lscore": "l3", "persist": "persist3"})
    d = d1.merge(d3, on=KEYS, how="inner").rename(columns={"lscore": "l1", "persist": "persist1"})
    d = d[~d[["l3", "persist3"]].isna().any(axis=1)].reset_index(drop=True)
    return d, extra


def with_version(d, ver):
    """Columns named as the danger model expects (lscore, persist) for v1 or v3."""
    return d.assign(lscore=d[f"l{ver}"], persist=d[f"persist{ver}"])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    V3.mkdir(exist_ok=True)
    d, extra = load()
    groups = [c for c in extra if c != "persist"]
    pk = pick()
    out = [f"TASK 12, v3 danger model (decision log 4 Dec rule), DESIGN only, {len(d):,} moments, danger "
           f"{d.y.mean():.3f}; v3 pick {pk}; groups fixed: {extra}; test matches not read",
           f"corr(v1 log score, v3 log score) {np.corrcoef(d.l1, d.l3)[0, 1]:.2f}; "
           f"corr(v3 score, its open so far) {np.corrcoef(d.l3, d.persist3)[0, 1]:.2f}; "
           f"share of moments where v3's score is 0 (all reachable space guarded out): {(d.l3 <= np.log(1e-9) + 1e-6).mean():.3f}"]
    holds, rows = True, []
    for lab, form in v1.FORMS:
        out.append(f"\n-- {lab}")
        a0, l0 = v1.held(d, form, [])
        for ver in (1, 3):
            x = with_version(d, ver)
            alone, withg = v1.fit_odds(x, form, []), v1.fit_odds(x, form, extra)
            a1, l1 = v1.held(x, form, ["lscore"])
            ag, lg = v1.held(x, form, groups + ["persist"])            # baseline + groups (persist is the version's)
            af, lf = v1.held(x, form, ["lscore"] + extra)
            out.append(f"   v{ver}: odds per SD alone {v1.fmt(alone)}; with the groups {v1.fmt(withg)}; held-out "
                       f"score gain ll {l1 - l0:+.5f} (AUC {a1 - a0:+.4f}); full model ll {lf:.5f}, AUC {af:.4f}; "
                       f"score beyond groups ll {lf - lg:+.5f}")
            rows.append({"form": lab, "ver": ver, "alone": alone, "withg": withg, "gain": l1 - l0, "beyond": lf - lg,
                         "full_ll": lf, "full_auc": af})
            if ver == 3:
                holds &= alone[1] > 1 and withg[1] > 1 and (l1 - l0) < 0
    # the full v3 model's terms on all design rows (match-clustered), for reading signs
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    x = with_version(d, 3)
    g = smf.glm(ta.FORM_BASE + "".join(f" + {c}" for c in ["lscore"] + extra), x,
                family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": x.match_id.to_numpy()})
    out.append("\nfull v3 model, odds per SD of each term (match-clustered 95% CI):")
    for c in ["lscore"] + extra:
        sd = x[c].std()
        lo, hi = g.conf_int().loc[c].to_numpy() * sd
        out.append(f"   {c:15s} {np.exp(g.params[c] * sd):.2f} ({np.exp(lo):.2f}-{np.exp(hi):.2f})")
    out.append("\nwithin depth band (bar 2's form), odds per SD alone, v1 then v3:")
    for lo_, hi_ in ((0, 30), (30, 105)):
        sub = d[(d.ball_h >= lo_) & (d.ball_h < hi_)]
        o1 = v1.fit_odds(with_version(sub, 1), ta.FORM_BASE, [])
        o3 = v1.fit_odds(with_version(sub, 3), ta.FORM_BASE, [])
        out.append(f"   ball {lo_}-{hi_} m from goal: {len(sub):,} moments, danger {sub.y.mean():.3f}; v1 {v1.fmt(o1)}; "
                   f"v3 {v1.fmt(o3)}")
    out.append(f"\nREADING (rule fixed 4 Dec): {'HOLDS: v3 goes on to positioning (task 13)' if holds else 'DOES NOT HOLD: stop, take to Ben'}")
    text = "\n".join(out)
    (V3 / "v3_danger.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    # figure: held-out gain of the score and of the score beyond the groups, v1 vs v3, by form
    r = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    labs = [f for f, _ in v1.FORMS]
    short = ["ball position\n+ phase (bar 2)", "+ log V(ball)", "depth x width", "+ low block's\ndepth curve"]
    w, xs = 0.38, np.arange(len(labs))
    for ax, col, title in ((axes[0], "gain", "Score alone: held-out gain over the baseline"),
                           (axes[1], "beyond", "Score beyond the four groups: held-out gain")):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#ddd")
        for k, (ver, colr) in enumerate(((1, "#9aa0a6"), (3, "#1f5f99"))):
            vals = [-r[(r.form == f) & (r.ver == ver)][col].iloc[0] * 1000 for f in labs]
            b = ax.bar(xs + (k - 0.5) * w, vals, w, color=colr, label=f"v{ver}")
            for bb, v in zip(b, vals):
                ax.text(bb.get_x() + bb.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", fontsize=8.5)
        ax.set_xticks(xs, short, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Log-loss gain (x1000), leave one match out")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
        ax.legend(frameon=False, loc="upper left", ncol=2)
    fig.suptitle(f"v3 danger model on the design matches ({len(d):,} moments; tuned here, so optimistic)", fontsize=11)
    fig.tight_layout()
    fig.savefig(V3 / "fig_v3_danger.png", dpi=130)


def fit():
    """The danger model on all 6 design matches (V from all 6, as v1's freeze), for task 13's positioning."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    pk = pick()
    kept = json.loads((V1 / "threat_kept.json").read_text(encoding="utf-8"))
    extra = [c for g in kept["kept"] for c in kept["groups"][g]]
    guarded, _ = v3s.load()
    grid = threat.value_grid(tf.design_receptions(), ts.BW)
    for m in guarded:
        j, S, _ = guarded[m]
        cells = np.load(V1 / "field" / f"{m}.npz")["cells"]
        guarded[m] = (j, S, threat.value_at(grid, cells[:, 0], cells[:, 1]))
    d = frame(guarded, pk)
    d = d[~d[["y", "ball_h", "ay", "phase", "lscore"] + extra].isna().any(axis=1)].reset_index(drop=True)
    model = smf.glm(ta.FORM_BASE + "".join(f" + {c}" for c in ["lscore"] + extra), d,
                    family=sm.families.Binomial()).fit()
    with open(V3 / "v3_danger_model.pkl", "wb") as fh:
        pickle.dump({"model": model, "extra": extra, "pick": pk, "lscore_sd": float(d.lscore.std()),
                     "n": len(d), "note": "design only; V from all 6 design matches; frozen at task 14"}, fh)
    np.save(V3 / "v3_V_design.npy", grid)
    print(f"fitted on {len(d):,} design moments; terms: lscore + {extra}")
    print(model.summary().tables[1])


if __name__ == "__main__":
    fit() if sys.argv[1:] == ["fit"] else main()
