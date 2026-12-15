"""Idea P, v3 positioning, options B + C: how often does the advice drop the back line, against real back lines?
(plan docs/plans/2026-11-27-threat-model.md, decision log 10 Dec "B (regain value) + C": a check, not a target, no
bar). DESIGN matches only.

For the 300 design moments of `v3_bar_dryrun.py --n 300 --variant score_run_regain` (the 1,000 dry-run's first 300):
the back line's mean change in depth at the best shape, for B (danger minus regains given away, attack carried on
0.7 s), for plain score (`v3_bar_dryrun_score.parquet`, same moments), for score_run (attack carried on 0.7 s, no
regain cost: `--n 300 --variant score_run`, same moments, 10 Dec, to separate B's two changes) and the real back
line's change over the next 0.7 s (tracking). Share deeper than 0.25 m, by quarter of the moment's threat score and by C's advice line.

    python ideas/P_openings/v3_drop_compare.py   -> output/v3/v3_drop_compare.txt, fig_v3_drop_compare.png

Anchored check (task 18, decision log 11 Dec, rule set before the run): for the same 300 moments of
`v3_bar_dryrun.py --n 300 --variant score_regain_anchor --level rule`, the back line's mean change in depth from the
start shape S0 (where the defenders were when the carrier got the ball, 0.7-2.3 s before), advised (the move rule's
shape) against real (the moment's shape), both over the same t. Share with the advice more than 0.25 m deeper than
the real line, by quarter of the moment's threat score and by C's advice line; also how often a real defender went
further than the typical distance, moments skipped for a missing start, how often the extrapolation cap binds.

    python ideas/P_openings/v3_drop_compare.py anchor   -> output/v3/v3_drop_compare_anchor.txt, fig_v3_drop_compare_anchor.png
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V3 = HERE / "output" / "v3"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "J_step_or_drop"))

KEYS = ["match_id", "frame", "team_id"]
DEEPER = -0.25          # m: a back line counted as dropping


def line_shift(x: pd.DataFrame, col: str) -> np.ndarray:
    """The back line's mean change in depth (m, - = deeper) from P0 to the shape in `col`."""
    out = []
    for p0, p1, b in zip(x.P0, x[col], x.back):
        b = np.array(b, bool)
        out.append(float((np.array(p1).reshape(-1, 2)[b, 0] - np.array(p0).reshape(-1, 2)[b, 0]).mean())
                   if b.any() else np.nan)
    return np.array(out)


def real_shift(x: pd.DataFrame) -> np.ndarray:
    """The real back line's mean change in depth over the next 0.7 s (players seen at both frames)."""
    import v3_position as vp
    from ac2 import roles
    from build_responses import match_players
    rt = roles.role_table()[vp.RT_COLS]
    real = np.full(len(x), np.nan)
    for m, idx in x.groupby("match_id").groups.items():
        f, *_ = match_players(int(m), rt)
        f = f[f.line == "back"][["frame", "player_id", "team_id", "h"]]
        later_h = f.set_index(["frame", "player_id"]).h
        for i in idx:
            r = x.loc[i]
            now = f[(f.frame == r.frame) & (f.team_id == r.team_id)]
            later = later_h.reindex(list(zip(now.frame + vp.REACT, now.player_id)))
            ok = later.notna().to_numpy()
            if ok.any():
                real[x.index.get_loc(i)] = float((later.to_numpy()[ok] - now.h.to_numpy()[ok]).mean())
    return real


def main():
    import v3_position as vp
    from ac2 import threat
    b = pd.read_parquet(V3 / "v3_bar_dryrun_n300_score_run_regain.parquet")
    b = b[b.status == "ok"].reset_index(drop=True)
    s = pd.read_parquet(V3 / "v3_bar_dryrun_score.parquet")
    s = s[s.status == "ok"]
    threat.require_design(set(b.match_id))
    x = b.merge(s[KEYS + ["P_best"]].rename(columns={"P_best": "P_best_score"}), on=KEYS, how="inner")
    assert len(x) == len(b), f"{len(b) - len(x)} B moments have no plain-score row"
    r = pd.read_parquet(V3 / "v3_bar_dryrun_n300_score_run.parquet")
    r = r[r.status == "ok"]
    x = x.merge(r[KEYS + ["P_best"]].rename(columns={"P_best": "P_best_run"}), on=KEYS, how="inner")
    assert len(x) == len(b), f"{len(b) - len(x)} B moments have no score_run row"
    with open(V3 / "v3_danger_model.pkl", "rb") as fh:
        extra = pickle.load(fh)["extra"]
    d, _, _ = vp.design_frame()
    d = d[~d[["lscore"] + extra].isna().any(axis=1)]
    cut = vp.advise_cut(d)
    x["B"] = line_shift(x, "P_best")
    x["score"] = line_shift(x, "P_best_score")
    x["run"] = line_shift(x, "P_best_run")
    x["real"] = real_shift(x)
    x["q"] = pd.qcut(x.ls_stored, 4, labels=["quietest", "2nd", "3rd", "most dangerous"])
    x["advise"] = x.ls_stored >= cut
    x["regain_share"] = x.o_regain_best.abs() / (x.o_danger_best.abs() + x.o_regain_best.abs())
    t = x.dropna(subset=["B", "score", "run", "real"])
    dr = lambda v: float(np.mean(v < DEEPER))
    agg = dict(n=("B", "size"), score=("score", dr), run=("run", dr), B=("B", dr), real=("real", dr),
               regain_share=("regain_share", "median"))
    tab = t.groupby("q", observed=True).agg(**agg)
    adv = t.groupby("advise").agg(**agg)
    out = [f"BACK LINE DROPS, advice vs real (decision log 10 Dec, B + C; a check, not a target). DESIGN only; "
           f"{len(t)} of {len(b)} moments with all three (real back line seen 0.7 s later)",
           f"deeper = back line's mean change in depth < {DEEPER} m; B = danger minus regains given away (attack on "
           f"0.7 s), score = plain threat score (attack frozen), run = score_run (attack carried on 0.7 s, no regain cost), "
           f"real = tracking 0.7 s later",
           f"overall share deeper: score {dr(t.score):.0%}, run {dr(t.run):.0%}, B {dr(t.B):.0%}, real "
           f"{dr(t.real):.0%}; median change score {t.score.median():+.2f} m, run {t.run.median():+.2f} m, "
           f"B {t.B.median():+.2f} m, real {t.real.median():+.2f} m",
           "\nby quarter of the moment's threat score (share deeper; regain side's median share of B's objective):",
           tab.round(3).to_string(),
           f"\nby C's advice line (threat score >= {cut:.3f}, the design 75% quantile):", adv.round(3).to_string(),
           f"\nB and real in the same direction (both deeper or both not): {np.mean((t.B < DEEPER) == (t.real < DEEPER)):.0%}"
           f"; correlation {np.corrcoef(t.B, t.real)[0, 1]:.2f} (score: "
           f"{np.mean((t.score < DEEPER) == (t.real < DEEPER)):.0%}, {np.corrcoef(t.score, t.real)[0, 1]:.2f}; run: "
           f"{np.mean((t.run < DEEPER) == (t.real < DEEPER)):.0%}, {np.corrcoef(t.run, t.real)[0, 1]:.2f})"]
    text = "\n".join(out)
    (V3 / "v3_drop_compare.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    figure(tab, len(t))


def figure(tab: pd.DataFrame, n: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e5e5e5")
    cols = [("score", "advice: threat score only", "#adb5bd"),
            ("run", "advice: threat score, attack carried on 0.7 s", "#74c0fc"),
            ("B", "advice: B (that, minus regains given away)", "#1c7ed6"),
            ("real", "real back lines, 0.7 s later", "#2b2b2b")]
    w = 0.2
    xs = np.arange(len(tab))
    for j, (c, lab, col) in enumerate(cols):
        bars = ax.bar(xs + (j - 1.5) * w, tab[c] * 100, w, color=col, label=lab)
        for bar, v in zip(bars, tab[c]):
            ax.text(bar.get_x() + bar.get_width() / 2, v * 100 + 1, f"{v:.0%}", ha="center", fontsize=7.5)
    ax.set_xticks(xs, [f"{q}\n(n {k})" for q, k in zip(tab.index, tab.n)])
    ax.set_ylabel("moments where the back line drops (%)")
    ax.set_ylim(0, 110)
    ax.axvspan(len(tab) - 1.5, len(tab) - 0.5, color="#fff3bf", zorder=0)
    ax.text(len(tab) - 1, 104, "top quarter: about C's advice line", ha="center", fontsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    ax.set_title(f"How often the back line drops, by the moment's threat (design, {n} moments)", fontsize=10,
                 loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(V3 / "fig_v3_drop_compare.png", dpi=130)


def anchor():
    """Task 18's check (decision log 11 Dec): advised against real back-line change from the start shape."""
    import v3_position as vp
    from ac2 import threat
    a = pd.read_parquet(V3 / "v3_bar_dryrun_n300_score_regain_anchor_rule.parquet")
    n_all = len(a)
    status = a.status.value_counts().to_dict()
    x = a[a.status == "ok"].reset_index(drop=True)
    threat.require_design(set(x.match_id))
    with open(V3 / "v3_danger_model.pkl", "rb") as fh:
        extra = pickle.load(fh)["extra"]
    d, _, _ = vp.design_frame()
    d = d[~d[["lscore"] + extra].isna().any(axis=1)]
    cut = vp.advise_cut(d)
    rise_lo = float(np.percentile((d.lscore - d.persist).to_numpy(), 5))     # as v3_bar_dryrun.setup
    x = x.merge(d[KEYS + ["lag5", "lag10"]], on=KEYS, how="left", validate="one_to_one")
    assert x.lag5.notna().sum() + x.lag10.notna().sum() > 0 and len(x) == (a.status == "ok").sum()
    # the cap's floor as in moment_objective: min(actual score, open-before + rise_lo) when a lag exists, else none
    before = x[["lag5", "lag10"]].min(axis=1)
    floor = np.where(before.notna(), np.minimum(x.ls_actual, before + rise_lo), -np.inf)
    x["cap_binds"] = x.ls_best < floor - 1e-9
    x["n_def"] = x.P0.map(len) // 2
    x["diff"] = x.line_rule - x.line_real
    x["q"] = pd.qcut(x.ls_stored, 4, labels=["quietest", "2nd", "3rd", "most dangerous"])
    x["advise"] = x.ls_stored >= cut
    t = x.dropna(subset=["line_real", "line_rule"])
    deeper = lambda v: float(np.mean(v < DEEPER))
    higher = lambda v: float(np.mean(v > -DEEPER))
    agg = dict(n=("diff", "size"), advice_deeper=("diff", deeper), advice_higher=("diff", higher),
               advice_drops=("line_rule", deeper), real_drops=("line_real", deeper),
               median_diff=("diff", "median"))
    tab = t.groupby("q", observed=True).agg(**agg)
    adv = t.groupby("advise").agg(**agg)
    past = x.n_past_typ
    out = [f"BACK LINE, ADVICE vs REAL FROM THE START SHAPE (task 18, decision log 11 Dec: rule set before the run; a "
           f"check, not a target). DESIGN only. Sample {n_all} moments (the 1,000 dry-run's first 300, seed as "
           f"v3_bar_dryrun); status {status}; {len(t)} with a back line at both shapes",
           f"start: time on the ball clipped to 0.7-2.3 s; at 0.7 s {np.mean(x.t_used <= 0.7 + 1e-9):.0%}, at 2.3 s "
           f"{np.mean(x.t_used >= 2.3 - 1e-9):.0%}, median {x.t_used.median():.1f} s; typical reach median "
           f"{x.reach_typ.median():.2f} m",
           f"real defenders past the typical distance: in {np.mean(past > 0):.0%} of moments; "
           f"{past.sum() / x.n_def.sum():.0%} of defender-moments ({int(past.sum())} of {int(x.n_def.sum())})",
           f"extrapolation cap binds at the best shape in {int(x.cap_binds.sum())} of {len(x)} moments "
           f"({x.cap_binds.mean():.0%}); runs made per moment: min {int(x.runs_made.min())}, "
           f"{np.mean(x.runs_made == 10):.0%} got all 10",
           f"moves made: median {x.n_made.median():.0f} (none in {np.mean(x.n_made == 0):.0%}); keeps-the-shape moves "
           f"median {x.n_keeps.median():.0f}",
           f"\nback line's mean change in depth from the start (m, - = deeper): advised median "
           f"{t.line_rule.median():+.2f}, real {t.line_real.median():+.2f}; advised minus real median "
           f"{t['diff'].median():+.2f} (IQR {t['diff'].quantile(.25):+.2f} to {t['diff'].quantile(.75):+.2f}); "
           f"correlation {np.corrcoef(t.line_rule, t.line_real)[0, 1]:.2f}",
           f"advice more than {-DEEPER} m deeper than the real line: {deeper(t['diff']):.0%}; more than {-DEEPER} m "
           f"higher: {higher(t['diff']):.0%}; within {-DEEPER} m: {1 - deeper(t['diff']) - higher(t['diff']):.0%}",
           f"from the start: advice drops (< {DEEPER} m) {deeper(t.line_rule):.0%}, real line drops "
           f"{deeper(t.line_real):.0%}",
           "\nby quarter of the moment's threat score:", tab.round(3).to_string(),
           f"\nby C's advice line (threat score >= {cut:.3f}, the design 75% quantile):", adv.round(3).to_string()]
    text = "\n".join(out)
    (V3 / "v3_drop_compare_anchor.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    figure_anchor(t, tab)


def figure_anchor(t: pd.DataFrame, tab: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e5e5e5")
    cols = [("advice_deeper", f"advice > {-DEEPER} m deeper than real", "#1c7ed6"),
            ("same", f"within {-DEEPER} m", "#ced4da"),
            ("advice_higher", f"advice > {-DEEPER} m higher than real", "#f08c00")]
    tab = tab.assign(same=1 - tab.advice_deeper - tab.advice_higher)
    xs = np.arange(len(tab))
    bottom = np.zeros(len(tab))
    for c, lab, col in cols:
        ax.bar(xs, tab[c] * 100, 0.6, bottom=bottom * 100, color=col, label=lab)
        for i, v in enumerate(tab[c]):
            if v >= 0.05:
                ax.text(i, (bottom[i] + v / 2) * 100, f"{v:.0%}", ha="center", va="center", fontsize=8.5)
        bottom += tab[c].to_numpy()
    ax.set_xticks(xs, [f"{q}\n(n {k})" for q, k in zip(tab.index, tab.n)])
    ax.set_ylabel("moments (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    ax.set_title("Advised vs real back line, change from the start shape,\nby quarter of the moment's threat score",
                 fontsize=10, loc="left")
    ax = axes[1]
    ax.set_axisbelow(True)
    ax.grid(color="#eee")
    lim = np.nanpercentile(np.abs(np.r_[t.line_real, t.line_rule]), 99) + 0.5
    ax.fill_between([-lim, lim], [-lim + DEEPER, lim + DEEPER], [-lim - DEEPER, lim - DEEPER], color="#e9ecef",
                    zorder=0, label=f"within {-DEEPER} m")
    ax.plot([-lim, lim], [-lim, lim], color="#868e96", lw=1, zorder=1)
    ax.scatter(t.line_real, t.line_rule, s=12, color="#1c7ed6", alpha=0.6, zorder=2)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("real back line's change from the start (m, - = deeper)")
    ax.set_ylabel("advised change from the start (m)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title(f"Each moment ({len(t)}); below the band = advice deeper", fontsize=10, loc="left")
    for a_ in axes:
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(V3 / "fig_v3_drop_compare_anchor.png", dpi=130)


if __name__ == "__main__":
    anchor() if sys.argv[1:] == ["anchor"] else main()
