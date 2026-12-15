"""Idea P, threat model v3, Task 15: the third and last look at the 14 test matches (plan
docs/plans/2026-11-27-threat-model.md; design doc "Frozen settings v3", Ben 10 Dec "Yes, freeze"). Every setting is
frozen on the 6 design matches; nothing is refitted on the test matches except bar 2's association, a measurement.
No revision after this look: if v3 fails, v1's first-look pass stands as the tested result.

    python ideas/P_openings/v3_test.py field    -> output/v3/field_split_test/<mid>.npz (v1's field, ground and
                                                   lofted apart, + arrival times, frozen coefficients, halfway offside)
    python ideas/P_openings/v3_test.py dryrun   -> output/v3/v3_test_dryrun.txt: the same bar code on the DESIGN
                                                   matches (in sample, so optimistic; only checks the code runs)
    python ideas/P_openings/v3_test.py test     -> output/v3/v3_test_result.txt, written once; refuses to run again

Bars (V3-4, exactly as the plan's "Bars"): 1 "where" (runs and passes, fair version), 2 (odds per SD of the log
score with ball position + phase, match-clustered 95% interval above 1, the frozen danger model calibrated in >= 8 of
10 deciles; and the odds above 1 under the three fairer forms), secondary (AUC gain over ball position >= 0.02,
match-bootstrap interval above 0, log loss better). The baseline for the secondary bar is ball position + phase fitted
on the same design rows as the frozen danger model; refitting the full model on those rows must reproduce the frozen
pickle's coefficients, or the test refuses.

Credits: as threat_field.py (Spearman 2018 structure and arrival times; Laurie Shaw's LaurieOnTracking).
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from ac2 import threat

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
V1 = OUT / "v1"
V3 = OUT / "v3"
SPLIT_TEST = V3 / "field_split_test"
RESULT = V3 / "v3_test_result.txt"
DRY = V3 / "v3_test_dryrun.txt"
FROZEN = "## Frozen settings v3"
MAX_CHANGED = 0.01      # field rebuild vs v1's stored test field: share of moments allowed to differ (halfway offside;
                        # design: 12 of 14,442); set before the build (plan decision log 10 Dec)
sys.path.insert(0, str(HERE))
import threat_additions as ta                                    # noqa: E402
import threat_fit as tf                                          # noqa: E402
import threat_select as ts                                       # noqa: E402
import threat_test as t1                                         # noqa: E402
import v1_checks as v1c                                          # noqa: E402
import v1_recheck as v1r                                         # noqa: E402
import v3_danger as v3d                                          # noqa: E402
import v3_select as v3s                                          # noqa: E402

EARLIER = [  # output/v1/threat_test_result.txt (v1) and threat_test_result_v11.txt (v1.1), the same 14 matches
    "v1   (first look):  AUC baseline 0.8474, + score 0.8585, full 0.8666; bar 1 runs +0.069 (0.042-0.092), passes "
    "+0.010 (0.002-0.018) MET; bar 2 odds 11.38 (7.81-16.57), 8/10 deciles MET; secondary +0.0192 NOT MET",
    "v1.1 (second look): AUC baseline 0.8474, + score 0.8493, full 0.8640; bar 1 runs +0.020 (-0.009-0.047), passes "
    "-0.151 NOT MET; bar 2 odds 3.43 (2.08-5.66), 6/10 deciles NOT MET; secondary +0.0166 NOT MET",
    "v2   (never tested: stopped 2 Dec before its freeze)"]


# ------------------------------------------------------------------------------------------------ field
def field(workers=6):
    threat.require_frozen(FROZEN)
    ids = threat.test_ids()
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    args = [(m, fr[fr.match_id == m][["frame", "team_id", "att_id", "period"]], SPLIT_TEST) for m in ids
            if not (SPLIT_TEST / f"{m}.npz").exists()]
    t0 = time.time()
    if args:
        with Pool(min(workers, len(args))) as pool:
            for mid, n, sec in pool.imap_unordered(v1c.match_split, args):
                print(f"{mid}: {n} moments, {sec:.0f} s (elapsed {time.time() - t0:.0f} s)", flush=True)
    out = [f"v3 test fields (task 15): {len(ids)} test matches, frozen v1 coefficients, halfway offside "
           f"(threat_field.HALFWAY); rebuild vs v1's stored (first-look) test field, which had no halfway rule"]
    bad = []
    for m in ids:
        a, s = np.load(SPLIT_TEST / f"{m}.npz"), np.load(V1 / "field" / f"{m}.npz")
        fa, fs = a["frame"], s["frame"]
        common, ia, is_ = np.intersect1d(fa, fs, return_indices=True)
        diff = np.abs(np.maximum(a["G"][ia].astype(np.float32), a["L"][ia].astype(np.float32))
                      - s["S"][is_].astype(np.float32)).max(1)
        changed = int((diff > 2e-3).sum()) + len(np.setxor1d(fa, fs))
        share = changed / max(len(np.union1d(fa, fs)), 1)
        out.append(f"  {m}: {len(fa)} moments (v1 {len(fs)}), changed {changed} ({share:.4f})")
        if share > MAX_CHANGED:
            bad.append(m)
    text = "\n".join(out)
    (V3 / "v3_test_field.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    if bad:
        raise SystemExit(f"GUARD FAILED for {bad}: more than {MAX_CHANGED:.0%} of moments differ from v1's field; stop")
    print("guard passed")


# ------------------------------------------------------------------------------------------------ data
def load(ids, split_dir, V):
    """(match -> (moments, v3 guarded field, V at the cells)) and log V(ball) per moment."""
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    fr = fr[fr.match_id.isin(ids) & fr.xg_ok].copy()
    fr["y"] = (fr.shot_10s | fr.box_10s).astype(int)
    parts, lvb = {}, []
    for m in ids:
        z = np.load(split_dir / f"{m}.npz")
        cells = np.load(V1 / "field" / f"{m}.npz")["cells"]
        v = threat.value_at(V, cells[:, 0], cells[:, 1])
        f = pd.DataFrame({"frame": z["frame"], "i": np.arange(len(z["frame"]))})
        j = fr[fr.match_id == m].merge(f, on="frame")
        i = j.i.to_numpy()
        parts[m] = (j, v3s.guard(z["G"][i].astype(np.float32), z["L"][i].astype(np.float32),
                                 z["TA"][i].astype(np.float32), z["TB"][i].astype(np.float32)), v)
        lvb.append(pd.DataFrame({"match_id": m, "frame": j.frame.to_numpy(), "team_id": j.team_id.to_numpy(),
                                 "lvb": np.log(threat.value_at(V, j.ball_h.to_numpy(float), j.ball_y.to_numpy(float)))}))
    return parts, pd.concat(lvb, ignore_index=True)


def rows(parts, lvb, pk, extra):
    d = v3d.frame(parts, pk).merge(lvb, on=v3d.KEYS, how="left")
    need = ["y", "ball_h", "ay", "phase", "lscore", "lvb"] + extra
    miss = d[need].isna().any(axis=1)
    return d[~miss].reset_index(drop=True), int(miss.sum())


def baseline_model(fz, V):
    """Ball position + phase on the design rows the frozen danger model was fitted on (v3_danger.fit). Guard: the
    full model refitted on these rows reproduces the frozen pickle's coefficients."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    ids = threat.design_ids()
    threat.require_design(ids)
    parts, _ = load(ids, V1 / "field_split", V)
    d = v3d.frame(parts, fz["pick"])
    d = d[~d[["y", "ball_h", "ay", "phase", "lscore"] + fz["extra"]].isna().any(axis=1)].reset_index(drop=True)
    full = smf.glm(ta.FORM_BASE + "".join(f" + {c}" for c in ["lscore"] + fz["extra"]), d,
                   family=sm.families.Binomial()).fit()
    gap = float(np.max(np.abs(full.params - fz["model"].params)))
    if len(d) != fz["n"] or gap > 1e-6:
        raise SystemExit(f"refused: design rows don't reproduce the frozen danger model ({len(d)} vs {fz['n']} rows, "
                         f"max coefficient gap {gap:.2e})")
    base = smf.glm(ta.FORM_BASE, d, family=sm.families.Binomial()).fit()
    return base, f"design rows reproduce the frozen danger model: {len(d):,} rows, max coefficient gap {gap:.1e}"


# ------------------------------------------------------------------------------------------------ bars
def bars(which):
    fz = pickle.load(open(V3 / "v3_danger_model.pkl", "rb"))
    pk = json.loads((V3 / "v3_pick.json").read_text(encoding="utf-8"))
    if {k: pk[k] for k in ("a", "b", "how", "temp")} != {k: fz["pick"][k] for k in ("a", "b", "how", "temp")}:
        raise SystemExit(f"refused: v3_pick.json {pk} differs from the danger model's pick {fz['pick']}")
    extra = fz["extra"]
    V = np.load(V1 / "threat_V_final.npy")
    base, guard_line = baseline_model(fz, V)
    if which == "test":
        ids = threat.test_ids()
        missing = [m for m in ids if not (SPLIT_TEST / f"{m}.npz").exists()]
        if missing:
            raise SystemExit(f"refused: no test field for {missing}; run `v3_test.py field` first")
        parts, lvb = load(ids, SPLIT_TEST, V)
    else:
        ids = threat.design_ids()
        parts, lvb = load(ids, V1 / "field_split", V)
    d, dropped = rows(parts, lvb, pk, extra)
    y = d.y.to_numpy()
    head = ("v3 THIRD LOOK at the 14 test matches (after v1's first and v1.1's second look; v2 never tested). Frozen "
            "settings v3; nothing refitted except bar 2's association." if which == "test" else
            "DRY RUN of task 15's bar code on the 6 DESIGN matches (in sample: the danger model and V were fitted "
            "here, so this is optimistic and says nothing about the test). Test matches not read.")
    out = [head, guard_line,
           f"pick {pk}; {len(d):,} moments with a carrier and every feature (dropped {dropped}); danger rate {y.mean():.3f}"]
    p_base = base.predict(d).to_numpy()
    p_full = fz["model"].predict(d).to_numpy()
    auc_b, ll_b = ts.metrics(y, p_base)
    auc_f, ll_f = ts.metrics(y, p_full)
    out.append(f"baseline (ball position + phase, design-fitted): AUC {auc_b:.4f}, log loss {ll_b:.4f}")
    out.append(f"frozen danger model (+ v3 score + v1's four groups): AUC {auc_f:.4f}, log loss {ll_f:.4f}")

    # bar 2: the score's association under bar 2's form and the three fairer forms; calibration of the frozen model
    odds = {lab: v1r.fit_odds(d, form, []) for lab, form in v1r.FORMS}
    t, inside = tf.calib_deciles(p_full, y)
    main_lab = v1r.FORMS[0][0]
    bar2_strict = odds[main_lab][1] > 1 and inside >= 8
    fair_ok = all(o[1] > 1 for lab, o in odds.items() if lab != main_lab)
    bar2 = bar2_strict and fair_ok
    out.append(f"BAR 2: odds per SD of log v3 score, ball position + phase held: {v1r.fmt(odds[main_lab])}; frozen "
               f"danger model calibrated in {inside}/10 deciles -> {'met' if bar2_strict else 'not met'}")
    for lab, o in odds.items():
        if lab != main_lab:
            out.append(f"   fairer form, {lab}: {v1r.fmt(o)} -> {'above 1' if o[1] > 1 else 'NOT above 1'}")
    out.append(f"BAR 2 with the fairer forms -> {'MET' if bar2 else 'NOT MET'}")
    out.append(t.round(4).to_string(index=False))

    # bar 1: where (fair version), on the v3 per-cell threat P(success)^a x V^b
    w = ta.where_metric(parts, pk, ids)
    w["diff"] = w.rank_threat - w.rank_near
    res1 = {}
    for kind in ("run", "pass"):
        x = w[w.kind == kind]
        mt, mn, md = ta.boot_mean(x, "rank_threat"), ta.boot_mean(x, "rank_near"), ta.boot_mean(x, "diff")
        res1[kind] = md[1] > 0
        out.append(f"BAR 1 {kind}{'es' if kind == 'pass' else 's'} (n {len(x):,}): percentile rank by threat {mt[0]:.3f}, by the rival {mn[0]:.3f}; "
                   f"difference {md[0]:+.3f} ({md[1]:+.3f} to {md[2]:+.3f})")
    for lab, x in (("forward passes", w[(w.kind == "pass") & w.forward]),
                   ("passes bypassing an opponent", w[(w.kind == "pass") & w.breaks])):
        md = ta.boot_mean(x, "diff")
        out.append(f"   {lab} (n {len(x):,}): difference {md[0]:+.3f} ({md[1]:+.3f} to {md[2]:+.3f})")
    bar1 = all(res1.values())
    out.append(f"BAR 1 -> {'MET' if bar1 else 'NOT MET'} (runs {'yes' if res1['run'] else 'no'}, "
               f"passes {'yes' if res1['pass'] else 'no'})")

    # secondary: AUC gain >= 0.02 with the match-bootstrap interval above 0, and log loss better
    glo, ghi = t1.auc_gain_boot(d, p_full, p_base)
    sec = (auc_f - auc_b >= 0.02) and glo > 0 and ll_f < ll_b
    out.append(f"SECONDARY (original bar): AUC gain {auc_f - auc_b:+.4f} ({glo:+.4f} to {ghi:+.4f}); log loss "
               f"{ll_f:.4f} vs {ll_b:.4f} -> {'MET' if sec else 'NOT MET'}")
    so = d.all_seen.astype(bool).to_numpy()
    if so.sum() > 200 and y[so].min() != y[so].max():
        a1, _ = ts.metrics(y[so], p_full[so])
        a0, _ = ts.metrics(y[so], p_base[so])
        out.append(f"seen-only ({int(so.sum()):,} moments, every defending outfielder seen): AUC {a1:.4f} vs baseline "
                   f"{a0:.4f} ({a1 - a0:+.4f})")
    if which == "test":
        out.append("SIDE BY SIDE on the same 14 matches:")
        out += EARLIER
    out.append(f"v3   ({'third look' if which == 'test' else 'design dry run'}): AUC baseline {auc_b:.4f}, full "
               f"{auc_f:.4f}; bar 1 {'MET' if bar1 else 'NOT MET'}; bar 2 {'MET' if bar2 else 'NOT MET'}; secondary "
               f"{auc_f - auc_b:+.4f} {'MET' if sec else 'NOT MET'}")
    return "\n".join(out), w, d.assign(p_base=p_base, p_full=p_full)


def test():
    if RESULT.exists():
        raise SystemExit(f"refused: {RESULT} exists; the test runs once (plan R4)")
    threat.require_frozen(FROZEN)
    text, w, d = bars("test")
    RESULT.write_text(text + "\n", encoding="utf-8", newline="\n")
    w.to_parquet(V3 / "v3_test_where.parquet", index=False)
    d[v3d.KEYS + ["y", "phase", "ball_h", "lscore", "p_base", "p_full"]].to_parquet(V3 / "v3_test_rows.parquet",
                                                                                    index=False)
    print(text)


def dryrun():
    text, _, _ = bars("design")
    DRY.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


def figure():
    """The result file as a figure (numbers read from it, the record): bar 1 with v1 beside it, bar 2's odds under
    the four forms, the secondary bar's AUC gain against its 0.02 line, and the frozen model's calibration."""
    import re
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    text = RESULT.read_text(encoding="utf-8")
    num = r"([+-]?\d+\.\d+)"
    b1 = {}
    for lab, pat in (("runs", r"BAR 1 runs .*?difference "), ("passes", r"BAR 1 passes .*?difference "),
                     ("forward\npasses", r"forward passes .*?difference "),
                     ("passes past\nan opponent", r"passes bypassing an opponent .*?difference ")):
        m = re.search(pat + num + r" \(" + num + " to " + num, text)
        b1[lab] = [float(x) for x in m.groups()]
    v1b1 = {"runs": (0.069, 0.042, 0.092), "passes": (0.010, 0.002, 0.018), "forward\npasses": (0.065, 0.055, 0.077),
            "passes past\nan opponent": (0.089, 0.079, 0.099)}           # output/v1/threat_test_result.txt
    b2 = [(f.split(" (")[0], [float(x) for x in re.search(re.escape(pre) + num + r" \(" + num + "-" + num, text).groups()])
          for f, pre in (("ball position\n+ phase (bar 2)", "ball position + phase held: "),
                         ("+ log V(ball)", "+ log V(ball): "), ("depth x width", "depth x width: "),
                         ("+ low block's\ndepth curve", "depth curve: "))]
    sec = [float(x) for x in re.search(r"AUC gain " + num + r" \(" + num + " to " + num, text).groups()]
    cal = pd.read_parquet(V3 / "v3_test_rows.parquet")
    t, inside = tf.calib_deciles(cal.p_full.to_numpy(), cal.y.to_numpy())
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.6), gridspec_kw={"width_ratios": [1.5, 1.3, 0.8, 1.1]})
    for a in ax:
        a.set_axisbelow(True)
        a.grid(axis="y", color="#ddd")
    xs, w = np.arange(len(b1)), 0.36
    for k, (src, col, lab) in enumerate(((v1b1, "#9aa0a6", "v1 (first look)"), (b1, "#1f5f99", "v3 (third look)"))):
        vals = [src[q] for q in b1]
        ax[0].bar(xs + (k - 0.5) * w, [v[0] for v in vals], w, color=col, label=lab,
                  yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], capsize=3)
        for x_, v in zip(xs + (k - 0.5) * w, vals):
            ax[0].text(x_, v[2] + 0.003, f"{v[0]:+.3f}", ha="center", fontsize=8)
    ax[0].axhline(0, color="#333", lw=0.8)
    ax[0].set_xticks(xs, list(b1), fontsize=9)
    ax[0].set_ylabel("Threat's rank minus nearness's rank")
    ax[0].set_title("Bar 1: does the map pick where the attack goes?\n(runs and passes are the bar; met if above 0)",
                    fontsize=10)
    ax[0].set_ylim(0, 0.125)
    ax[0].legend(frameon=False, loc="upper left", ncol=2)
    xs = np.arange(len(b2))
    o = np.array([v for _, v in b2])
    ax[1].bar(xs, o[:, 0], 0.6, color="#1f5f99", yerr=[o[:, 0] - o[:, 1], o[:, 2] - o[:, 0]], capsize=3)
    for x_, v in zip(xs, o):
        ax[1].text(x_, v[2] + 0.1, f"{v[0]:.2f}", ha="center", fontsize=8.5)
    ax[1].axhline(1, color="#333", lw=0.8)
    ax[1].set_ylim(0, o[:, 2].max() * 1.12)
    ax[1].set_xticks(xs, [f for f, _ in b2], fontsize=8.5)
    ax[1].set_ylabel("Odds of danger per SD of log threat score")
    ax[1].set_title("Bar 2: more threat, more danger,\nwherever the ball is (met if above 1)", fontsize=10)
    for k, (lab, g, col) in enumerate((("v1", (0.0192, 0.0141, 0.0248), "#9aa0a6"), ("v3", sec, "#1f5f99"))):
        ax[2].bar(k, g[0], 0.6, color=col, yerr=[[g[0] - g[1]], [g[2] - g[0]]], capsize=3)
        ax[2].text(k, g[2] + 0.0008, f"{g[0]:+.4f}", ha="center", fontsize=8.5)
    ax[2].axhline(0.02, color="#b3261e", lw=1, ls="--")
    ax[2].set_xticks([0, 1], ["v1", "v3"])
    ax[2].set_xlim(-0.6, 1.6)
    ax[2].set_ylim(0, 0.028)
    ax[2].set_ylabel("AUC gain over ball position + phase")
    ax[2].set_title("Secondary: how much it adds\n(needs 0.02, red line; not met)", fontsize=10)
    lim = max(t.pred.max(), t.hi.max()) * 1.08
    ax[3].plot([0, lim], [0, lim], color="#999", lw=0.8)
    ax[3].errorbar(t.pred, t.obs, yerr=[t.obs - t.lo, t.hi - t.obs], fmt="o", color="#1f5f99", ms=4, capsize=2)
    ax[3].set_xlabel("Predicted chance of danger (decile mean)")
    ax[3].set_ylabel("Observed share")
    ax[3].set_title(f"Bar 2: danger model calibrated in\n{inside} of 10 deciles (8 needed)", fontsize=10)
    ax[3].grid(axis="x", color="#ddd")
    fig.suptitle(f"v3 threat map on the 14 held-out test matches, third look ({len(cal):,} moments): bars 1 and 2 met, "
                 "secondary not met", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(V3 / "fig_v3_test.png", dpi=130)
    print(V3 / "fig_v3_test.png")


if __name__ == "__main__":
    {"field": field, "dryrun": dryrun, "test": test, "figure": figure}[sys.argv[1]]()
