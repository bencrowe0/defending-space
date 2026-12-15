"""Idea P, v3 positioning: back-line drop sanity check (plan decision log 8 Dec, rule set before any result).
DESIGN matches only; the 14 test matches are not read.

Does a real back-line drop go with less danger? Per design moment of the v3 danger model: line drop = the back line's
mean depth (h from own goal) now minus 0.7 s later, over the same players (+ = deeper); ball advance over the same
0.7 s (+ = towards the defending goal). Model: the v3 danger model's terms (base + score + kept groups, which hold
the line's current speed and runners) + line drop + ball advance, logistic, match-clustered errors. Read as odds per
metre of drop. Observational: lines drop because attacks arrive, which biases towards "more danger".

    python ideas/P_openings/v3_drop_check.py   -> output/v3/v3_drop_check.txt, fig_v3_drop_check.png
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ac2 import roles, threat

HERE = Path(__file__).resolve().parent
V3 = HERE / "output" / "v3"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "J_step_or_drop"))
import threat_additions as ta                                    # noqa: E402
import v3_position as vp                                         # noqa: E402
from build_responses import match_players                       # noqa: E402

REACT = 7            # frames: 0.7 s, as the positioning reach (R1)
PRESSED = 3.0        # m: ball pressed if the nearest defender is within this


def drops(d, rt):
    """Line drop and ball advance over the next 0.7 s for each design moment."""
    out = []
    for m in sorted(d.match_id.unique()):
        f, balls, dirs, length, *_ = match_players(int(m), rt)
        fb = f[f.line == "back"][["frame", "team_id", "player_id", "h"]]
        rows = d[d.match_id == m][["match_id", "frame", "team_id", "period", "ball_h"]]
        a = rows.merge(fb, on=["frame", "team_id"])
        b = fb.assign(frame=fb.frame - REACT)[["frame", "team_id", "player_id", "h"]].rename(columns={"h": "h7"})
        ab = a.merge(b, on=["frame", "team_id", "player_id"])
        g = ab.groupby(["match_id", "frame", "team_id"]).agg(n_back=("h", "size"), h=("h", "mean"), h7=("h7", "mean"))
        g = g[g.n_back >= 2].reset_index()
        g["line_drop"] = g.h - g.h7
        bx = balls.ball_x
        r = rows.merge(g[["match_id", "frame", "team_id", "line_drop"]], on=["match_id", "frame", "team_id"])
        dd = np.array([dirs[(int(t_), int(p_))] for t_, p_ in zip(r.team_id, r.period)])
        b0 = bx.reindex(r.frame).to_numpy() * dd + length / 2
        b1 = bx.reindex(r.frame + REACT).to_numpy() * dd + length / 2
        ok = np.isfinite(b0)
        gap = np.nanmedian(np.abs(b0[ok] - r.ball_h.to_numpy()[ok]))
        assert gap < 0.5, f"ball frame check failed in match {m}: median gap {gap:.2f} m"
        r["ball_adv"] = b0 - b1
        out.append(r[["match_id", "frame", "team_id", "line_drop", "ball_adv"]])
    return pd.concat(out, ignore_index=True)


def odds(fit, term, x):
    lo, hi = fit.conf_int().loc[term].to_numpy()
    return np.exp(fit.params[term]), np.exp(lo), np.exp(hi)


def reading(o):
    return "LESS DANGER" if o[2] < 1 else "MORE DANGER" if o[1] > 1 else "NO CLEAR LINK"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    with open(V3 / "v3_danger_model.pkl", "rb") as fh:
        extra = pickle.load(fh)["extra"]
    d, _, _ = vp.design_frame()
    d = d[~d[["y", "ball_h", "ay", "phase", "lscore"] + extra].isna().any(axis=1)].reset_index(drop=True)
    threat.require_design(set(d.match_id))
    rt = roles.role_table()[vp.RT_COLS]
    x = d.merge(drops(d, rt), on=["match_id", "frame", "team_id"])
    x = x[np.isfinite(x.line_drop) & np.isfinite(x.ball_adv)].reset_index(drop=True)
    x["pressed"] = (np.expm1(x.l_press) < PRESSED).astype(int)
    base = ta.FORM_BASE + "".join(f" + {c}" for c in ["lscore"] + extra) + " + ball_adv"
    fam = sm.families.Binomial()

    def fit(data, form):
        return smf.glm(form, data, family=fam).fit(cov_type="cluster",
                                                   cov_kwds={"groups": data.match_id.to_numpy()})
    out = [f"Back-line drop sanity check (decision log 8 Dec), DESIGN only: {len(x):,} of {len(d):,} moments with "
           f"the back line seen now and 0.7 s later; danger {x.y.mean():.3f}",
           f"line drop over 0.7 s (m, + = deeper): median {x.line_drop.median():+.2f}, 10th-90th "
           f"{x.line_drop.quantile(.1):+.2f} to {x.line_drop.quantile(.9):+.2f}; share dropping > 1 m "
           f"{(x.line_drop > 1).mean():.3f}; corr with ball advance {np.corrcoef(x.line_drop, x.ball_adv)[0, 1]:.2f}"]
    res = {}
    f_all = fit(x, base + " + line_drop")
    res["all moments"] = odds(f_all, "line_drop", x)
    hi = x[x.lscore > x.groupby("phase").lscore.transform("median")].reset_index(drop=True)
    res["score above phase median (as the slice)"] = odds(fit(hi, base + " + line_drop"), "line_drop", hi)
    f_p = fit(x, base + " + pressed + line_drop + line_drop:pressed")
    res["drop, ball not pressed"] = odds(f_p, "line_drop", x)
    res["extra per m when pressed (x)"] = odds(f_p, "line_drop:pressed", x)
    out.append("\nodds of a shot or box entry in 10 s per metre the back line drops over the next 0.7 s "
               "(match-clustered 95% CI), after the v3 danger model's terms and the ball's advance:")
    for k, o in res.items():
        out.append(f"   {k:42s} {o[0]:.3f} ({o[1]:.3f}-{o[2]:.3f})  -> {reading(o)}")
    raw = smf.glm("y ~ line_drop", x, family=fam).fit(cov_type="cluster", cov_kwds={"groups": x.match_id.to_numpy()})
    o_raw = odds(raw, "line_drop", x)
    out.append(f"   {'unadjusted (drop alone)':42s} {o_raw[0]:.3f} ({o_raw[1]:.3f}-{o_raw[2]:.3f})")
    out.append(f"\nREADING (rule fixed 8 Dec): all moments {reading(res['all moments'])}; high-threat moments "
               f"{reading(res['score above phase median (as the slice)'])}; drops under pressure vs not "
               f"{'WORSE' if res['extra per m when pressed (x)'][1] > 1 else 'BETTER' if res['extra per m when pressed (x)'][2] < 1 else 'NO CLEAR DIFFERENCE'}")
    out.append("Caveat (fixed in advance): observational; lines drop because attacks arrive (bias towards more "
               "danger). This checks the advice's direction against real drops; it can't validate the model.")
    text = "\n".join(out)
    (V3 / "v3_drop_check.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    # figure: raw danger by drop band, and the adjusted odds per metre
    bins = [-np.inf, -1, -0.5, 0, 0.5, 1, np.inf]
    labs = ["steps up\n> 1 m", "steps up\n0.5-1 m", "steps up\n0-0.5 m", "drops\n0-0.5 m", "drops\n0.5-1 m",
            "drops\n> 1 m"]
    x["band"] = pd.cut(x.line_drop, bins, labels=labs)
    tb = x.groupby("band", observed=False).agg(rate=("y", "mean"), n=("y", "size"))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#ddd")
    bars = ax.bar(range(len(tb)), tb.rate * 100, color="#1f5f99")
    for bb, (rate, n) in zip(bars, tb.itertuples(index=False)):
        ax.text(bb.get_x() + bb.get_width() / 2, rate * 100 + 0.2, f"{rate:.1%}\nn={n:,}", ha="center", fontsize=8)
    ax.set_xticks(range(len(tb)), labs, fontsize=8.5)
    ax.set_ylabel("Shot or box entry within 10 s (%)")
    ax.set_ylim(0, tb.rate.max() * 100 * 1.3)
    ax.set_title("Raw: danger by what the back line did in the next 0.7 s", fontsize=10, loc="left")
    ax = axes[1]
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#ddd")
    keys = list(res)
    for i, k in enumerate(keys):
        o = res[k]
        ax.plot([o[1], o[2]], [i, i], color="#1f5f99", lw=2)
        ax.plot(o[0], i, "o", color="#1f5f99")
    ax.axvline(1, color="#888", lw=1, ls="--")
    ax.set_yticks(range(len(keys)), keys, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Odds per metre dropped (< 1 = less danger)")
    ax.set_title("Adjusted: odds per metre dropped (95% CI, by match)", fontsize=10, loc="left")
    fig.suptitle(f"Do real back-line drops go with less danger? Design matches, {len(x):,} moments "
                 f"(observational: lines drop because attacks arrive)", fontsize=11)
    fig.tight_layout()
    fig.savefig(V3 / "fig_v3_drop_check.png", dpi=130)


if __name__ == "__main__":
    main()
