"""Idea P, second pass: analysis of `second_pass.py`'s tables (exploration.md, "Second pass definitions", analysis
1-8). Run through `python ideas/P_openings/second_pass.py analyse`."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

# by path: idea J's folder (on sys.path for match_players) has its own second_pass.py
_spec = importlib.util.spec_from_file_location("p_second_pass", Path(__file__).with_name("second_pass.py"))
sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sp)

OUT = sp.OUT
RNG = np.random.default_rng(0)
LAB = {"high_block": "high", "medium_block": "medium", "low_block": "low"}
T1_KINDS = ["high->medium", "medium->low", "low->medium", "medium->high"]
T2_KINDS = ["mid drop", "wide drop", "back step"]


def boot_mean(d, col, n=1000):
    g = d.groupby("match_id")[col].agg(["sum", "size"])
    s, k = g["sum"].to_numpy(float), g["size"].to_numpy(float)
    i = RNG.integers(0, len(g), size=(n, len(g)))
    b = s[i].sum(1) / k[i].sum(1)
    return s.sum() / k.sum(), *np.percentile(b, [2.5, 97.5])


def f3(t, nd=2):
    return f"{t[0]:.{nd}f} ({t[1]:.{nd}f} to {t[2]:.{nd}f})"


def glm(formula, d, fam="binomial"):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    family = sm.families.Binomial() if fam == "binomial" else sm.families.Poisson()
    return smf.glm(formula, d, family=family).fit(cov_type="cluster", cov_kwds={"groups": d.match_id.to_numpy()})


def ratio(f, term):
    ci = f.conf_int()
    return f"{np.exp(f.params[term]):.2f} ({np.exp(ci.loc[term, 0]):.2f}-{np.exp(ci.loc[term, 1]):.2f}), " \
           f"p {f.pvalues[term]:.3f}"


def lomo_auc(d, formula_with, formula_without, y):
    from sklearn.metrics import roc_auc_score
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    p1, p0, ys = [], [], []
    for mid in d.match_id.unique():
        tr, te = d[d.match_id != mid], d[d.match_id == mid]
        if te[y].nunique() < 2:
            continue
        for fm, store in ((formula_with, p1), (formula_without, p0)):
            f = smf.glm(fm, tr, family=sm.families.Binomial()).fit()
            store.append(f.predict(te))
        ys.append(te[y])
    yy = pd.concat(ys)
    return roc_auc_score(yy, pd.concat(p1)), roc_auc_score(yy, pd.concat(p0))


def build_maps(fr: pd.DataFrame) -> dict:
    """Extra exploitable value per cell: each transition group's mean attack ownership minus settled frames
    reweighted to the group's (phase, ball zone) mix, times the mean value grid."""
    sums, ns = {}, {}
    for fpath in sorted(OUT.glob("sp_maps_*.npz")):
        z = np.load(fpath)
        for key, sm_, n_ in zip(z["keys"], z["sums"], z["n"]):
            sums[str(key)] = sums.get(str(key), 0) + sm_
            ns[str(key)] = ns.get(str(key), 0) + n_
    vgrid = np.mean(list(sp.value_grids().values()), axis=0)
    counts = fr[fr.group != "other"].groupby(["group", "phase", "bz"]).size()
    maps = {}
    for g in [f"T1:{x}" for x in T1_KINDS] + [f"T2:{x}" for x in T2_KINDS]:
        if g not in counts.index.get_level_values(0):
            continue
        cg = counts.loc[g]
        bzs = cg.index.get_level_values("bz").unique()
        tot_g = sum(sums.get(f"{g}|{bz}", 0) for bz in bzs)
        n_g = sum(ns.get(f"{g}|{bz}", 0) for bz in bzs)
        base, wsum = 0, 0
        for (ph, bz), n_ in cg.items():
            key = f"S:{ph}|{bz}"
            if ns.get(key, 0) >= 10:
                base = base + n_ * sums[key] / ns[key]
                wsum += n_
        if wsum:
            maps[g] = ((tot_g / n_g - base / wsum) * vgrid).reshape(len(sp.YS), len(sp.HS))
    return maps


def draw_maps(maps: dict):
    import matplotlib.pyplot as plt
    from mplsoccer import Pitch
    keys = list(maps)
    vmax = max(np.abs(m_).max() for m_ in maps.values())
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5), dpi=150)
    pitch = Pitch(pitch_type="custom", pitch_length=105, pitch_width=68, line_color="#52514e", linewidth=0.8,
                  line_zorder=3, half=False)
    for ax, k in zip(axes.ravel(), keys):
        pitch.draw(ax=ax)
        im = ax.imshow(maps[k], extent=(0, sp.H_MAX, 0, 68), origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       zorder=1)
        ax.set_xlim(-1, 55)
        ax.set_ylim(-1, 69)
        ax.set_aspect("equal")
        ax.set_title(k.replace("T1:", "Block change: ").replace("T2:", "Line move: "), loc="left", fontsize=9)
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.5, label="Extra exploitable value per cell (red = more)")
    fig.suptitle("Where exploitable space appears in the 3 s after a structure change (defending goal on the left, own "
                 "half shown; settled frames reweighted to the same phase and ball zones)", x=0.01, ha="left",
                 fontsize=11)
    fig.savefig(OUT / "fig4_where_maps.png", bbox_inches="tight")


def maps_only():
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    draw_maps(build_maps(fr))
    print("wrote", OUT / "fig4_where_maps.png")


def checks():
    """Post-result check (exploration.md, "Changes after a run", 27 Nov): is the T1 danger the attack's momentum?"""
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    for c in ("box_10s", "shot_10s", "xg_ok"):
        fr[c] = fr[c].astype(int)
    fr["kind"] = fr.group.str.split(":").str[0]
    prev = fr[["match_id", "team_id", "period", "frame", "ball_h"]].assign(frame=lambda x: x.frame + 20) \
        .rename(columns={"ball_h": "ball_h_prev"})
    fr = fr.merge(prev, on=["match_id", "team_id", "period", "frame"], how="left")
    fr["advance"] = fr.ball_h_prev - fr.ball_h                 # + = ball moved towards the defending goal in 2 s
    d = fr[(fr.xg_ok == 1) & fr.kind.isin(["S", "T1", "T2"]) & fr.advance.notna()].copy()
    d["bzc"], d["lev"] = d.bz.astype(str), np.log1p(d.ev)
    d["g"] = np.where(d.kind == "S", "S", d.group)
    out = [f"frames with the ball 2 s earlier: {len(d):,}",
           "ball advance in 2 s (m, median): " + ", ".join(f"{k} {v:.1f}" for k, v in
                                                          d.groupby("g").advance.median().items())]
    for y, fam in (("shot_10s", "binomial"), ("box_10s", "binomial"), ("xg_10s", "poisson")):
        for adj, lab in (("", "phase + ball zone + EV"), (" + bs(advance, df=4)", "+ ball advance in 2 s")):
            f = glm(f"{y} ~ C(g, Treatment('S')) + lev + C(phase) + C(bzc){adj}", d, fam=fam)
            terms = [t for t in f.params.index if t.startswith("C(g")]
            out.append(f"{y}, {lab}: " + "; ".join(f"{t.split('T.')[1].rstrip(']')} {ratio(f, t)}" for t in terms))
    text = "\n".join(out)
    (OUT / "sp_checks.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


def main():
    import matplotlib.pyplot as plt
    from mplsoccer import Pitch
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    t1 = pd.read_parquet(OUT / "sp_t1.parquet")
    t2 = pd.read_parquet(OUT / "sp_t2.parquet")
    owned = pd.read_parquet(OUT / "sp_owned.parquet")
    for c in ("box_10s", "shot_10s", "used", "next_rec", "all_seen", "xg_ok"):
        fr[c] = fr[c].astype(int)
    fr["lev"] = np.log1p(fr.ev)
    fr["kind"] = fr.group.str.split(":").str[0]
    out = []
    p = out.append
    p(f"Frames (2 fps, settled-block phases): {len(fr):,}; groups {fr.kind.value_counts().to_dict()}")
    p(f"T1 changes {len(t1)} {t1.kind.value_counts().to_dict()}; T2 moves {len(t2)} {t2.kind.value_counts().to_dict()}")
    p(f"All defending outfielders seen: {fr.all_seen.mean():.2f} of frames")

    # 1. does EV predict danger?
    p("\n## 1. Exploitable value (EV) against danger in the next 10 s (frames with the window inside the period)")
    d = fr[fr.xg_ok == 1].copy()
    d["bzc"] = d.bz.astype(str)
    for y in ("box_10s", "shot_10s"):
        a1, a0 = lomo_auc(d, f"{y} ~ lev + C(phase) + C(bzc)", f"{y} ~ C(phase) + C(bzc)", y)
        f = glm(f"{y} ~ lev + C(phase) + C(bzc)", d)
        p(f"{y} (rate {d[y].mean():.3f}): out-of-match AUC with EV {a1:.3f} vs phase + ball zone only {a0:.3f}; "
          f"odds per +1 log EV {ratio(f, 'lev')}")
    f = glm("xg_10s ~ lev + C(phase) + C(bzc)", d, fam="poisson")
    p(f"xg_10s: rate ratio per +1 log EV {ratio(f, 'lev')}")
    for ph in sp.BLOCKS:
        x = d[d.phase == ph]
        q = pd.qcut(x.ev, 4, labels=False, duplicates="drop")
        p(f"{LAB[ph]} block: box reception in 10 s by EV quarter {[round(x[q == k].box_10s.mean(), 3) for k in range(4)]}")

    # 2. excess EV through a transition
    p("\n## 2. Excess EV (EV minus settled frames with the same phase and ball zone)")
    s = fr[fr.group.str.startswith("S:")]
    exp = s.groupby(["phase", "bz"]).ev.mean().rename("ev_exp")
    exp_used = s.groupby(["phase", "bz"]).used.mean().rename("used_exp")
    fr = fr.join(exp, on=["phase", "bz"]).join(exp_used, on=["phase", "bz"])
    fr["exc"] = fr.ev - fr.ev_exp
    curves = {}
    for name, tab, kinds in (("T1", t1, T1_KINDS), ("T2", t2, T2_KINDS)):
        tab = tab.reset_index(drop=True).assign(eid=lambda x: np.arange(len(x)))
        j = tab.merge(fr[["match_id", "team_id", "period", "frame", "exc", "ev", "ev_exp"]],
                      on=["match_id", "team_id", "period"])
        j["rel"] = j.frame - j.t
        j = j[(j.rel >= -30) & (j.rel <= 60)]
        j["rel_s"] = (np.round(j.rel / 5) * 5) / sp.FPS
        for k in kinds:
            x = j[j.kind == k]
            c = x.groupby("rel_s").agg(exc=("exc", "mean"), exp=("ev_exp", "mean"), n=("exc", "size"))
            lo, hi = [], []
            for r_, g in x.groupby("rel_s"):
                b = boot_mean(g.assign(one=1), "exc", n=300)
                lo.append(b[1]); hi.append(b[2])
            c["lo"], c["hi"] = lo, hi
            curves[(name, k)] = c
            w = x[(x.rel >= 0) & (x.rel <= sp.WINDOW)]
            pre = x[(x.rel >= -30) & (x.rel <= -10)]
            p(f"{name} {k} (n {tab[tab.kind == k].shape[0]}): excess EV 0-3 s {f3(boot_mean(w, 'exc'))} "
              f"(expected {w.ev_exp.mean():.2f}, so {100 * w.exc.mean() / w.ev_exp.mean():+.0f}%); "
              f"-3 to -1 s {pre.exc.mean():+.2f}; peak {c.exc.max():+.2f} at {c.exc.idxmax():+.1f} s")
        if name == "T2":
            t2j = j

    # 3. used
    p("\n## 3. Used: next reception within 3 s lands in a top-quarter attack-owned cell")
    for k in [f"T1:{x}" for x in T1_KINDS] + [f"T2:{x}" for x in T2_KINDS]:
        x = fr[(fr.group == k) & (fr.next_rec == 1)]
        p(f"{k}: used {x.used.mean():.3f} vs expected {x.used_exp.mean():.3f} (n {len(x)} frames with a reception)")
    x = fr[fr.group.str.startswith("S:") & (fr.next_rec == 1)]
    p(f"settled: used {x.used.mean():.3f}")

    # 4. danger with EV held
    p("\n## 4. Danger with EV held: is a transition worse than its EV says?")
    d = fr[(fr.xg_ok == 1) & (fr.kind.isin(["S", "T1", "T2"]))].copy()
    d["bzc"] = d.bz.astype(str)
    d["T1"], d["T2"] = (d.kind == "T1").astype(int), (d.kind == "T2").astype(int)
    for y, fam in (("box_10s", "binomial"), ("shot_10s", "binomial"), ("xg_10s", "poisson")):
        f = glm(f"{y} ~ lev + T1 + T2 + C(phase) + C(bzc)", d, fam=fam)
        f0 = glm(f"{y} ~ T1 + T2 + C(phase) + C(bzc)", d, fam=fam)
        p(f"{y}: T1 {ratio(f, 'T1')}, T2 {ratio(f, 'T2')} with EV held; without EV T1 {ratio(f0, 'T1')}, "
          f"T2 {ratio(f0, 'T2')}")

    # 5. maps
    p("\n## 5. Where (maps): extra exploitable value per cell, transition window vs settled frames reweighted to the "
      "same phase and ball zones")
    maps = build_maps(fr)
    for g, dd in maps.items():
        hs, ys = sp.GH, sp.GY
        zones = {"in front of the box, central (h 16-30, |y|<10)": (hs >= 16) & (hs < 30) & (np.abs(ys) < 10),
                 "box": (hs < 16.5) & (np.abs(ys) < 20.16),
                 "wide, h<30": (hs < 30) & (np.abs(ys) >= 20.16),
                 "h 30-50": (hs >= 30) & (hs < 50)}
        p(f"{g}: extra EV by zone " + ", ".join(f"{k} {dd[v].sum():+.3f}" for k, v in zones.items()))

    # 6. who
    p("\n## 6. Who")
    rt = __import__("ac2.roles", fromlist=["role_table"]).role_table()[["match_id", "team_id", "player_id", "state",
                                                                         "role"]]
    rows = []
    o_by = {k: g for k, g in owned.groupby(["match_id", "team_id"])}
    for r in t1.itertuples():
        o = o_by.get((r.match_id, r.team_id))
        if o is None:
            continue
        o = o[(o.frame >= r.t - 30) & (o.frame <= r.t + 40)]
        fa = o.frame.unique()
        if not len(fa):
            continue
        before = fa[np.argmin(np.abs(fa - (r.t - 10)))]
        after = fa[np.argmin(np.abs(fa - (r.t + 20)))]
        if before >= after:
            continue
        a = o[o.frame == before].set_index("player_id").owned
        b = o[o.frame == after].set_index("player_id").owned
        drop = (a - b.reindex(a.index)).dropna()
        if not len(drop):
            continue
        pid = int(drop.idxmax())
        state = r.kind.split("->")[1] + "_block"
        role = rt[(rt.match_id == r.match_id) & (rt.player_id == pid) & (rt.state == state)].role
        rows.append({"kind": r.kind, "role": role.iloc[0] if len(role) else "GK", "drop": float(drop.max())})
    who = pd.DataFrame(rows)
    for k in T1_KINDS:
        x = who[who.kind == k]
        p(f"T1 {k}: defender losing most owned value (tc-1 s to tc+2 s): {x.role.value_counts().head(6).to_dict()}")
    t2m = t2.dropna(subset=["covered"]).copy()
    t2m["covered"] = t2m.covered.astype(bool)
    w = t2j[(t2j.rel >= 0) & (t2j.rel <= sp.WINDOW)].groupby(["match_id", "team_id", "t", "player_id"]).exc.mean() \
        .rename("exc_win").reset_index()
    t2m = t2m.merge(w, on=["match_id", "team_id", "t", "player_id"], how="left")
    st = fr.set_index(["match_id", "team_id", "frame"])[["box_10s", "xg_10s", "xg_ok"]]
    t2m = t2m.join(st, on=["match_id", "team_id", "t"])
    for k in T2_KINDS:
        x = t2m[t2m.kind == k]
        for cov, lab in ((True, "cover-then-move"), (False, "move-then-cover")):
            y = x[x.covered == cov]
            p(f"T2 {k}, {lab} (n {len(y)}): excess EV 0-3 s {y.exc_win.mean():+.2f}; box reception 10 s "
              f"{y.box_10s.mean():.3f}; xG 10 s {y.xg_10s.mean():.4f}")
        p(f"T2 {k}: movers by role {x.role.value_counts().head(5).to_dict()}; covered share {x.covered.mean():.2f}")
    d = t2m.dropna(subset=["exc_win"]).copy()
    d["cov"] = d.covered.astype(int)
    import statsmodels.formula.api as smf
    ols = smf.ols("exc_win ~ cov + C(kind)", d).fit(cov_type="cluster", cov_kwds={"groups": d.match_id.to_numpy()})
    ci = ols.conf_int().loc["cov"]
    p(f"excess EV 0-3 s, covered vs not, kind held: {ols.params['cov']:+.2f} ({ci[0]:+.2f} to {ci[1]:+.2f}), "
      f"p {ols.pvalues['cov']:.3f}")

    # 7. attacking set-up
    p("\n## 7. Attacking set-up: wide EV matters more against wide teams?")
    tw = fr.groupby(["match_id", "att_id"]).n_att_wide.apply(lambda v: (v >= 2).mean()).rename("wide_share")
    fr = fr.join(tw, on=["match_id", "att_id"])
    fr["wide_team"] = (fr.wide_share > tw.median()).astype(int)
    p(f"team-match share of frames with 2+ attackers wide: median {tw.median():.2f} (range {tw.min():.2f}-{tw.max():.2f})")
    d = fr[fr.xg_ok == 1].copy()
    d["bzc"] = d.bz.astype(str)
    d["lw"], d["lc"] = np.log1p(d.ev_wide), np.log1p(d.ev_central)
    for y in ("box_10s", "shot_10s"):
        f = glm(f"{y} ~ lw * wide_team + lc * wide_team + C(phase) + C(bzc)", d)
        p(f"{y}: wide EV {ratio(f, 'lw')}, x wide team {ratio(f, 'lw:wide_team')}; central EV {ratio(f, 'lc')}, "
          f"x wide team {ratio(f, 'lc:wide_team')}")

    # 8. seen-only
    p("\n## 8. Seen-only")
    sa = fr[fr.all_seen == 1]
    es = sa[sa.group.str.startswith("S:")].groupby(["phase", "bz"]).ev.mean().rename("ev_exp_seen")
    sa = sa.join(es, on=["phase", "bz"])
    sa["exc2"] = sa.ev - sa.ev_exp_seen
    for k in [f"T1:{x}" for x in T1_KINDS] + [f"T2:{x}" for x in T2_KINDS]:
        x = sa[sa.group == k].dropna(subset=["exc2"])
        p(f"{k}: excess EV, every outfielder seen: {x.exc2.mean():+.2f} (n {len(x)} frames)")
    y = t2m[(t2m.seen_mover == True) & (t2m.seen_cover == True)]                    # noqa: E712
    for cov, lab in ((True, "cover-then-move"), (False, "move-then-cover")):
        z = y[y.covered == cov]
        p(f"T2 mover and nearest teammate seen, {lab} (n {len(z)}): excess EV 0-3 s {z.exc_win.mean():+.2f}")

    text = "\n".join(out)
    (OUT / "sp_summary.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)

    # figures
    cols = {"high->medium": "#2a78d6", "medium->low": "#eb6834", "low->medium": "#1baf7a", "medium->high": "#eda100",
            "mid drop": "#2a78d6", "wide drop": "#eda100", "back step": "#eb6834"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), dpi=150)
    for ax, (name, kinds, title) in zip(axes, (("T1", T1_KINDS, "Block-stage change (T1)"),
                                               ("T2", T2_KINDS, "A player moving between lines (T2)"))):
        for k in kinds:
            c = curves.get((name, k))
            if c is None:
                continue
            ax.plot(c.index, c.exc, color=cols[k], lw=2, label=k)
            ax.fill_between(c.index, c.lo, c.hi, color=cols[k], alpha=0.12, lw=0)
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.axvline(0, color="#9e9d97", lw=0.8, ls=":")
        ax.set_title(f"{title}: excess exploitable value", loc="left", fontsize=10)
        ax.set_xlabel("Seconds from the change (T1) or the move's start (T2)", fontsize=8)
        ax.legend(frameon=False, fontsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4e3df", lw=0.8)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
        ax.tick_params(colors="#52514e", labelsize=8)
    fig.suptitle("Exploitable value around structure changes, against settled frames with the same phase and ball zone",
                 x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.005, "Exploitable value: value of the cells an attacker reaches first (value = xG in the next 10 s "
             "after a reception there, other matches only). Mean excess and 95% match-bootstrap band. SkillCorner "
             "A-League 2024/25 open data, 20 matches.", fontsize=7, color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(OUT / "fig3_excess_ev.png")

    if maps:
        draw_maps(maps)
    print("wrote figures")
