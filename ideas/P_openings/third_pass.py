"""Idea P, third pass: what differs in the 3 s after a block is pushed back a stage, and which difference carries the
extra danger (definitions fixed before results: exploration.md, "Third pass definitions").

Builds movement features for the second pass's 2 fps frames (`output/sp_frames.parquet`, `second_pass.py`), then
compares retreat frames (T1 high->medium, medium->low, 0-3 s) with settled frames of the same phase and ball zone.
Lines: idea A's role-based ones (role templates after Sotudeh's position maps, `ac2.roles`), via J's
`match_players`. Body pose facing: SkillCorner's convention (`ac2.cleaning._heading`). Credits in CREDITS.md.
Only data loaded through ac2.data / ac2.cleaning (competition rule).

    python ideas/P_openings/third_pass.py build
    python ideas/P_openings/third_pass.py analyse
    python ideas/P_openings/third_pass.py pose
"""
from __future__ import annotations

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "J_step_or_drop"))
from build_responses import match_players                       # noqa: E402
from ac2 import cleaning, data, roles                            # noqa: E402

OUT = HERE / "output"
RUN_BACK, RUNNER_V, NEAR_LINE, OFFSIDE_TOL = 2.0, 3.0, 5.0, 1.0
FACING_CONE = 60.0
RETREAT = ["T1:high->medium", "T1:medium->low"]
DEF_F = ["back_v", "n_running_back", "n_goalside", "press", "line_gap", "block_len"]
ATT_F = ["att_runners", "att_near_line", "ball_v", "ball_to_line"]


def match_features(args):
    mid, rt, keys = args
    f, balls, dirs, length, _, _ = match_players(mid, rt)
    f = f[f.frame.isin(set(keys.frame))]
    k = keys[["frame", "team_id", "att_id", "period", "ball_h", "ball_y"]]
    de = f.merge(k, on=["frame", "team_id"], suffixes=("", "_k"))
    at = f.merge(k.rename(columns={"team_id": "def_id", "att_id": "team_id"}), on=["frame", "team_id"],
                 suffixes=("", "_k"))
    de["v_ok"] = ~de.qc_speed_high.fillna(False).astype(bool)
    de["d_ball"] = np.hypot(de.h - de.ball_h, de.y - de.ball_y)
    g = de.groupby(["frame", "team_id"])
    out = pd.DataFrame({
        "n_running_back": g.apply(lambda x: int(((x.vx < -RUN_BACK) & x.v_ok).sum()), include_groups=False),
        "n_goalside": g.apply(lambda x: int((x.h < x.ball_h).sum()), include_groups=False),
        "press": g.d_ball.min(), "block_len": g.h.max() - g.h.min(), "deepest": g.h.min()})
    b = de[de.line == "back"].groupby(["frame", "team_id"])
    m_ = de[de.line == "mid"].groupby(["frame", "team_id"])
    out["back_h"] = b.h.mean()
    out["back_v"] = de[(de.line == "back") & de.v_ok].groupby(["frame", "team_id"]).vx.mean()
    out["back_seen"] = b.detected.all()
    out["line_gap"] = m_.h.mean() - out.back_h
    out = out.reset_index().merge(k, on=["frame", "team_id"])
    out["ball_to_line"] = out.ball_h - out.back_h
    # attackers in the defending team's frame
    at["hd"] = length - at.h
    at = at.merge(out[["frame", "team_id", "deepest", "back_h"]].rename(columns={"team_id": "def_id"}),
                  on=["frame", "def_id"])
    onside = at.hd >= at.deepest - OFFSIDE_TOL
    at["runner"] = (at.vx > RUNNER_V) & (at.hd < at.ball_h) & onside
    at["near_line"] = (at.hd <= at.back_h + NEAR_LINE) & onside
    ga = at.groupby(["frame", "def_id"])[["runner", "near_line"]].sum().rename(
        columns={"runner": "att_runners", "near_line": "att_near_line"}).reset_index().rename(
        columns={"def_id": "team_id"})
    out = out.merge(ga, on=["frame", "team_id"], how="left")
    # ball speed towards the defending goal over the previous 0.5 s
    d = np.array([dirs[(int(t), int(p))] for t, p in zip(out.team_id, out.period)])
    bx_prev = balls.ball_x.reindex(out.frame - 5).to_numpy()
    bh_prev = bx_prev * d + length / 2
    out["ball_v"] = (bh_prev - out.ball_h) / 0.5
    out["match_id"] = mid
    return out.drop(columns=["deepest", "att_id", "period", "ball_h", "ball_y"])


def build():
    t0 = time.time()
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    rt = roles.role_table()[["match_id", "team_id", "player_id", "state", "role", "deep_share", "source"]]
    mids = sorted(fr.match_id.unique())
    with Pool(4) as pool:
        parts = pool.map(match_features, [(int(m), rt, fr[fr.match_id == m]) for m in mids])
    ft = pd.concat(parts, ignore_index=True)
    ft.to_parquet(OUT / "tp_features.parquet", index=False)
    print(f"{len(ft):,} frames with features; {time.time() - t0:.0f} s")


def boot_diff(x, n=500, rng=np.random.default_rng(0)):
    g = x.groupby("match_id").z.agg(["sum", "size"])
    s, k = g["sum"].to_numpy(), g["size"].to_numpy()
    i = rng.integers(0, len(g), size=(n, len(g)))
    return np.percentile(s[i].sum(1) / k[i].sum(1), [2.5, 97.5])


def analyse():
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    ft = pd.read_parquet(OUT / "tp_features.parquet")
    d = fr.merge(ft, on=["match_id", "frame", "team_id"], how="inner")
    d = d[d.xg_ok & (d.group.str.startswith("S:") | d.group.isin(RETREAT))].copy()
    d = d.dropna(subset=DEF_F + ATT_F)
    for c in ("shot_10s", "box_10s"):
        d[c] = d[c].astype(int)
    d["g"] = np.where(d.group.str.startswith("S:"), "S", d.group.str.replace("T1:", "").str.replace("->", "_to_"))
    d["bzc"], d["lev"] = d.bz.astype(str), np.log1p(d.ev)
    d["retreat"] = (d.g != "S").astype(int)
    out = []
    p = out.append
    p(f"Frames: settled {int((d.g == 'S').sum()):,}; retreat {d.g.value_counts().drop('S').to_dict()}")

    # 1. what differs (standardised, against settled frames with the same phase and ball zone)
    p("\n## 1. What differs in retreat frames (mean minus settled same phase and ball zone, in SDs of settled frames)")
    s = d[d.g == "S"]
    for c in ATT_F + DEF_F:
        exp = s.groupby(["phase", "bz"])[c].mean()
        sd = s[c].std()
        r = d[d.retreat == 1].join(exp.rename("e"), on=["phase", "bz"]).dropna(subset=["e"])
        r["z"] = (r[c] - r.e) / sd
        lo, hi = boot_diff(r)
        p(f"{c}: retreat {r[c].mean():.2f} vs expected {r.e.mean():.2f} -> {r.z.mean():+.2f} SD ({lo:+.2f} to {hi:+.2f})")

    # 2. what carries the danger: attenuation of the retreat terms
    p("\n## 2. Retreat odds as features are added (phase + ball zone + log EV always held)")
    zs = d.copy()
    for c in ATT_F + DEF_F:
        zs[c] = (zs[c] - s[c].mean()) / s[c].std()
    base = "C(g, Treatment('S')) + C(phase) + C(bzc) + lev"
    sets = {"none": "", "attack context": " + " + " + ".join(ATT_F), "defender features": " + " + " + ".join(DEF_F),
            "both": " + " + " + ".join(ATT_F + DEF_F)}
    for y, fam in (("shot_10s", sm.families.Binomial()), ("xg_10s", sm.families.Poisson())):
        for lab, add in sets.items():
            f = smf.glm(f"{y} ~ {base}{add}", zs, family=fam).fit(cov_type="cluster",
                                                                   cov_kwds={"groups": zs.match_id.to_numpy()})
            terms = [t for t in f.params.index if t.startswith("C(g")]
            ci = f.conf_int()
            p(f"{y}, + {lab}: " + "; ".join(f"{t.split('T.')[1].rstrip(']')} {np.exp(f.params[t]):.2f} "
                                             f"({np.exp(ci.loc[t, 0]):.2f}-{np.exp(ci.loc[t, 1]):.2f})" for t in terms))
        for c in ATT_F + DEF_F:
            f = smf.glm(f"{y} ~ {base} + {c}", zs, family=fam).fit(cov_type="cluster",
                                                                   cov_kwds={"groups": zs.match_id.to_numpy()})
            t = "C(g, Treatment('S'))[T.high_to_medium]"
            t2 = "C(g, Treatment('S'))[T.medium_to_low]"
            p(f"   {y} + {c} alone: per SD {np.exp(f.params[c]):.2f} (p {f.pvalues[c]:.3f}); retreat terms "
              f"{np.exp(f.params[t]):.2f}, {np.exp(f.params[t2]):.2f}")

    # 3. levers within retreat frames (attack context held), and interaction with settled
    p("\n## 3. Defender features as levers (per SD; attack context, phase, ball zone, log EV held; clustered by match)")
    r = zs[zs.retreat == 1]
    for y, fam in (("shot_10s", sm.families.Binomial()), ("xg_10s", sm.families.Poisson())):
        # ball depth as a spline, not 55 zone dummies: the dummies separate in 7k frames (changes log, 27 Nov)
        f = smf.glm(f"{y} ~ C(g) + bs(ball_h, df=4) + lev + {' + '.join(ATT_F + DEF_F)}", r, family=fam) \
            .fit(cov_type="cluster", cov_kwds={"groups": r.match_id.to_numpy()})
        ci = f.conf_int()
        p(f"{y}, retreat frames (n {len(r):,}): " + "; ".join(
            f"{c} {np.exp(f.params[c]):.2f} ({np.exp(ci.loc[c, 0]):.2f}-{np.exp(ci.loc[c, 1]):.2f})"
            for c in DEF_F + ATT_F))
        for c in DEF_F:
            fi = smf.glm(f"{y} ~ {base} + {' + '.join(ATT_F + DEF_F)} + {c}:retreat", zs, family=fam) \
                .fit(cov_type="cluster", cov_kwds={"groups": zs.match_id.to_numpy()})
            t = f"{c}:retreat"
            p(f"   {y} {c}: settled per SD {np.exp(fi.params[c]):.2f}, extra in retreat x{np.exp(fi.params[t]):.2f} "
              f"(p {fi.pvalues[t]:.3f})")
    # raw bins for the strongest defender features
    for c in ("back_v", "n_running_back", "n_goalside", "press"):
        q = pd.qcut(d[d.retreat == 1][c], 4, duplicates="drop")
        x = d[d.retreat == 1].assign(q=q)
        p(f"retreat frames, {c} quarters: " + ", ".join(
            f"{iv.left:.1f}..{iv.right:.1f}: shots {g_.shot_10s.mean():.3f} (n {len(g_)})"
            for iv, g_ in x.groupby("q", observed=True)))

    # 4. seen-only
    p("\n## 4. Seen-only (every back-line player seen)")
    so = zs[zs.back_seen == True]                                               # noqa: E712
    for y, fam in (("shot_10s", sm.families.Binomial()),):
        for lab, add in (("none", ""), ("both", sets["both"])):
            f = smf.glm(f"{y} ~ {base}{add}", so, family=fam).fit(cov_type="cluster",
                                                                   cov_kwds={"groups": so.match_id.to_numpy()})
            terms = [t for t in f.params.index if t.startswith("C(g")]
            p(f"{y} seen-only (n {len(so):,}), + {lab}: " + "; ".join(
                f"{t.split('T.')[1].rstrip(']')} {np.exp(f.params[t]):.2f} (p {f.pvalues[t]:.3f})" for t in terms))
    text = "\n".join(out)
    (OUT / "tp_summary.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


def pose():
    """Body pose check (2 matches): back-line players facing their own goal, retreat vs settled frames."""
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    rt = roles.role_table()[["match_id", "team_id", "player_id", "state", "role", "deep_share", "source"]]
    rows = []
    for mid in sorted(data.POSE_FILES):
        fc = cleaning.load_pose(mid)["facing"]
        f, _, dirs, _, _, _ = match_players(mid, rt)
        k = fr[(fr.match_id == mid) & fr.xg_ok & (fr.group.str.startswith("S:") | fr.group.isin(RETREAT))]
        b = f[f.line == "back"].merge(k[["frame", "team_id", "group", "period"]], on=["frame", "team_id"])
        b = b.merge(fc[["frame", "player_id", "facing_deg"]], on=["frame", "player_id"], how="inner")
        d = np.array([dirs[(int(t), int(p_))] for t, p_ in zip(b.team_id, b.period_x if "period_x" in b else b.period)])
        own_goal = np.where(d > 0, 180.0, 0.0)          # raw x direction of the team's own goal
        diff = np.abs((b.facing_deg.to_numpy() - own_goal + 180) % 360 - 180)
        b["facing_own"] = diff <= FACING_CONE
        b["moving_back"] = b.vx < -RUN_BACK
        b["match_id"] = mid
        rows.append(b)
    b = pd.concat(rows, ignore_index=True)
    b["kind"] = np.where(b.group.str.startswith("S:"), "settled", b.group)
    out = [f"back-line player-frames with reliable facing: {len(b):,} (2 matches)"]
    for kname, g in b.groupby("kind"):
        out.append(f"{kname}: facing own goal {g.facing_own.mean():.3f}; moving back >2 m/s {g.moving_back.mean():.3f} "
                   f"(n {len(g):,})")
    ct = pd.crosstab(b.moving_back, b.facing_own, normalize="index")
    out.append(f"facing own goal given moving back: {ct.loc[True, True]:.2f}; given not: {ct.loc[False, True]:.2f}")
    text = "\n".join(out)
    (OUT / "tp_pose.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


LABELS = {"n_running_back": "Defenders running back", "back_v": "Back line's speed up the pitch",
          "n_goalside": "Defenders goal-side of the ball", "block_len": "Block length", "line_gap": "Back-to-midfield gap",
          "press": "Nearest defender to the ball", "att_runners": "Attackers running on", "ball_v": "Ball speed towards goal",
          "ball_to_line": "Ball to back line", "att_near_line": "Attackers at or beyond the line"}


def figures():
    """Fig 5: what differs in the 3 s after a stage drop; fig 6: shots in 10 s by the defence's state (raw)."""
    import matplotlib.pyplot as plt
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    ft = pd.read_parquet(OUT / "tp_features.parquet")
    d = fr.merge(ft, on=["match_id", "frame", "team_id"])
    d = d[d.xg_ok & (d.group.str.startswith("S:") | d.group.isin(RETREAT))].dropna(subset=DEF_F + ATT_F).copy()
    d["shot_10s"] = d.shot_10s.astype(int)
    d["retreat"] = d.group.isin(RETREAT)
    s = d[~d.retreat]
    rows = []
    for c in DEF_F + ATT_F:
        exp = s.groupby(["phase", "bz"])[c].mean().rename("e")
        r = d[d.retreat].join(exp, on=["phase", "bz"]).dropna(subset=["e"])
        r["z"] = (r[c] - r.e) / s[c].std()
        lo, hi = boot_diff(r)
        rows.append((c, r.z.mean(), lo, hi, c in DEF_F))
    t = pd.DataFrame(rows, columns=["f", "z", "lo", "hi", "defender"]).sort_values("z")
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    col = np.where(t.defender, "#2a78d6", "#eb6834")
    ax.barh([LABELS[f] for f in t.f], t.z, color=col, height=0.6)
    ax.errorbar(t.z, np.arange(len(t)), xerr=[t.z - t.lo, t.hi - t.z], fmt="none", color="#0b0b0b", lw=1, capsize=2)
    ax.axvline(0, color="#52514e", lw=0.8)
    ax.set_xlabel("Difference from the same block settled (SDs; same phase and ball zone)", fontsize=8)
    ax.bar(0, 0, color="#2a78d6", label="Defending team")
    ax.bar(0, 0, color="#eb6834", label="Attacking team and ball")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e4e3df", lw=0.8)
    for sp_ in ("top", "right"):
        ax.spines[sp_].set_visible(False)
    ax.tick_params(colors="#52514e", labelsize=8)
    fig.suptitle("In the 3 s after the block is pushed back a stage, the defence is turned and stretched", x=0.01,
                 ha="left", fontsize=12)
    fig.text(0.01, 0.005, f"{int(d.retreat.sum()):,} frames after high→medium or medium→low against {len(s):,} settled "
             "frames; 95% match-bootstrap intervals. SkillCorner A-League 2024/25 open data, 20 matches.", fontsize=7,
             color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(OUT / "fig5_what_differs.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150)
    specs = [("back_v", [-9, -3.5, -2, -0.7, 9], ["sprinting back\n(< -3.5 m/s)", "dropping\n(-3.5 to -2)",
                                                     "easing back\n(-2 to -0.7)", "holding or\nstepping up"]),
             ("n_running_back", [-1, 1, 5, 8, 11], ["0-1", "2-5", "6-8", "9-10"]),
             ("n_goalside", [-1, 4, 6, 8, 11], ["0-4", "5-6", "7-8", "9-10"])]
    titles = ["Back line's speed up the pitch", "Defenders running towards own goal", "Defenders goal-side of the ball"]
    for ax, (c, edges, labs), title in zip(axes, specs, titles):
        for k, (sub, colr, off, lab) in enumerate(((d[~d.retreat], "#9e9d97", -0.2, "settled"),
                                                   (d[d.retreat], "#eb6834", 0.2, "3 s after a stage drop"))):
            b = pd.cut(sub[c], edges, labels=labs)
            r = sub.groupby(b, observed=False).shot_10s.agg(["mean", "size"])
            ax.bar(np.arange(len(labs)) + off, r["mean"] * 100, width=0.4, color=colr, label=lab)
            for x_, (m_, n_) in enumerate(zip(r["mean"], r["size"])):
                ax.text(x_ + off, m_ * 100 + 0.3, f"n {n_:,}", ha="center", fontsize=6, color="#52514e")
        ax.set_xticks(np.arange(len(labs)), labs, fontsize=7.5)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel("Shot within 10 s (%)", fontsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4e3df", lw=0.8)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
        ax.tick_params(colors="#52514e", labelsize=8)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Shots follow a turned defence: back line sprinting back, many running towards goal, few goal-side",
                 x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.005, "Raw rates (no adjustment); the turned defence is partly the result of the attack getting in "
             "behind, so these aren't yet advice. SkillCorner A-League 2024/25 open data, 20 matches.", fontsize=7,
             color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(OUT / "fig6_shots_by_defence_state.png")
    print("wrote fig5, fig6")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    {"build": build, "analyse": analyse, "pose": pose, "figures": figures}[cmd]()
