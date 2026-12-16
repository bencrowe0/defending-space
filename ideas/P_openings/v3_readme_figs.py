"""Idea P, task 17: the README's two figures in the plain layout Ben agreed on 13 Dec ("Yes, this layout"; mock-ups
of that day). Both use one picture language: own goal on the left, blue defending players, red attackers, the ball
in black, and the threatening space in pale red. Every player reference is genderless (Ben, 13 Dec).

Figure 1, "what the map sees": one moment from the 14 held-out matches, the v3 map as frozen (stored test fields,
`v3_test.py field`; nothing refitted), and a dashed arrow to where the ball went next. The two plain lines of results
are read from the third look's record (frozen/v3_test_result.txt), never typed in. The moment is picked by the rule
in FIG1_RULE (written before any candidate was drawn, logged in the plan's decision log 13 Dec); Ben picks one of the
drawn candidates by eye.

Figure 2, "where the defending players could have been": the anchored advice (`v3_position.py score_regain_anchor`,
task 18) at one display-slice moment, redrawn plainly from that run's saved arrays: three panels, one danger number
each, in the look Ben locked in on 13 Dec (`fig2_locked`; panel order by `--layout`).
Reads the saved outputs only; `v3_position.py` is not changed.

    python ideas/P_openings/v3_readme_figs.py fig1-same   -> output/v3/writeup/fig_readme_1.png (README figure 1,
                                                             "same ball, different shape"; Ben 13 Dec; pair
                                                             matched on ball and back line, Ben 14 Dec)
    python ideas/P_openings/v3_readme_figs.py fig1-same --first -> output/v3/writeup/fig_readme_1_first.png (the
                                                             first draw's pair, ball only; earlier look)
    python ideas/P_openings/v3_readme_figs.py fig1-same --lines -> output/v3/writeup/fig_readme_1_lines.png (Ben's
                                                             pair with the back lines dashed; earlier look)
    python ideas/P_openings/v3_readme_figs.py fig1-candidates   -> output/v3/writeup/fig1_candidates.png (earlier look)
    python ideas/P_openings/v3_readme_figs.py fig1 <match>:<frame> -> output/v3/writeup/fig_readme_1_old.png
    python ideas/P_openings/v3_readme_figs.py fig2 [<match>:<frame>] [--layout=advised-mid|advised|start]
                                                                 -> output/v3/writeup/fig_readme_2[_<layout>].png
    python ideas/P_openings/v3_readme_figs.py fig2 [<match>:<frame>] --old [--pale [--trade]]   (earlier looks)
    python ideas/P_openings/v3_readme_figs.py fig2-zones [<match>:<frame>]
                                                  -> output/v3/writeup/fig2_zones_<match>_<frame>.txt (where the
                                                     advised moves change the danger, by zone; Figure 2's caption)

Figure 2's look was locked in by Ben on 13 Dec after five rounds of mock-ups (see `fig2_locked`).

Credits: pitch drawing, mplsoccer; arrival times in the map, Spearman (2018) via Laurie Shaw's LaurieOnTracking (see
CREDITS.md); SkillCorner open data.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from mplsoccer import Pitch  # noqa: E402

from ac2 import cleaning, roles, threat  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3_select as v3s  # noqa: E402

OUT = HERE / "output"
V1, V3 = OUT / "v1", OUT / "v3"
WR = V3 / "writeup"
REC = HERE / "frozen" / "v3_test_result.txt"
SPLIT_TEST = V3 / "field_split_test"
ANCHOR = "score_regain_anchor"
ON_P, ON_V = 0.75, 0.088          # a threatening cell, as v3_position.ON_P / ON_V (Task 7 definition)
NEXT_WIN = 30                     # frames: the next pass within 3 s, as bar 1 (threat_additions.NEXT_WIN)
FIG2_DEFAULT = (1925299, 50245)   # the clearest display-slice moment (one-page.md; 5.6 s on the ball)

BLUE, ATT, SPACE, INK, MUTED = "#1c7ed6", "#c92a2a", "#ff8787", "#222222", "#666666"
SPACE_A = 0.45                    # the agreed pale red (RED_STYLES "pale")
TONE_MIN = 0.25                   # tone shading: cells under a quarter of the figure's top threat are left out
PICK = {"a": 4.0, "b": 0.5}       # v3's frozen weighting (v3_pick.json); checked against the file in main

# Written 13 Dec before any candidate was drawn (decision log 13 Dec): the eligible moments are every pass in the 14
# held-out matches that bar 1 scored (`v3_test_where.parquet`) that is forward and bypasses at least one opponent (a
# moment a coach recognises: a line broken). Six are drawn at random (seed 13) whatever the map said about them; Ben
# picks one by eye. The figure states the share of all bar-1 passes where the map ranked the target above "nearest
# teammate", so the example's count sits beside it.
FIG1_RULE = {"kind": "pass", "forward": True, "breaks": True, "n": 6, "seed": 13}


def record():
    t = REC.read_text(encoding="utf-8")
    odds = float(re.search(r"ball position \+ phase held: ([0-9.]+)", t).group(1))
    n = re.search(r"BAR 1 passes \(n ([0-9,]+)\)", t).group(1)
    return {"odds": odds, "n_passes": n}


def pitch(ax, L, W):
    Pitch(pitch_type="custom", pitch_length=L, pitch_width=W, line_color="#9a9a9a", linewidth=0.9).draw(ax=ax)


def space(ax, cells, red, W, s=26):
    ax.scatter(cells[red, 0], cells[red, 1] + W / 2, marker="s", s=s, color=SPACE, alpha=SPACE_A, lw=0, zorder=1)


def tone(ax, cells, T, W, top, s=26):
    """Darker = more dangerous (Ben, 13 Dec: "we can try darker shading"): each cell's threat T = P(success)^a x
    V^b, the quantity the moment score's soft max is taken over, on one scale per figure (`top`); faint cells are
    left out."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("tone", ["#ffe3e3", "#ff8787", "#c92a2a", "#7d1414"])
    x = np.clip(T / top, 0, 1)
    on = x >= TONE_MIN
    ax.scatter(cells[on, 0], cells[on, 1] + W / 2, marker="s", s=s, c=x[on], cmap=cmap, vmin=0, vmax=1, lw=0,
               zorder=1)


def threat_T(S, v):
    return (S ** PICK["a"]) * (v ** PICK["b"])


def players(ax, D, A, ball, W, s=80):
    ax.scatter(D[:, 0], D[:, 1] + W / 2, s=s, color=BLUE, edgecolor="white", lw=0.8, zorder=5)
    ax.scatter(A[:, 0], A[:, 1] + W / 2, s=s * 0.85, marker="X", color=ATT, edgecolor="white", lw=0.6, zorder=5)
    if np.isfinite(ball).all():
        ax.scatter(ball[0], ball[1] + W / 2, s=s * 0.45, color="black", zorder=6)


def legend_handles(extra=(), shade="tone"):
    sp = (Patch(color="#c92a2a", label="space the attackers can get to first (darker = more dangerous)")
          if shade == "tone" else Patch(color=SPACE, alpha=SPACE_A, label="dangerous space the attackers can get to first"))
    return [Line2D([], [], marker="o", ls="", color=BLUE, ms=9, label="defending player"),
            Line2D([], [], marker="X", ls="", color=ATT, ms=9, label="attacker"),
            Line2D([], [], marker="o", ls="", color="black", ms=6, label="ball"), sp, *extra]


def view(ax, pts, L, W, mx=8):
    """Own goal line to just past the furthest player; always the full width of the pitch, top to bottom (Ben, 13 Dec:
    "I prefer it where it can see the full width of the pitch")."""
    ax.set_xlim(-2, min(max(pts[:, 0].max() + mx, L / 2 + 4), L + 2))
    ax.set_ylim(-2, W + 2)


# ------------------------------------------------------------------------------------------------ figure 1
def test_moment(m, f):
    """One held-out moment in the defending team's frame (h from its own goal, as the stored field): defending and
    attacking outfielders, ball, the map's threatening cells, and where the next pass went (targeted spot)."""
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    r = fr[(fr.match_id == m) & (fr.frame == f)].iloc[0]
    z = np.load(SPLIT_TEST / f"{m}.npz")
    i = int(np.where(z["frame"] == f)[0][0])
    S = v3s.guard(z["G"][i].astype(np.float32), z["L"][i].astype(np.float32), z["TA"][i].astype(np.float32),
                  z["TB"][i].astype(np.float32))
    fz = np.load(V1 / "field" / f"{m}.npz")
    cells, L = fz["cells"], float(fz["length"])
    v = threat.value_at(np.load(V1 / "threat_V_final.npy"), cells[:, 0], cells[:, 1])
    red = (S >= ON_P) & (v >= ON_V)
    T = threat_T(S.astype(float), v)
    cm = cleaning.load_clean(m)
    W = float(cm.meta["pitch_width"])
    dd = roles.directions(cm.meta)[(r.team_id, r.period)]
    lu = roles.lineup(cm.meta)
    pl = cm.players[cm.players.frame == f][["player_id", "x_s", "y_s"]].dropna().merge(
        lu[["player_id", "team_id", "is_gk"]], on="player_id")
    pl = pl[~pl.is_gk]
    xy = lambda g: np.column_stack([g.x_s.to_numpy() * dd + L / 2, g.y_s.to_numpy() * dd])
    D, A = xy(pl[pl.team_id == r.team_id]), xy(pl[pl.team_id == r.att_id])
    b = cm.frames.set_index("frame").loc[f]
    ball = np.array([b.ball_x * dd + L / 2, b.ball_y * dd])
    ev = cm.events
    p_ = ev[(ev.event_type == "player_possession") & (ev.end_type == "pass") & (ev.team_id == r.att_id)
            & (ev.frame_end > f) & (ev.frame_end <= f + NEXT_WIN) & ev.player_targeted_x_pass.notna()]
    p_ = p_.sort_values("frame_end").iloc[0]
    to = np.array([L / 2 - p_.player_targeted_x_pass, -p_.player_targeted_y_pass])
    return dict(L=L, W=W, D=D, A=A, ball=ball, cells=cells, red=red, T=T, to=to)


def eligible():
    w = pd.read_parquet(V3 / "v3_test_where.parquet")
    e = w[(w.kind == FIG1_RULE["kind"]) & (w.forward == FIG1_RULE["forward"]) & (w.breaks == FIG1_RULE["breaks"])]
    return w, e.drop_duplicates(["match_id", "frame"]).reset_index(drop=True)


def draw_fig1(ax, mo, shade="tone"):
    pitch(ax, mo["L"], mo["W"])
    if shade == "tone":
        tone(ax, mo["cells"], mo["T"], mo["W"], mo["T"].max())
    else:
        space(ax, mo["cells"], mo["red"], mo["W"])
    players(ax, mo["D"], mo["A"], mo["ball"], mo["W"])
    W = mo["W"]
    ax.annotate("", xy=(mo["to"][0], mo["to"][1] + W / 2), xytext=(mo["ball"][0], mo["ball"][1] + W / 2), zorder=7,
                arrowprops=dict(arrowstyle="-|>", color="black", lw=2.0, ls=(0, (4, 2)), shrinkA=4, shrinkB=2))
    pts = np.vstack([mo["D"], mo["A"], mo["ball"][None], mo["to"][None]])
    pts = pts[pts[:, 0] <= mo["L"] * 0.62]          # the defending half and a little more
    view(ax, pts, mo["L"], W)


def fig1_candidates():
    w, e = eligible()
    pick = e.sample(FIG1_RULE["n"], random_state=FIG1_RULE["seed"]).reset_index(drop=True)
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    for ax, r in zip(axes.ravel(), pick.itertuples()):
        draw_fig1(ax, test_moment(r.match_id, r.frame))
        ax.set_title(f"{r.match_id}:{r.frame}", fontsize=11, loc="left")
    fig.suptitle(f"Figure 1 candidates: {FIG1_RULE['n']} of {len(e):,} forward line-breaking passes in the 14 "
                 f"held-out matches, drawn at random (seed {FIG1_RULE['seed']}) before looking. Ben picks by eye.",
                 fontsize=12, x=0.01, ha="left")
    fig.legend(handles=legend_handles(), loc="lower center", ncol=4, frameon=False, fontsize=10)
    WR.mkdir(parents=True, exist_ok=True)
    fig.savefig(WR / "fig1_candidates.png", dpi=110, bbox_inches="tight")
    print(f"eligible {len(e):,} (of {len(w):,} bar-1 rows); drew {list(zip(pick.match_id, pick.frame))}")


def fig1(m, f):
    n = record()
    w, e = eligible()
    pw = w[w.kind == "pass"]
    share = (pw.rank_threat > pw.rank_near).mean()
    mo = test_moment(m, f)
    fig, ax = plt.subplots(figsize=(9, 8))
    draw_fig1(ax, mo)
    ax.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False,
              fontsize=10)
    ax.text(mo["to"][0], mo["to"][1] + mo["W"] / 2 - 2.5, "where the ball went next", fontsize=10, ha="center",
            va="top", zorder=8, bbox=dict(facecolor="white", alpha=0.8, lw=0, pad=1.5))
    fig.suptitle("The threat map: the space the attackers can get to first, and how dangerous it is",
                 fontsize=14, fontweight="bold", x=0.03, ha="left", y=0.995)
    fig.text(0.03, 0.925,
             f"On 14 matches it never saw, the ball went where the map pointed more often than to the nearest "
             f"teammate,\nand more of this space meant {n['odds']:.1f}x the odds of a shot or box entry, wherever "
             f"the ball was.", fontsize=10.5, color=INK, va="top")
    fig.text(0.03, 0.005, f"Own goal on the left. Held-out match {m}, frame {f}. The map ranked the target above "
             f"\"nearest teammate\" in {share:.0%} of {n['n_passes']} held-out passes.", fontsize=8.5, color=MUTED)
    WR.mkdir(parents=True, exist_ok=True)
    fig.savefig(WR / "fig_readme_1_old.png", dpi=150, bbox_inches="tight")   # earlier look, kept as an option
    print(f"fig_readme_1_old.png: {m}:{f}; share above nearest {share:.3f}")


# ------------------------------------------------------------------------------------------------ figure 2
def trails(ax, P_from, P_to, W, col, lw=1.0, alpha=0.35):
    """Faint lines: where each player came from in the time they had (Ben, 13 Dec)."""
    for a_, b_ in zip(P_from, P_to):
        ax.plot([a_[0], b_[0]], [a_[1] + W / 2, b_[1] + W / 2], color=col, lw=lw, alpha=alpha, zorder=3)


def fig2(m, f, shade="tone", trade=False):
    """Three panels at one display-slice moment. shade "tone" (darker = more dangerous, Ben 13 Dec) or "pale" (the
    on/off red agreed in the mock-up). trade (pale only): also colour the space the moves close (green) and open
    (orange), Ben's 11 Dec look, kept as an option (memory: visual variants as options). Faint lines show where each
    player came from since the carrier got the ball; in the third panel a dark arrow marks each move the advice makes.
    Start and end arrays share the player order (`v3_position.py` builds both from one roster)."""
    t = pd.read_parquet(V3 / f"v3_position_{ANCHOR}.parquet")
    z = np.load(V3 / f"v3_position_arrays_{ANCHOR}.npz")
    k = int(np.where((t.match_id == m) & (t.frame == f))[0][0])
    g = lambda n: z[f"m{k}_{n}"]
    L, W = g("LW")
    P0, Ps, P1, cells, v = g("P0"), g("Pstart"), g("Pkey_rule"), g("cells"), g("v")
    moved = g("key_rule").astype(bool)
    A, As = np.c_[L - g("A")[:, 0], g("atty")], g("Astart")
    red0 = (g("S0") >= ON_P) & (v >= ON_V) & g("reach")
    red1 = (g("Skey_rule") >= ON_P) & (v >= ON_V) & g("reachkey_rule")
    T0 = threat_T(np.where(g("reach"), g("S0"), 0.0), v)
    T1 = threat_T(np.where(g("reachkey_rule"), g("Skey_rule"), 0.0), v)
    has_start = f"m{k}_Sstart_map" in z
    Ts = threat_T(np.where(g("reachstart_map"), g("Sstart_map"), 0.0), g("vstart_map")) if has_start else None
    top = max(T0.max(), T1.max(), Ts.max() if has_start else 0.0)
    pa, p1 = t.p_actual.iloc[k], t.p_key_rule.iloc[k]
    fig, axs = plt.subplots(1, 3, figsize=(18, 7.2))
    for ax in axs:
        pitch(ax, L, W)

    def shade_cells(ax, cs, T, red):
        if shade == "tone":
            tone(ax, cs, T, W, top)
        else:
            space(ax, cs, red, W)
    # 1: when they got the ball
    if has_start:
        shade_cells(axs[0], g("cellsstart_map"), Ts,
                    (g("Sstart_map") >= ON_P) & (g("vstart_map") >= ON_V) & g("reachstart_map"))
    players(axs[0], Ps, As, g("ballstart"), W)
    # 2: what happened, with where everyone came from
    shade_cells(axs[1], cells, T0, red0)
    trails(axs[1], Ps, P0, W, BLUE)
    trails(axs[1], As, A, W, ATT)
    players(axs[1], P0, A, g("ball"), W)
    # 3: where they could have been, from the same start
    ax = axs[2]
    if trade and shade == "pale":
        space(ax, cells, red1 & red0, W)
        for msk, col in ((red0 & ~red1, "#2f9e44"), (red1 & ~red0, "#f08c00")):
            ax.scatter(cells[msk, 0], cells[msk, 1] + W / 2, marker="s", s=26, color=col, alpha=0.85, lw=0, zorder=1)
    else:
        shade_cells(ax, cells, T1, red1)
    trails(ax, Ps[~moved], P1[~moved], W, BLUE)
    trails(ax, As, A, W, ATT)
    for i in np.where(moved)[0]:
        ax.annotate("", xy=(P1[i, 0], P1[i, 1] + W / 2), xytext=(Ps[i, 0], Ps[i, 1] + W / 2), zorder=6,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", color="#0b3d91", lw=1.8,
                                    shrinkA=0, shrinkB=5))
    players(ax, P1, A, g("ball"), W)
    heads = [("When they got the ball", f"{t.t_used.iloc[k]:.1f} s earlier", False),
             ("What happened", f"danger {pa:.1%}", True),
             ("Where they could have been", f"danger {p1:.1%}", True)]
    for ax, (h, s_, big) in zip(axs, heads):
        ax.set_title(h + "\n", fontsize=13, loc="left", fontweight="bold")
        ax.text(0.0, 1.01, s_, transform=ax.transAxes, fontsize=15 if big else 11, color=ATT if big else MUTED,
                fontweight="bold" if big else None)
    pts = np.vstack([Ps, P0, P1, A, As, g("ball")[None, :]])
    for ax in axs:
        view(ax, pts, L, W)
    axs[0].text(0, 1.17, "Where the defending players could have been, in the time they had", fontsize=16,
                fontweight="bold", transform=axs[0].transAxes)
    extra = [Line2D([], [], color="#555", lw=1, alpha=0.6, label="where each player came from in that time"),
             Line2D([], [], color="#0b3d91", lw=1.8, marker=">", ms=6, label="a move the advice makes")]
    if trade and shade == "pale":
        extra += [Patch(color="#2f9e44", alpha=0.85, label="space the moves close"),
                  Patch(color="#f08c00", alpha=0.85, label="space the moves open")]
    axs[1].legend(handles=legend_handles(extra, shade), loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3,
                  frameon=False, fontsize=10.5)
    axs[1].text(0.5, -0.24, "Own goal on the left. Design match, shown not tested. Attackers stay where they really "
                "were. Danger = predicted chance of a shot or box entry in the next 10 s.", fontsize=9.5, color=MUTED,
                ha="center", transform=axs[1].transAxes)
    WR.mkdir(parents=True, exist_ok=True)
    name = "fig_readme_2" + ("" if shade == "tone" else "_pale") + ("_trade" if trade and shade == "pale" else "")
    fig.savefig(WR / f"{name}.png", dpi=130, bbox_inches="tight")
    print(f"{name}.png: {m}:{f}, danger {pa:.3f} -> {p1:.3f}, {int(moved.sum())} moved")


# --------------------------------------------------------------------- figure 2, the look Ben locked in 13 Dec
# Picked from five rounds of mock-ups on 13 Dec (scratch fig2_round2/4.py): squares that pass the map's frozen
# "threatening" test, shaded on a subtle red range by their threat T (darker = more dangerous; variant D's range);
# solid 2 m squares; pitch lines over the squares; one scale for every panel (own goal to 12 m past halfway, the map
# stops at 10 m past); trails for where each player ran; the change panel colours every threatening square by how
# much its threat changes (green less, red more, grey no change: "variant 4"); a pale mid-blue dot and line from
# where each moved player really ended up ("4b", smaller dot). Display only: the numbers are the run's own.
GRADE = LinearSegmentedColormap.from_list("grade", ["#fff0f0", "#ffc9c9", "#ff8787", "#f03e3e"])
GRADE_A = 0.6
DIVERGE = LinearSegmentedColormap.from_list("diverge", ["#0ca678", "#e9ecef", "#e03131"])
LESS, MORE, NOCHANGE = "#0ca678", "#e03131", "#e9ecef"
GHOST = dict(dot="#74c0fc", line="#339af0", s=55, lw=1.3, alpha=0.75)
X_PAST_HALF = 12
DOCFIG = Path(__file__).resolve().parents[2] / "docs" / "figures"
LAYOUTS = {"start": ("start", "real", "change"),            # the 3 panels as first agreed
           "advised": ("real", "advised", "change"),        # Ben 13 Dec: drop the start panel, add the advised map
           "advised-mid": ("real", "change", "advised")}    # Ben's order as he put it
FIG2_LAYOUT = "advised-mid"       # the README's order (Ben 13 Dec: "go for 2", happened | change | should have)


def pitch_over(ax, L, W):
    """Pitch with its lines over the squares (Ben: the change panel's solid squares hid them)."""
    Pitch(pitch_type="custom", pitch_length=L, pitch_width=W, line_color="#9a9a9a", linewidth=0.9,
          line_zorder=2.5).draw(ax=ax)


def tiles(ax, W, cs, msk, values=None, cmap=GRADE, norm=None, color=None, alpha=GRADE_A, z_=1):
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle
    pc = PatchCollection([Rectangle((x - 0.9, y + W / 2 - 0.9), 1.8, 1.8) for x, y in cs[msk]], alpha=alpha,
                         zorder=z_, linewidths=0, edgecolors="none")
    if values is None:
        pc.set_facecolor(color)
    else:
        pc.set_cmap(cmap)
        pc.set_norm(norm)
        pc.set_array(values[msk])
    ax.add_collection(pc)


def runs(ax, P_from, P_to, W, col):
    for a_, b_ in zip(P_from, P_to):
        ax.plot([a_[0], b_[0]], [a_[1] + W / 2, b_[1] + W / 2], color=col, lw=1.4, alpha=0.6, zorder=3,
                solid_capstyle="round")


KEEPER = BLUE                     # the defending goalkeeper, drawn since Ben 14 Dec ("where's the goalkeeper"); same
                                  # blue as the defenders (Ben 14 Dec; the darker "#0b3d91" was the first look)


def keeper_at(cm, f, team, L):
    """The defending goalkeeper at frame f, team frame (h from own goal, y): in the map (arrival times and the offside
    line), never moved by the advice (v3_position: "the goalkeeper, attackers and ball stay")."""
    lu = roles.lineup(cm.meta)
    gk = lu[lu.is_gk & (lu.team_id == team)].player_id
    k = cm.players[(cm.players.frame == f) & cm.players.player_id.isin(gk)].dropna(subset=["x_s", "y_s"])
    if not len(k):
        return None
    dd = roles.directions(cm.meta)[(team, int(cm.frames.set_index("frame").at[f, "period"]))]
    return np.array([float(k.x_s.iloc[0]) * dd + L / 2, float(k.y_s.iloc[0]) * dd])


def bodies(ax, D, A, ball, W, K=None):
    ax.scatter(D[:, 0], D[:, 1] + W / 2, s=95, color=BLUE, edgecolor="white", lw=1.2, zorder=5)
    if K is not None:
        ax.scatter(K[0], K[1] + W / 2, s=95, color=KEEPER, edgecolor="white", lw=1.2, zorder=5)
    ax.scatter(A[:, 0], A[:, 1] + W / 2, s=85, marker="X", color=ATT, edgecolor="white", lw=0.9, zorder=5)
    ax.scatter(ball[0], ball[1] + W / 2, s=45, color="black", edgecolor="white", lw=0.8, zorder=6)


def moment2(m, f, run=""):
    """One moment of an anchored advice run: `run` "" = the display slice, or "late", "domino", "goal3p"."""
    sfx = f"_{run}" if run not in ("", "slice") else ""
    t = pd.read_parquet(V3 / f"v3_position_{ANCHOR}{sfx}.parquet")
    z = np.load(V3 / f"v3_position_arrays_{ANCHOR}{sfx}.npz")
    k = int(np.where((t.match_id == m) & (t.frame == f))[0][0])
    g = lambda n: z[f"m{k}_{n}"]
    L, W = g("LW")
    v = g("v")
    d = dict(L=L, W=W, P0=g("P0"), Ps=g("Pstart"), P1=g("Pkey_rule"), cells=g("cells"),
             moved=g("key_rule").astype(bool), A=np.c_[L - g("A")[:, 0], g("atty")], As=g("Astart"),
             ball=g("ball"), pa=float(t.p_actual.iloc[k]), p1=float(t.p_key_rule.iloc[k]), tu=float(t.t_used.iloc[k]))
    d["red0"] = (g("S0") >= ON_P) & (v >= ON_V) & g("reach")
    d["red1"] = (g("Skey_rule") >= ON_P) & (v >= ON_V) & g("reachkey_rule")
    d["T0"] = threat_T(np.where(g("reach"), g("S0"), 0.0), v)
    d["T1"] = threat_T(np.where(g("reachkey_rule"), g("Skey_rule"), 0.0), v)
    cm = cleaning.load_clean(m)
    team = int(t.team_id.iloc[k])
    d["K"] = keeper_at(cm, f, team, L)
    d["Ks"] = keeper_at(cm, int(t.start_frame.iloc[k]), team, L)
    d["has_start"] = f"m{k}_Sstart_map" in z
    if d["has_start"]:
        d["cs"], d["ballstart"] = g("cellsstart_map"), g("ballstart")
        d["reds"] = (g("Sstart_map") >= ON_P) & (g("vstart_map") >= ON_V) & g("reachstart_map")
        d["Ts"] = threat_T(np.where(g("reachstart_map"), g("Sstart_map"), 0.0), g("vstart_map"))
    on = [d["T0"][d["red0"]], d["T1"][d["red1"]]] + ([d["Ts"][d["reds"]]] if d["has_start"] else [])
    on = np.concatenate(on)
    d["norm"] = (plt.Normalize(on.min(), on.max()) if on.size     # one red scale across the figure
                 else plt.Normalize(0, 1))                  # a quiet moment: no red square to scale
    return d


def fig2_options():
    """Figure 2 options (rule written first: plan's decision log, 14 Dec): every moment of the display slice, the
    12 late goal moments and the 3 domino moments where the anchored advice moves at least one defending player, each
    drawn in the locked look, plus one unranked table."""
    rows = []
    for run in ("", "late", "domino"):
        t = pd.read_parquet(V3 / f"v3_position_{ANCHOR}{'_' + run if run else ''}.parquet")
        for r in t.sort_values(["match_id", "frame"]).itertuples():
            if int(r.n_key_rule) < 1:
                continue
            try:
                fig2_locked(int(r.match_id), int(r.frame), run=run or "slice")
                drawn = "yes"
            except ValueError:           # no dangerous square changes: the locked look has nothing to show
                plt.close("all")
                drawn = "no: no dangerous square changes"
            rows.append(dict(run=run or "slice", moment=f"{r.match_id}:{r.frame}", phase=r.phase,
                             secs_on_ball=r.t_used, danger_now=r.p_actual, danger_advised=r.p_key_rule,
                             moved=int(r.n_key_rule), drawn=drawn))
    tab = pd.DataFrame(rows)
    txt = tab.to_string(index=False, float_format=lambda x: f"{x:.3f}")
    (WR / "fig2_options" / "fig2_options.txt").write_text(txt + "\n", encoding="utf-8", newline="\n")
    print(txt)


BOX_D, BOX_HALF_W = 16.5, 20.16    # penalty box depth and half-width (40.32 m wide), metres


def fig2_zones(m, f, run=""):
    """Where Figure 2's advised moves change the danger (plan's decision log, 14 Dec): the change in each square's
    danger (T, advised minus real) summed by zone, as shares of the total fall and the total rise. Zones are the box,
    the band 16.5-30 m from goal and beyond, centre or flank (outside the box's width), flanks split by the ball's
    side. Describes one illustration; zone edges chosen after seeing the figure, so not a tested result."""
    d = moment2(m, f, run)
    h, y = d["cells"][:, 0], d["cells"][:, 1]
    dT = d["T1"] - d["T0"]
    side = np.sign(d["ball"][1]) or 1.0
    wide, same = np.abs(y) > BOX_HALF_W, np.sign(y) == side
    band = (h > BOX_D) & (h <= 30)
    zones = {
        "in the box": (h <= BOX_D) & ~wide,
        "centre, 16.5-30 m": band & ~wide,
        "flank, ball's side, level with box": (h <= BOX_D) & wide & same,
        "flank, ball's side, 16.5-30 m": band & wide & same,
        "flank, far side, up to 30 m": (h <= 30) & wide & ~same,
        "beyond 30 m": h > 30,
    }
    fall, rise = -dT[dT < 0].sum(), dT[dT > 0].sum()
    lines = [f"Figure 2 moment {m}:{f}{' (' + run + ')' if run else ''}; ball at {np.round(d['ball'], 1)} "
             f"(m from goal, m across)", f"total fall {fall:.3f}, total rise {rise:.3f} (sum of T, advised - real)",
             f"{'zone':38s} {'fall':>6s} {'rise':>6s} {'squares':>8s}"]
    for k, z in zones.items():
        lines.append(f"{k:38s} {-dT[z & (dT < 0)].sum() / fall:6.1%} {dT[z & (dT > 0)].sum() / rise:6.1%} "
                     f"{int(z.sum()):8d}")
    top = d["T0"] >= np.quantile(d["T0"][d["T0"] > 0], 0.9)
    lines.append(f"darkest 10% of squares before the moves: danger change "
                 f"{d['T1'][top].sum() / d['T0'][top].sum() - 1:+.1%}, median at {np.median(h[top]):.1f} m from goal, "
                 f"{np.median(y[top]):.1f} m across")
    txt = "\n".join(lines)
    (WR / f"fig2_zones_{m}_{f}.txt").write_text(txt + "\n", encoding="utf-8", newline="\n")
    print(txt)


def kruns(ax, d, W):
    """The keeper's real run in the time they had (the advice keeps it)."""
    if d["K"] is not None and d["Ks"] is not None:
        runs(ax, d["Ks"][None], d["K"][None], W, KEEPER)


def panel(ax, d, kind):
    W = d["W"]
    if kind == "start":
        tiles(ax, W, d["cs"], d["reds"], d["Ts"], norm=d["norm"])
        bodies(ax, d["Ps"], d["As"], d["ballstart"], W, d["Ks"])
        return "When they got the ball", f"{d['tu']:.1f} s earlier", False
    if kind == "real":
        tiles(ax, W, d["cells"], d["red0"], d["T0"], norm=d["norm"])
        runs(ax, d["Ps"], d["P0"], W, BLUE)
        runs(ax, d["As"], d["A"], W, ATT)
        kruns(ax, d, W)
        bodies(ax, d["P0"], d["A"], d["ball"], W, d["K"])
        return "What happened", f"danger {d['pa']:.1%}", True
    if kind == "advised":
        tiles(ax, W, d["cells"], d["red1"], d["T1"], norm=d["norm"])
        runs(ax, d["Ps"], d["P1"], W, BLUE)
        runs(ax, d["As"], d["A"], W, ATT)
        kruns(ax, d, W)
        bodies(ax, d["P1"], d["A"], d["ball"], W, d["K"])
        return "Where they should have ended up", f"danger {d['p1']:.1%}", True
    # change: every threatening square (before or after) by how much its threat moves
    from matplotlib.colors import TwoSlopeNorm
    cells, either = d["cells"], d["red0"] | d["red1"]
    dT = d["T1"] - d["T0"]
    ch = either & (np.abs(dT) > 1e-4)
    mx = float(np.abs(dT[ch]).max())
    tiles(ax, W, cells, either, color=NOCHANGE, alpha=1)
    tiles(ax, W, cells, ch, dT, cmap=DIVERGE, norm=TwoSlopeNorm(0, -mx, mx), alpha=1, z_=2)
    P0, P1, mv = d["P0"], d["P1"], d["moved"]
    ax.scatter(P0[mv, 0], P0[mv, 1] + W / 2, s=GHOST["s"], color=GHOST["dot"], alpha=GHOST["alpha"], lw=0, zorder=4)
    for i in np.where(mv)[0]:
        ax.plot([P0[i, 0], P1[i, 0]], [P0[i, 1] + W / 2, P1[i, 1] + W / 2], color=GHOST["line"], lw=GHOST["lw"],
                zorder=4)
    bodies(ax, P1, d["A"], d["ball"], W, d["K"])
    head = "Where they should have ended up" if "advised" not in d["kinds"] else "What the moves change"
    sub = (f"danger {d['p1']:.1%}" if "advised" not in d["kinds"]
           else f"danger {d['pa']:.1%} \u2192 {d['p1']:.1%}")   # not a difference: rounding made 49.9-43.2 read 6.6
    return head, sub, True


def fig2_locked(m, f, layout=FIG2_LAYOUT, run=""):
    """Figure 2 in the look Ben locked in on 13 Dec; `layout` picks the three panels (LAYOUTS). `run` draws a moment
    of another anchored run into `fig2_options/` (rule: plan's decision log, 14 Dec), never over the README copy."""
    d = moment2(m, f, run)
    d["kinds"] = LAYOUTS[layout]
    fig, axs = plt.subplots(1, 3, figsize=(18, 6.6))
    for ax, kind in zip(axs, d["kinds"]):
        pitch_over(ax, d["L"], d["W"])
        h, s_, big = panel(ax, d, kind)
        ax.set_xlim(-2, d["L"] / 2 + X_PAST_HALF)
        ax.set_ylim(-2, d["W"] + 2)
        ax.set_title(h + "\n", fontsize=13, loc="left", fontweight="bold")
        ax.text(0, 1.01, s_, transform=ax.transAxes, fontsize=15 if big else 11, color=ATT if big else MUTED,
                fontweight="bold" if big else None)
    # "in X s", not "in the X s they had": X is the time on the ball clipped to 0.7-2.3 s (the Fig 2 moment's
    # attacker had the ball 5.6 s), so it's the time the advice allows (goal review, 15 Dec)
    axs[0].text(0, 1.17, f"Where the defending players could have been, in {d['tu']:.1f} s",
                fontsize=16, fontweight="bold", transform=axs[0].transAxes)
    h = [Line2D([], [], marker="o", ls="", color=BLUE, ms=9, label="defending player"),
         Line2D([], [], marker="X", ls="", color=ATT, ms=9, label="attacker"),
         Line2D([], [], marker="o", ls="", color="black", ms=6, label="ball"),
         Patch(color="#ff8787", alpha=GRADE_A, label="space the attackers can get to first (darker = more dangerous)"),
         Line2D([], [], color="#555", lw=1.4, alpha=0.7, label="where each player ran in that time"),
         Line2D([], [], color=GHOST["line"], lw=GHOST["lw"], marker="o", mfc=GHOST["dot"], mec=GHOST["dot"], ms=7,
                label="pale: where they really ended up"),
         Patch(color=LESS, label="square less dangerous after the moves"),
         Patch(color=MORE, label="square more dangerous after the moves")]
    axs[1].legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=10.5)
    axs[1].text(0.5, -0.26, "Own goal on the left. Build match, shown not tested. The goalkeeper and attackers stay "
                "where they really were. Danger = predicted chance of a shot or box entry in the next 10 s.", fontsize=9.5,
                color=MUTED, ha="center", transform=axs[1].transAxes)
    WR.mkdir(parents=True, exist_ok=True)
    name = "fig_readme_2_panels" + ("" if layout == FIG2_LAYOUT else f"_{layout}")
    if run or (m, f) != FIG2_DEFAULT:
        out = WR / "fig2_options"
        out.mkdir(parents=True, exist_ok=True)
        name = f"fig2_{run or 'slice'}_{m}_{f}"
        fig.savefig(out / f"{name}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"{name}.png: danger {d['pa']:.3f} -> {d['p1']:.3f}, {int(d['moved'].sum())} moved")
        return
    fig.savefig(WR / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"{name}.png: {m}:{f}, danger {d['pa']:.3f} -> {d['p1']:.3f}, {int(d['moved'].sum())} moved")


HOLLOW = dict(s=68, lw=1.8)       # where a moved defender really was: a hollow blue circle (Ben, 15 Dec: "the hollow is
                                  # where they were and the solid is where the advice moves them"); s=68 so its outer
                                  # edge matches a solid dot (s=95 less its white rim; Ben 15 Dec: "the same size")


def fig2_single(m=FIG2_DEFAULT[0], f=FIG2_DEFAULT[1]):
    """README figure 2 since 15 Dec: one pitch (figures are one panel each, Cup 1.0 rule; see `fig1_bars`). The map
    after the moves (red squares, the locked look's shading; Ben 15 Dec), each defender where the advice puts them (solid;
    unmoved ones stay where they were) and, for those it moves, a line from where they really were (hollow; Ben,
    15 Dec, swapped from the first draw); the danger before and after in the title.
    Same run and numbers as `fig2_locked`, whose three-panel look stays as an option (`fig2 --panels`)."""
    d = moment2(m, f)
    L, W = d["L"], d["W"]
    fig, ax = plt.subplots(figsize=(10, 8.6))
    pitch_over(ax, L, W)
    tiles(ax, W, d["cells"], d["red1"], d["T1"], norm=d["norm"])     # the map after the moves (Ben, 15 Dec)
    P0, P1, mv = d["P0"], d["P1"], d["moved"]
    for i in np.where(mv)[0]:
        ax.plot([P0[i, 0], P1[i, 0]], [P0[i, 1] + W / 2, P1[i, 1] + W / 2], color=BLUE, lw=1.6, zorder=4)
    ax.scatter(P0[mv, 0], P0[mv, 1] + W / 2, s=HOLLOW["s"], facecolor="white", edgecolor=BLUE, lw=HOLLOW["lw"],
               zorder=5)
    bodies(ax, P1, d["A"], d["ball"], W, d["K"])
    ax.set_xlim(-2, L / 2 + X_PAST_HALF)
    ax.set_ylim(-2, W + 2)
    ax.text(0, 1.1, f"Where the defending players could have moved, in {d['tu']:.1f} s", fontsize=14,
            fontweight="bold", transform=ax.transAxes)
    ax.text(0, 1.03, f"danger {d['pa']:.1%} → {d['p1']:.1%} with the moves", fontsize=15, fontweight="bold",
            color=ATT, transform=ax.transAxes)
    h = [Line2D([], [], marker="o", ls="", color=BLUE, ms=9, label="defending player, where the advice puts them"),
         Line2D([], [], color=BLUE, lw=1.6, marker="o", mfc="white", mec=BLUE, mew=1.8, ms=7.6,
                label="where a moved player really was"),
         Line2D([], [], marker="X", ls="", color=ATT, ms=9, label="attacker"),
         Line2D([], [], marker="o", ls="", color="black", ms=6, label="ball"),
         Patch(color="#ff8787", alpha=GRADE_A, label="space the attackers can get to first after the moves (darker = more dangerous)")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0, -0.01), ncol=2, frameon=False, fontsize=10.5)
    ax.text(0, -0.2, "Own goal on the left. A build match: shown, not tested. The goalkeeper and attackers stay where "
            "they were.\nDanger = predicted chance of a shot or box entry in the next 10 s.", fontsize=9, color=MUTED,
            transform=ax.transAxes)
    WR.mkdir(parents=True, exist_ok=True)
    DOCFIG.mkdir(parents=True, exist_ok=True)               # the README's copy (output/ is gitignored)
    outs = ((WR / "fig_readme_2.png", DOCFIG / "fig_readme_2.png") if (m, f) == FIG2_DEFAULT
            else (WR / f"fig2_single_{m}_{f}.png",))        # another moment never overwrites the README copy
    for p in outs:
        fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"fig_readme_2.png (single): {m}:{f}, danger {d['pa']:.3f} -> {d['p1']:.3f}, {int(mv.sum())} moved")


# ------------------------------------------------------------------------- figure 1: same ball, different shape
# The rule (plan's decision log, 13 Dec, commit 60f0fb5, written before any number was computed): the third look's
# held-out rows (v3_test_rows.parquet) in ten groups by the ball-position baseline (deciles of p_base, ties by row
# order), each split in thirds by the moment score; pooled share followed by a shot or box entry in 10 s per third,
# 95% interval from 2,000 match bootstraps (seed 13); example pairs from group 7: a random bottom-third moment (seed
# 13) and the top-third moment of that group with the nearest ball; three pairs, Ben picks one by eye. Computed once
# on 13 Dec (output/v3/writeup/fig1_same_ball.txt); this rebuild must reproduce that file exactly or it stops.
# Ben picked pair 2 on 13 Dec ("i like pair 2").
SB_SEED, SB_GROUP, SB_NPAIRS, SB_PICK = 13, 7, 3, 2
SB_RES = WR / "fig1_same_ball.txt"
SB_LABELS = ("Mildly dangerous space", "Very dangerous space")   # Ben 14 Dec "Yes, reword": the score reads the
# darkest squares (decision log 13 Dec), so "how dangerous", not "how much"
# Second draw (plan's decision log, 14 Dec, commit 0329cb6, written before searching): same rows, groups and thirds;
# group 7; a pair = bottom- and top-third moments with balls <= 3 m and back-line heights (tp_features back_h) <= 2 m
# apart; bottom-third moments in random order (seed 13), partner = the eligible top-third moment nearest on
# sqrt(ball distance^2 + line difference^2), each top moment used once; skip no partner / no field / under 10
# defenders; six pairs. Drawn 14 Dec (output/v3/writeup/fig1_line_pairs.txt); Ben picked pair 2 on 14 Dec ("Pair 2").
# The first draw's pair 2 (ball only) is kept as an option: `fig1-same --first` -> fig_readme_1_first.png.
LP_NPAIRS, LP_BALL_M, LP_LINE_M, LP_PICK = 6, 3.0, 2.0, 2
LP_RES = WR / "fig1_line_pairs.txt"


def sb_moment(m, f, team):
    """Defending and attacking outfielders, ball, threatening cells and T at a held-out moment (no pass needed)."""
    z = np.load(SPLIT_TEST / f"{m}.npz")
    w = np.where(z["frame"] == f)[0]
    if not len(w):
        return None
    i = int(w[0])
    S = v3s.guard(*(z[k][i].astype(np.float32) for k in ("G", "L", "TA", "TB"))).astype(float)
    fz = np.load(V1 / "field" / f"{m}.npz")
    cells, L = fz["cells"], float(fz["length"])
    v = threat.value_at(np.load(V1 / "threat_V_final.npy"), cells[:, 0], cells[:, 1])
    sp = pd.read_parquet(OUT / "sp_frames.parquet", filters=[("match_id", "==", m), ("frame", "==", f)])
    r = sp[sp.team_id == team].iloc[0]
    cm = cleaning.load_clean(m)
    W = float(cm.meta["pitch_width"])
    dd = roles.directions(cm.meta)[(r.team_id, r.period)]
    lu = roles.lineup(cm.meta)
    pl = cm.players[cm.players.frame == f][["player_id", "x_s", "y_s"]].dropna().merge(
        lu[["player_id", "team_id", "is_gk"]], on="player_id")
    pl = pl[~pl.is_gk]
    xy = lambda g: np.column_stack([g.x_s.to_numpy() * dd + L / 2, g.y_s.to_numpy() * dd])
    b = cm.frames.set_index("frame").loc[f]
    return dict(L=L, W=W, D=xy(pl[pl.team_id == r.team_id]), A=xy(pl[pl.team_id == r.att_id]),
                K=keeper_at(cm, f, int(r.team_id), L),
                ball=np.array([b.ball_x * dd + L / 2, b.ball_y * dd]), cells=cells,
                red=(S >= ON_P) & (v >= ON_V), T=threat_T(S, v))


def same_ball():
    """The rule's numbers and pairs, rebuilt; the text must match the 13 Dec result file (written if absent)."""
    rows = pd.read_parquet(V3 / "v3_test_rows.parquet")
    fr = pd.read_parquet(OUT / "sp_frames.parquet", columns=["match_id", "frame", "team_id", "ball_y"])
    d = rows.merge(fr, on=["match_id", "frame", "team_id"], how="left", validate="one_to_one")
    assert len(d) == 32813 and d.ball_y.notna().all()
    d["grp"] = pd.qcut(d.p_base.rank(method="first"), 10, labels=False)
    d["third"] = d.groupby("grp").lscore.transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
    rates = lambda x: x.groupby("third").y.mean()
    head, mids = rates(d), d.match_id.unique()
    rng = np.random.default_rng(SB_SEED)
    by = {m: g for m, g in d.groupby("match_id")}
    boot = []
    for _ in range(2000):
        r = rates(pd.concat([by[m] for m in rng.choice(mids, len(mids), replace=True)]))
        boot.append((r[0], r[1], r[2], r[2] / r[0]))
    lo, hi = np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)
    per = d.groupby(["grp", "third"]).y.agg(["mean", "size"]).unstack()
    lines = [
        "README figure 1, same ball different shape: the rule in the plan's decision log (13 Dec, commit 60f0fb5),",
        "computed once on the third look's saved held-out rows (v3_test_rows.parquet). Descriptive; nothing refitted.",
        f"moments {len(d):,} in {len(mids)} held-out matches; groups = deciles of p_base; thirds of lscore within each",
        f"share followed by a shot or box entry in 10 s (pooled; 95% interval, 2,000 match bootstraps, seed {SB_SEED}):",
        f"  least dangerous space (bottom third): {head[0]:.3f} ({lo[0]:.3f}-{hi[0]:.3f})",
        f"  middle third:                         {head[1]:.3f} ({lo[1]:.3f}-{hi[1]:.3f})",
        f"  most dangerous space (top third):     {head[2]:.3f} ({lo[2]:.3f}-{hi[2]:.3f})",
        f"  top / bottom: {head[2] / head[0]:.2f}x ({lo[3]:.2f}-{hi[3]:.2f})",
        "per group (group = decile of the ball-position baseline; rate and n by third):",
        " grp  p_base range      bottom        middle        top",
    ]
    for g in range(10):
        pb = d.loc[d.grp == g, "p_base"]
        lines.append(f"  {g}   {pb.min():.4f}-{pb.max():.4f}  " + "  ".join(
            f"{per.loc[g, ('mean', t)]:.3f} ({per.loc[g, ('size', t)]:,})" for t in range(3)))
    gx = d[d.grp == SB_GROUP]
    bot, top = gx[gx.third == 0], gx[gx.third == 2]
    pairs, skipped = [], 0
    for j in np.random.default_rng(SB_SEED).permutation(len(bot)):
        a = bot.iloc[j]
        dist = np.hypot(top.ball_h - a.ball_h, top.ball_y - a.ball_y)
        b = top.iloc[int(np.argmin(dist.to_numpy()))]
        ma, mb = sb_moment(a.match_id, a.frame, a.team_id), sb_moment(b.match_id, b.frame, b.team_id)
        if ma is None or mb is None or len(ma["D"]) < 10 or len(mb["D"]) < 10:
            skipped += 1
            continue
        pairs.append((a, b, ma, mb, float(dist.min())))
        if len(pairs) == SB_NPAIRS:
            break
    lines.append(f"example group {SB_GROUP} (p_base {gx.p_base.min():.4f}-{gx.p_base.max():.4f}); pairs drawn "
                 f"(seed {SB_SEED}), skipped {skipped}:")
    for k, (a, b, *_, dist) in enumerate(pairs, 1):
        lines.append(f"  pair {k}: little space {a.match_id}:{a.frame} (danger followed: {int(a.y)}), a lot "
                     f"{b.match_id}:{b.frame} (followed: {int(b.y)}); balls {dist:.1f} m apart")
    txt = "\n".join(lines) + "\n"
    if SB_RES.exists():
        if SB_RES.read_text(encoding="utf-8") != txt:
            raise SystemExit(f"refused: the rebuild differs from the 13 Dec result file {SB_RES}")
    else:
        SB_RES.parent.mkdir(parents=True, exist_ok=True)
        SB_RES.write_text(txt, encoding="utf-8", newline="\n")
    return head, lo, hi, pairs, d


def line_pairs(d):
    """The 14 Dec second draw: pairs matched on the ball and the back-line height; the text must match the 14 Dec
    result file (written if absent). Returns [(a, b, ma, mb, ball distance, line difference)]."""
    tp = pd.read_parquet(OUT / "tp_features.parquet", columns=["match_id", "frame", "team_id", "back_h"])
    d = d.merge(tp, on=["match_id", "frame", "team_id"], how="left", validate="one_to_one")
    assert len(d) == 32813 and d.back_h.notna().all()
    g = d[d.grp == SB_GROUP]
    bot, top = g[g.third == 0].reset_index(drop=True), g[g.third == 2].reset_index(drop=True)

    def partners(a, used):
        db = np.hypot(top.ball_h - a.ball_h, top.ball_y - a.ball_y).to_numpy()
        dl = np.abs(top.back_h - a.back_h).to_numpy()
        return db, dl, (db <= LP_BALL_M) & (dl <= LP_LINE_M) & ~top.index.isin(list(used))

    n_any = sum(bool(partners(a, set())[2].any()) for a in bot.itertuples())
    pairs, used, skipped = [], set(), 0
    for j in np.random.default_rng(SB_SEED).permutation(len(bot)):
        a = bot.iloc[j]
        db, dl, ok = partners(a, used)
        if not ok.any():
            skipped += 1
            continue
        c = int(np.where(ok)[0][np.argmin(np.hypot(db, dl)[ok])])
        b = top.iloc[c]
        ma, mb = sb_moment(a.match_id, a.frame, a.team_id), sb_moment(b.match_id, b.frame, b.team_id)
        if ma is None or mb is None or len(ma["D"]) < 10 or len(mb["D"]) < 10:
            skipped += 1
            continue
        used.add(c)
        pairs.append((a, b, ma, mb, float(db[c]), float(dl[c])))
        if len(pairs) == LP_NPAIRS:
            break
    lines = [
        "README figure 1 pairs, second draw: ball and back line matched (plan's decision log, 14 Dec, commit 0329cb6).",
        f"group {SB_GROUP}: {len(bot):,} bottom-third moments, {n_any:,} with at least one partner (balls <= "
        f"{LP_BALL_M:.0f} m, back lines <= {LP_LINE_M:.0f} m apart); drawn (seed {SB_SEED}), skipped {skipped}:",
    ]
    for k, (a, b, *_, db, dl) in enumerate(pairs, 1):
        lines.append(f"  pair {k}: mild {a.match_id}:{a.frame} ({a.phase}, line {a.back_h:.1f} m, score {a.lscore:.3f},"
                     f" followed {int(a.y)}) | very {b.match_id}:{b.frame} ({b.phase}, line {b.back_h:.1f} m, score "
                     f"{b.lscore:.3f}, followed {int(b.y)}) | balls {db:.1f} m, lines {dl:.1f} m apart")
    txt = "\n".join(lines) + "\n"
    if LP_RES.exists():
        if LP_RES.read_text(encoding="utf-8") != txt:
            raise SystemExit(f"refused: the rebuild differs from the 14 Dec result file {LP_RES}")
    else:
        LP_RES.parent.mkdir(parents=True, exist_ok=True)
        LP_RES.write_text(txt, encoding="utf-8", newline="\n")
    return pairs


def fig1_bars():
    """README figure 1 since 15 Dec: the three thirds' bar chart alone. The organiser ruled on Discord (15 Dec) that
    figure rules are as in Cup 1.0, where panels (a, b, c) count as separate figures, so the README's figures are one
    panel each (Ben, 15 Dec: "Draw the panels as recommended"). Same numbers and rule as `fig1_same_ball`; the
    three-panel look with the example pair stays as an option (`fig1-same --panels`) and goes in the video."""
    head, lo, hi, pairs, d = same_ball()
    line_pairs(d)                                               # the 14 Dec pairs file is still checked on rebuild
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    ax.set_axisbelow(True)                                      # gridlines behind the bars
    ax.grid(axis="y", color="#e9ecef", lw=0.8)
    for i, c in enumerate(["#ffc9c9", "#ff8787", "#f03e3e"]):
        ax.bar(i, head[i] * 100, width=0.62, color=c)
        ax.plot([i, i], [lo[i] * 100, hi[i] * 100], color="#555555", lw=1.2, zorder=3, solid_capstyle="butt")
        ax.text(i + 0.06, hi[i] * 100 + 0.35, f"{head[i]:.1%}", ha="center", fontsize=15, fontweight="bold",
                color=INK)
    ax.set_xticks(range(3), ["mild", "in between", "very"], fontsize=11.5)
    ax.set_xlabel("how dangerous the space the defending shape left the attackers", fontsize=11, color=MUTED)
    ax.set_yticks([0, 5, 10, 15], ["0%", "5%", "10%", "15%"], fontsize=9.5, color=MUTED)
    ax.set_ylim(0, 15.5)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(length=0)
    ax.text(0, 1.13, "How often a shot or box entry followed within 10 s", fontsize=14, fontweight="bold",
            transform=ax.transAxes)
    ax.text(0, 1.035, f"{32813:,} moments in the 14 test matches, each compared only with moments where the ball's\n"
            "position and the block gave a similar chance of danger", fontsize=10, color=MUTED,
            transform=ax.transAxes)
    ax.text(0, -0.2, "Grey lines: 95% intervals (2,000 resamples of the matches).", fontsize=9, color=MUTED,
            transform=ax.transAxes)
    WR.mkdir(parents=True, exist_ok=True)
    DOCFIG.mkdir(parents=True, exist_ok=True)                   # the README's copy (output/ is gitignored)
    for p in (WR / "fig_readme_1.png", DOCFIG / "fig_readme_1.png"):
        fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"fig_readme_1.png (bars): {head[0]:.3f} / {head[1]:.3f} / {head[2]:.3f}")


def fig1_same_ball(first=False, dashed=False):
    """The three-panel figure 1 (README figure 1 from 13 to 15 Dec; now an option, `fig1-same --panels`, for the
    video): two held-out moments with the ball and the back line in the same place (Ben's pair, second draw), and the
    three thirds. Earlier looks kept as options: `first`, the first draw's pair (ball only); `dashed`, Ben's pair with
    each back line dashed (dropped 14 Dec, Ben: "don't draw the backine height line")."""
    head, lo, hi, pairs, d = same_ball()
    if first:
        a, b, ma, mb, dist = pairs[SB_PICK - 1]
        lines, sub, name = None, "ball in the same place", "fig_readme_1_first.png"
    else:
        a, b, ma, mb, dist, dl = line_pairs(d)[LP_PICK - 1]
        sub = "ball and back line in a similar place"
        lines, name = ((a.back_h, b.back_h), "fig_readme_1_lines.png") if dashed else (None, "fig_readme_1_panels.png")
    on = np.r_[ma["T"][ma["red"]], mb["T"][mb["red"]]]
    norm = plt.Normalize(on.min(), on.max())                    # one red scale for both pitches
    fig, axs = plt.subplots(1, 3, figsize=(18, 6.8), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
    for k, (ax, mo, lab) in enumerate(zip(axs, (ma, mb), SB_LABELS)):
        pitch_over(ax, mo["L"], mo["W"])
        tiles(ax, mo["W"], mo["cells"], mo["red"], mo["T"], norm=norm)
        if lines:
            ax.plot([lines[k]] * 2, [0, mo["W"]], color=BLUE, ls="--", lw=1.2, alpha=0.6, zorder=2.6)
        bodies(ax, mo["D"], mo["A"], mo["ball"], mo["W"], mo["K"])
        ax.set_xlim(-2, mo["L"] / 2 + X_PAST_HALF)
        ax.set_ylim(-2, mo["W"] + 2)
        ax.set_title(lab + "\n", fontsize=13, loc="left", fontweight="bold")
        ax.text(0, 1.01, sub, transform=ax.transAxes, fontsize=11, color=MUTED)
    ax = axs[2]
    ax.set_axisbelow(True)                                      # gridlines behind the bars
    ax.grid(axis="y", color="#e9ecef", lw=0.8)
    for i, c in enumerate(["#ffc9c9", "#ff8787", "#f03e3e"]):
        ax.bar(i, head[i] * 100, width=0.62, color=c)
        ax.text(i, head[i] * 100 + 0.4, f"{head[i]:.1%}", ha="center", fontsize=15, fontweight="bold", color=INK)
    ax.set_xticks(range(3), ["mild", "in between", "very"], fontsize=11)
    ax.set_xlabel("how dangerous the space the shape left the attackers", fontsize=10.5, color=MUTED)
    ax.set_yticks([0, 5, 10, 15], ["0%", "5%", "10%", "15%"], fontsize=9, color=MUTED)
    ax.set_ylim(0, 15)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(length=0)
    ax.set_title("How often a shot or box entry\nfollowed within 10 s\n", fontsize=12.5, loc="left", fontweight="bold")
    axs[0].text(0, 1.27, "Same ball, different shape", fontsize=17, fontweight="bold", transform=axs[0].transAxes)
    # 15 Dec (goal review of the README): the bars compare moments within groups of similar ball position and block,
    # not of similar back line, so the top line says what the bars do; the pair's own subtitles stay (true for it)
    axs[0].text(0, 1.155, "Comparing only moments where the ball's position and the block gave a similar chance of "
                "danger,\nthe more dangerous the space the defending shape leaves, the more often danger follows. "
                "14 test matches.", fontsize=11, color=INK, transform=axs[0].transAxes)
    leg = [Line2D([], [], marker="o", ls="", color=BLUE, ms=9, label="defending player"),
           Line2D([], [], marker="X", ls="", color=ATT, ms=9, label="attacker"),
           Line2D([], [], marker="o", ls="", color="black", ms=6, label="ball")]
    if lines:
        leg.append(Line2D([], [], color=BLUE, ls="--", lw=1.2, alpha=0.6, label="back-line height"))
    leg.append(Patch(color="#ff8787", alpha=GRADE_A,
                     label="space the attackers can get to first (darker = more dangerous)"))
    axs[1].legend(handles=leg, loc="upper center", bbox_to_anchor=(0, -0.02), ncol=4 if len(leg) == 4 else 3,
                  frameon=False, fontsize=10)              # five entries: two rows, clear of the bar chart
    axs[2].text(0, -0.2, f"Own goal on the left. {32813:,} moments in the 14 test matches, compared within ten groups\n"
                f"of similar ball position and block; 95% intervals {lo[0]:.1%}-{hi[0]:.1%}, {lo[1]:.1%}-{hi[1]:.1%}, "
                f"{lo[2]:.1%}-{hi[2]:.1%}.", fontsize=8.5, color=MUTED, transform=axs[2].transAxes)
    WR.mkdir(parents=True, exist_ok=True)
    fig.savefig(WR / name, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"{name}: {a.match_id}:{a.frame} vs {b.match_id}:{b.frame} (balls {dist:.1f} m apart); "
          f"{head[0]:.3f} / {head[1]:.3f} / {head[2]:.3f}")


def mf(s):
    a, b = s.split(":")
    return int(a), int(b)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "fig2"
    if cmd == "fig1-same":
        if any(a in sys.argv for a in ("--panels", "--first", "--lines")):
            fig1_same_ball(first="--first" in sys.argv, dashed="--lines" in sys.argv)
        else:
            fig1_bars()
    elif cmd == "fig1-candidates":
        fig1_candidates()
    elif cmd == "fig1":
        import json
        assert {k: json.loads((V3 / "v3_pick.json").read_text())[k] for k in PICK} == PICK
        fig1(*mf(sys.argv[2]))
    elif cmd == "fig2":
        args = [a for a in sys.argv[2:] if not a.startswith("--")]
        mo = mf(args[0]) if args else FIG2_DEFAULT
        if "--old" in sys.argv:          # earlier looks, kept as options (memory: visual variants as options)
            fig2(*mo, shade="pale" if "--pale" in sys.argv else "tone", trade="--trade" in sys.argv)
        elif not any(a.startswith(("--panels", "--layout=", "--run=")) for a in sys.argv):
            fig2_single(*mo)             # the README's figure 2 since 15 Dec
        else:
            lay = next((a[9:] for a in sys.argv if a.startswith("--layout=")), FIG2_LAYOUT)
            run = next((a[6:] for a in sys.argv if a.startswith("--run=")), "")
            fig2_locked(*mo, layout=lay, run=run)
    elif cmd == "fig2-options":      # every eligible moment (plan's decision log, 14 Dec), with the table
        fig2_options()
    elif cmd == "fig2-zones":        # where Figure 2's moves change the danger (decision log, 14 Dec)
        args = [a for a in sys.argv[2:] if not a.startswith("--")]
        fig2_zones(*(mf(args[0]) if args else FIG2_DEFAULT))
    else:
        raise SystemExit(__doc__)
