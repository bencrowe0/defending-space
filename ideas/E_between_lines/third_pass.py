"""Exploration (idea E, third pass, 23 Nov 2026): the holes inside the block. Which triangles between neighbouring
defenders does the ball get into, and how do a hole's size and its distance from the ball change that?

Ben's question (23 Nov): shapes inside the hull, and whether holes should be kept small on the ball side without
collapsing width and length. The triangles (Delaunay triangulation of the 10 outfield defenders) tile the hull, so
with width and length held the total hole area is fixed and only its share-out can change. This pass measures the
entry rates a later optimiser would need; it doesn't optimise.

Definitions were fixed before results were looked at: exploration.md, "Third pass definitions: triangles". In short:
moments twice a second in settled block phases with exactly 10 outfield defenders and a ball position; per triangle:
area, longest edge, smallest angle, centroid depth, edge or interior, distance from the ball, attackers inside, all
three defenders seen; entry = a reception within 2 s inside the triangle formed by the same three defenders at the
reception frame; danger = project xG within 10 s after it.

Run from the project folder:  python ideas/E_between_lines/third_pass.py [--rebuild]
Per-match tables cache to ideas/E_between_lines/output/cache/ (tri_*, mom_*, and pos_*: every moment's defenders,
attackers and ball, for the shape optimiser); figures and tables to output/. Geometry: ac2.shape.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from matplotlib.colors import LinearSegmentedColormap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from ac2 import cleaning, data, roles, shape, xg

OUT = Path(__file__).resolve().parent / "output"
CACHE = OUT / "cache"
STEP = 5
ENTRY_WINDOW = 20      # frames: 2 s
SWITCH_WINDOW = 50     # frames: 5 s
SWITCH_DIST = 25.0     # m from the ball's position at the moment
BALL_SIDE = 15.0       # m: triangles this close to the ball count as ball-side
BLOCKS = ["high_block", "medium_block", "low_block"]
LABELS = {"high_block": "High block", "medium_block": "Medium block", "low_block": "Low block"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIST_COLOURS = {"0-5 m": "#2a78d6", "5-15 m": "#eb6834", "15-25 m": "#1baf7a", "25 m+": "#eda100"}
AREA_EDGES = [0, 25, 50, 75, 100, 150, 1e9]
AREA_LABELS = ["<25", "25-50", "50-75", "75-100", "100-150", "150+"]
DIST_EDGES = [-0.1, 5, 15, 25, 1e9]
DIST_LABELS = list(DIST_COLOURS)
N_BOOT = 500
SEED = 0


# ------------------------------------------------------------------------------------------------ build per match
def build_match(mid: int, shots: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    m = cleaning.load_clean(mid)
    meta = m.meta
    length = float(meta["pitch_length"])
    dirs = roles.directions(meta)
    home, away = int(meta["home_team"]["id"]), int(meta["away_team"]["id"])
    other = {home: away, away: home}

    f = roles.match_frames(mid, m).sort_values(["frame", "team_id", "player_id"]).reset_index(drop=True)
    fr = f.frame.to_numpy()
    starts = {int(k): (int(a), int(b)) for k, a, b in zip(*np.unique(fr, return_index=True),
                                                         np.r_[np.unique(fr, return_index=True)[1][1:], len(fr)])}
    team, pid, x, y = f.team_id.to_numpy(), f.player_id.to_numpy(), f.x.to_numpy(), f.y.to_numpy()
    det, inposs, phase = f.detected.to_numpy(), f.in_poss.to_numpy(), f.phase.to_numpy()
    balls = m.frames.set_index("frame")[["ball_x", "ball_y"]]

    def defenders(frame: int, d_team: int):
        a, b = starts.get(frame, (0, 0))
        s = slice(a, b)
        k = team[s] == d_team
        return pid[s][k], np.c_[x[s][k] + length / 2, y[s][k]], det[s][k], phase[s][k], inposs[s][k]

    def attackers(frame: int, d_team: int):
        a, b = starts.get(frame, (0, 0))
        s = slice(a, b)
        k = team[s] != d_team
        return np.c_[-x[s][k] + length / 2, -y[s][k]]   # attacking team's frame turned into the defenders'

    # receptions by either team, in the defending team's frame, with xG within 10 s after each
    rec = shape.receptions(m, other, dirs, length, shots[shots.match_id == mid])
    rec_by_def = {t: g.sort_values("frame_start") for t, g in rec.groupby("def_team")}

    tri_rows, mom_rows, pos_rows = [], [], []
    for frame in sorted(k for k in starts if k % STEP == 0):
        a, b = starts[frame]
        for d_team in (home, away):
            ids, P, seen, ph, ip = defenders(frame, d_team)
            if len(ids) != 10 or ip.any() or ph[0] not in BLOCKS:
                continue
            if frame not in balls.index or pd.isna(balls.loc[frame, "ball_x"]):
                continue
            per = int(f.period.iat[a])
            dsg = dirs[(d_team, per)]
            ball = np.array([balls.loc[frame, "ball_x"] * dsg + length / 2, balls.loc[frame, "ball_y"] * dsg])
            att = attackers(frame, d_team)
            tr = shape.triangles(P, ball, att)
            if tr is None:      # qhull can't triangulate (collinear players)
                continue
            S, T, area, dball = tr["simplices"], tr["T"], tr["area"], tr["d_ball"]
            hull_area = area.sum()
            trio = np.sort(ids[S], axis=1)

            # entries: receptions by the attacking team in the next 2 s, inside the same trio's triangle then
            entry = np.zeros(len(S), bool)
            entry_xg = np.zeros(len(S))
            entry_ev = np.full(len(S), None, dtype=object)
            r = rec_by_def.get(d_team)
            any_entry, switch, switch_xg = False, False, 0.0
            if r is not None:
                fs = r.frame_start.to_numpy()
                lo, hi = np.searchsorted(fs, frame, side="right"), np.searchsorted(fs, frame + SWITCH_WINDOW, side="right")
                for e in r.iloc[lo:hi].itertuples():
                    if not switch and np.hypot(e.rh - ball[0], e.ry - ball[1]) >= SWITCH_DIST:
                        switch, switch_xg = True, e.xg10     # the first far reception's 10 s xG
                    if e.frame_start > frame + ENTRY_WINDOW:
                        continue
                    ids2, P2, *_ = defenders(int(e.frame_start), d_team)
                    pos = dict(zip(ids2, P2))
                    ok = np.array([all(p_ in pos for p_ in t_) for t_ in trio])
                    if not ok.any():
                        continue
                    T2 = np.zeros_like(T)
                    T2[ok] = np.array([[pos[p_] for p_ in t_] for t_ in trio[ok]])
                    hit = ok & shape.inside(T2, np.array([[e.rh, e.ry]]))[:, 0]
                    if hit.any():
                        any_entry = True
                        entry |= hit
                        entry_xg[hit] = np.maximum(entry_xg[hit], e.xg10)
                        entry_ev[hit & (entry_ev == None)] = e.event_id  # noqa: E711
            seen3 = seen[S].all(axis=1)
            tri_rows.append(pd.DataFrame({
                "match_id": mid, "frame": frame, "def_team": d_team, "phase": ph[0], "period": per,
                "p1": trio[:, 0], "p2": trio[:, 1], "p3": trio[:, 2], "area": area, "long_edge": tr["long_edge"],
                "min_angle": tr["min_angle"], "cx": tr["cx"], "cy": tr["cy"], "on_hull": tr["on_hull"],
                "d_ball": dball, "n_att_in": tr["n_att_in"], "seen3": seen3, "entry": entry, "entry_xg": entry_xg, "entry_ev": entry_ev}))
            mom_rows.append({"match_id": mid, "frame": frame, "def_team": d_team, "phase": ph[0], "period": per,
                             "hull_area": hull_area, "ball_h": ball[0], "ball_y": ball[1],
                             "ballside_area": area[dball <= BALL_SIDE].sum(), "n_tri": len(S),
                             "all_seen": bool(seen.all()), "entry_any": any_entry, "switch": switch,
                             "switch_xg": switch_xg})
            n_a = len(att)
            pos_rows.append(pd.DataFrame({
                "match_id": mid, "frame": frame, "def_team": d_team,
                "side": ["def"] * 10 + ["att"] * n_a + ["ball"],
                "player_id": np.r_[ids, np.full(n_a + 1, -1)].astype("int64"),
                "h": np.r_[P[:, 0], att[:, 0] if n_a else [], ball[0]],
                "y": np.r_[P[:, 1], att[:, 1] if n_a else [], ball[1]],
                "seen": np.r_[seen, np.ones(n_a + 1, bool)]}))
    return (pd.concat(tri_rows, ignore_index=True), pd.DataFrame(mom_rows),
            pd.concat(pos_rows, ignore_index=True))


def build(rebuild: bool, only=None):
    CACHE.mkdir(parents=True, exist_ok=True)
    shots = xg.shots_with_xg()
    tris, moms = [], []
    ids = data.matches().match_id.tolist() if only is None else only
    for i, mid in enumerate(ids, 1):
        pt, pm, pp = (CACHE / f"{k}_{mid}.parquet" for k in ("tri", "mom", "pos"))
        if rebuild or not (pt.exists() and pm.exists() and pp.exists()):
            print(f"[{i}/{len(ids)}] building {mid}", flush=True)
            t, mo, po = build_match(mid, shots)
            t.to_parquet(pt)
            mo.to_parquet(pm)
            po.to_parquet(pp)
        tris.append(pd.read_parquet(pt))
        moms.append(pd.read_parquet(pm))
    return pd.concat(tris, ignore_index=True), pd.concat(moms, ignore_index=True)


# ------------------------------------------------------------------------------------------------ analysis
def boot_w(matches, n, rng):
    idx = rng.integers(0, len(matches), size=(n, len(matches)))
    w = np.zeros((n, len(matches)))
    for b in range(n):
        np.add.at(w[b], idx[b], 1)
    return w


def binned_rate(t: pd.DataFrame, by: list[str], rng) -> pd.DataFrame:
    """Entry rate per group with a 90% match bootstrap."""
    matches = np.sort(t.match_id.unique())
    g = t.groupby(by + ["match_id"], observed=True).entry.agg(["sum", "size"]).reset_index()
    w = boot_w(matches, N_BOOT, rng)
    rows = []
    for key, d in g.groupby(by, observed=True):
        s = d.set_index("match_id")[["sum", "size"]].reindex(matches).fillna(0)
        bs, bn = w @ s["sum"].to_numpy(), w @ s["size"].to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            br = bs / bn
        key = key if isinstance(key, tuple) else (key,)
        rows.append(dict(zip(by, key), n=int(s["size"].sum()), entries=int(s["sum"].sum()),
                         rate=s["sum"].sum() / s["size"].sum(), lo=np.nanquantile(br, 0.05),
                         hi=np.nanquantile(br, 0.95)))
    return pd.DataFrame(rows)


def lomo_gain(t: pd.DataFrame) -> pd.DataFrame:
    """Leave-one-match-out log loss: position only vs position + size (+ attackers inside)."""
    t = t.assign(log_area=np.log(t.area.clip(lower=1)), att_in=(t.n_att_in > 0).astype(int),
                 edge=t.on_hull.astype(int))
    base = ["d_ball", "cx"]
    specs = {
        "position (distance to ball, depth, edge, phase)": (base, ["edge"]),
        "+ size (log area)": (base + ["log_area"], ["edge"]),
        "+ size + attacker inside": (base + ["log_area"], ["edge", "att_in"]),
    }
    rows = []
    y = t.entry.to_numpy().astype(int)
    for name, (spl, plain) in specs.items():
        ct = ColumnTransformer([("s", SplineTransformer(n_knots=5, degree=3), spl),
                                ("p", "passthrough", plain),
                                ("ph", OneHotEncoder(drop="first"), ["phase"])])
        losses = []
        for mid in t.match_id.unique():
            tr, te = t.match_id != mid, t.match_id == mid
            model = make_pipeline(ct, LogisticRegression(C=10.0, max_iter=500))
            model.fit(t[tr], y[tr])
            losses.append((te.sum(), log_loss(y[te], model.predict_proba(t[te])[:, 1], labels=[0, 1])))
        n = sum(a for a, _ in losses)
        rows.append({"model": name, "lomo_log_loss": sum(a * b for a, b in losses) / n})
    out = pd.DataFrame(rows)
    p0 = t.entry.mean()
    null = -(p0 * np.log(p0) + (1 - p0) * np.log(1 - p0))
    out["gain_vs_null_%"] = (1 - out.lomo_log_loss / null) * 100
    out["gain_vs_position_%"] = (1 - out.lomo_log_loss / out.lomo_log_loss.iloc[0]) * 100
    return out


def glm_curves(t: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Logistic GLM (statsmodels, match-clustered errors) for the partial effect of size at fixed distances."""
    d = t.assign(log_area=np.log(t.area.clip(lower=1)), att_in=(t.n_att_in > 0).astype(int),
                 edge=t.on_hull.astype(int), entry_i=t.entry.astype(int))
    fit = smf.glm("entry_i ~ bs(d_ball, df=4) + bs(cx, df=3) + log_area + log_area:edge + edge + att_in + C(phase)",
                  data=d, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": d.match_id})
    grid = []
    for ph in BLOCKS:
        cx = d[d.phase == ph].cx.median()
        for db in (0.0, 10.0, 20.0):
            for a in np.linspace(10, 200, 40):
                grid.append({"phase": ph, "d_ball": db, "cx": cx, "log_area": np.log(a), "area": a, "edge": 0,
                             "att_in": 0})
    g = pd.DataFrame(grid)
    g["p"] = fit.predict(g)
    return g, fit.summary().as_text()


MAX_EDGES = [0, 50, 75, 100, 150, 1e9]
MAX_MIDS = [40, 62.5, 87.5, 125, 175]


def moment_tradeoff(mo: pd.DataFrame, t: pd.DataFrame, rng) -> pd.DataFrame:
    """Changed after the first look (23 Nov): the planned ball-side share mostly tracked where the ball was (with the
    ball's distance to the hull held, it barely moved entries). So: moments with the ball inside the hull or within
    5 m of it, binned by the biggest hole within 10 m of the ball, against an entry anywhere within 2 s and a
    far-side reception within 5 s."""
    k = ["match_id", "frame", "def_team"]
    g = t.groupby(k).d_ball.min().rename("ball_to_hull")
    near = t[t.d_ball <= 10].groupby(k).area.max().rename("max_near")
    mo = mo.join(g, on=k).join(near, on=k)
    mo = mo[(mo.ball_to_hull <= 5) & mo.max_near.notna()].copy()
    mo["b"] = pd.cut(mo.max_near, MAX_EDGES, labels=False)
    rows = []
    for ph in BLOCKS:
        d = mo[mo.phase == ph]
        for outcome in ("entry_any", "switch"):
            r = binned_rate(d.rename(columns={outcome: "entry"}).assign(entry=lambda z: z.entry.astype(int)),
                            ["b"], rng)
            r["max_mid"] = [MAX_MIDS[int(b)] for b in r.b]
            r["phase"], r["outcome"] = ph, outcome
            rows.append(r)
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------------------------------------ figures
def style(ax):
    ax.set_axisbelow(True)   # gridlines behind bars and lines (Ben, 23 Nov)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)


def fig_heat(heat: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), dpi=150)
    vmax = heat.rate.max() * 100
    for ax, ph in zip(axes, BLOCKS):
        h = heat[heat.phase == ph].pivot(index="dist", columns="area_bin", values="rate").reindex(
            index=DIST_LABELS, columns=AREA_LABELS) * 100
        n = heat[heat.phase == ph].pivot(index="dist", columns="area_bin", values="n").reindex(
            index=DIST_LABELS, columns=AREA_LABELS)
        ax.imshow(h.to_numpy(), cmap=BLUE, vmin=0, vmax=vmax, aspect="auto")
        for i in range(h.shape[0]):
            for j in range(h.shape[1]):
                v, nn = h.iat[i, j], n.iat[i, j]
                if pd.notna(v):
                    ax.text(j, i, f"{v:.1f}%\n{nn / 1000:.0f}k" if nn >= 1000 else f"{v:.1f}%\n{nn:.0f}",
                            ha="center", va="center", fontsize=6.5, color=INK if v < vmax * 0.6 else "white")
        ax.set_xticks(range(len(AREA_LABELS)), AREA_LABELS, fontsize=7.5)
        ax.set_yticks(range(len(DIST_LABELS)), DIST_LABELS, fontsize=7.5)
        ax.set_xlabel("Triangle area (m²)", fontsize=8.5, color=INK2)
        ax.set_title(LABELS[ph], loc="left", fontsize=10, color=INK)
        ax.tick_params(colors=INK2)
    axes[0].set_ylabel("Ball's distance from the triangle", fontsize=8.5, color=INK2)
    fig.suptitle("Chance the ball is received inside a hole within 2 s: near the ball, bigger holes get used more",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, "Each cell: share of triangle-moments entered (a reception inside the triangle of the same "
             "three defenders within 2 s), then the number of triangle-moments. 20 matches, settled blocks.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(OUT / "fig5_entry_heat.png")
    plt.close(fig)


def fig_size(curves: pd.DataFrame, raw: pd.DataFrame, raw_seen: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), dpi=150, sharey=True)
    for ax, ph in zip(axes, BLOCKS):
        for dist, col in zip(DIST_LABELS[:3], list(DIST_COLOURS.values())[:3]):
            r = raw[(raw.phase == ph) & (raw.dist == dist)].sort_values("area_mid")
            ax.fill_between(r.area_mid, r.lo * 100, r.hi * 100, color=col, alpha=0.15, linewidth=0)
            ax.plot(r.area_mid, r.rate * 100, color=col, linewidth=2, marker="o", markersize=4,
                    label=f"Ball {dist} away")
            s = raw_seen[(raw_seen.phase == ph) & (raw_seen.dist == dist)].sort_values("area_mid")
            s = s[s.n >= 300]
            ax.plot(s.area_mid, s.rate * 100, color=col, linewidth=1, linestyle="--")
        ax.set_title(LABELS[ph], loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Triangle area (m², bin middle)", fontsize=8.5, color=INK2)
        style(ax)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Entered within 2 s (%)", fontsize=8.5, color=INK2)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Hole size matters most right next to the ball", x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, "Solid: all triangles, 90% match bootstrap bands. Dashed: triangles whose three defenders "
             "were all seen (bins with 300+ triangle-moments). 20 matches, settled blocks.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(OUT / "fig6_size_by_distance.png")
    plt.close(fig)


def fig_tradeoff(tr: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), dpi=150, sharey=True)
    cols = {"entry_any": ("#2a78d6", "Ball received inside a hole within 2 s"),
            "switch": ("#eb6834", "Reception 25 m+ from the ball within 5 s")}
    for ax, ph in zip(axes, BLOCKS):
        for oc, (col, lab) in cols.items():
            r = tr[(tr.phase == ph) & (tr.outcome == oc) & (tr.n >= 100)].sort_values("max_mid")
            ax.fill_between(r.max_mid, r.lo * 100, r.hi * 100, color=col, alpha=0.15, linewidth=0)
            ax.plot(r.max_mid, r.rate * 100, color=col, linewidth=2, marker="o", markersize=4, label=lab)
        ax.set_title(LABELS[ph], loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Biggest hole within 10 m of the ball (m², bin middle)", fontsize=8.5, color=INK2)
        style(ax)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Share of moments (%)", fontsize=8.5, color=INK2)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Closing the biggest hole next to the ball cuts entries about 3x; switches to the far side rise only a little",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, "Moments with the ball inside the block's outline or within 5 m of it. Bins under 100 moments "
             "dropped. Bands: 90% match bootstrap. Descriptive: the attack also moves the ball towards open space.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(OUT / "fig7_ballside_share.png")
    plt.close(fig)


def fig_danger(dg: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), dpi=150)
    for ax, ph in zip(axes, BLOCKS):
        r = dg[dg.phase == ph]
        xs = np.arange(len(r))
        ax.bar(xs, r.xg_per100, color="#2a78d6", width=0.7)
        for x_, y_, n_ in zip(xs, r.xg_per100, r.entries):
            ax.text(x_, y_, f"{y_:.1f}\n{n_:,}", ha="center", va="bottom", fontsize=6.5, color=INK2)
        ax.set_xticks(xs, r.depth.astype(str), fontsize=7.5)
        ax.set_xlabel("Hole's depth: centroid from own goal line (m)", fontsize=8.5, color=INK2)
        ax.set_title(LABELS[ph], loc="left", fontsize=10, color=INK)
        style(ax)
        ax.margins(y=0.2)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("xG within 10 s per 100 entries", fontsize=8.5, color=INK2)
    fig.suptitle("What an entry costs: deeper holes are where it turns into chances (each panel its own scale)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, "Entries counted once per reception (deduplicated across the moments before it). Labels: "
             "xG per 100, then entries. Project xG (ac2.xg).", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(OUT / "fig8_danger_by_depth.png")
    plt.close(fig)


def main():
    t, mo = build("--rebuild" in sys.argv)
    rng = np.random.default_rng(SEED)
    t = t[t.phase.isin(BLOCKS)].copy()
    t["area_bin"] = pd.cut(t.area, AREA_EDGES, labels=AREA_LABELS, right=False)
    t["dist"] = pd.cut(t.d_ball, DIST_EDGES, labels=DIST_LABELS)
    print(f"{len(mo):,} moments, {len(t):,} triangle-moments, entry rate {t.entry.mean():.2%}; "
          f"moments with an entry {mo.entry_any.mean():.1%}; median hull {mo.hull_area.median():.0f} m², "
          f"median triangles {mo.n_tri.median():.0f}")
    print("triangle area quantiles:", t.area.quantile([.1, .25, .5, .75, .9]).round(0).to_dict())

    heat = binned_rate(t, ["phase", "dist", "area_bin"], rng)
    heat.to_csv(OUT / "e3_entry_heat.csv", index=False)
    mids = dict(zip(AREA_LABELS, [12.5, 37.5, 62.5, 87.5, 125, 175]))
    raw = heat.assign(area_mid=heat.area_bin.map(mids).astype(float))
    raw_seen = binned_rate(t[t.seen3], ["phase", "dist", "area_bin"], rng)
    raw_seen = raw_seen.assign(area_mid=raw_seen.area_bin.map(mids).astype(float))
    raw_seen.to_csv(OUT / "e3_entry_heat_seen.csv", index=False)

    gain = lomo_gain(t)
    gain.to_csv(OUT / "e3_lomo.csv", index=False)
    curves, summary = glm_curves(t)
    curves.to_csv(OUT / "e3_glm_curves.csv", index=False)
    (OUT / "e3_glm_summary.txt").write_text(summary, encoding="utf-8", newline="\n")

    # danger per entry, one row per entering reception (the triangle-moment closest before it)
    ent = t[t.entry].sort_values("frame").drop_duplicates(["match_id", "entry_ev"], keep="last")
    ent = ent.assign(depth=pd.cut(ent.cx, [0, 20, 30, 40, 55, 110], right=False))
    dg = ent.groupby(["phase", "depth"], observed=True).agg(entries=("entry_xg", "size"),
                                                            xg_per100=("entry_xg", "mean")).reset_index()
    dg["xg_per100"] *= 100
    dg.to_csv(OUT / "e3_danger_by_depth.csv", index=False)

    tr = moment_tradeoff(mo, t, rng)
    tr.to_csv(OUT / "e3_ballside_tradeoff.csv", index=False)

    pd.set_option("display.width", 220)
    print("\nEntry rate (%) by distance x area:")
    print((heat.pivot_table(index=["phase", "dist"], columns="area_bin", values="rate", observed=True) * 100)
          .round(2).to_string())
    print("\nSeen-only entry rate (%):")
    print((raw_seen.pivot_table(index=["phase", "dist"], columns="area_bin", values="rate", observed=True) * 100)
          .round(2).to_string())
    print("\nLeave-one-match-out:")
    print(gain.round(4).to_string(index=False))
    print("\nGLM partial effect (edge=0, no attacker inside), entry %:")
    print((curves.assign(p=curves.p * 100).pivot_table(index=["phase", "d_ball"], columns="area", values="p")
           .iloc[:, [0, 4, 8, 16, 24, 39]]).round(2).to_string())
    print("\nDanger by depth:")
    print(dg.round(2).to_string(index=False))
    print("\nBall-side share trade-off:")
    print(tr[["phase", "outcome", "b", "max_mid", "n", "rate", "lo", "hi"]].round(3).to_string(index=False))

    fig_heat(heat)
    fig_size(raw, raw, raw_seen)
    fig_tradeoff(tr)
    fig_danger(dg)
    print("wrote figures to", OUT)


if __name__ == "__main__":
    main()
