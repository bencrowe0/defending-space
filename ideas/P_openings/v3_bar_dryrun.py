"""Idea P, v3: the positioning bar (design doc V3-6) dry-run on the DESIGN matches (plan decision log 8 Dec, rule set
before any result). The 14 test matches are not read.

V3-6 asks: when defenders actually moved the way the model recommends in the next 0.7 s, was danger in 10 s lower?
Here, for a random sample of design moments: the unit-variant optimiser (as `v3_position.py unit`: cap on, speeds
held, back line a unit, retreat allowed) gives the advice (key moves at the default level); each key-moved defender's
actual 0.7 s displacement is compared with his recommended move (cosine); a moment is "followed" if the mean cosine
is > 0. Then shot or box entry in 10 s ~ ball position + phase + v3 score + followed, match-clustered.

Solver and constraints are idea E's `optimise_moment` (credit: Amar Shah's Analytics Cup 1.0 winner, via idea E).

    python ideas/P_openings/v3_bar_dryrun.py [--n 1000] [--workers 10]
        -> output/v3/v3_bar_dryrun.txt, .parquet, fig_v3_bar_dryrun.png   (a run with --n other than 1000 writes
           *_n<n>.* so a smaller run can't overwrite the real one; a smaller draw is the 1,000's first n)
    --variant score_run_regain: option B's objective (decision log 10 Dec); rows also carry the danger and regain
        sides at the best shape and the moment's stored threat score `ls_stored` (for C's advice line)
    python ideas/P_openings/v3_bar_dryrun.py report     -> refit and redraw from the saved parquet
    --level rule: the advice is the move rule (decision log 10 Dec: 10 single-start runs, made = leave-one-out >= 2%
        and near-optimal runs agree, cosine >= 0.8, plus "keeps the shape" moves) instead of a key-move level;
        outputs get "_rule" (e.g. v3_bar_dryrun_score_rule.*). About 2.5x the run time (10 runs instead of 4 starts).
    --variant score_regain_anchor --level rule (task 18, decision log 11 Dec): the anchored reach; rows also carry the
        start (time on the ball, start frame, typical reach) and the back line's depth change from the start, real
        (start -> the moment) and advised (start -> the rule's shape), for v3_drop_compare.py anchor.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread per worker: 8 workers x
    os.environ.setdefault(_v, "1")                                         # many BLAS threads ran ~5x slower (8 Dec)
import numpy as np                                                         # noqa: E402
import pandas as pd

HERE = Path(__file__).resolve().parent
V1 = HERE / "output" / "v1"
V3 = HERE / "output" / "v3"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "J_step_or_drop"))

N, SEED, CHUNK = 1000, 0, 20
VARIANT = "unit"
LEVEL = "default"
G = {}


def init(grid, pk, reach, rise_lo, variant="unit", level="default"):
    """Worker set-up: the danger model, v1 coefficients, E's optimiser, roles (loaded once per process); the
    variant and level are passed in because spawned workers re-import this module with the defaults."""
    global VARIANT, LEVEL
    VARIANT, LEVEL = variant, level
    import v3_position as vp
    vp.low_priority()
    from ac2 import roles
    with open(V3 / "v3_danger_model.pkl", "rb") as fh:
        fit = pickle.load(fh)
    G.update(vp=vp, E=vp.load_e(), model=fit["model"], grid=grid, pk=pk, reach=reach, rise_lo=rise_lo,
             coef_c=json.loads((V1 / "threat_C_coef.json").read_text(encoding="utf-8")),
             coef_s=json.loads((V1 / "threat_S_coef.json").read_text(encoding="utf-8")),
             rt=roles.role_table()[vp.RT_COLS], regain=vp.regain_of(variant),
             tab={int(w): v for w, v in json.loads(vp.REACH_TABLE.read_text(encoding="utf-8"))["p75"].items()}
             if variant in vp.ANCHOR_VARIANTS else None)


def run_chunk(chunk):
    """Optimise each moment of one match's chunk; return advice and what the key movers actually did."""
    import threat_field as tfd
    from build_responses import match_players
    vp, E, model = G["vp"], G["E"], G["model"]
    m = int(chunk.match_id.iloc[0])
    f, *_ = match_players(m, G["rt"])
    pos = f.set_index(["frame", "player_id"])[["h", "y"]]
    mos = {(mo["frame"], mo["team_id"]): mo for mo in tfd.moments(m, chunk[["frame", "team_id", "att_id", "period"]])}
    out = []
    for r in chunk.itertuples():
        t1 = time.time()
        mo = mos.get((int(r.frame), int(r.team_id)))
        if mo is None:
            out.append({"match_id": m, "frame": r.frame, "team_id": r.team_id, "status": "no moment"})
            continue
        fm = f[f.frame == r.frame]
        ob = vp.moment_objective(r, mo, fm, model, G["grid"], G["pk"], G["coef_c"], G["coef_s"],
                                 rise_lo=G["rise_lo"], objective=vp.objective_of(VARIANT),
                                 ahead=vp.ahead_of(VARIANT), regain=G["regain"])
        extra = vp.line_unit(ob["P0"], ob["back"])
        bk = list(np.where(ob["back"])[0])
        rule_row = {}
        anc = None
        if VARIANT in vp.ANCHOR_VARIANTS:       # task 18: anchored reach (decision log 11 Dec); move rule only
            assert LEVEL == "rule", "the anchored variant runs with --level rule"
            anc = vp.anchor_start(r, f, ob, G["tab"])
            if anc is None:
                out.append({"match_id": m, "frame": r.frame, "team_id": r.team_id, "status": "no start"})
                continue
        if LEVEL == "rule":                     # the move rule (decision log 10 Dec)
            info = {}
            if anc is not None:
                c, runs_, _ = vp.anchored_runs(E, ob, anc, extra, VARIANT, np.random.default_rng([SEED, int(r.k)]),
                                               G["reach"], info)
            else:
                c = E.context(ob["P0"], ob["ball"], reach=G["reach"], extra=extra, **vp.VARIANTS[VARIANT])
                runs_, _ = vp.restart_runs(E, ob, c, np.random.default_rng([SEED, int(r.k)]), info=info)
            res = {"P": runs_[0]["P"], "O1": runs_[0]["O1"]}
            mr = vp.move_rule(E, ob, c, runs_, vp.move_units(ob["P0"], ob["back"], extra))
            hi, Pk = mr["made"] | mr["keeps"], mr["P"]
            rule_row = {"n_made": int(mr["made"].sum()), "n_keeps": int(mr["keeps"].sum()), "n_near": mr["n_near"],
                        "rule_feasible": mr["feasible"], "keeps": mr["keeps"].astype(int).tolist(),
                        "runs_made": info["starts"]}
            if anc is not None:                 # the back line's depth change from the start: real, rule, best
                b_ = ob["back"]
                line = lambda P: float((P[b_, 0] - anc["S0"][b_, 0]).mean()) if b_.any() else np.nan
                rule_row.update({"t_ball": anc["t_ball"], "t_used": anc["t_used"], "start_frame": anc["start_frame"],
                                 "reach_typ": anc["typ"], "n_past_typ": int((anc["went"] > anc["typ"]).sum()),
                                 "line_real": line(ob["P0"]), "line_rule": line(mr["P"]),
                                 "line_best": line(runs_[0]["P"]), "S0": anc["S0"].ravel().tolist()})
        else:
            res = E.optimise_moment(ob["P0"], ob["ball"], ob["score"], np.random.default_rng([SEED, int(r.k)]),
                                    n_starts=4, reach=G["reach"], extra=extra, **vp.VARIANTS[VARIANT])
            units = ([bk] + [[i] for i in range(len(ob["P0"])) if i not in bk]) if extra else [[i] for i in
                                                                                              range(len(ob["P0"]))]
            mv = np.hypot(*(res["P"] - ob["P0"]).T)
            solo = vp.solo_saves(ob, res["P"], res["O1"], units)
            dist, share = vp.LEVELS[LEVEL]
            hi = (mv >= dist) & (solo[:, 1] >= share) & (mv > 0)
            for u in units:
                hi[u] = (mv[u].max() >= dist) & (solo[u[0], 1] >= share) & (mv[u].max() > 0)
            Pk = ob["P0"].copy()
            Pk[hi] = res["P"][hi]
        pr = float(model.predict(pd.DataFrame([r._asdict()])).iloc[0])
        eta0 = float(np.log(pr / (1 - pr)))
        dz = lambda P: ob["danger"](P)[0]
        lsr = lambda P: ob["score"](P)[1]["lscore_raw"]
        p_key = 1 / (1 + np.exp(-(eta0 + dz(Pk))))
        row = {"match_id": m, "frame": int(r.frame), "team_id": int(r.team_id), "status": "ok", "p_actual": pr,
               "p_best": 1 / (1 + np.exp(-(eta0 + dz(res["P"])))), "p_key": p_key, "n_key": int(hi.sum()),
               "ls_actual": ob["f0"]["lscore_raw"], "ls_best": lsr(res["P"]), "ls_key": lsr(Pk),
               # shapes (team frame), for check B (9 Dec): actual, optimum, key moves only; back-line flags
               "P0": ob["P0"].ravel().tolist(), "P_best": res["P"].ravel().tolist(), "P_key": Pk.ravel().tolist(),
               "back": ob["back"].astype(int).tolist(), "secs": 0.0, "ls_stored": float(r.lscore), **rule_row}
        if ob["regain_parts"]:            # option B: danger and regain sides at the best shape (chance units)
            row["o_danger_best"], row["o_regain_best"], _ = ob["regain_parts"](res["P"])
        back_key = bool(extra and hi[bk].all())
        row["advice_line_shift"] = float((Pk[ob["back"], 0] - ob["P0"][ob["back"], 0]).mean()) if back_key else 0.0
        cos, proj, n_seen = [], [], 0
        for i in np.where(hi)[0]:
            pid = ob["ids"][i]
            k7 = (int(r.frame) + vp.REACT, pid)
            if k7 not in pos.index:
                continue
            a = pos.loc[k7].to_numpy(float) - ob["P0"][i]
            rec = Pk[i] - ob["P0"][i]
            nr = np.hypot(*rec)
            na = np.hypot(*a)
            proj.append(float(a @ rec / nr))
            cos.append(float(a @ rec / (na * nr)) if na > 1e-6 else 0.0)
            n_seen += 1
        row.update({"n_key_seen": n_seen, "cos": float(np.mean(cos)) if cos else np.nan,
                    "proj": float(np.mean(proj)) if proj else np.nan, "secs": time.time() - t1})
        out.append(row)
    return out


def run_saved(args):
    """Run one chunk and save it in the worker, so a stopped run keeps every finished chunk."""
    chunk, path = args
    out = run_chunk(chunk)
    pd.DataFrame(out).to_parquet(path, index=False)
    return len(out)


def setup(n):
    import v3_position as vp
    with open(V3 / "v3_danger_model.pkl", "rb") as fh:
        extra = pickle.load(fh)["extra"]
    from ac2 import threat
    d, grid, pk = vp.design_frame()
    d = d[~d[["lscore"] + extra].isna().any(axis=1)].reset_index(drop=True)
    threat.require_design(set(d.match_id))
    rise_lo = float(np.percentile((d.lscore - d.persist).to_numpy(), 5))
    reach = float(np.load(V3 / "v3_position_arrays_unit.npz")["reach"])
    s = d.sample(n=n, random_state=SEED)
    if n < N:      # a smaller run is the start of the full run's draw (decision log 10 Dec: 300 = the 1,000's first 300)
        assert s.index.equals(d.sample(n=N, random_state=SEED).index[:n]), "smaller draw is not a prefix"
    s = s.reset_index(drop=True)
    s["k"] = np.arange(len(s))
    chunks = [g.iloc[i:i + CHUNK] for _, g in s.groupby("match_id") for i in range(0, len(g), CHUNK)]
    return d, s, chunks, grid, pk, reach, rise_lo, extra


def report(x, d, extra, tag_):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    import threat_additions as ta
    import v3_drop_check as dc
    from ac2 import roles
    import v3_position as vp
    fam = sm.families.Binomial()

    def fit(data, form):
        return smf.glm(form, data, family=fam).fit(cov_type="cluster", cov_kwds={"groups": data.match_id.to_numpy()})

    def odds(f_, term):
        lo, hi = f_.conf_int().loc[term].to_numpy()
        return np.exp(f_.params[term]), np.exp(lo), np.exp(hi)

    def read(o):
        if not np.isfinite(o[0]):
            return "COULD NOT FIT"
        return "PASS (lower)" if o[2] < 1 else "FAIL (higher)" if o[1] > 1 else "NO CLEAR LINK"

    def try_odds(lab, data, form, term):
        """Odds for `term`, or NaN with the reason printed when the fit fails. Small samples fail: the 300-moment
        runs (10 Dec) have 29 danger outcomes for 12 terms, the fit separates and the cluster sandwich's Hessian is
        singular. A failed fit is reported as COULD NOT FIT, never as a result."""
        try:
            res[lab] = odds(fit(data, form), term)
        except Exception as e:
            res[lab] = (np.nan, np.nan, np.nan)
            print("fit failed:", lab, type(e).__name__, e)

    n_all = len(x)
    ok = x[x.status == "ok"]
    nokey = ok[ok.n_key == 0]
    x = ok[(ok.n_key > 0) & np.isfinite(ok.cos)].copy()
    x = x.merge(d, on=["match_id", "frame", "team_id"])
    x["followed"] = (x.cos > 0).astype(int)
    rt = roles.role_table()[vp.RT_COLS]
    x = x.merge(dc.drops(x, rt), on=["match_id", "frame", "team_id"], how="left")
    x["advice_drops"] = (x.advice_line_shift < 0).astype(int)
    base = ta.FORM_BASE + " + lscore"
    above = x.lscore > x.phase.map(d.groupby("phase").lscore.median())
    res = {}
    try_odds("PRIMARY: followed (mean cosine > 0)", x, base + " + followed", "followed")
    try_odds("per metre moved along the advice", x, base + " + proj", "proj")
    xb = x[np.isfinite(x.ball_adv)].reset_index(drop=True)
    try_odds("followed, + ball's 0.7 s advance", xb, base + " + ball_adv + followed", "followed")
    for lab, sub in [("advice drops the back line", x[x.advice_drops == 1]),
                     ("advice doesn't drop the line", x[x.advice_drops == 0]),
                     ("score above phase median", x[above])]:
        try_odds(f"followed, {lab} (n {len(sub):,})", sub.reset_index(drop=True), base + " + followed", "followed")
    secs = ok.secs
    out = [f"Positioning bar (V3-6) dry-run on DESIGN (decision log 8 Dec, rule set first); unit variant, key moves "
           f"at the default level. Sample {n_all:,} moments (seed {SEED}); optimised {len(ok):,}; no key move "
           f"{len(nokey):,}; key movers not seen 0.7 s later {len(ok) - len(nokey) - len(x):,}; analysed {len(x):,}, "
           f"danger {x.y.mean():.3f}",
           f"optimiser time per moment: median {secs.median():.0f} s, total {secs.sum() / 3600:.1f} CPU-hours",
           f"advice: median key movers {x.n_key.median():.0f}; drops the back line in {x.advice_drops.mean():.0%}; "
           f"median predicted danger actual {x.p_actual.median():.3f} -> key moves {x.p_key.median():.3f}",
           f"followed (mean cosine > 0): {x.followed.mean():.0%} of moments; mean cosine {x.cos.mean():+.2f}; mean "
           f"move along the advice {x.proj.mean():+.2f} m",
           f"raw danger: followed {x[x.followed == 1].y.mean():.3f} (n {int(x.followed.sum()):,}), not followed "
           f"{x[x.followed == 0].y.mean():.3f} (n {int((1 - x.followed).sum()):,})",
           "\nodds of a shot or box entry in 10 s (match-clustered 95% CI), ball position + phase + v3 score held:"]
    for k, o in res.items():
        out.append(f"   {k:52s} {o[0]:.3f} ({o[1]:.3f}-{o[2]:.3f})  -> {read(o)}")
    out.append(f"\nREADING (rule fixed 8 Dec, primary): {read(res['PRIMARY: followed (mean cosine > 0)'])}")
    out.append("Design is where the model was built: a pass here is optimistic, a fail is informative. Observational: "
               "defenders move as they do partly because of what the attack is doing.")
    text = "\n".join(out)
    (V3 / f"v3_bar_dryrun{tag_}.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#ddd")
    bins = [-1.01, -0.5, 0, 0.5, 1.01]
    labs = ["against\n(cos < -0.5)", "away-ish\n(-0.5 to 0)", "towards-ish\n(0 to 0.5)", "with\n(cos > 0.5)"]
    x["band"] = pd.cut(x.cos, bins, labels=labs)
    tb = x.groupby("band", observed=False).agg(rate=("y", "mean"), n=("y", "size"), p=("p_actual", "mean"))
    bars = ax.bar(range(len(tb)), tb.rate * 100, color="#1f5f99", label="actual")
    ax.plot(range(len(tb)), tb.p * 100, "o", color="#e07b00", label="danger model's prediction (actual shape)")
    for bb, (rate, n) in zip(bars, tb[["rate", "n"]].itertuples(index=False)):
        ax.text(bb.get_x() + bb.get_width() / 2, rate * 100 + 0.3, f"{rate:.1%}\nn={n:,}", ha="center", fontsize=8)
    ax.set_xticks(range(len(tb)), labs, fontsize=8.5)
    ax.set_ylabel("Shot or box entry within 10 s (%)")
    ax.set_ylim(0, max(tb.rate.max(), tb.p.max()) * 100 * 1.35)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Raw: danger by how the key movers' real 0.7 s\nmove lined up with the advice", fontsize=10, loc="left")
    ax = axes[1]
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#ddd")
    keys = list(res)
    for i, k in enumerate(keys):
        o = res[k]
        ax.plot([o[1], o[2]], [i, i], color="#1f5f99", lw=2)
        ax.plot(o[0], i, "o", color="#1f5f99")
    ax.axvline(1, color="#888", lw=1, ls="--")
    ax.set_yticks(range(len(keys)), keys, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Odds (< 1 = less danger when the advice was followed)")
    ax.set_title("Adjusted for ball position, phase and v3 score (95% CI, by match)", fontsize=10, loc="left")
    fig.suptitle(f"Positioning bar dry-run, design matches: did following the advice go with less danger? "
                 f"({len(x):,} moments)", fontsize=11)
    fig.tight_layout()
    fig.savefig(V3 / f"fig_v3_bar_dryrun{tag_}.png", dpi=130)


def main(argv):
    global VARIANT, LEVEL
    import v3_position as vp
    vp.low_priority()
    n = int(argv[argv.index("--n") + 1]) if "--n" in argv else N
    workers = int(argv[argv.index("--workers") + 1]) if "--workers" in argv else 10
    VARIANT = argv[argv.index("--variant") + 1] if "--variant" in argv else VARIANT
    LEVEL = argv[argv.index("--level") + 1] if "--level" in argv else LEVEL
    tag_ = (("" if n == N else f"_n{n}") + ("" if VARIANT == "unit" else f"_{VARIANT}")
            + ("" if LEVEL == "default" else f"_{LEVEL}"))
    d, s, chunks, grid, pk, reach, rise_lo, extra = setup(n)
    if "report" in argv:
        report(pd.read_parquet(V3 / f"v3_bar_dryrun{tag_}.parquet"), d, extra, tag_)
        return
    t0 = time.time()
    # each chunk is saved as it finishes and skipped on a rerun (same sample, seed and per-moment rng), so a stopped
    # run resumes (8 Dec: the first run was stopped part-way and its results were only written at the end)
    cache = V3 / f"bar_dryrun_cache{tag_}"
    cache.mkdir(exist_ok=True)
    names = [cache / f"{int(c.match_id.iloc[0])}_{int(c.k.iloc[0])}.parquet" for c in chunks]
    todo = [(c, p) for c, p in zip(chunks, names) if not p.exists()]
    print(f"{len(s)} moments in {len(chunks)} chunks ({len(chunks) - len(todo)} cached), {workers} workers; "
          f"reach {reach:.2f} m, cap {rise_lo:+.3f}", flush=True)
    with Pool(workers, initializer=init, initargs=(grid, pk, reach, rise_lo, VARIANT, LEVEL)) as pool:
        for i, n_ in enumerate(pool.imap_unordered(run_saved, todo)):
            print(f"chunk {i + 1}/{len(todo)} saved ({n_} moments), {time.time() - t0:.0f} s", flush=True)
    x = pd.concat([pd.read_parquet(p) for p in names], ignore_index=True)
    x.to_parquet(V3 / f"v3_bar_dryrun{tag_}.parquet", index=False)
    if VARIANT in vp.ANCHOR_VARIANTS:
        # task 18's check is the back-line comparison (v3_drop_compare.py anchor); this file's own report is the
        # positioning bar's, dropped 10 Dec, and can't fit at 300 moments, so it is not run for the anchored advice
        print(f"saved {len(x)} rows; the check's result: python ideas/P_openings/v3_drop_compare.py anchor")
    else:
        report(x, d, extra, tag_)
    print(f"run time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
