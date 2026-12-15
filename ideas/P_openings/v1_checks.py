"""Idea P, threat model v1: three design-only checks (plan docs/plans/2026-11-27-threat-model.md, decision log 4 Dec,
written before any result). Descriptive: the test matches are not read; v1's frozen score and test result stand.

    python ideas/P_openings/v1_checks.py carry   -> check 4: v2's carry score beside v1; where v1's best cell sits
    python ideas/P_openings/v1_checks.py field   -> rebuild v1's design fields, ground and lofted apart, + arrival times
    python ideas/P_openings/v1_checks.py score   -> checks 5 (ground vs lofted) and 3 (reach weighting)
All write to output/v1/v1_checks_<part>.txt.

Credits: as threat_field.py (Spearman 2018 structure and arrival times; Laurie Shaw's LaurieOnTracking).
"""
from __future__ import annotations

import json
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
SPLIT = V1 / "field_split"
sys.path.insert(0, str(HERE))
SLACKS = (1.0, 3.0, 5.0, 10.0)
ON_P, ON_V = 0.75, 0.088                                         # a "threatening" cell (Task 7 definition)


def fmt(o):
    return f"{o[0]:.2f} ({o[1]:.2f}-{o[2]:.2f})"


def held_per_match(d, form, cols):
    """Leave-one-match-out predictions; pooled AUC and log loss, and log loss per held-out match."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from sklearn.metrics import log_loss, roc_auc_score
    f_ = form + "".join(f" + {c}" for c in cols)
    pred = np.zeros(len(d))
    for m in d.match_id.unique():
        tr, te = (d.match_id != m).to_numpy(), (d.match_id == m).to_numpy()
        pred[te] = smf.glm(f_, d[tr], family=sm.families.Binomial()).fit().predict(d[te])
    y = d.y.to_numpy()
    per = {m: log_loss(y[(d.match_id == m).to_numpy()], pred[(d.match_id == m).to_numpy()], labels=[0, 1])
           for m in d.match_id.unique()}
    return roc_auc_score(y, pred), log_loss(y, pred), per


def write(name, out):
    (V1 / f"v1_checks_{name}.txt").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


# ------------------------------------------------------------------------------------------------ check 4
def carry():
    import layer_explore as le
    import v1_recheck as v1
    d1, pick, _ = v1.load()
    d2, _ = le.build()
    d = d1.merge(d2[["match_id", "frame", "team_id", "carry_a"]], on=["match_id", "frame", "team_id"], how="inner")
    out = [f"CHECK 4: v2's carry score beside v1 (decision log 4 Dec), DESIGN only, {len(d):,} moments "
           f"(v1 {len(d1):,}, v2 {len(d2):,}); test matches not read",
           f"corr(v1 log score, carry) {np.corrcoef(d.lscore, d.carry_a)[0, 1]:.2f}"]
    adds_all = True
    for lab, form in v1.FORMS:
        a1, l1, p1 = held_per_match(d, form, ["lscore"])
        a2, l2, p2 = held_per_match(d, form, ["lscore", "carry_a"])
        better = sum(p2[m] < p1[m] for m in p1)
        o = v1.fit_odds(d, form, ["lscore"], key="carry_a")
        adds = l2 < l1 and better >= 5
        adds_all &= adds
        out.append(f"-- {lab}: v1 AUC {a1:.4f} ll {l1:.5f}; + carry AUC {a2:.4f} ({a2 - a1:+.4f}) ll {l2:.5f} "
                   f"({l2 - l1:+.5f}); better in {better} of {len(p1)} matches; carry odds with v1 in {fmt(o)}"
                   f"  -> {'adds' if adds else 'does not add'}")
        out.append("   per match ll change: " + ", ".join(f"{m} {p2[m] - p1[m]:+.5f}" for m in sorted(p1)))
    out.append(f"READING (rule fixed 4 Dec): carry {'ADDS' if adds_all else 'DOES NOT ADD'} beside v1")

    # where v1's best cell sits relative to the ball (descriptive)
    from ac2 import threat as th
    import threat_fit as tf
    import threat_select as ts
    rec = tf.design_receptions()
    dist, lofted_best = [], []
    fr = d1[["match_id", "frame", "team_id", "ball_h", "ball_y", "y"]]
    rows = []
    for m in th.design_ids():
        z = np.load(V1 / "field" / f"{m}.npz")
        cells = z["cells"]
        grid = th.value_grid(rec[rec.match_id != m], ts.BW)
        v = th.value_at(grid, cells[:, 0], cells[:, 1])
        f = pd.DataFrame({"frame": z["frame"], "i": np.arange(len(z["frame"]))})
        j = fr[fr.match_id == m].merge(f, on="frame")
        S = z["S"][j.i.to_numpy()].astype(np.float32)
        best = np.argmax(S ** pick["a"] * v ** pick["b"], axis=1)
        bh, by = cells[best, 0], cells[best, 1]
        rows.append(j.assign(best_h=bh, best_y=by,
                             dist=np.hypot(bh - j.ball_h.to_numpy(float), by - j.ball_y.to_numpy(float))))
    b = pd.concat(rows, ignore_index=True)
    b["ahead"] = b.ball_h - b.best_h                                  # + = nearer the defending goal than the ball
    out.append(f"\nWHERE v1's BEST CELL SITS ({len(b):,} moments): distance from the ball median {b.dist.median():.1f} m "
               f"(IQR {b.dist.quantile(.25):.1f}-{b.dist.quantile(.75):.1f}); within 5 m {(b.dist <= 5).mean():.3f}, "
               f"within 10 m {(b.dist <= 10).mean():.3f}, within 15 m {(b.dist <= 15).mean():.3f}; "
               f"nearer goal than the ball by median {b.ahead.median():.1f} m")
    for lo, hi in [(0, 10), (10, 20), (20, 200)]:
        x = b[(b.dist >= lo) & (b.dist < hi)]
        out.append(f"  best cell {lo}-{hi if hi < 200 else '+'} m from the ball: {len(x) / len(b):.3f} of moments, "
                   f"danger {x.y.mean():.3f}")
    write("carry", out)


# ------------------------------------------------------------------------------------------------ rebuild
def match_split(args):
    import threat_field as tfd
    mid, frames, *rest = args                        # optional third: output folder (v3_test.py's test fields)
    out_dir = rest[0] if rest else SPLIT
    t0 = time.time()
    coef_c = json.loads((V1 / "threat_C_coef.json").read_text(encoding="utf-8"))
    coef_s = json.loads((V1 / "threat_S_coef.json").read_text(encoding="utf-8"))
    keep, G, L, TA, TB = [], [], [], [], []
    for mo in tfd.moments(mid, frames):
        cells = mo["raw"]
        per = []
        for lofted in (False, True):
            F = threat.control_features(mo["P_def"], mo["V_def"], mo["P_att"], mo["V_att"], cells, mo["ball"],
                                        threat.SPEED[lofted])
            c = np.clip(threat.control_fitted(F, coef_c), 1e-6, 1 - 1e-6)
            mg = np.clip(threat.access_margin(mo["P_def"], mo["V_def"], mo["ball"], cells, threat.SPEED[lofted],
                                              lofted), *threat.MARGIN_CLIP)
            z = (coef_s["const"] + coef_s["logit_c"] * np.log(c / (1 - c)) + coef_s["lofted"] * float(lofted)
                 + (coef_s["margin_lofted"] if lofted else coef_s["margin_ground"]) * mg)
            per.append(1 / (1 + np.exp(-z)))
        PA = np.vstack([mo["P_att"], mo["P_car"][None, :]])
        VA = np.vstack([mo["V_att"], mo["V_car"][None, :]])
        ta = threat.arrival(PA, VA, cells, threat.MOVE["react"], threat.MOVE["vmax"], threat.MOVE["accel"]).min(1)
        tb = np.hypot(cells[:, 0] - mo["ball"][0], cells[:, 1] - mo["ball"][1]) / threat.SPEED[False]
        keep.append(mo["frame"])
        G.append(per[0].astype(np.float16))
        L.append(per[1].astype(np.float16))
        TA.append(ta.astype(np.float16))
        TB.append(tb.astype(np.float16))
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{mid}.npz", frame=np.array(keep), G=np.array(G), L=np.array(L), TA=np.array(TA),
                        TB=np.array(TB))
    return mid, len(keep), time.time() - t0


def field():
    ids = threat.design_ids()
    threat.require_design(ids)
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    args = [(m, fr[fr.match_id == m][["frame", "team_id", "att_id", "period"]]) for m in ids]
    with Pool(min(4, len(ids))) as pool:
        for mid, n, sec in pool.imap_unordered(match_split, args):
            print(f"{mid}: {n} moments, {sec:.0f} s", flush=True)
    bad = []
    for m in ids:                                                     # guard: max(ground, lofted) == stored v1 field
        a, s = np.load(SPLIT / f"{m}.npz"), np.load(V1 / "field" / f"{m}.npz")
        same_frames = np.array_equal(a["frame"], s["frame"])
        diff = (np.abs(np.maximum(a["G"].astype(np.float32), a["L"].astype(np.float32)) - s["S"].astype(np.float32))
                .max() if same_frames else np.inf)
        print(f"guard {m}: frames equal {same_frames}, max |max(G,L) - S| {diff:.4f}")
        if not same_frames or diff > 2e-3:
            bad.append(m)
    if bad:
        raise SystemExit(f"GUARD FAILED for {bad}: the rebuild doesn't reproduce v1's stored field; stop")
    print("guard passed: the rebuild reproduces v1's stored field")


# ------------------------------------------------------------------------------------------------ checks 5 and 3
def score():
    import threat_additions as ta
    import threat_fit as tf
    import threat_select as ts
    import v1_recheck as v1
    base, pick, _ = v1.load()
    keys = ["match_id", "frame", "team_id"]
    ids = threat.design_ids()
    threat.require_design(ids)
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    fr = fr[fr.match_id.isin(ids) & fr.xg_ok].copy()
    fr["y"] = (fr.shot_10s | fr.box_10s).astype(int)
    rec = tf.design_receptions()
    variants = {"ground": {}, "lofted": {}, **{f"reach{s:g}": {} for s in SLACKS}}
    removed = {s: [0, 0] for s in SLACKS}
    lofted_best = []
    for m in ids:
        z = np.load(SPLIT / f"{m}.npz")
        cells = np.load(V1 / "field" / f"{m}.npz")["cells"]
        v = threat.value_at(threat.value_grid(rec[rec.match_id != m], ts.BW), cells[:, 0], cells[:, 1])
        f = pd.DataFrame({"frame": z["frame"], "i": np.arange(len(z["frame"]))})
        j = fr[fr.match_id == m].merge(f, on="frame")
        i = j.i.to_numpy()
        G, L = z["G"][i].astype(np.float32), z["L"][i].astype(np.float32)
        S = np.maximum(G, L)
        lofted_best.append((L > G)[np.arange(len(i)), np.argmax(S ** pick["a"] * v ** pick["b"], axis=1)])
        variants["ground"][m] = (j, G, v)
        variants["lofted"][m] = (j, L, v)
        on = (S >= ON_P) & (v[None, :] >= ON_V)
        for s in SLACKS:
            reach = z["TA"][i].astype(np.float32) <= z["TB"][i].astype(np.float32) + s
            variants[f"reach{s:g}"][m] = (j, np.where(reach, S, 0.0), v)
            removed[s][0] += int((on & ~reach).sum())
            removed[s][1] += int(on.sum())
    lb = np.concatenate(lofted_best)
    cols = {}
    for name, parts in variants.items():
        x = ta.with_features(parts, pick)[keys + ["lscore"]].rename(columns={"lscore": f"l_{name}"})
        cols[name] = x
    d = base
    for x in cols.values():
        d = d.merge(x, on=keys, how="inner")
    out = [f"CHECKS 5 and 3 (decision log 4 Dec), DESIGN only, {len(d):,} moments (v1 re-check rows {len(base):,}); "
           f"test matches not read; v1 = a {pick['a']:g}, b {pick['b']:g}, {pick['how']}",
           f"\nCHECK 5, ground vs lofted: the best cell is won by the lofted pass in {lb.mean():.3f} of moments; "
           f"corr(ground, lofted) {np.corrcoef(d.l_ground, d.l_lofted)[0, 1]:.2f}, "
           f"corr(v1, ground) {np.corrcoef(d.lscore, d.l_ground)[0, 1]:.2f}, "
           f"corr(v1, lofted) {np.corrcoef(d.lscore, d.l_lofted)[0, 1]:.2f}"]
    gains = {}
    for lab, form in v1.FORMS:
        a0, l0, _ = held_per_match(d, form, [])
        line = [f"-- {lab}: baseline ll {l0:.5f}"]
        for nm in ["lscore", "l_ground", "l_lofted"]:
            a, l, _ = held_per_match(d, form, [nm])
            line.append(f"   {nm:9s} alone {fmt(v1.fit_odds(d, form, [], key=nm))}; held-out AUC {a - a0:+.4f}, "
                        f"ll {l - l0:+.5f}")
        a, l, _ = held_per_match(d, form, ["l_ground", "l_lofted"])
        tg = v1.fit_odds(d, form, ["l_lofted"], key="l_ground")
        tl = v1.fit_odds(d, form, ["l_ground"], key="l_lofted")
        line.append(f"   together: ground {fmt(tg)}, lofted {fmt(tl)}; held-out AUC {a - a0:+.4f}, ll {l - l0:+.5f}")
        out += line
        gains[lab] = (a0, l0)
    out.append("\nCHECK 3, reach weighting (cells no attacker or the carrier reaches within the ground ball's arrival "
               "+ s set to 0):")
    keep_s = []
    for s in SLACKS:
        nm = f"l_reach{s:g}"
        r, tot = removed[s]
        ok = True
        out.append(f"-- s {s:g} s: removes {r / max(tot, 1):.3f} of threatening cells; "
                   f"corr with v1 {np.corrcoef(d.lscore, d[nm])[0, 1]:.2f}")
        for lab, form in v1.FORMS:
            a0, l0 = gains[lab]
            _, l1, _ = held_per_match(d, form, ["lscore"])
            a, l, _ = held_per_match(d, form, [nm])
            o = v1.fit_odds(d, form, [], key=nm)
            half = (l - l0) <= 0.5 * (l1 - l0)
            ok &= o[1] > 1 and half
            out.append(f"   {lab}: odds {fmt(o)}; held-out ll {l - l0:+.5f} (v1 {l1 - l0:+.5f}); "
                       f"{'keeps' if o[1] > 1 and half else 'loses'}")
        out.append(f"   -> s {s:g}: {'KEEPS the signal' if ok else 'does not keep it'}")
        if ok:
            keep_s.append(s)
    out.append(f"\nREADING (rule fixed 4 Dec): check 3 candidate s = {min(keep_s):g} s" if keep_s else
               "\nREADING (rule fixed 4 Dec): check 3, no s keeps the signal: positioning uses v1 unweighted, limitation "
               "stated")
    write("score", out)
    d[keys + ["y", "ball_h", "lscore", "l_ground", "l_lofted"] + [f"l_reach{s:g}" for s in SLACKS]] \
        .to_parquet(V1 / "v1_checks_scores.parquet")


if __name__ == "__main__":
    {"carry": carry, "field": field, "score": score}[sys.argv[1]]()
