"""Idea P, threat model v2, Tasks 6.7-6.8 (plan docs/plans/2026-11-27-threat-model.md; design doc "v2 design",
V2-4 to V2-6), design matches only.

  checks   Task 6.7: the unreachable check (the map marks <= 2% of the half threatening-but-unreachable, no guard;
           the rule and sampling of v1.1's check) and the chosen-teammate diagnostic.
  select   Task 6.8: the run layer's horizon h and aggregation, by held-out log loss (one design match out at a time)
           of ball position + phase + log pass score + log run score; then the four kept groups (fixed, v1's);
           the design "where" (bar 1) and bar-2 numbers, reported.
  freeze   Task 6.8: the danger models fitted on all 6 design matches, saved for the third look.
  select carry   Task 6.10 (plan decision log Q10 (9)): the same selection with the carry layer's score as its own
           term (log carry score); writes threat2_select_carry.txt and keeps the earlier files.

Pass score = the better of the best ground direction (expected V of the pass) and the best lofted landing
(P(win) x V); run score = an aggregation over cells of P(an attacker gets there first) x V, for cells an attacker
reaches within h; carry score (Task 6.10) = the best cell the carrier reaches within threat.CARRY_CAP of
S (he still has the ball there) x V. Only data loaded through ac2.data / ac2.cleaning.

    python ideas/P_openings/threat2_select.py checks|select|freeze
"""
from __future__ import annotations

import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ac2 import threat

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
V2 = OUT / "v2"
FIELD2 = V2 / "field"
FIELDC = V2 / "field_carry3"                   # carry revision 3 (plan Q14; 0 and 2 never got a field in use)
sys.path.insert(0, str(HERE))
import threat_additions as ta                                    # noqa: E402
import threat_fit as tf                                          # noqa: E402
import threat_select as ts                                       # noqa: E402

H_GRID = (1.0, 2.0, 3.0)                 # s: the run layer's horizon, shortlist by reasoning (design V2-4)
AGG = ts.AGG                             # the run layer's aggregation, v1's shortlist (design V2-5)
THR_P, THR_V = 0.75, 0.088               # a cell "on": the attack's chance >= 0.75 and V >= the base rate (as v1)
UNREACH_LIMIT = 0.02                     # bar (design V2-6): no more of the half threatening-but-unreachable
GROUPS = [c for g in ("defence", "arriving", "open_so_far", "pressure") for c in ta.GROUPS[g]]   # v1's four, fixed


def load(which: str, vkey: str, carry: bool = False):
    """Per match: (moments joined to the field, the field arrays, V at the cells). `vkey` 'lomo' = V without the
    match (design selection), 'final' = V from all 6 design matches."""
    ids = threat.design_ids() if which == "design" else threat.test_ids()
    if which == "design":
        threat.require_design(ids)
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    fr = fr[fr.match_id.isin(ids) & fr.xg_ok].copy()
    fr["y"] = (fr.shot_10s | fr.box_10s).astype(int)
    grid_final = np.load(OUT / "threat_V_final.npy")
    rec = tf.design_receptions() if vkey == "lomo" else None
    parts = {}
    for m in ids:
        z = dict(np.load(FIELD2 / f"{m}.npz"))
        cells = z["cells"]
        grid = threat.value_grid(rec[rec.match_id != m], ts.BW) if vkey == "lomo" else grid_final
        v = threat.value_at(grid, cells[:, 0], cells[:, 1])
        f = pd.DataFrame({"frame": z["frame"]})
        f["i"] = np.arange(len(f))
        j = fr[fr.match_id == m].merge(f, on="frame")
        idx = j.i.to_numpy()
        F = {k: z[k][idx].astype(np.float32) for k in ("G", "L", "O", "TA")}
        F["D"] = z["D_lomo" if vkey == "lomo" else "D_final"][idx]
        if carry:
            zc = np.load(FIELDC / f"{m}.npz")
            pos = {f: i for i, f in enumerate(zc["frame"].tolist())}
            ic = np.array([pos[f] for f in j.frame])
            F["KS"] = zc["S"][ic].astype(np.float32)
            F["KT"] = zc["TC"][ic].astype(np.float32) if "TC" in zc.files else np.zeros_like(F["KS"])  # r3: reach built in
        parts[m] = (j.reset_index(drop=True), F, v, z)
    return parts


def pass_score(F, v):
    return np.maximum(F["D"].max(1), (F["L"] * v[None, :]).max(1))


def run_field(F, v, h):
    return F["O"] * v[None, :] * (F["TA"] <= h)


def run_score(F, v, h, how, temp):
    return ts.scores(run_field(F, v, h), np.ones_like(v), 1.0, 1.0, how, temp)


def carry_score(F, v):
    return (F["KS"] * v[None, :] * (F["KT"] <= threat.CARRY_CAP)).max(1)


def frame(parts, pick):
    rows = []
    for m, (j, F, v, _) in parts.items():
        j = j.assign(lpass=np.log(np.maximum(pass_score(F, v), 1e-9)),
                     lrun=np.log(np.maximum(run_score(F, v, pick["h"], pick["how"], pick["temp"]), 1e-9)))
        if "KS" in F:
            j = j.assign(lcarry=np.log(np.maximum(carry_score(F, v), 1e-9)))
        rows.append(ta.with_persist(j, "lpass"))
    d = ta.with_groups(pd.concat(rows, ignore_index=True))
    d["ay"] = d.ball_y.abs()
    return d


def where2(parts, pick, ids):
    """Bar 1 for v2: runs by the run layer at the cell; passes by each candidate's pass value = the better of the
    ground direction towards him (D, linear between the two nearest rays) and a lofted ball to his cell (L x V)."""
    out = []
    for m in ids:
        j, F, v, z = parts[m]
        cells, length, phis = z["cells"], float(z["length"]), z["phis"]
        R = run_field(F, v, pick["h"])
        step = 2 * np.pi / len(phis)

        def pass_value(i, Ac, ball, dd, F=F, v=v, cells=cells, length=length, phis=phis):
            raw_c = np.column_stack([(Ac[:, 0] - length / 2) * dd, Ac[:, 1] * dd])
            raw_b = np.array([(ball[0] - length / 2) * dd, ball[1] * dd])
            ang = np.mod(np.arctan2(raw_c[:, 1] - raw_b[1], raw_c[:, 0] - raw_b[0]) - phis[0], 2 * np.pi)
            k0 = np.floor(ang / step).astype(int) % len(phis)
            w = ang / step - np.floor(ang / step)
            g = (1 - w) * F["D"][i][k0] + w * F["D"][i][(k0 + 1) % len(phis)]
            cix = np.argmin(np.hypot(cells[:, None, 0] - Ac[None, :, 0], cells[:, None, 1] - Ac[None, :, 1]), axis=0)
            return np.maximum(g, F["L"][i][cix] * v[cix])
        out.append(ta.where_rows(m, j, cells, length, lambda i, R=R: R[i], pass_value))
    w = pd.concat(out, ignore_index=True)
    w["diff"] = w.rank_threat - w.rank_near
    return w


def where_lines(w, label):
    out = []
    for kind in ("run", "pass"):
        x = w[w.kind == kind]
        mt, mn, md = ta.boot_mean(x, "rank_threat"), ta.boot_mean(x, "rank_near"), ta.boot_mean(x, "diff")
        out.append(f"{label} {kind}s (n {len(x):,}): rank by threat {mt[0]:.3f}, by the rival {mn[0]:.3f}; difference "
                   f"{md[0]:+.3f} ({md[1]:+.3f} to {md[2]:+.3f})")
    for lab, x in (("forward passes", w[(w.kind == "pass") & w.forward]),
                   ("passes bypassing an opponent", w[(w.kind == "pass") & w.breaks])):
        md = ta.boot_mean(x, "diff")
        out.append(f"   {lab} (n {len(x):,}): difference {md[0]:+.3f} ({md[1]:+.3f} to {md[2]:+.3f})")
    return out


def checks(n=300, seed=0):
    """Unreachable check (v1.1's rule: reachable = an onside attacker, MOVE, by the ground ball's arrival + 1 s) and
    the chosen-teammate diagnostic, on design matches."""
    import threat_field as tfd
    V = np.load(OUT / "threat_V_final.npy")
    fr = pd.read_parquet(OUT / "sp_frames.parquet")
    rng = np.random.default_rng(seed)
    rows = []
    for m in threat.design_ids():
        z = np.load(FIELD2 / f"{m}.npz")
        pos = {f: i for i, f in enumerate(z["frame"].tolist())}
        f = fr[(fr.match_id == m) & fr.frame.isin(set(pos))]
        f = f.iloc[rng.choice(len(f), min(n // 6, len(f)), replace=False)]
        v = threat.value_at(V, z["cells"][:, 0], z["cells"][:, 1])
        for mo in tfd.moments(m, f[["frame", "team_id", "att_id", "period"]]):
            i = pos[mo["frame"]]
            raw, ball = mo["raw"], mo["ball"]
            t_att = threat.arrival(mo["P_att"], mo["V_att"], raw, threat.MOVE["react"], threat.MOVE["vmax"],
                                   threat.MOVE["accel"]).min(1)
            reach = t_att <= np.hypot(raw[:, 0] - ball[0], raw[:, 1] - ball[1]) / threat.SPEED[False] + tf.REACH_SLACK
            on_p = (np.maximum(z["G"][i].astype(float), z["L"][i].astype(float)) >= THR_P) & (v >= THR_V)
            rows.append({"match_id": m, "frame": mo["frame"], "thr": on_p.mean(), "unreach": (on_p & ~reach).mean(),
                         "thr_g": ((z["G"][i] >= THR_P) & (v >= THR_V)).mean(),
                         "thr_l": ((z["L"][i] >= THR_P) & (v >= THR_V)).mean()})
    d = pd.DataFrame(rows)
    ok = d.unreach.mean() <= UNREACH_LIMIT
    out = [f"v2 unreachable check: {len(d)} sampled design moments (seed {seed}), share of the defending half (+10 m)",
           f"pass layer on (max(G, L) >= {THR_P} and V >= {THR_V}): {d.thr.mean():.3f} (ground {d.thr_g.mean():.3f}, "
           f"lofted {d.thr_l.mean():.3f}); v1 0.179, v1.1 0.169",
           f"threatening but unreachable: {d.unreach.mean():.4f} (bar <= {UNREACH_LIMIT}; v1 0.064, v1.1 before its "
           f"guard 0.034) -> {'MET' if ok else 'NOT MET'}"]
    text = "\n".join(out)
    (V2 / "threat2_checks_map.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


def select(carry: bool = False):
    parts = load("design", "lomo", carry)
    base = frame(parts, {"h": 2.0, "how": "max", "temp": None})
    L = ("lpass", "lrun") + (("lcarry",) if carry else ())
    need = GROUPS + list(L)
    keep = ~base[need].isna().any(axis=1)
    out = [f"v2 selection, design matches held out one at a time: {int(keep.sum()):,} moments with every feature "
           f"(of {len(base):,}); danger rate {base.y[keep].mean():.3f}"]
    a0, l0 = ta.held_out_ll(base[keep], [], scores=())
    ap, lp = ta.held_out_ll(base[keep], [], scores=("lpass",))
    out.append(f"baseline (ball position + phase): AUC {a0:.4f}, log loss {l0:.4f}; + pass score: AUC {ap:.4f}, "
               f"log loss {lp:.4f}")
    if carry:
        ac, lc = ta.held_out_ll(base[keep], [], scores=("lcarry",))
        out.append(f"baseline + carry score alone: AUC {ac:.4f}, log loss {lc:.4f}")
    rows = []
    for h, (how, temp) in itertools.product(H_GRID, AGG):
        d = frame(parts, {"h": h, "how": how, "temp": temp})[keep.to_numpy()]
        a, l_ = ta.held_out_ll(d, [], scores=L)
        rows.append({"h": h, "how": how, "temp": temp, "auc": a, "ll": l_})
    t = pd.DataFrame(rows).sort_values("ll")
    best = t.iloc[0]
    pick = {"h": float(best.h), "how": best.how, "temp": None if pd.isna(best.temp) else float(best.temp)}
    out.append("run layer, best 8 by held-out log loss (with the other layers):\n" + t.head(8).round(4).to_string(index=False))
    edge = (pick["h"] in (H_GRID[0], H_GRID[-1])) or (pick["temp"] in (AGG[1][1], AGG[-2][1]))
    out.append(f"PICK: h {pick['h']} s, {pick['how']} {pick['temp']}: AUC {best.auc:.4f} (+{best.auc - a0:.4f}), "
               f"log loss {best.ll:.4f}; at a grid edge: {edge}")
    d = frame(parts, pick)[keep.to_numpy()]
    af, lf, pred = ta.held_out_ll(d, GROUPS, scores=L, return_pred=True)
    out.append(f"full (+ v1's four groups, fixed): AUC {af:.4f} (+{af - a0:.4f} over the baseline; v1 design +0.0174), "
               f"log loss {lf:.4f}")
    t_, inside = tf.calib_deciles(pred, d.y.to_numpy())
    out.append(f"full held-out deciles inside: {inside}/10")
    # bar 2 on design (reported): each layer's odds per SD with the other in the model
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    g = smf.glm(ta.FORM_BASE + "".join(f" + {c}" for c in L), d, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": d.match_id.to_numpy()})
    for c in L:
        sd, ci = d[c].std(), g.conf_int().loc[c]
        out.append(f"bar 2 on design, {c}: odds per SD {np.exp(g.params[c] * sd):.2f} "
                   f"({np.exp(ci[0] * sd):.2f}-{np.exp(ci[1] * sd):.2f})")
    if carry:
        a4, l4 = ta.held_out_ll(d, GROUPS, scores=())
        a4c, l4c = ta.held_out_ll(d, GROUPS, scores=("lcarry",))
        out.append(f"four groups alone: AUC {a4:.4f}, log loss {l4:.4f}; + carry score only: AUC {a4c:.4f}, "
                   f"log loss {l4c:.4f} (the carry layer's own addition beyond v1's groups)")
        pr = ta.GROUPS["pressure"]
        out.append("carry score's correlation with the pressure group: "
                   + ", ".join(f"{c} {d.lcarry.corr(d[c]):+.2f}" for c in pr))
        gf = smf.glm(ta.FORM_BASE + "".join(f" + {c}" for c in list(L) + GROUPS), d,
                     family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": d.match_id.to_numpy()})
        gn = smf.glm(ta.FORM_BASE + "".join(f" + {c}" for c in list(L) + [x for x in GROUPS if x not in pr]), d,
                     family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": d.match_id.to_numpy()})
        for lab, gg in (("full model (all four groups)", gf), ("pressure group left out", gn)):
            sd, ci = d.lcarry.std(), gg.conf_int().loc["lcarry"]
            out.append(f"lcarry odds per SD, {lab}: {np.exp(gg.params['lcarry'] * sd):.2f} "
                       f"({np.exp(ci[0] * sd):.2f}-{np.exp(ci[1] * sd):.2f})")
    print("\n".join(out), flush=True)
    w = where2(parts, pick, threat.design_ids())
    out += where_lines(w, "'where' on design (bar 1 form):")
    out.append("v1 design: runs 0.724 vs 0.632, passes 0.688 vs 0.672; v1.1: runs 0.660, passes 0.520")
    text = "\n".join(out)
    sfx = "_carry" if carry else ""
    pick["carry"] = carry
    (V2 / f"threat2_select{sfx}.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    t.to_csv(V2 / f"threat2_select{sfx}_grid.csv", index=False)
    (V2 / f"threat2_pick{sfx}.json").write_text(json.dumps(pick) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out[-6:]))


LAYERS = ("lpass", "lrun", "lcarry")     # v2's layers after carries were integrated (plan decision log, 1 Dec); Q9
                                         # may drop one before the freeze by editing this tuple (logged first)


def freeze(layers=LAYERS):
    """Danger models on all 6 design matches with the layers in `layers`, saved with that list for the third look.
    The carry layer (when listed) reads the carry pick (threat2_pick_carry.json, same run pick)."""
    carry = "lcarry" in layers
    pick = json.loads((V2 / ("threat2_pick_carry.json" if carry else "threat2_pick.json")).read_text(encoding="utf-8"))
    d = frame(load("design", "final", carry), pick)
    d = d[~d[GROUPS + list(layers)].isna().any(axis=1)]
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    lay = "".join(f" + {c}" for c in layers)
    models = {"baseline": smf.glm(ta.FORM_BASE, d, family=sm.families.Binomial()).fit(),
              "layers": smf.glm(ta.FORM_BASE + lay, d, family=sm.families.Binomial()).fit(),
              "full": smf.glm(ta.FORM_BASE + lay + "".join(f" + {c}" for c in GROUPS), d,
                              family=sm.families.Binomial()).fit()}
    with open(V2 / "threat2_frozen_models.pkl", "wb") as fh:
        pickle.dump({"models": models, "extra": GROUPS, "pick": pick, "layers": list(layers), "carry": carry}, fh)
    print(f"frozen on {len(d):,} design moments; layers {list(layers)}; pick {pick}")
    print(models["full"].summary().tables[1])


if __name__ == "__main__":
    if sys.argv[1] == "select" and len(sys.argv) > 2 and sys.argv[2] == "carry":
        select(carry=True)
    else:
        {"checks": checks, "select": select, "freeze": freeze}[sys.argv[1]]()
