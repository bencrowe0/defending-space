"""Idea E: the shape optimiser (plan docs/plans/2026-11-23-shape-optimiser.md).

For a real settled-block moment, where should the 10 outfield defenders have stood, each within reach of where he
was, so the holes between them are as little used and as harmless as possible, without changing the block's width,
length or line height much? Attackers and ball stay where they were.

Objective (lower is better), per moment, in xG:
  O = sum over triangles of P(entry within 2 s | hole) x E[xG within 10 s | entry]  +  P(switch within 5 s) x xG/switch
The three models are learned from the third pass's tables (third_pass.py) and validated against the plan's bars:
  entry   logistic on the hole's distance from the ball, depth, size (splines), edge or interior, an attacker in it,
          block phase (sklearn, leave-one-match-out log loss and calibration);
  danger  Poisson regression of the 10 s xG after an entry on the hole's depth and phase;
  switch  logistic on the biggest hole within 10 m of the ball, the ball's distance to the block, the ball's depth
          and phase; times the mean 10 s xG after a switch in that phase.
Constraints (plan R5, measured): each defender within REACH of where he was; no pair closer than SPACING unless it
already was; width and length within BAND of actual; the deepest defender's depth within LINE of actual. Solver:
scipy COBYLA from the actual shape and a few feasible random starts; the actual shape is kept unless a feasible one
beats it (plan R6).

Credit: moving defenders in a real frame to optimise an objective, with each move limited to what a player can reach,
follows Amar Shah, "Simulated Annealing for Positional Optimisation" (SkillCorner x PySport Analytics Cup 1.0
winner, 2025; https://github.com/amarshah1999/analytics_cup_research). No code is used from it; the objective, the
reach measured here and the solver are this project's. Full list: CREDITS.md.

  python ideas/E_between_lines/optimise_shape.py models        fit, validate against bars 1-3, save
  python ideas/E_between_lines/optimise_shape.py time [n]      time n moments (default 10)
  python ideas/E_between_lines/optimise_shape.py run [n]       optimise n moments per phase (default 500)
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import log_loss, mean_poisson_deviance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer

from ac2 import data, shape


def _load_third_pass():
    """The third pass's cached tables and definitions, loaded by file path under its own name: idea A's folder (on
    the test path) has a second_pass.py too, so this folder is never put on sys.path."""
    import importlib.util
    path = Path(__file__).resolve().parent / "third_pass.py"
    spec = importlib.util.spec_from_file_location("e_third_pass", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["e_third_pass"] = mod
    spec.loader.exec_module(mod)
    return mod


T3 = _load_third_pass()

OUT = T3.OUT
MODELS = OUT / "shape_models.pkl"
BLOCKS = T3.BLOCKS
NEAR = 10.0        # m: the switch model's "biggest hole near the ball"
REACH = 3.4        # m: 75th percentile of a defender's 1 s displacement in settled blocks (survey, 23 Nov)
SPACING = 2.8      # m: 10th percentile of the closest pair at a moment
BAND = 1.9         # m: 75th percentile of the 1 s change in width and in length
LINE = 1.0         # m: the deepest defender's depth (line height is idea A's lever)
TOL = 1e-3         # m: constraint tolerance when checking a returned shape
SEED = 0


# ------------------------------------------------------------------------------------------------ model features
def entry_frame(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"d_ball": d.d_ball.to_numpy(), "cx": d.cx.to_numpy(),
                         "log_area": np.log(np.clip(d.area.to_numpy(), 1.0, None)),
                         "edge": d.on_hull.to_numpy().astype(int), "att_in": (d.n_att_in.to_numpy() > 0).astype(int),
                         "phase": d.phase.to_numpy()})


def entry_pipeline(size=True, attackers=True, team=False):
    spl = ["d_ball", "cx"] + (["log_area"] if size else [])
    plain = ["edge"] + (["att_in"] if attackers else [])
    parts = [("s", SplineTransformer(n_knots=5, degree=3), spl), ("p", "passthrough", plain),
             ("ph", OneHotEncoder(drop="first", categories=[BLOCKS]), ["phase"])]
    if team:      # the attacking team's own level (sensitivity: plan R7)
        parts.append(("tm", OneHotEncoder(drop="first"), ["att_team"]))
    return make_pipeline(ColumnTransformer(parts), LogisticRegression(C=10.0, max_iter=1000))


def attacking_team(t: pd.DataFrame) -> np.ndarray:
    """The attacking team of each row (the other team of its match)."""
    other = {}
    for mid in t.match_id.unique():
        meta = data.metadata(int(mid))
        h, a = int(meta["home_team"]["id"]), int(meta["away_team"]["id"])
        other[(int(mid), h)], other[(int(mid), a)] = a, h
    return np.array([other[(int(m), int(d))] for m, d in zip(t.match_id, t.def_team)])


def danger_pipeline(depth=True):
    parts = [("ph", OneHotEncoder(categories=[BLOCKS]), ["phase"])]
    if depth:
        parts.append(("s", SplineTransformer(n_knots=4, degree=3), ["cx"]))
    return make_pipeline(ColumnTransformer(parts), PoissonRegressor(alpha=1e-4, max_iter=1000))


def switch_frame(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"max_near": d.max_near.to_numpy(), "ball_to_hull": d.ball_to_hull.to_numpy(),
                         "ball_h": d.ball_h.to_numpy(), "phase": d.phase.to_numpy()})


def switch_pipeline(hole=True):
    spl = ["ball_to_hull", "ball_h"] + (["max_near"] if hole else [])
    ct = ColumnTransformer([("s", SplineTransformer(n_knots=4, degree=3), spl),
                            ("ph", OneHotEncoder(drop="first", categories=[BLOCKS]), ["phase"])])
    return make_pipeline(ct, LogisticRegression(C=10.0, max_iter=1000))


def moment_terms(t: pd.DataFrame, mo: pd.DataFrame) -> pd.DataFrame:
    """Per moment: the ball's distance to the block (0 inside) and the biggest hole within NEAR m of the ball (0 when
    none is that close)."""
    k = ["match_id", "frame", "def_team"]
    g = t.groupby(k).d_ball.min().rename("ball_to_hull")
    near = t[t.d_ball <= NEAR].groupby(k).area.max().rename("max_near")
    out = mo.join(g, on=k).join(near, on=k)
    out["max_near"] = out.max_near.fillna(0.0)
    return out


def lomo(df: pd.DataFrame, make, X, y, loss, pred="proba"):
    """Leave-one-match-out predictions and pooled loss."""
    oof = np.zeros(len(df))
    for mid in df.match_id.unique():
        te = (df.match_id == mid).to_numpy()
        model = make()
        model.fit(X[~te], y[~te])
        oof[te] = model.predict_proba(X[te])[:, 1] if pred == "proba" else model.predict(X[te])
    return oof, loss(y, oof)


def models():
    t, mo = T3.build(False)
    t = t[t.phase.isin(BLOCKS)].reset_index(drop=True)
    res = {}

    # entry
    X, y = entry_frame(t), t.entry.to_numpy().astype(int)
    t0 = time.time()
    oof, ll = lomo(t, entry_pipeline, X, y, log_loss)
    _, ll_pos = lomo(t, lambda: entry_pipeline(size=False, attackers=False), X, y, log_loss)
    dec = pd.qcut(oof, 10, labels=False, duplicates="drop")
    cal = pd.DataFrame({"pred": oof, "obs": y, "dec": dec}).groupby("dec").agg(
        pred=("pred", "sum"), obs=("obs", "sum"), n=("obs", "size"))
    cal["ratio"] = cal.obs / cal.pred
    cells = pd.DataFrame({"pred": oof, "obs": y, "phase": t.phase,
                          "dist": pd.cut(t.d_ball, T3.DIST_EDGES, labels=T3.DIST_LABELS),
                          "area": pd.cut(t.area, T3.AREA_EDGES, labels=T3.AREA_LABELS, right=False)}).groupby(
        ["phase", "dist", "area"], observed=True).agg(pred=("pred", "sum"), obs=("obs", "sum"))
    cells["ratio"] = cells.obs / cells.pred
    big = cells[cells.obs >= 50]
    res["entry"] = {"lomo_log_loss": ll, "lomo_log_loss_position_only": ll_pos,
                    "gain_vs_position_%": (1 - ll / ll_pos) * 100,
                    "decile_ratio": cal.ratio.round(3).tolist(), "decile_entries": cal.obs.astype(int).tolist(),
                    "deciles_ok": bool(cal[cal.obs >= 100].ratio.between(0.8, 1.25).all()),
                    "cells_50plus": int(len(big)), "cells_ok_share": float(big.ratio.between(0.8, 1.25).mean()),
                    "fit_s": round(time.time() - t0, 1)}
    res["entry"]["bar1"] = bool(ll < ll_pos and res["entry"]["deciles_ok"] and res["entry"]["cells_ok_share"] >= 0.8)
    cells.reset_index().to_csv(OUT / "opt_entry_cells.csv", index=False)
    entry = entry_pipeline().fit(X, y)

    # danger: one row per entering reception (the triangle-moment closest before it)
    ent = t[t.entry].sort_values("frame").drop_duplicates(["match_id", "entry_ev"], keep="last").reset_index(drop=True)
    Xd, yd = ent[["phase", "cx"]], ent.entry_xg.to_numpy()
    _, dev = lomo(ent, danger_pipeline, Xd, yd, mean_poisson_deviance, pred="value")
    _, dev0 = lomo(ent, lambda: danger_pipeline(depth=False), Xd, yd, mean_poisson_deviance, pred="value")
    res["danger"] = {"entries": int(len(ent)), "lomo_deviance": dev, "lomo_deviance_phase_only": dev0,
                     "bar2": bool(dev < dev0)}
    danger = danger_pipeline(depth=res["danger"]["bar2"]).fit(Xd, yd)

    # switch
    mm = moment_terms(t, mo)
    mm = mm[mm.phase.isin(BLOCKS)].reset_index(drop=True)
    Xs, ys = switch_frame(mm), mm.switch.to_numpy().astype(int)
    _, lls = lomo(mm, switch_pipeline, Xs, ys, log_loss)
    _, lls0 = lomo(mm, lambda: switch_pipeline(hole=False), Xs, ys, log_loss)
    xg_sw = mm[mm.switch].groupby("phase").switch_xg.mean().reindex(BLOCKS).to_dict()
    res["switch"] = {"moments": int(len(mm)), "lomo_log_loss": lls, "lomo_log_loss_no_hole": lls0,
                     "xg_per_switch": xg_sw, "bar3": bool(lls < lls0)}
    switch = switch_pipeline().fit(Xs, ys) if res["switch"]["bar3"] else None

    # the numpy scorer must give the pipelines' own predictions (guard: plan R8)
    rs = np.random.default_rng(SEED)
    i = rs.choice(len(t), 20000, replace=False)
    Xi = X.iloc[i]
    gap = [np.abs(Fast(entry, "logit").predict({c: Xi[c].to_numpy() for c in Xi}) - entry.predict_proba(Xi)[:, 1]).max(),
           np.abs(Fast(danger, "log").predict({"phase": Xi.phase.to_numpy(), "cx": Xi.cx.to_numpy()})
                  - danger.predict(Xi[["phase", "cx"]])).max()]
    if switch is not None:
        Xj = Xs.iloc[rs.choice(len(Xs), 20000, replace=False)]
        gap.append(np.abs(Fast(switch, "logit").predict({c: Xj[c].to_numpy() for c in Xj})
                          - switch.predict_proba(Xj)[:, 1]).max())
    res["fast_scorer_max_gap"] = float(max(gap))
    assert max(gap) < FAST_TOL, f"numpy scorer differs from the pipelines by {max(gap)}"

    with open(MODELS, "wb") as fh:
        pickle.dump({"entry": entry, "danger": danger, "switch": switch, "xg_per_switch": xg_sw}, fh)
    (OUT / "opt_models.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8", newline="\n")
    print(json.dumps(res, indent=2, default=float))
    print(cal.round(4).to_string())


def variants():
    """Model variants for the sensitivity runs (plan R7), fitted on all data; validation is the main models' job:
    danger_phase (danger a per-phase constant), no_att (entry without the attacker-in-hole term), team (entry with
    the attacking team's own term)."""
    t, _ = T3.build(False)
    t = t[t.phase.isin(BLOCKS)].reset_index(drop=True)
    main = load_models()
    X, y = entry_frame(t), t.entry.to_numpy().astype(int)
    ent = t[t.entry].sort_values("frame").drop_duplicates(["match_id", "entry_ev"], keep="last")
    out = {
        "danger_phase": {"danger": danger_pipeline(depth=False).fit(ent[["phase", "cx"]], ent.entry_xg.to_numpy())},
        "no_att": {"entry": entry_pipeline(attackers=False).fit(X, y)},
        "team": {"entry": entry_pipeline(team=True).fit(X.assign(att_team=attacking_team(t)), y)},
    }
    Xt = X.assign(att_team=attacking_team(t)).sample(20000, random_state=SEED)
    tm = out["team"]["entry"]
    gap = np.abs(Fast(tm, "logit").predict({c: Xt[c].to_numpy() for c in Xt}) - tm.predict_proba(Xt)[:, 1]).max()
    assert gap < FAST_TOL, f"numpy scorer differs from the team pipeline by {gap}"
    for name, parts in out.items():
        M = {k: main[k] for k in ("entry", "danger", "switch", "xg_per_switch")}
        M.update(parts)
        M["team"] = name == "team"
        with open(OUT / f"shape_models_{name}.pkl", "wb") as fh:
            pickle.dump(M, fh)
        print("saved", name)


# ------------------------------------------------------------------------------------------------ objective
class Fast:
    """A fitted pipeline (ColumnTransformer of splines, passthrough and one-hot, then a GLM) scored in numpy from its
    own fitted transformers and coefficients: the optimiser calls it thousands of times per moment, where sklearn's
    per-call checks dominate. Checked equal to the pipeline's own predictions in `models` (FAST_TOL)."""
    def __init__(self, pipe, link: str):
        ct, est = pipe[0], pipe[-1]
        self.parts = [(tr, list(cols)) for name, tr, cols in ct.transformers_ if name != "remainder"]
        self.coef, self.b, self.link = est.coef_.ravel(), float(np.ravel(est.intercept_)[0]), link

    def predict(self, cols: dict) -> np.ndarray:
        n = max(len(np.atleast_1d(v)) for v in cols.values())
        blocks = []
        for tr, names in self.parts:
            # sklearn 1.9 stores a fitted "passthrough" as an identity FunctionTransformer
            if (isinstance(tr, str) and tr == "passthrough") or (isinstance(tr, FunctionTransformer) and tr.func is None):
                blocks.append(np.column_stack([np.broadcast_to(cols[c], n) for c in names]).astype(float))
            elif isinstance(tr, SplineTransformer):
                blocks.append(tr.transform(np.column_stack([np.broadcast_to(cols[c], n) for c in names]).astype(float)))
            elif isinstance(tr, OneHotEncoder):
                cats = tr.categories_[0]
                if tr.drop_idx_ is not None:
                    cats = np.delete(cats, tr.drop_idx_[0])
                v = np.broadcast_to(np.asarray(cols[names[0]]), n)
                blocks.append((v[:, None] == cats[None, :]).astype(float))
            else:
                raise TypeError(f"unexpected transformer {tr!r}")
        eta = np.hstack(blocks) @ self.coef + self.b
        return 1 / (1 + np.exp(-eta)) if self.link == "logit" else np.exp(eta)


FAST_TOL = 1e-9


def load_models(path=None) -> dict:
    with open(path or MODELS, "rb") as fh:
        M = pickle.load(fh)
    M["f_entry"] = Fast(M["entry"], "logit")
    M["f_danger"] = Fast(M["danger"], "log")
    M["f_switch"] = Fast(M["switch"], "logit") if M["switch"] is not None else None
    return M


def evaluate(P: np.ndarray, ball: np.ndarray, att: np.ndarray, phase: str, M: dict, team=None) -> tuple[float, dict]:
    """The objective for defenders at P (10, 2): entry part, switch part and their sum (xG). inf if untriangulable."""
    tr = shape.triangles(P, ball, att)
    if tr is None:
        return np.inf, {}
    cols = {"d_ball": tr["d_ball"], "cx": tr["cx"], "log_area": np.log(np.clip(tr["area"], 1.0, None)),
            "edge": tr["on_hull"].astype(int), "att_in": (tr["n_att_in"] > 0).astype(int), "phase": phase}
    if M.get("team"):
        cols["att_team"] = team
    p = M["f_entry"].predict(cols)
    danger = M["f_danger"].predict({"phase": phase, "cx": tr["cx"]})
    entry = float((p * danger).sum())
    near = tr["area"][tr["d_ball"] <= NEAR]
    terms = {"max_near": float(near.max()) if len(near) else 0.0, "ball_to_hull": float(tr["d_ball"].min()),
             "ball_h": float(ball[0]), "phase": phase}
    p_sw = float(M["f_switch"].predict(terms)[0]) if M["f_switch"] is not None else 0.0
    sw = p_sw * M["xg_per_switch"][phase]
    return entry + sw, {"entry": entry, "switch": sw, "p_switch": p_sw, "p_entry_sum": float(p.sum()), **terms}


# ------------------------------------------------------------------------------------------------ constraints
def context(P0: np.ndarray, ball: np.ndarray, reach=REACH, spacing=SPACING, band=BAND, line=LINE, no_retreat=1.0,
            same_holes=1.0, extra=None) -> dict:
    """The actual shape's reference values for the constraints. `extra`: optional function P -> array, more
    constraints as g >= 0 (idea P's back line as a unit, 7 Dec); None leaves E's constraints exactly as they were."""
    b2h, nv = shape.hull_facts(P0, ball)
    return {"P0": P0, "ball": ball, "d0": pair_distances(P0), "W0": np.ptp(P0[:, 1]), "L0": np.ptp(P0[:, 0]),
            "H0": P0[:, 0].min(), "b2h0": b2h, "near0": near3(P0, ball), "nv0": nv, "reach": reach,
            "spacing": spacing, "band": band, "line": line, "no_retreat": bool(no_retreat),
            "same_holes": bool(same_holes), "extra": extra}


def near3(P: np.ndarray, ball: np.ndarray) -> float:
    """Mean distance from the ball of the three nearest defenders."""
    return float(np.sort(np.hypot(*(P - ball).T))[:3].mean())


def constraint_values(P: np.ndarray, c: dict) -> np.ndarray:
    """Every constraint as g >= 0: reach (10); spacing (45 pairs, no closer than min(spacing, actual)); width and
    length within band (4); deepest defender's depth within line (2); and, unless switched off, no retreat from the
    ball (the block no further from it, the three nearest defenders no further on average: 2) and the same number
    of defenders on the outline, so the same number of holes (1). The last three close the ways a lower score could
    be bought without limiting where the ball enters (plan decision 7)."""
    W, Ln, H = np.ptp(P[:, 1]), np.ptp(P[:, 0]), P[:, 0].min()
    g = [c["reach"] - np.hypot(*(P - c["P0"]).T), pair_distances(P) - np.minimum(c["spacing"], c["d0"]),
         [c["band"] - (W - c["W0"]), c["band"] + (W - c["W0"]), c["band"] - (Ln - c["L0"]), c["band"] + (Ln - c["L0"]),
          c["line"] - (H - c["H0"]), c["line"] + (H - c["H0"])]]
    if c["no_retreat"] or c["same_holes"]:
        b2h, nv = shape.hull_facts(P, c["ball"])
        if c["no_retreat"]:
            g.append([c["b2h0"] - b2h, c["near0"] - near3(P, c["ball"])])
        if c["same_holes"]:
            g.append([-abs(nv - c["nv0"])])
    if c.get("extra") is not None:
        g.append(c["extra"](P))
    return np.concatenate([np.ravel(x) for x in g])


def feasible(P, c) -> bool:
    return bool((constraint_values(P, c) >= -TOL).all())


def pair_distances(P: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(len(P), 1)
    return np.hypot(*(P[:, None, :] - P[None, :, :]).transpose(2, 0, 1))[iu]


def optimise_moment(P0, ball, score, rng, n_starts=4, **consts) -> dict:
    """Best feasible shape from the actual one and n_starts - 1 feasible random starts (COBYLA), for any scoring
    function score(P) -> (value, parts), lower better (v1: `evaluate`; v2: shape_v2's linear predictor). The actual
    shape is returned unless a feasible shape beats it (plan R6)."""
    c = context(P0, ball, **consts)
    O0, parts0 = score(P0)
    best, bestO, bestparts = P0.copy(), O0, parts0
    starts = [P0.copy()]
    tries = 0
    while len(starts) < n_starts and tries < 50:
        tries += 1
        ang = rng.uniform(0, 2 * np.pi, len(P0))
        rad = c["reach"] * 0.5 * np.sqrt(rng.uniform(0, 1, len(P0)))
        S = P0 + np.c_[rad * np.cos(ang), rad * np.sin(ang)]
        if feasible(S, c):
            starts.append(S)
    n_eval = 0
    for S in starts:
        def f(z):
            nonlocal n_eval
            n_eval += 1
            return score(z.reshape(-1, 2))[0]
        r = minimize(f, S.ravel(), method="COBYLA",
                     constraints=[{"type": "ineq", "fun": lambda z: constraint_values(z.reshape(-1, 2), c)}],
                     options={"rhobeg": 1.0, "maxiter": 400, "tol": 1e-4})
        P = r.x.reshape(-1, 2)
        if not feasible(P, c):
            continue
        O, parts = score(P)
        if O < bestO:
            best, bestO, bestparts = P, O, parts
    assert feasible(best, c), "returned shape breaks a constraint"
    assert bestO <= O0, "returned shape is worse than the actual one"
    return {"P": best, "O0": O0, "O1": bestO, "parts0": parts0, "parts1": bestparts, "n_starts": len(starts),
            "n_eval": n_eval}


# ------------------------------------------------------------------------------------------------ running
def sample_moments(n_per_phase: int, seed=SEED) -> pd.DataFrame:
    """n settled-block moments per phase, drawn at random (fixed seed) from the third pass's moments."""
    _, mo = T3.build(False)
    mo = mo[mo.phase.isin(BLOCKS)]
    assert mo.phase.value_counts().min() >= n_per_phase, "a phase has fewer moments than asked for"
    return mo.groupby("phase").sample(n=n_per_phase, random_state=seed).reset_index(drop=True)


def positions(match_id: int) -> pd.DataFrame:
    return pd.read_parquet(T3.CACHE / f"pos_{match_id}.parquet")


def moment_arrays(pos: pd.DataFrame):
    d = pos[pos.side == "def"].sort_values("player_id")
    a = pos[pos.side == "att"]
    b = pos[pos.side == "ball"]
    return (d.player_id.to_numpy(), d[["h", "y"]].to_numpy(), a[["h", "y"]].to_numpy(), b[["h", "y"]].to_numpy()[0],
            d.seen.to_numpy())


_M = None


def _init_worker(models_path=None):
    global _M
    _M = load_models(models_path)


def _run_match(args):
    """All sampled moments of one match (one worker)."""
    mid, rows, consts, seed = args
    pos = positions(mid)
    keyed = {k: g for k, g in pos.groupby(["frame", "def_team"])}
    rng = np.random.default_rng([seed, mid])
    meta = data.metadata(mid)
    h, a = int(meta["home_team"]["id"]), int(meta["away_team"]["id"])
    other = {h: a, a: h}
    res, shapes = [], []
    for r in rows.itertuples():
        ids, P0, att, ball, seen = moment_arrays(keyed[(r.frame, r.def_team)])
        t0 = time.time()
        team = other[int(r.def_team)]
        o = optimise_moment(P0, ball, lambda P, att=att, ball=ball, ph=r.phase, tm=team: evaluate(P, ball, att, ph, _M, tm),
                            rng, **consts)
        moved = np.hypot(*(o["P"] - P0).T)
        res.append({"match_id": mid, "frame": r.frame, "def_team": r.def_team, "phase": r.phase,
                    "all_seen": bool(seen.all()), "O0": o["O0"], "O1": o["O1"],
                    **{f"{k}0": v for k, v in o["parts0"].items() if k != "phase"},
                    **{f"{k}1": v for k, v in o["parts1"].items() if k != "phase"},
                    "max_move": moved.max(), "mean_move": moved.mean(), "n_eval": o["n_eval"],
                    "n_starts": o["n_starts"], "secs": time.time() - t0})
        shapes.append(pd.DataFrame({"match_id": mid, "frame": r.frame, "def_team": r.def_team, "player_id": ids,
                                    "h0": P0[:, 0], "y0": P0[:, 1], "h1": o["P"][:, 0], "y1": o["P"][:, 1]}))
    return pd.DataFrame(res), pd.concat(shapes, ignore_index=True)


def run(n_per_phase: int, tag="main", workers=16, models_path=None, **consts):
    """Optimise n moments per phase in parallel (one job per match). consts override REACH, SPACING, BAND, LINE."""
    from multiprocessing import Pool
    s = sample_moments(n_per_phase)
    jobs = [(int(mid), g, consts, SEED) for mid, g in s.groupby("match_id")]
    t0 = time.time()
    with Pool(min(workers, len(jobs)), initializer=_init_worker, initargs=(models_path,)) as pool:
        out = pool.map(_run_match, jobs)
    res = pd.concat([a for a, _ in out], ignore_index=True)
    shp = pd.concat([b for _, b in out], ignore_index=True)
    res.to_parquet(OUT / f"opt_results_{tag}.parquet")
    shp.to_parquet(OUT / f"opt_shapes_{tag}.parquet")
    print(f"{tag}: {len(res)} moments in {time.time() - t0:.0f} s; consts {consts or 'default'}")
    print(res.assign(rel=1 - res.O1 / res.O0).groupby("phase").agg(
        O0=("O0", "mean"), O1=("O1", "mean"), rel_mean=("rel", "mean"), improved_1pct=("rel", lambda x: (x > 0.01).mean()),
        secs=("secs", "median")).round(4).to_string())


def time_slice(n=10):
    """Time n moments in one process (the speed plan's slice)."""
    global _M
    _M = load_models()
    s = sample_moments(n).groupby("phase").head(-(-n // 3)).head(n)
    t0 = time.time()
    parts = [_run_match((int(mid), g, {}, SEED))[0] for mid, g in s.groupby("match_id")]
    res = pd.concat(parts, ignore_index=True)
    print(res[["phase", "O0", "O1", "max_move", "n_eval", "n_starts", "secs"]].round(4).to_string())
    print(f"{len(res)} moments, {time.time() - t0:.1f} s")


# ------------------------------------------------------------------------------------------------ checks
DEPTH_EDGES = [0, 20, 30, 40, 55, 120]
MAXNEAR_EDGES = [-1, 0.5, 50, 75, 100, 150, 1e9]
SUPPORT_MIN = 200


def raw_tables():
    """The raw binned rates the model's answer is checked against (plan bar 5) and the data's support (bar 4)."""
    t, mo = T3.build(False)
    t = t[t.phase.isin(BLOCKS)]
    cell = lambda d: (d.phase.astype(str) + "|" + pd.cut(d.d_ball, T3.DIST_EDGES, labels=False).astype(str) + "|"  # noqa: E731
                      + pd.cut(d.area, T3.AREA_EDGES, labels=False, right=False).astype(str))
    t = t.assign(cell=cell(t), depth=pd.cut(t.cx, DEPTH_EDGES, labels=False, right=False))
    entry = t.groupby("cell").entry.mean()
    ent = t[t.entry].sort_values("frame").drop_duplicates(["match_id", "entry_ev"], keep="last")
    danger = ent.groupby(["phase", "depth"]).entry_xg.mean()
    danger_phase = ent.groupby("phase").entry_xg.mean()
    support = t.groupby(t.cell + "|" + t.depth.astype(str)).size()
    mm = moment_terms(t, mo)
    mm = mm[mm.phase.isin(BLOCKS)]
    sw = mm.groupby(["phase", pd.cut(mm.max_near, MAXNEAR_EDGES, labels=False)]).switch.mean()
    xg_sw = mm[mm.switch].groupby("phase").switch_xg.mean()
    return {"cell": cell, "entry": entry, "danger": danger, "danger_phase": danger_phase, "support": support,
            "switch": sw, "xg_sw": xg_sw}


def raw_objective(P, ball, att, phase, R) -> tuple[float, float]:
    """The objective with raw binned rates in place of the models; and the share of triangles in well-supported cells."""
    tr = shape.triangles(P, ball, att)
    d = pd.DataFrame({"phase": phase, "d_ball": tr["d_ball"], "area": tr["area"], "cx": tr["cx"]})
    c = R["cell"](d)
    depth = pd.cut(d.cx, DEPTH_EDGES, labels=False, right=False)
    rate = c.map(R["entry"]).fillna(0.0).to_numpy()
    dz = np.array([R["danger"].get((phase, k), R["danger_phase"][phase]) for k in depth])
    near = tr["area"][tr["d_ball"] <= NEAR]
    b = int(pd.cut([near.max() if len(near) else 0.0], MAXNEAR_EDGES, labels=False)[0])
    sw = R["switch"].get((phase, b), 0.0) * R["xg_sw"][phase]
    supported = (c + "|" + depth.astype(str)).map(R["support"]).fillna(0).to_numpy() >= SUPPORT_MIN
    return float((rate * dz).sum() + sw), float(supported.mean())


def check(tag="main"):
    res = pd.read_parquet(OUT / f"opt_results_{tag}.parquet")
    shp = pd.read_parquet(OUT / f"opt_shapes_{tag}.parquet")
    R = raw_tables()
    rows = []
    for mid, g in res.groupby("match_id"):
        pos = positions(int(mid))
        keyed = {k: v for k, v in pos.groupby(["frame", "def_team"])}
        sm = {k: v.sort_values("player_id") for k, v in shp[shp.match_id == mid].groupby(["frame", "def_team"])}
        for r in g.itertuples():
            _, P0, att, ball, _ = moment_arrays(keyed[(r.frame, r.def_team)])
            s1 = sm[(r.frame, r.def_team)]
            P1 = s1[["h1", "y1"]].to_numpy()
            assert np.allclose(s1[["h0", "y0"]].to_numpy(), P0), "stored actual shape differs from the cache"
            r0, sup0 = raw_objective(P0, ball, att, r.phase, R)
            r1, sup1 = raw_objective(P1, ball, att, r.phase, R)
            near3_0 = np.sort(np.hypot(*(P0 - ball).T))[:3].mean()
            near3_1 = np.sort(np.hypot(*(P1 - ball).T))[:3].mean()
            rows.append({"match_id": mid, "frame": r.frame, "def_team": r.def_team, "raw0": r0, "raw1": r1,
                         "support1": sup1, "near3_0": near3_0, "near3_1": near3_1,
                         "dW": np.ptp(P1[:, 1]) - np.ptp(P0[:, 1]), "dL": np.ptp(P1[:, 0]) - np.ptp(P0[:, 0])})
    c = res.merge(pd.DataFrame(rows), on=["match_id", "frame", "def_team"])
    c.to_parquet(OUT / f"opt_checks_{tag}.parquet")
    rng = np.random.default_rng(SEED)
    out = {}
    for ph, d in c.groupby("phase"):
        mids = d.match_id.unique()
        boots = []
        for _ in range(1000):
            pick = rng.choice(mids, len(mids))
            b = pd.concat([d[d.match_id == m] for m in pick])
            boots.append(1 - b.O1.sum() / b.O0.sum())
        model_fall = 1 - d.O1.sum() / d.O0.sum()
        raw_fall = 1 - d.raw1.sum() / d.raw0.sum()
        out[ph] = {"moments": int(len(d)), "model_fall": model_fall, "model_fall_lo": float(np.quantile(boots, 0.05)),
                   "model_fall_hi": float(np.quantile(boots, 0.95)), "raw_fall": raw_fall,
                   "bar5": bool(0.5 * model_fall <= raw_fall <= 2 * model_fall),
                   "support_share": float(d.support1.mean()), "bar4_support": bool(d.support1.mean() >= 0.95),
                   "improved_1pct": float((1 - d.O1 / d.O0 > 0.01).mean()),
                   "entry_fall": 1 - d.entry1.sum() / d.entry0.sum(), "switch_change": float(d.switch1.sum() - d.switch0.sum()),
                   "max_near_change_median": float((d.max_near1 - d.max_near0).median()),
                   "near3_change_median": float((d.near3_1 - d.near3_0).median()),
                   "dW_median": float(d.dW.median()), "dL_median": float(d.dL.median()),
                   "mean_move_median": float(d.mean_move.median()), "seen_moments": int(d.all_seen.sum()),
                   "seen_model_fall": float(1 - d[d.all_seen].O1.sum() / d[d.all_seen].O0.sum())
                   if d.all_seen.any() else None}
    (OUT / f"opt_checks_{tag}.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8",
                                                newline="\n")
    print(tag)
    print(pd.DataFrame(out).T.to_string())


# ------------------------------------------------------------------------------------------------ figures
RUNS = {"main": "Main", "reach235": "Reach 2.35 m", "reach448": "Reach 4.48 m", "spacing4": "Spacing 4 m",
        "band29": "Width/length band 2.9 m", "danger_phase": "Danger constant by phase",
        "no_att": "Entry without attacker term", "team": "Entry with attacking-team term",
        "open": "No-retreat and same-holes off"}
INK, INK2, GRID = T3.INK, T3.INK2, T3.GRID


def pick_example(c: pd.DataFrame, phase: str) -> pd.Series:
    """The rule for the real-moment figure (fixed before looking): in this phase, fully seen moments with the ball
    inside or within 5 m of the block that improved by more than 1%; the one at the median relative improvement."""
    d = c[(c.phase == phase) & c.all_seen & (c.ball_to_hull0 <= 5) & (1 - c.O1 / c.O0 > 0.01)].copy()
    d["rel"] = 1 - d.O1 / d.O0
    d = d.sort_values("rel").reset_index(drop=True)
    return d.iloc[len(d) // 2]


def draw_moment(ax, P, ball, att, phase, M, team, title, P_from=None):
    from matplotlib.collections import PolyCollection
    from mplsoccer import Pitch
    tr = shape.triangles(P, ball, att)
    cols = {"d_ball": tr["d_ball"], "cx": tr["cx"], "log_area": np.log(np.clip(tr["area"], 1.0, None)),
            "edge": tr["on_hull"].astype(int), "att_in": (tr["n_att_in"] > 0).astype(int), "phase": phase}
    if M.get("team"):
        cols["att_team"] = team
    risk = M["f_entry"].predict(cols) * M["f_danger"].predict({"phase": phase, "cx": tr["cx"]}) * 100
    Pitch(pitch_type="custom", pitch_length=105, pitch_width=68, line_color="#b9b8b3", linewidth=1).draw(ax=ax)
    sh = lambda a: np.c_[a[..., 0], a[..., 1] + 34] if a.ndim == 2 else np.stack([a[..., 0], a[..., 1] + 34], -1)  # noqa: E731
    pc = PolyCollection(sh(tr["T"]), array=risk, cmap=T3.BLUE, clim=(0, 0.6), edgecolor="white", linewidth=1.1)
    ax.add_collection(pc)
    for T_, v in zip(tr["T"], risk):
        if v >= 0.05:
            cx, cy = T_.mean(0)
            ax.text(cx, cy + 34, f"{v:.2f}", ha="center", va="center", fontsize=6, color=INK)
    if P_from is not None:
        for a, b in zip(P_from, P):
            ax.annotate("", xy=(b[0], b[1] + 34), xytext=(a[0], a[1] + 34),
                        arrowprops={"arrowstyle": "->", "color": INK2, "lw": 0.9})
    ax.scatter(P[:, 0], P[:, 1] + 34, s=45, color="#2a78d6", edgecolor="white", zorder=5, label="Defenders")
    if len(att):
        ax.scatter(att[:, 0], att[:, 1] + 34, s=45, color="#eb6834", edgecolor="white", zorder=5, label="Attackers")
    ax.scatter(ball[0], ball[1] + 34, s=28, color=INK, zorder=6, label="Ball")
    ax.set_title(title, loc="left", fontsize=9.5, color=INK)
    return risk.sum()


def figures():
    import matplotlib.pyplot as plt
    M = load_models()
    c = pd.read_parquet(OUT / "opt_checks_main.parquet")
    shp = pd.read_parquet(OUT / "opt_shapes_main.parquet")

    # fig 9: one real moment per phase, actual vs optimised
    fig, axes = plt.subplots(3, 2, figsize=(12, 13), dpi=150)
    for row, ph in zip(axes, BLOCKS):
        ex = pick_example(c, ph)
        pos = positions(int(ex.match_id))
        k = pos[(pos.frame == ex.frame) & (pos.def_team == ex.def_team)]
        ids, P0, att, ball, _ = moment_arrays(k)
        s1 = shp[(shp.match_id == ex.match_id) & (shp.frame == ex.frame) & (shp.def_team == ex.def_team)]
        P1 = s1.sort_values("player_id")[["h1", "y1"]].to_numpy()
        meta = data.metadata(int(ex.match_id))
        h_, a_ = int(meta["home_team"]["id"]), int(meta["away_team"]["id"])
        team = a_ if int(ex.def_team) == h_ else h_
        draw_moment(row[0], P0, ball, att, ph, M, team,
                    f"{T3.LABELS[ph]}, actual: {ex.O0 * 100:.2f} xG per 100 such moments")
        draw_moment(row[1], P1, ball, att, ph, M, team,
                    f"Optimised: {ex.O1 * 100:.2f} ({(1 - ex.O1 / ex.O0) * 100:.0f}% lower); "
                    f"biggest hole near ball {ex.max_near0:.0f} → {ex.max_near1:.0f} m²", P_from=P0)
    axes[0][0].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.suptitle("Where the block could have stood: each defender within 3.4 m of where he was, same width, length "
                 "and line height (±1.9 m, ±1 m), no retreat from the ball", x=0.01, ha="left", fontsize=11.5,
                 color=INK)
    fig.text(0.01, 0.005, "Defending team's goal on the left. Hole shading and labels: modelled xG from entries into "
             "that hole within 2 s, per 100 moments. Moment per phase: the fully seen moment at the median improvement "
             "among those with the ball in or near the block that improved by more than 1%.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.015, 1, 0.97))
    fig.savefig(OUT / "fig9_optimised_moments.png")
    plt.close(fig)

    # fig 10: relative fall per phase, every run; raw-rate fall alongside
    rows = []
    for tag, label in RUNS.items():
        p = OUT / f"opt_checks_{tag}.json"
        if not p.exists():
            continue
        js = json.loads(p.read_text(encoding="utf-8"))
        for ph, v in js.items():
            rows.append({"tag": tag, "label": label, "phase": ph, **v})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "opt_summary.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), dpi=150, sharey=True)
    labels = [RUNS[t] for t in RUNS if t in set(r.tag)][::-1]
    for ax, ph in zip(axes, BLOCKS):
        d = r[r.phase == ph].set_index("label").reindex(labels)
        ys = np.arange(len(labels))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        main = d.loc[RUNS["main"]]
        ax.axvspan(main.model_fall_lo * 100, main.model_fall_hi * 100, color="#cde2fb", alpha=0.7, linewidth=0)
        ax.scatter(d.model_fall * 100, ys, color="#2a78d6", s=30, zorder=3, label="Model objective")
        ax.scatter(d.raw_fall * 100, ys, facecolor="white", edgecolor="#eb6834", s=30, zorder=3,
                   label="Raw binned rates")
        for y_, v in zip(ys, d.model_fall):
            ax.text(v * 100, y_ + 0.25, f"{v * 100:.0f}%", fontsize=6.5, color=INK2, ha="center")
        ax.set_yticks(ys, labels, fontsize=8)
        ax.set_title(T3.LABELS[ph], loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Fall in expected xG from holes, optimised vs actual (%)", fontsize=8, color=INK2)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.set_xlim(left=0)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.suptitle("How much a better share-out of the holes would cut the danger, under every check",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, "500 sampled moments per phase. Shaded: 90% match bootstrap of the main run. Raw: the same "
             "shapes scored with the third pass's binned entry and danger rates instead of the models.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(OUT / "fig10_fall_by_run.png")
    plt.close(fig)

    # fig 11: how defenders move, relative to the ball (mean move in 5 m cells)
    s = shp.merge(c[["match_id", "frame", "def_team", "phase"]], on=["match_id", "frame", "def_team"])
    balls = []
    for mid in s.match_id.unique():
        pos = positions(int(mid))
        balls.append(pos[pos.side == "ball"][["match_id", "frame", "def_team", "h", "y"]]
                     .rename(columns={"h": "bh", "y": "by"}))
    s = s.merge(pd.concat(balls), on=["match_id", "frame", "def_team"])
    s["rx"], s["ry"] = s.h0 - s.bh, (s.y0 - s.by) * np.sign(s.by.replace(0, 1))   # + towards the ball's touchline
    s["dx"], s["dy"] = s.h1 - s.h0, (s.y1 - s.y0) * np.sign(s.by.replace(0, 1))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), dpi=150, sharey=True)
    for ax, ph in zip(axes, BLOCKS):
        d = s[(s.phase == ph) & s.rx.between(-40, 15) & s.ry.between(-40, 25)].copy()
        d["gx"], d["gy"] = (d.rx // 5) * 5 + 2.5, (d.ry // 5) * 5 + 2.5
        g = d.groupby(["gx", "gy"]).agg(dx=("dx", "mean"), dy=("dy", "mean"), n=("dx", "size")).reset_index()
        g = g[g.n >= 30]
        ax.set_axisbelow(True)
        ax.grid(color=GRID, linewidth=0.6)
        ax.quiver(g.gx, g.gy, g.dx, g.dy, angles="xy", scale_units="xy", scale=0.4, color="#2a78d6", width=0.004)
        ax.scatter([0], [0], s=40, color=INK, zorder=5)
        ax.text(1, 1, "ball", fontsize=7.5, color=INK)
        ax.set_title(T3.LABELS[ph], loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Defender's depth relative to the ball (m; - = nearer own goal)", fontsize=8, color=INK2)
        ax.set_aspect("equal")
        ax.tick_params(colors=INK2, labelsize=8)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axes[0].set_ylabel("Across, relative to the ball (m; + = ball's touchline side)", fontsize=8, color=INK2)
    fig.suptitle("How the optimiser moves defenders, by where they stand relative to the ball (arrows x2.5)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, "Mean move per 5 m cell, cells with 30+ defender-moments. Main run, 500 moments per phase.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(OUT / "fig11_move_pattern.png")
    plt.close(fig)
    print(r[["tag", "phase", "model_fall", "model_fall_lo", "model_fall_hi", "raw_fall", "bar5", "support_share",
             "max_near_change_median", "near3_change_median"]].round(3).to_string(index=False))


def parse_kv(args):
    out = {}
    for a in args:
        k, v = a.split("=", 1)
        out[k] = v if k in ("tag", "models_path") else float(v)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "models"
    if cmd == "models":
        models()
    elif cmd == "time":
        time_slice(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    elif cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 500, **parse_kv(sys.argv[3:]))
    elif cmd == "variants":
        variants()
    elif cmd == "figures":
        figures()
    elif cmd == "check":
        check(sys.argv[2] if len(sys.argv) > 2 else "main")
    else:
        raise SystemExit(f"unknown command {cmd}")
