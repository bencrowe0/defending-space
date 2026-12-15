"""A basic xG model fitted on the open data's own shots (idea A v2, plan docs/plans/2026-11-20-runs-behind-v2.md).

The open events carry no shot outcome, and `lead_to_goal` doesn't say a shot was scored (summed per team it disagrees
with the final score in 8 of 20 matches). So goals are labelled from score changes: `team_score` changes at the first
event after the restart (54-102 s after the shot in match 1874553), so each rise in a team's score goes to that team's
last shot before it, within GOAL_WINDOW_S. A goal still owed at full time (the final score above the last event's)
goes to the team's last shots after its last score change. A rise with no shot to give it to (an own goal, or the
shot already holding a goal) is counted as `no_shot`.

Two models, both fitted only on these shots:

- **basic (v2, 20 Nov):** the standard logistic on distance and angle (after Pollard & Reep 1997, The Statistician
  46(4), and Pollard, Ensum & Taylor 2004, Int J Soccer Sci 2(1)) plus header. `fit_xg` / `xg`; idea A's saved
  results use it.
- **track (v3, 24 Nov):** the basic terms plus the defending team's positions at the shot frame, in a ridge-penalised
  logistic (`fit_xg_track` / `xg_track`). The default of `shots_with_xg` from 24 Nov 2026: out of match it beat the
  basic model on log loss (0.334 vs 0.344), AUC (0.746 vs 0.717) and Brier, calibrated as well; the AUC gain's 95%
  interval over matches just includes zero (`scripts/xg_compare.py`, `docs/xg_comparison.md`). Results built before
  then (ideas A-E) used the basic model. Feature choice after Iapteff, Le Coz, Rioland, Houde, Carling &
  Imbach 2025, "Toward interpretable expected goals modeling using Bayesian mixed models" (Frontiers in Sports and
  Active Living; goalkeeper distance, opponents in the shot's path, closest opponent), and the soft-blocker idea of
  Hudl StatsBomb's "Upgrading Expected Goals" (2022) and Bajons & Harringer 2025, "One xG model to rule them all?";
  the soft-blocker formula here is this project's own. The ridge penalty is a Gaussian prior centred on zero with its
  width chosen by leave-one-match-out log loss: no information from outside this data. Features (defined 24 Nov
  before any fit, in the shooter's attacking frame; posts at (L/2, ±HALF_GOAL); "opponents" = the defending team's
  outfield players; the shot spot is the event's x_end, y_end):
  - `gk_dist_line`: the defending goalkeeper's distance from his goal line (m);
  - `gk_offset`: his distance from the straight line between the shot spot and the goal centre (m);
  - `open_goal`: 1 when he is outside the triangle between the shot spot and the two posts;
  - `soft_block`: sum over opponents of exp(-d² / (2 SOFT_SIGMA²)), d = distance to that triangle (0 inside it): a
    count of players in the shot's path that fades for those just outside it;
  - `nearest_def`: distance from the shooter to the nearest opponent (m), capped at NEAREST_CAP.
  Positions are the cleaned, smoothed tracking (`cleaning.load_clean`, x_s / y_s) at the shot's frame_end. Every one
  of the 526 shots has a tracking frame at exactly that frame; `ctx_seen` marks shots whose goalkeeper and every
  opponent within SOFT_SIGMA * 3 of the triangle were seen rather than estimated.

Full credits: CREDITS.md.

Shot geometry is in the attacking team's frame, as in the events: the goal centre is at (+pitch_length / 2, 0).
Only data loaded through ac2.data (competition rule).
"""
import numpy as np
import pandas as pd

from ac2 import cleaning, data, roles

FPS = 10
GOAL_WINDOW_S = 180
HALF_GOAL = 7.32 / 2           # m, goal centre to post
PENALTY_SPOT = 11.0            # m from the goal line
SPOT_TOL = 0.6                 # m: a shot this close to the spot is flagged as a likely penalty
FORMULA = "goal ~ dist + angle + header"
SOFT_SIGMA = 0.5               # m: how fast a soft blocker's weight fades outside the shot triangle
NEAREST_CAP = 10.0             # m: nearest-opponent distance beyond this counts as 10
TRACK_FEATURES = ["dist", "angle", "header", "gk_dist_line", "gk_offset", "open_goal", "soft_block", "nearest_def"]
C_GRID = np.logspace(-2, 1, 7)  # inverse ridge strengths tried (standardised features)


def shots_of(ev: pd.DataFrame) -> pd.DataFrame:
    """Player possessions ending in a shot, ordered by the frame the shot was taken."""
    s = ev[(ev.event_type == "player_possession") & (ev.end_type == "shot")].dropna(subset=["frame_end"])
    return s.sort_values("frame_end", kind="stable").reset_index(drop=True).copy()


def label_goals(ev: pd.DataFrame, final: dict) -> tuple[pd.DataFrame, dict]:
    """The match's shots with `goal` (0/1), and per team {final, attributed, no_shot}; attributed + no_shot = final.
    `final`: team id -> goals at full time (match.json)."""
    shots = shots_of(ev)
    goal = np.zeros(len(shots), int)
    sc = ev.dropna(subset=["team_score", "opponent_team_score", "frame_start"]).sort_values("frame_start", kind="stable")
    rec = {}
    for t in final:
        own = shots.index[shots.team_id.astype("int64") == t].to_numpy()
        fr = shots.frame_end.to_numpy()[own]
        score = np.where(sc.team_id.astype("int64") == t, sc.team_score, sc.opponent_team_score).astype("int64")
        frames = sc.frame_start.to_numpy()
        prev, last_change, attributed, no_shot = 0, -np.inf, 0, 0
        for f, s_ in zip(frames, score):
            for _ in range(max(int(s_) - prev, 0)):
                k = np.searchsorted(fr, f, side="right") - 1          # last shot at or before the change
                if k >= 0 and f - fr[k] <= GOAL_WINDOW_S * FPS and goal[own[k]] == 0:
                    goal[own[k]] = 1
                    attributed += 1
                else:
                    no_shot += 1
            if s_ > prev:
                last_change = f
            prev = max(prev, int(s_))
        owed = int(final[t]) - prev
        if owed < 0:
            raise ValueError(f"team {t}: events reach {prev} goals but match.json says {final[t]}")
        late = [i for i in own[fr > last_change][::-1] if goal[i] == 0][:owed]
        goal[late] = 1
        attributed += len(late)
        no_shot += owed - len(late)
        rec[int(t)] = {"final": int(final[t]), "attributed": attributed, "no_shot": no_shot}
    return shots.assign(goal=goal), rec


def geometry(shots: pd.DataFrame, length: float) -> pd.DataFrame:
    """Distance to the goal centre (m), the angle the goal mouth subtends from the shot (radians), header 0/1, and
    whether the shot was taken from the penalty spot."""
    dx = length / 2 - shots.x_end.to_numpy(float)
    y = shots.y_end.to_numpy(float)
    angle = np.arctan2(2 * HALF_GOAL * dx, dx ** 2 + y ** 2 - HALF_GOAL ** 2)
    spot = (np.abs(dx - PENALTY_SPOT) < SPOT_TOL) & (np.abs(y) < SPOT_TOL)
    return pd.DataFrame({"dist": np.hypot(dx, y), "angle": np.clip(angle, 0.0, np.pi),
                         "header": shots.is_header.fillna(False).astype(bool).astype(int).to_numpy(),
                         "penalty_spot": spot}, index=shots.index)


def _triangle_dist(px, py, sx, sy, gx):
    """Distance from points (px, py) to the triangle shot (sx, sy), post (gx, -HALF_GOAL), post (gx, +HALF_GOAL);
    0 inside it. Returns (distance, inside)."""
    verts = [(sx, sy), (gx, -HALF_GOAL), (gx, HALF_GOAL)]

    def cross(a, b, x, y):
        return (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])

    c = [cross(verts[i], verts[(i + 1) % 3], px, py) for i in range(3)]
    inside = ((c[0] >= 0) & (c[1] >= 0) & (c[2] >= 0)) | ((c[0] <= 0) & (c[1] <= 0) & (c[2] <= 0))
    dist = np.full(np.shape(px), np.inf)
    for i in range(3):
        (ax, ay), (bx, by) = verts[i], verts[(i + 1) % 3]
        vx, vy = bx - ax, by - ay
        t = np.clip(((px - ax) * vx + (py - ay) * vy) / (vx * vx + vy * vy), 0.0, 1.0)
        dist = np.minimum(dist, np.hypot(px - (ax + t * vx), py - (ay + t * vy)))
    return np.where(inside, 0.0, dist), inside


def context(shots: pd.DataFrame, m: "cleaning.Match") -> pd.DataFrame:
    """The defending team's positions at each shot's frame_end, as the track model's features (module docstring).
    `shots` needs player_id, team_id, period, frame_end, x_end, y_end."""
    meta = m.meta
    gx = float(meta["pitch_length"]) / 2
    lu = roles.lineup(meta).set_index("player_id")
    dirs = roles.directions(meta)
    p = m.players[["frame", "player_id", "x_s", "y_s", "is_detected"]].dropna(subset=["x_s", "y_s"])
    p = p[p.frame.isin(shots.frame_end.astype(int))]
    p = p.assign(team_id=p.player_id.map(lu.team_id), is_gk=p.player_id.map(lu.is_gk).fillna(False).astype(bool))
    byf = {int(f): g for f, g in p.groupby("frame")}
    rows = []
    for i, s in shots.iterrows():
        fp = byf.get(int(s.frame_end))
        if fp is None:
            raise ValueError(f"match {m.match_id}: no tracking at shot frame {int(s.frame_end)}")
        d = dirs[(int(s.team_id), int(s.period))]
        opp = fp[fp.team_id != int(s.team_id)]
        ax, ay = opp.x_s.to_numpy() * d, opp.y_s.to_numpy() * d
        sx, sy = float(s.x_end), float(s.y_end)
        tri, inside = _triangle_dist(ax, ay, sx, sy, gx)
        gk, out = opp.is_gk.to_numpy(), ~opp.is_gk.to_numpy()
        if gk.sum() != 1:
            raise ValueError(f"match {m.match_id} frame {int(s.frame_end)}: {gk.sum()} defending goalkeepers")
        kx, ky = ax[gk][0], ay[gk][0]
        ux, uy = gx - sx, -sy
        offset = abs(ux * (ky - sy) - uy * (kx - sx)) / max(np.hypot(ux, uy), 1e-9)
        seen = opp.is_detected.to_numpy().astype(bool)
        near = out & (tri <= 3 * SOFT_SIGMA)
        rows.append({"gk_dist_line": gx - kx, "gk_offset": offset, "open_goal": int(not inside[gk][0]),
                     "soft_block": float(np.exp(-tri[out] ** 2 / (2 * SOFT_SIGMA ** 2)).sum()),
                     "nearest_def": float(min(np.hypot(ax[out] - sx, ay[out] - sy).min(), NEAREST_CAP)),
                     "ctx_seen": bool(seen[gk][0] and seen[near].all())})
    return pd.DataFrame(rows, index=shots.index)


def match_shots(match_id: int, with_context: bool = True) -> tuple[pd.DataFrame, dict]:
    """One match's shots with goal labels, geometry and (by default) the track model's features, and its goal
    reconciliation."""
    meta = data.metadata(match_id)
    final = {int(meta["home_team"]["id"]): int(meta["home_team_score"]),
             int(meta["away_team"]["id"]): int(meta["away_team_score"])}
    lab, rec = label_goals(data.dynamic_events(match_id), final)
    g = geometry(lab, float(meta["pitch_length"]))
    cols = ["team_id", "player_id", "frame_end", "period", "x_end", "y_end", "is_header", "goal"]
    out = pd.concat([lab[cols].assign(match_id=int(match_id)), g], axis=1)
    if with_context:
        out = pd.concat([out, context(out, cleaning.load_clean(match_id))], axis=1)
    return out, rec


def shots_table(ids=None, with_context: bool = True) -> tuple[pd.DataFrame, dict]:
    """Every match's shots (all 20 by default) and the reconciliation per match and team."""
    ids = data.matches().match_id.tolist() if ids is None else ids
    parts, recs = [], {}
    for mid in ids:
        s, r = match_shots(int(mid), with_context)
        parts.append(s)
        recs[int(mid)] = r
    return pd.concat(parts, ignore_index=True), recs


def fit_xg(shots: pd.DataFrame):
    """The logistic xG model on shots not taken from the penalty spot."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    return smf.glm(FORMULA, shots[~shots.penalty_spot], family=sm.families.Binomial()).fit()


def xg(shots: pd.DataFrame, fit) -> np.ndarray:
    return fit.predict(shots).to_numpy()


def _ridge(C: float, features=TRACK_FEATURES):
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(ColumnTransformer([("z", StandardScaler(), list(features))]),
                         LogisticRegression(C=C, max_iter=5000))


def choose_c(shots: pd.DataFrame, features=TRACK_FEATURES, grid=C_GRID) -> float:
    """The ridge strength with the lowest leave-one-match-out log loss on these (non-penalty) shots."""
    from sklearn.metrics import log_loss
    s = shots[~shots.penalty_spot]
    y, mids = s.goal.to_numpy(), s.match_id.to_numpy()
    best, best_c = np.inf, None
    for C in grid:
        p = np.empty(len(s))
        for mid in np.unique(mids):
            te = mids == mid
            p[te] = _ridge(C, features).fit(s[~te], y[~te]).predict_proba(s[te])[:, 1]
        ll = log_loss(y, p, labels=[0, 1])
        if ll < best:
            best, best_c = ll, float(C)
    return best_c


def fit_xg_track(shots: pd.DataFrame, C: float | None = None, features=TRACK_FEATURES):
    """The track model (module docstring) on shots not taken from the penalty spot; C chosen by `choose_c` if None."""
    s = shots[~shots.penalty_spot]
    C = choose_c(s, features) if C is None else C
    return _ridge(C, features).fit(s, s.goal.to_numpy())


def xg_track(shots: pd.DataFrame, fit) -> np.ndarray:
    return fit.predict_proba(shots)[:, 1]


def shots_with_xg(ids=None, model: str = "track") -> pd.DataFrame:
    """Every shot (all 20 matches by default) with its xG from the model fitted on all of them: the one call any idea
    needs. Columns: match_id, team_id, player_id, frame_end, period, x_end, y_end, is_header, goal, dist, angle,
    header, penalty_spot, the track features, ctx_seen, xg. `model`: "track" (v3) or "basic" (v2). Shots from the
    penalty spot get the model's value too (the fit leaves them out). Validation: `scripts/xg_compare.py`
    (`docs/xg_comparison.md`); the basic model's first check is idea A's `model.py xg`, bar X1."""
    shots, _ = shots_table(ids)
    if model == "track":
        return shots.assign(xg=xg_track(shots, fit_xg_track(shots)))
    if model == "basic":
        return shots.assign(xg=xg(shots, fit_xg(shots)))
    raise ValueError(f"unknown xG model {model!r}")
