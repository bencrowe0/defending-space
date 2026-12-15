"""The holes inside a defending block: Delaunay triangles of its 10 outfield players and their features (idea E).

One implementation for the third exploration pass (`ideas/E_between_lines/third_pass.py`), which learns how often
and how dangerously each kind of hole is entered, and the shape optimiser (`ideas/E_between_lines/optimise_shape.py`),
which recomputes the same features after moving defenders. Positions are in the defending team's frame: `h` = depth
from its own goal line (m), `y` across the pitch (m).

Triangulation: scipy's Delaunay (qhull). Definitions: ideas/E_between_lines/exploration.md, "Third pass definitions".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, Delaunay, QhullError

SHOT_WINDOW = 100      # frames: 10 s of xG after a reception


def tri_area(p: np.ndarray) -> np.ndarray:
    """Areas of triangles p (n, 3, 2)."""
    u, v = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    return 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])


def inside(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Points q (m, 2) inside or on triangles p (n, 3, 2): (n, m) booleans (signs of the three edge cross products)."""
    def cross(a, b, c):
        return (b[:, None, 0] - a[:, None, 0]) * (c[None, :, 1] - a[:, None, 1]) - \
               (b[:, None, 1] - a[:, None, 1]) * (c[None, :, 0] - a[:, None, 0])
    d1, d2, d3 = cross(p[:, 0], p[:, 1], q), cross(p[:, 1], p[:, 2], q), cross(p[:, 2], p[:, 0], q)
    neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    return ~(neg & pos)


def dist_point_tri(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Distance from one point q (2,) to each triangle p (n, 3, 2); 0 inside."""
    best = np.full(len(p), np.inf)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = p[:, i], p[:, j]
        ab = b - a
        t = np.clip(((q - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
        best = np.minimum(best, np.linalg.norm(a + t[:, None] * ab - q, axis=1))
    best[inside(p, q[None, :])[:, 0]] = 0.0
    return best


def min_angle(p: np.ndarray) -> np.ndarray:
    """Smallest interior angle of each triangle (degrees)."""
    a = np.linalg.norm(p[:, 1] - p[:, 2], axis=1)
    b = np.linalg.norm(p[:, 0] - p[:, 2], axis=1)
    c = np.linalg.norm(p[:, 0] - p[:, 1], axis=1)
    ang = [np.arccos(np.clip((b ** 2 + c ** 2 - a ** 2) / (2 * b * c + 1e-9), -1, 1)),
           np.arccos(np.clip((a ** 2 + c ** 2 - b ** 2) / (2 * a * c + 1e-9), -1, 1))]
    ang.append(np.pi - ang[0] - ang[1])
    return np.degrees(np.min(ang, axis=0))


def triangles(P: np.ndarray, ball: np.ndarray, att: np.ndarray) -> dict | None:
    """Triangle features for one moment. P: the 10 defenders (10, 2); ball (2,); att: attacking outfield players
    (k, 2), may be empty. None when qhull can't triangulate (e.g. collinear players)."""
    try:
        tri = Delaunay(P)
    except QhullError:
        return None
    S = tri.simplices
    T = P[S]
    area = tri_area(T)
    edges = np.stack([np.linalg.norm(T[:, 0] - T[:, 1], axis=1), np.linalg.norm(T[:, 1] - T[:, 2], axis=1),
                      np.linalg.norm(T[:, 2] - T[:, 0], axis=1)])
    return {
        "simplices": S, "T": T, "area": area, "long_edge": edges.max(axis=0), "min_angle": min_angle(T),
        "cx": T[:, :, 0].mean(1), "cy": T[:, :, 1].mean(1), "on_hull": (tri.neighbors == -1).any(axis=1),
        "d_ball": dist_point_tri(T, ball),
        "n_att_in": inside(T, att).sum(axis=1) if len(att) else np.zeros(len(S), int),
    }


def hull_facts(P: np.ndarray, q: np.ndarray) -> tuple[float, int]:
    """Distance from point q to the convex hull of P (0 inside or on it) and the number of hull vertices. Same value
    as `triangles(...)["d_ball"].min()`, without triangulating."""
    try:
        hull = ConvexHull(P)
    except QhullError:
        return np.inf, 0
    V = P[hull.vertices]                                   # counter-clockwise
    a, b = V, np.roll(V, -1, axis=0)
    ab = b - a
    cross = ab[:, 0] * (q[1] - a[:, 1]) - ab[:, 1] * (q[0] - a[:, 0])
    if (cross >= 0).all():
        return 0.0, len(V)
    t = np.clip(((q - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
    return float(np.linalg.norm(a + t[:, None] * ab - q, axis=1).min()), len(V)


# ------------------------------------------------------------------------------------------------ v2 levers
# Idea E v2 (plan docs/plans/2026-11-24-shape-v2.md, R3, R6): one moment's levers, recomputed after any move.
NEAR = 10.0          # m: a hole counts as near the ball within this distance
GS_REACH = 10.0      # m: an attacker is a back-four defender's runner only within this distance of him
OFFSIDE_TOL = 1.0    # m: runners more than this beyond the deepest defender are left out (offside-ish)
SHOULDER = 2.0       # m: attackers this close to the deepest defender's depth are "on the shoulder"
LEVERS = ["max_near", "att_in", "runners", "flat", "press"]
DROPPED = ["width", "length", "back_gap", "shoulder", "inside_block", "hole_depth"]


def goal_points(width: float) -> np.ndarray:
    """Option 2's extra vertices: the defending team's goal line at both touchlines and the middle (h = 0)."""
    return np.array([[0.0, -width / 2], [0.0, 0.0], [0.0, width / 2]])


def levers(P: np.ndarray, ball: np.ndarray, att: np.ndarray, back: np.ndarray, option: int,
           width: float | None = None) -> dict | None:
    """Levers, moving context and dropped measures for defenders P (10, 2), ball (2,), attackers att (k, 2) and the
    back four's row indices `back` (4,). Option 1 triangulates the defenders; option 2 the defenders plus
    `goal_points(width)`, so holes behind the back line count. None when the shape can't be triangulated."""
    if option not in (1, 2):
        raise ValueError(f"option must be 1 or 2, not {option!r}")
    if option == 2 and width is None:
        raise ValueError("option 2 needs the pitch width")
    att = np.asarray(att, float).reshape(-1, 2)
    pts = P if option == 1 else np.vstack([P, goal_points(width)])
    tr = triangles(pts, ball, att)
    if tr is None:
        return None
    near = tr["d_ball"] <= NEAR
    if near.any():
        i = np.flatnonzero(near)[np.argmax(tr["area"][near])]
        max_near, att_in, hole_depth = float(tr["area"][i]), int(tr["n_att_in"][i] > 0), float(tr["cx"][i])
    else:
        max_near, att_in, hole_depth = 0.0, 0, float(ball[0])     # no hole near the ball: depth = the ball's
    B = P[back]
    line = float(P[:, 0].min())
    runners = shoulder = inside_block = 0
    if len(att):
        D = np.hypot(att[:, None, 0] - B[None, :, 0], att[:, None, 1] - B[None, :, 1])
        j = D.argmin(axis=1)
        runners = int(((D[np.arange(len(att)), j] <= GS_REACH) & (att[:, 0] < B[j, 0])
                       & (att[:, 0] >= line - OFFSIDE_TOL)).sum())
        shoulder = int(((np.abs(att[:, 0] - line) <= SHOULDER) & (att[:, 1] >= B[:, 1].min())
                        & (att[:, 1] <= B[:, 1].max())).sum())
        try:
            inside_block = int((Delaunay(P).find_simplex(att) >= 0).sum())
        except QhullError:
            inside_block = 0
    b2h, _ = hull_facts(P, ball)
    by = np.sort(B[:, 1])
    return {"max_near": max_near, "att_in": att_in, "runners": runners, "flat": float(np.ptp(B[:, 0])),
            "press": float(np.hypot(*(P - ball).T).min()), "ball_to_block": b2h, "line": line,
            "width": float(np.ptp(P[:, 1])), "length": float(np.ptp(P[:, 0])), "back_gap": float(np.diff(by).max()),
            "shoulder": shoulder, "inside_block": inside_block, "hole_depth": hole_depth}


def receptions(m, other: dict, dirs: dict, length: float, shots: pd.DataFrame) -> pd.DataFrame:
    """Every reception (player possession starting with a reception) in the defending team's frame (`rh`, `ry`), with
    the project xG of the receiving team's shots in the same period within 10 s after it (`xg10`)."""
    ev = m.events
    rec = ev[(ev.event_type == "player_possession") & ev.start_type.astype(str).str.endswith("_reception")
             & ev.frame_start.notna() & ev.x_start_trk.notna()][["event_id", "frame_start", "period", "team_id",
                                                                 "x_start_trk", "y_start_trk"]].copy()
    rec = rec.astype({"frame_start": "int64", "team_id": "int64", "period": "int64"})
    rec["def_team"] = rec.team_id.map(other)
    dd = np.array([dirs[(int(t), int(p))] for t, p in zip(rec.def_team, rec.period)])
    rec["rh"], rec["ry"] = rec.x_start_trk.to_numpy() * dd + length / 2, rec.y_start_trk.to_numpy() * dd
    rec["xg10"] = 0.0
    for s in shots.itertuples():
        hit = (rec.team_id == s.team_id) & (rec.period == s.period) & (rec.frame_start <= s.frame_end) \
            & (rec.frame_start >= s.frame_end - SHOT_WINDOW)
        rec.loc[hit, "xg10"] += s.xg
    return rec
