"""A defending team's back line and midfield line at one frame, set by role (`ac2.roles`), and their shape: height,
width, flatness, the gaps across each line, the outside channels and the gap between the two lines.

Definitions fixed on 19 Nov 2026 before results were looked at: `ideas/A_runs_behind/exploration.md` ("Definitions").
Coordinates are the defending team's attacking frame (x towards the goal it attacks, +y to its left); heights are
metres from its own goal line (x + L/2).
"""
from __future__ import annotations

import numpy as np

BACK_ROLES = {"CB", "LCB", "RCB", "LB", "RB", "LWB", "RWB"}
HOLDING_ROLES = {"DM", "LDM", "RDM"}
CENTRAL_ROLES = {"CM", "LCM", "RCM"}
MID_ROLES = HOLDING_ROLES | CENTRAL_ROLES
WIDE_ROLES = {"LW", "RW"}
WIDE_DEEP_SHARE = 0.5      # a wide player is in the midfield line if over half his frames sit in grid rows B, D or M
FILLED_DEPTH = 4.0         # m: a defender between a pair, this close to its mean depth, fills the gap
DIAGONAL = 5.0             # m nearer the middle (or the touchline) at the end: an inward (outward) run
ATT_SPEED_BAND = 15.0      # m: attacker speed towards goal is read over attackers this far in front of the back line


def line_of(role: str, deep_share: float) -> str | None:
    """'back', 'mid' or None for a role (and, for wide players, his share of frames in grid rows B-M)."""
    if role in BACK_ROLES:
        return "back"
    if role in MID_ROLES or (role in WIDE_ROLES and deep_share > WIDE_DEEP_SHARE):
        return "mid"
    return None


def midfield_setup(roles) -> str:
    """The midfield line's set-up from its central roles (wide players aside)."""
    h = sum(r in HOLDING_ROLES for r in roles)
    c = sum(r in CENTRAL_ROLES for r in roles)
    if h >= 2:
        return "two holders"
    if h == 1 and c >= 1:
        return "staggered"
    if h == 0 and c >= 2:
        return "two centrals"
    if h == 1 and c == 0:
        return "one holder"
    return "other"


def measure_line(h: np.ndarray, y: np.ndarray, ball_y: float, half_width: float,
                 others_h: np.ndarray | None = None, others_y: np.ndarray | None = None) -> dict:
    """Shape of one line from its players' heights `h` and lateral positions `y` (np arrays). `others_*`: the other
    outfield defenders, for filled gaps. Gaps run right to left (ascending y)."""
    out = {"n": len(h)}
    if len(h) == 0:
        return out
    o = np.argsort(y, kind="stable")
    hs, ys = h[o], y[o]
    out.update(height=float(h.mean()), height_min=float(h.min()), height_max=float(h.max()),
               width=float(ys[-1] - ys[0]), flatness=float(h.max() - h.min()),
               chan_right=float(ys[0] + half_width), chan_left=float(half_width - ys[-1]))
    by = ball_y if np.isfinite(ball_y) else float(ys.mean())
    ball_right = by < ys.mean()
    out["chan_ball"] = out["chan_right"] if ball_right else out["chan_left"]
    out["chan_far"] = out["chan_left"] if ball_right else out["chan_right"]
    if len(h) < 2:
        return out
    gaps = np.diff(ys)
    dx = np.abs(np.diff(hs))
    filled = np.zeros(len(gaps), bool)
    if others_h is not None and len(others_h):
        mid_h = (hs[:-1] + hs[1:]) / 2
        for k in range(len(gaps)):
            between = (others_y > ys[k]) & (others_y < ys[k + 1])
            filled[k] = bool(np.any(between & (np.abs(others_h - mid_h[k]) <= FILLED_DEPTH)))
    k_max = int(np.argmax(gaps))
    k_ball = int(np.clip(np.searchsorted(ys, by) - 1, 0, len(gaps) - 1))
    out.update(gap_max=float(gaps[k_max]), gap_mean=float(gaps.mean()), gap_uneven=float(gaps[k_max] - gaps.mean()),
               gap_max_dx=float(dx[k_max]), gap_max_filled=bool(filled[k_max]),
               gap_ball=float(gaps[k_ball]), gap_ball_dx=float(dx[k_ball]), gap_ball_filled=bool(filled[k_ball]),
               dx_max=float(dx.max()), n_filled=int(filled.sum()), _ys=ys, _gaps=gaps, _dx=dx, _filled=filled)
    return out


def between(back: dict, mid: dict) -> dict:
    """Gap from the back line to the midfield line, and how much of the back line's width the midfield line screens."""
    if back.get("n", 0) == 0 or mid.get("n", 0) == 0:
        return {}
    out = {"gap_to_mid": mid["height"] - back["height"]}
    if back.get("n", 0) >= 2 and back["width"] > 0:
        b0, b1 = back["_ys"][0], back["_ys"][-1]
        m0, m1 = b0, b0
        if mid.get("n", 0) >= 2:
            m0, m1 = mid["_ys"][0], mid["_ys"][-1]
        out["screen"] = float(max(0.0, min(b1, m1) - max(b0, m0)) / (b1 - b0))
    return out


def between_band(back: dict, mid: dict) -> tuple[float | None, float | None]:
    """Heights bounding "between the lines": the back line's mean height up to the midfield line's deepest player.
    Not the midfield's mean: with a staggered midfield, part of the band behind the mean lies in front of the holding
    player (change logged 19 Nov 2026 in idea A's exploration.md). (None, None) when either line is missing."""
    if back.get("n", 0) == 0 or mid.get("n", 0) == 0:
        return None, None
    return back["height"], mid["height_min"]


def in_between(h: float, y: float, lo: float | None, hi: float | None, back_ys) -> bool:
    """Whether a point (height h, across y) lies between the lines: lo < h < hi and within the back line's width."""
    if lo is None or hi is None or len(back_ys) < 2:
        return False
    return bool(lo < h < hi and back_ys[0] <= y <= back_ys[-1])


def gap_used(back: dict, sx: float, sy: float, ex: float, ey: float, ball_y: float) -> dict:
    """The gap a run went through: where its path from (sx, sy) to (ex, ey), in heights from the defending goal,
    crosses the back line's mean height (its end point if it doesn't cross). Returns the gap kind ('inside',
    'outside'), whether it is on the ball side (outside channels), its width, the pair's depth difference and the
    gap's rank among the line's inside gaps (1 = largest)."""
    if back.get("n", 0) < 2:
        return {}
    hb = back["height"]
    if (sx - hb) * (ex - hb) <= 0 and sx != ex:
        t = (hb - sx) / (ex - sx)
        py, crossed = sy + t * (ey - sy), True
    else:
        py, crossed = ey, False
    ys, gaps = back["_ys"], back["_gaps"]
    out = {"cross_y": float(py), "crossed": crossed}
    if py < ys[0] or py > ys[-1]:
        right = py < ys[0]
        by = ball_y if np.isfinite(ball_y) else float(ys.mean())
        out.update(kind="outside", ball_side=bool(right == (by < ys.mean())),
                   width=float(back["chan_right"] if right else back["chan_left"]))
        return out
    k = int(np.clip(np.searchsorted(ys, py) - 1, 0, len(gaps) - 1))
    rank = int(1 + np.sum(gaps > gaps[k]))
    out.update(kind="inside", gap_index=k, width=float(gaps[k]), dx=float(back["_dx"][k]), rank=rank,
               n_gaps=len(gaps), filled=bool(back["_filled"][k]))
    return out


CB_ROLES = {"CB", "LCB", "RCB"}


def gap_name(right: str, left: str) -> str:
    """Name of the inside gap between two neighbouring back-line roles: 'centre' (two centre-backs), 'channel' (a
    centre-back and a full- or wing-back) or 'wide pair' (two full- or wing-backs)."""
    n = (right in CB_ROLES) + (left in CB_ROLES)
    return "centre" if n == 2 else "channel" if n == 1 else "wide pair"


def run_direction(sy: float, ey: float) -> str:
    """Inward diagonal, outward diagonal or straight, from how far across the pitch a run moves."""
    d = abs(sy) - abs(ey)
    return "inward" if d >= DIAGONAL else "outward" if d <= -DIAGONAL else "straight"
