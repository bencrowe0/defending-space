"""v2 plan (2026-11-20) task 2: goal labels from score changes and the basic xG model's shot geometry (ac2.xg)."""
import numpy as np
import pandas as pd

from ac2 import xg as X

L = 105.0


def events(rows, shots):
    """rows: (frame, team, team_score, opponent_team_score) score-carrying events; shots: (frame_end, team)."""
    ev = pd.DataFrame(rows, columns=["frame_start", "team_id", "team_score", "opponent_team_score"])
    ev["event_type"], ev["end_type"], ev["frame_end"] = "on_ball_engagement", None, ev.frame_start
    sh = pd.DataFrame(shots, columns=["frame_end", "team_id"])
    sh["frame_start"], sh["event_type"], sh["end_type"] = sh.frame_end - 20, "player_possession", "shot"
    sh["team_score"], sh["opponent_team_score"] = np.nan, np.nan
    sh["x_end"], sh["y_end"], sh["is_header"] = 40.0, 0.0, False
    return pd.concat([ev, sh], ignore_index=True)


def test_a_score_change_goes_to_the_teams_last_shot_within_180_s():
    ev = events(rows=[(100, 1, 0, 0), (2000, 2, 0, 1), (6000, 1, 1, 0), (9000, 1, 2, 0)],
                shots=[(500, 1), (1200, 1), (1300, 2), (5000, 1), (6500, 1)])
    # team 1: 0 -> 1 at 2000 (team 2's row says 0-1): last team-1 shot before is 1200 (80 s) -> goal;
    # 1 -> 2 at 9000: last team-1 shot before is 6500, 250 s earlier -> no shot within 180 s (unattributed)
    lab, rec = X.label_goals(ev, final={1: 2, 2: 0})
    assert lab.set_index("frame_end").goal.to_dict() == {500: 0, 1200: 1, 1300: 0, 5000: 0, 6500: 0}
    assert rec[1] == {"final": 2, "attributed": 1, "no_shot": 1} and rec[2] == {"final": 0, "attributed": 0, "no_shot": 0}


def test_a_goal_after_the_last_event_goes_to_the_last_shot_after_the_last_change():
    ev = events(rows=[(100, 1, 0, 0), (3000, 2, 1, 0)], shots=[(2500, 2), (5000, 1), (7000, 1)])
    # team 2 scores at 3000 (shot 2500); team 1's final 1 isn't in any event: its last shot (7000) is the goal
    lab, rec = X.label_goals(ev, final={1: 1, 2: 1})
    assert lab.set_index("frame_end").goal.to_dict() == {2500: 1, 5000: 0, 7000: 1}
    assert rec[1]["attributed"] == 1 and rec[2]["attributed"] == 1


def test_a_shot_is_never_given_two_goals():
    ev = events(rows=[(100, 1, 0, 0), (1000, 1, 1, 0), (1500, 1, 2, 0)], shots=[(900, 1)])
    lab, rec = X.label_goals(ev, final={1: 2, 2: 0})
    assert lab.goal.tolist() == [1] and rec[1] == {"final": 2, "attributed": 1, "no_shot": 1}


def test_shot_geometry_on_known_points():
    sh = pd.DataFrame({"x_end": [L / 2 - 11, L / 2, L / 2 - 20], "y_end": [0.0, 10.0, 15.0], "is_header": [False] * 3})
    g = X.geometry(sh, L)
    assert np.allclose(g.dist, [11.0, 10.0, np.hypot(20, 15)])
    assert np.isclose(g.angle.iloc[0], 2 * np.arctan(X.HALF_GOAL / 11))
    assert np.isclose(g.angle.iloc[1], 0.0)                     # on the goal line beside the post: no goal to see
    assert g.penalty_spot.tolist() == [True, False, False]


def test_angle_is_positive_and_largest_close_in_front_of_goal():
    sh = pd.DataFrame({"x_end": [L / 2 - 2, L / 2 - 2, L / 2 - 30], "y_end": [0.0, 1.0, 0.0], "is_header": [False] * 3})
    a = X.geometry(sh, L).angle.to_numpy()
    assert (a > 0).all() and a[0] > a[1] > a[2] and a[0] > np.pi / 2       # inside the six-yard box: wider than 90°


def test_triangle_distance_is_zero_inside_and_measured_outside():
    # shot from (40, 0) at a goal line x = 52.5: the triangle runs from the shot to the posts at y = ±3.66
    px = np.array([50.0, 50.0, 52.5, 30.0])
    py = np.array([0.0, 10.0, 0.0, 0.0])
    d, inside = X._triangle_dist(px, py, 40.0, 0.0, L / 2)
    assert inside.tolist() == [True, False, True, False]
    assert d[0] == 0.0 and d[2] == 0.0
    assert np.isclose(d[3], 10.0)                                   # 10 m behind the shooter, on the axis
    assert d[1] > 10.0 - X.HALF_GOAL - 0.5                          # well wide of the path


def test_soft_blocker_weight_fades_with_distance_outside_the_path():
    d, _ = X._triangle_dist(np.array([46.0, 46.0, 46.0]), np.array([0.0, 2.5, 4.0]), 40.0, 0.0, L / 2)
    w = np.exp(-d ** 2 / (2 * X.SOFT_SIGMA ** 2))
    assert w[0] == 1.0 and 0 < w[2] < w[1] <= 1.0
