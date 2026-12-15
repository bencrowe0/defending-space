"""Idea E: the triangle geometry shared by the third pass and the shape optimiser (ac2.shape)."""
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from ac2 import shape

ROOT = Path(__file__).resolve().parents[1]
UNIT = np.array([[[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]]])


def block(seed=0):
    rng = np.random.default_rng(seed)
    return np.c_[rng.uniform(20, 50, 10), rng.uniform(-25, 25, 10)]


def test_area_of_a_right_triangle():
    assert shape.tri_area(UNIT)[0] == 6.0


def test_inside_counts_interior_and_edge_not_outside():
    q = np.array([[1.0, 1.0], [2.0, 0.0], [4.0, 3.0]])
    assert shape.inside(UNIT, q)[0].tolist() == [True, True, False]


def test_distance_is_zero_inside_and_exact_outside():
    assert shape.dist_point_tri(UNIT, np.array([1.0, 1.0]))[0] == 0.0
    assert np.isclose(shape.dist_point_tri(UNIT, np.array([2.0, -5.0]))[0], 5.0)
    # nearest point is the vertex (4, 0)
    assert np.isclose(shape.dist_point_tri(UNIT, np.array([7.0, -4.0]))[0], 5.0)


def test_min_angle_of_equilateral_is_60():
    eq = np.array([[[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]]])
    assert np.isclose(shape.min_angle(eq)[0], 60.0)


def test_triangles_tile_the_hull():
    P = block()
    tr = shape.triangles(P, np.array([35.0, 0.0]), np.empty((0, 2)))
    assert np.isclose(tr["area"].sum(), ConvexHull(P).volume)
    # a triangle is on the hull exactly when one of its edges is a hull edge
    hull_edges = {tuple(sorted(e)) for e in ConvexHull(P).simplices}
    expect = [any(tuple(sorted((s[i], s[j]))) in hull_edges for i, j in ((0, 1), (1, 2), (0, 2)))
              for s in tr["simplices"]]
    assert tr["on_hull"].tolist() == expect


def test_attackers_and_ball_are_located():
    P = block(1)
    tr = shape.triangles(P, P[:3].mean(0), np.array([P[:3].mean(0), [200.0, 200.0]]))
    assert tr["n_att_in"].sum() >= 1          # the centroid of three defenders is inside the hull
    assert tr["d_ball"].min() == 0.0
    assert (tr["d_ball"] >= 0).all()


def test_collinear_players_give_none():
    P = np.c_[np.arange(10.0), np.arange(10.0)]
    assert shape.triangles(P, np.zeros(2), np.empty((0, 2))) is None


def test_third_pass_has_no_geometry_of_its_own():
    """One implementation: the pass and the optimiser both use ac2.shape (plan decision 4)."""
    src = (ROOT / "ideas" / "E_between_lines" / "third_pass.py").read_text(encoding="utf-8")
    for name in ("def tri_area", "def inside", "def dist_point_tri", "def min_angle", "Delaunay("):
        assert name not in src


def test_hull_facts_match_the_triangles():
    rng = np.random.default_rng(5)
    for _ in range(50):
        P = block(int(rng.integers(1000)))
        q = np.r_[rng.uniform(0, 80), rng.uniform(-40, 40)]
        d, nv = shape.hull_facts(P, q)
        assert np.isclose(d, shape.triangles(P, q, np.empty((0, 2)))["d_ball"].min())
        assert nv == len(ConvexHull(P).vertices)


# ---- idea E v2 levers (plan docs/plans/2026-11-24-shape-v2.md, R3)
def flat_block():
    """A 4-4-2 block defending the goal at h = 0: back four at h = 30, midfield at 40, front two at 50."""
    back = [[30.0, -20], [30.0, -7], [30.0, 7], [30.0, 20]]
    mid = [[40.0, -20], [40.0, -7], [40.0, 7], [40.0, 20]]
    front = [[50.0, -5], [50.0, 5]]
    return np.array(back + mid + front), np.arange(4)


def test_levers_flat_line_no_attackers():
    P, back = flat_block()
    lv = shape.levers(P, np.array([35.0, 0.0]), np.empty((0, 2)), back, 1)
    assert lv["flat"] == 0.0 and lv["line"] == 30.0 and lv["runners"] == 0 and lv["att_in"] == 0
    assert np.isclose(lv["press"], np.hypot(5, 7))          # nearest defender to (35, 0) is (30, 7) or (40, 7)
    assert lv["ball_to_block"] == 0.0 and lv["max_near"] > 0


def test_runners_are_goal_side_near_and_not_offside():
    P, back = flat_block()
    att = np.array([[27.0, 0.0],      # goal-side of (30, -7)/(30, 7), within 10 m, 3 m beyond the line: offside-ish
                    [29.5, -10.0],    # goal-side, 0.5 m beyond the line, within 10 m of (30, -7): a runner
                    [31.0, 0.0],      # in front of the line: not goal-side
                    [29.5, 34.0]])    # goal-side but 14 m from the nearest back-four player: not his runner
    lv = shape.levers(P, np.array([45.0, 0.0]), att, back, 1)
    assert lv["runners"] == 1
    assert lv["shoulder"] == 2        # 29.5 and 31 are within 2 m of the line; 27 is 3 m off; 34 is outside the width


def test_attacker_in_the_biggest_near_hole():
    P, back = flat_block()
    ball = np.array([35.0, 0.0])
    tr = shape.triangles(P, ball, np.empty((0, 2)))
    near = np.flatnonzero(tr["d_ball"] <= shape.NEAR)
    big = near[np.argmax(tr["area"][near])]                  # the hole levers() picks (first of any tie)
    other = near[np.argmin(tr["area"][near])]
    in_big = tr["T"][big].mean(0)[None, :]
    in_other = tr["T"][other].mean(0)[None, :]
    assert shape.levers(P, ball, np.empty((0, 2)), back, 1)["att_in"] == 0
    lv = shape.levers(P, ball, in_big, back, 1)
    assert lv["att_in"] == 1 and lv["inside_block"] == 1 and lv["max_near"] == tr["area"][big]
    assert shape.levers(P, ball, in_other, back, 1)["att_in"] == 0


def test_flatness_and_back_gap():
    P, back = flat_block()
    P[1, 0] = 33.0                                           # one centre-back steps up 3 m
    lv = shape.levers(P, np.array([45.0, 0.0]), np.empty((0, 2)), back, 1)
    assert lv["flat"] == 3.0 and lv["back_gap"] == 14.0


def test_option_2_counts_holes_behind_the_line():
    P, back = flat_block()
    ball = np.array([25.0, 0.0])                             # 5 m behind the back line
    lv1 = shape.levers(P, ball, np.empty((0, 2)), back, 1)
    lv2 = shape.levers(P, ball, np.empty((0, 2)), back, 2, width=68.0)
    assert lv2["max_near"] > lv1["max_near"]                 # the behind-line hole the ball is in is big
    tr = shape.triangles(np.vstack([P, shape.goal_points(68.0)]), ball, np.empty((0, 2)))
    assert np.isclose(tr["area"].sum(), ConvexHull(np.vstack([P, shape.goal_points(68.0)])).volume)


def test_levers_reject_bad_options():
    P, back = flat_block()
    import pytest
    with pytest.raises(ValueError):
        shape.levers(P, np.zeros(2), np.empty((0, 2)), back, 3)
    with pytest.raises(ValueError):
        shape.levers(P, np.zeros(2), np.empty((0, 2)), back, 2)
