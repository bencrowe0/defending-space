"""Tests for ac2.threat (idea P's threat model; plan docs/plans/2026-11-27-threat-model.md)."""
import pytest

from ac2 import threat


def test_split_is_six_and_fourteen():
    d, t = threat.design_ids(), threat.test_ids()
    assert len(d) == 6 and len(t) == 14 and not set(d) & set(t)


def test_design_ids_refuse_test_match():
    """R1: nothing is fitted on a test match."""
    with pytest.raises(ValueError):
        threat.require_design([threat.design_ids()[0], threat.test_ids()[0]])
    threat.require_design(threat.design_ids())          # design matches pass


def test_value_fit_refuses_test_match():
    import pandas as pd
    rec = pd.DataFrame({"match_id": [threat.test_ids()[0]], "rh": [10.0], "ry": [0.0], "y": [1]})
    with pytest.raises(ValueError):
        threat.value_grid(rec, bandwidth=5.0)


def test_value_grid_is_a_probability_and_smooth():
    import numpy as np
    import pandas as pd
    d = threat.design_ids()[0]
    rec = pd.DataFrame({"match_id": [d] * 4, "rh": [5.0, 5.0, 60.0, 60.0], "ry": [0.0, 1.0, 0.0, 1.0],
                        "y": [1, 1, 0, 0]})
    g = threat.value_grid(rec, bandwidth=5.0)
    assert g.shape == (len(threat.GY), len(threat.GH))
    assert np.nanmin(g) >= 0 and np.nanmax(g) <= 1
    assert threat.value_at(g, 5.0, 0.0) > 0.9 and threat.value_at(g, 60.0, 0.0) < 0.1


def test_arrival_with_acceleration_from_rest():
    """From standing, a = 5 m/s², top speed 8 m/s: 6.4 m to reach top speed in 1.6 s, then 3.6 m at 8 m/s."""
    import numpy as np
    t = threat.arrival(np.array([[0.0, 0.0]]), np.zeros((1, 2)), np.array([[10.0, 0.0]]), 0.5, 8.0, accel=5.0)
    assert abs(t[0, 0] - (0.5 + 1.6 + 3.6 / 8)) < 1e-9
    # already running at top speed towards it: plain distance / speed after the reaction drift
    t2 = threat.arrival(np.array([[0.0, 0.0]]), np.array([[8.0, 0.0]]), np.array([[14.0, 0.0]]), 0.5, 8.0, accel=5.0)
    assert abs(t2[0, 0] - (0.5 + 10.0 / 8)) < 1e-9


def test_control_features_and_fitted_control():
    """Plan Q2, option D: control from what's visible; nearer attacker -> more control, nearer defender -> less."""
    import numpy as np
    still = np.zeros((1, 2))
    pts = np.array([[0.0, 0.0]])
    f = threat.control_features(np.array([[6.0, 0.0]]), still, np.array([[-3.0, 0.0]]), np.array([[2.0, 0.0]]),
                                pts, np.array([20.0, 0.0]), 10.0)
    assert np.allclose(f[0], [np.log1p(3.0), np.log1p(6.0), 2.0, 0.0, 2.0])
    coef = {"const": 0.0, "log_d_att": -1.0, "log_d_def": 1.0, "s_att": 0.2, "s_def": -0.2, "t_ball": 0.0}
    near = threat.control_fitted(threat.control_features(np.array([[6.0, 0.0]]), still, np.array([[-2.0, 0.0]]),
                                                         still, pts, np.array([20.0, 0.0]), 10.0), coef)
    far = threat.control_fitted(threat.control_features(np.array([[6.0, 0.0]]), still, np.array([[-8.0, 0.0]]),
                                                        still, pts, np.array([20.0, 0.0]), 10.0), coef)
    assert 0 < far[0] < near[0] < 1


def test_access_margin_ground_and_lofted():
    import numpy as np
    ball, pts, still = np.array([0.0, 0.0]), np.array([[30.0, 0.0]]), np.zeros((1, 2))
    far = threat.access_margin(np.array([[15.0, 30.0]]), still, ball, pts, 11.2, lofted=False)
    on_line = threat.access_margin(np.array([[15.0, 1.0]]), still, ball, pts, 11.2, lofted=False)
    assert far[0] > on_line[0]
    assert on_line[0] < 0                     # a defender standing next to the line gets there first
    # a lofted ball goes over a defender halfway along
    lofted = threat.access_margin(np.array([[15.0, 1.0]]), still, ball, pts, 13.5, lofted=True)
    assert lofted[0] > 0


def test_success_field_prefers_open_cells():
    import numpy as np
    coef_c = {"const": 0.0, "log_d_att": 0.0, "log_d_def": 1.3, "s_att": 0.0, "s_def": 0.0, "t_ball": -0.8}
    coef_s = {"const": 0.5, "logit_c": 0.9, "margin_ground": 0.4, "margin_lofted": 0.0, "lofted": -1.4}
    ball = np.array([0.0, 0.0])
    cells = np.array([[20.0, 0.0], [20.0, 20.0]])
    P_def = np.array([[19.0, 0.5]])                       # a defender standing on the first cell
    P_att = np.array([[18.0, 18.0]])
    z = np.zeros((1, 2))
    s = threat.success_field(P_def, z, P_att, z, ball, cells, coef_c, coef_s)
    assert s.shape == (2,) and s[1] > s[0] and ((s > 0) & (s < 1)).all()


def test_reach_guard_zeroes_unreachable_cells():
    """Q5 fix: a cell no onside attacker can reach by the ball's arrival (+ slack) isn't a threat."""
    import numpy as np
    coef_c = {"const": 1.3, "log_d_att": -1.6, "log_d_def": 1.8, "s_att": 0.2, "s_def": -0.1, "t_ball": -0.6}
    coef_s = {"const": 0.9, "logit_c": 0.9, "margin_ground": 0.0, "margin_lofted": 0.0, "lofted": -1.3}
    z = np.zeros((1, 2))
    cells = np.array([[10.0, 0.0], [10.0, 60.0]])           # near the attacker; far from everyone
    s = threat.success_field(np.array([[40.0, 30.0]]), z, np.array([[8.0, 0.0]]), z, np.array([0.0, 0.0]), cells,
                             coef_c, coef_s, reach_slack=threat.REACH_SLACK)
    assert s[0] > 0 and s[1] == 0


def test_moment_score_aggregations():
    import numpy as np
    t = np.array([0.1, 0.2, 0.05])
    assert threat.moment_score(t, "max") == 0.2
    soft = threat.moment_score(t, "softmax", temp=0.05)
    assert 0.2 <= soft <= 0.2 + 0.05 * np.log(3) + 1e-12


def test_pass_kwargs_cover_every_model_parameter():
    """v2 guard: every model parameter of the package's simulation is passed from our own numbers, so no package
    default (fitted on other data) can enter; a package upgrade that adds one fails here."""
    import inspect
    from accessible_space import core
    sig = set(inspect.signature(core.simulate_passes).parameters)
    kw = threat.pass_kwargs(threat.PASS_START)
    assert sig - threat._SIM_INPUTS == set(kw)
    with pytest.raises(ValueError):
        threat.pass_kwargs({"v_max": 7.0})


def test_pass_start_inside_bounds():
    for k, (lo, hi) in threat.PASS_BOUNDS.items():
        assert lo <= threat.PASS_START[k] <= hi, k


def test_ground_pass_to_open_teammate_beats_pass_into_defender():
    import numpy as np
    prm = {**threat.PASS_START, "b0": 5.0, "log_factor": -2.0}         # a fast control rate: whoever is there takes it
    att = [np.array([[15.0, 0.0, 0.0, 0.0]]), np.array([[15.0, 0.0, 0.0, 0.0]])]
    deff = [np.array([[0.0, 25.0, 0.0, 0.0]]), np.array([[7.0, 0.0, 0.0, 0.0]])]   # far away; on the path
    pos, teams = threat.pack_players(att, deff)
    r = threat.simulate_ground(pos, teams, np.zeros((2, 2)), np.zeros((2, 1)), np.full((2, 1), 12.0), prm, (105, 68),
                               fields=("attack_cum_prob", "defense_cum_prob"))
    xc, xd = r["attack_cum_prob"][:, 0, -1], r["defense_cum_prob"][:, 0, -1]
    assert xc[0] > 0.9 and xc[1] < 0.1 and xd[1] > 0.9 and ((xc >= 0) & (xc <= 1)).all()


def test_ground_pass_into_empty_space_leaving_pitch_fails():
    """Nobody near the ray: the ball runs off the pitch, nobody's ball, so it counts against the attack."""
    import numpy as np
    pos, teams = threat.pack_players([np.array([[-30.0, -20.0, 0.0, 0.0]])], [np.array([[-30.0, 20.0, 0.0, 0.0]])])
    r = threat.simulate_ground(pos, teams, np.array([[40.0, 0.0]]), np.zeros((1, 1)), np.full((1, 1), 15.0),
                               dict(threat.PASS_START), (105, 68))
    assert r["attack_cum_prob"][0, 0, -1] < 0.05


def test_pack_players_refuses_too_many():
    import numpy as np
    with pytest.raises(ValueError):
        threat.pack_players([np.zeros((threat.SLOTS + 1, 4))], [np.zeros((3, 4))])


def test_loft_and_run_layers_favour_the_side_that_arrives_first():
    import numpy as np
    prm = dict(threat.PASS_START)
    z = np.zeros((1, 2))
    pts = np.array([[20.0, 0.0], [40.0, 0.0]])
    P_att, P_def = np.array([[20.0, 2.0]]), np.array([[40.0, 2.0]])       # each side standing near one point
    d = threat.loft_delta(P_def, z, P_att, z, np.zeros(2), pts, prm)
    p = threat.loft_p(d, {"const": 0.0, "slope": 2.0})
    assert p[0] > 0.5 > p[1]
    po, ta = threat.run_open(P_def, z, P_att, z, pts, prm, 2.0)
    assert po[0] > 0.5 > po[1] and ta[0] < ta[1]
    # nobody on one side: finite, no NaN
    d0 = threat.loft_delta(np.zeros((0, 2)), np.zeros((0, 2)), P_att, z, np.zeros(2), pts, prm)
    assert np.isfinite(d0).all() and (d0 > 0).all()


def test_ray_values_and_collect_against_a_hand_example():
    import numpy as np
    r_grid = np.arange(0.0, 20.0, 2.0)                         # 10 steps
    phis = np.linspace(-np.pi, np.pi, 4, endpoint=False)       # -180, -90, 0, 90 degrees
    cum = np.zeros((4, 10))
    cum[2, 5:] = 0.8                                           # ray at 0 deg: the attack collects at 10 m
    xg = np.cos(phis)[:, None] * r_grid
    yg = np.sin(phis)[:, None] * r_grid
    grid = np.full((len(threat.GY), len(threat.GH)), 0.1)
    D = threat.ray_values(cum, xg, yg, 1, 105.0, grid)
    assert np.allclose(D, [0, 0, 0.08, 0])                    # 0.8 gained x V 0.1, only on that ray
    R = threat.ray_reach(cum, xg, yg, 1, 105.0, grid, r_grid)
    assert np.isnan(R[[0, 1, 3]]).all() and np.isclose(R[2], 10.0)   # all the value earned at 10 m
    cum2 = cum.copy()
    cum2[2, 8:] = 1.0                                          # a further 0.2 collected at 16 m
    assert np.isclose(threat.ray_reach(cum2, xg, yg, 1, 105.0, grid, r_grid)[2], (0.8 * 10 + 0.2 * 16) / 1.0)
    cells = np.array([[10.0, 0.0], [16.0, 0.0], [0.0, 10.0], [6.0, 0.0], [10 / np.sqrt(2), 10 / np.sqrt(2)]])
    G = threat.ray_collect(cum, r_grid, phis, np.zeros(2), cells, 3.0)
    assert np.isclose(G[0], 0.8) and np.isclose(G[1], 0.0) and np.isclose(G[2], 0.0)
    assert np.isclose(G[3], 0.4)                               # window 3-9 m: halfway up the 8-10 m gain
    assert np.isclose(G[4], 0.4, atol=0.05)                    # 45 deg: halfway between the 0 and 90 deg rays


def test_loft_revision_term_and_nearest():
    import numpy as np
    pts = np.array([[0.0, 0.0], [10.0, 0.0]])
    ld = threat.log_nearest(np.array([[0.0, 3.0]]), pts)
    assert np.allclose(ld, np.log1p([3.0, np.hypot(10, 3)]))
    assert np.allclose(threat.log_nearest(np.zeros((0, 2)), pts), np.log1p(100.0))
    c0 = {"const": 0.0, "slope": 1.0}
    c1 = {**c0, "log_d_def": 0.5}
    d = np.zeros(2)
    assert np.allclose(threat.loft_p(d, c0), 0.5)
    p = threat.loft_p(d, c1, ld)
    assert p[1] > p[0] > 0.5                                # a defender further from the landing: better for the attack
    with pytest.raises(ValueError):
        threat.loft_p(d, c1)


def test_landed_ball_rule_zeroes_landings_no_attacker_reaches_in_time():
    import numpy as np
    P_att, V_att = np.array([[20.0, 0.0]]), np.zeros((1, 2))
    pts = np.array([[20.0, 0.0], [0.0, 40.0], [24.0, 0.0]])  # at his feet; 45 m away, ball 3 s; 4 m away
    reach = threat.loft_reach(P_att, V_att, np.zeros(2), pts, threat.PASS_START)
    assert reach.tolist() == [True, False, True]
    assert not threat.loft_reach(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(2), pts, threat.PASS_START).any()
    c = {"const": 0.0, "slope": 1.0, "landed": True}
    assert np.allclose(threat.loft_p(np.zeros(3), c, reach=reach), [0.5, 0.0, 0.5])
    with pytest.raises(ValueError):
        threat.loft_p(np.zeros(3), c)
    assert np.allclose(threat.loft_p(np.zeros(3), {"const": 0.0, "slope": 1.0}), 0.5)   # old files: no rule


def test_calibrate_rays_sets_the_end_value_and_keeps_the_shape():
    import numpy as np
    cum = np.array([[0.0, 0.1, 0.2, 0.2], [0.0, 0.0, 0.5, 0.9]])
    cal = {"a": 1.8, "b": 0.5}
    out = threat.calibrate_rays(cum, cal)
    p = cum[:, -1]
    q = 1 / (1 + np.exp(-(cal["a"] + cal["b"] * np.log(p / (1 - p)))))
    assert np.allclose(out[:, -1], q) and np.allclose(out, cum * (q / p)[:, None])
    assert (out <= 1).all() and (np.diff(out, axis=1) >= 0).all()


def test_control_even_when_both_arrive_together_and_monotone():
    import numpy as np
    pts = np.array([[0.0, 0.0]])
    still = np.zeros((1, 2))
    prm = {"react": 0.7, "vmax": 5.0, "spread": 0.45}
    # attacker and defender the same distance away: even
    c = threat.control(np.array([[10.0, 0.0]]), still, np.array([[-10.0, 0.0]]), still, pts, 0.0, prm)
    assert abs(c[0] - 0.5) < 1e-9
    # attacker closer: more than even; nearer still: more
    c1 = threat.control(np.array([[10.0, 0.0]]), still, np.array([[-5.0, 0.0]]), still, pts, 0.0, prm)
    c2 = threat.control(np.array([[10.0, 0.0]]), still, np.array([[-2.0, 0.0]]), still, pts, 0.0, prm)
    assert 0.5 < c1[0] < c2[0] < 1
    # the ball arrives after both: contested, even
    c3 = threat.control(np.array([[10.0, 0.0]]), still, np.array([[-5.0, 0.0]]), still, pts, 10.0, prm)
    assert abs(c3[0] - 0.5) < 1e-9


def test_carry_layer_against_a_hand_example():
    import numpy as np
    prm = threat.PASS_START
    # carrier at the origin, at rest; one defender 10 m straight ahead, at rest
    P_car, V_car = np.zeros(2), np.zeros(2)
    P_def, V_def = np.array([[10.0, 0.0]]), np.zeros((1, 2))
    u = np.array([[1.0, 0.0], [-1.0, 0.0]])                     # towards the defender, away from him
    pts = threat.carry_points(np.zeros(2), u, 4)
    assert pts.shape == (2, 4, 2) and np.allclose(pts[0, :, 0], [2, 4, 6, 8]) and np.allclose(pts[1, :, 0], [-2, -4, -6, -8])
    m, tc = threat.carry_margin(P_car, V_car, P_def, V_def, pts.reshape(-1, 2), prm, prm)
    m = m.reshape(2, 4)
    assert (np.diff(m[0]) < 0).all()                            # running at him: the margin shrinks step by step
    assert (m[1] > m[0]).all()                                  # running away is always safer
    assert np.all((m >= threat.MARGIN_CLIP[0]) & (m <= threat.MARGIN_CLIP[1]))
    assert np.all(np.diff(tc.reshape(2, 4), axis=1) > 0)
    c = {"b0": -3.0, "b1": -1.0}
    S = threat.carry_survival(m, c)
    assert np.all(np.diff(S, axis=1) <= 0) and np.all((S > 0) & (S <= 1))
    assert S[1, -1] > S[0, -1]
    lam = 1 / (1 + np.exp(-(c["b0"] + c["b1"] * m[0])))
    assert np.allclose(S[0], np.cumprod(1 - lam))               # the product of (1 - hazard), by hand
    with pytest.raises(ValueError):
        threat.carry_hazard(m, {"b0": 0.0, "b1": 1.0, "log_d_def": 1.0})
    # reading cells: at the start S = 1; on a ray, linear between step ends; between two rays, linear in angle
    phis = np.array([0.0, np.pi / 2, np.pi, -np.pi / 2])
    Sr = np.array([[0.9, 0.8], [1.0, 1.0], [0.5, 0.4], [1.0, 1.0]])
    cells = np.array([[0.0, 0.0], [1.0, 0.0], [4.0, 0.0], [9.0, 0.0], [-2.0, 0.0], [np.sqrt(2), np.sqrt(2)]])
    out = threat.carry_cells(Sr, phis, np.zeros(2), cells)
    assert np.allclose(out, [1.0, 0.95, 0.8, 0.8, 0.5, (0.9 + 1.0) / 2])


def test_carry_revision2_pursuit_gap_against_a_hand_example():
    import numpy as np
    prm = dict(threat.PASS_START)
    u = np.array([[1.0, 0.0], [-1.0, 0.0]])
    t_al = threat.carry_path_times(np.zeros(2), np.zeros(2), u, prm)
    assert t_al.shape == (2, len(threat.CARRY_S_GRID)) and (np.diff(t_al, axis=1) >= 0).all() and (t_al[:, 0] == 0).all()
    times = np.array([0.5, 1.0, 1.5, 2.0])
    s = threat.carry_distance(t_al, times)
    assert (np.diff(s, axis=1) > 0).all() and np.allclose(s[0], s[1])          # at rest: same either way
    assert (threat.carry_distance(t_al, times, cap=[1.0, 50.0])[0] <= 1.0).all()
    # by hand: carrier fixed at the origin, one defender 10 m away at rest, tau 0.5 s, v_p 4 m/s
    pos = np.zeros((1, 4, 2))
    g = threat.pursuit_gap(np.array([[10.0, 0.0]]), np.zeros((1, 2)), pos, times, u[:1], 0.5, 4.0)
    assert np.allclose(g, [[10.0, 8.0, 6.0, 4.0]])
    # moving defender: keeps his velocity for tau, then closes
    g2 = threat.pursuit_gap(np.array([[10.0, 0.0]]), np.array([[-2.0, 0.0]]), pos, times, u[:1], 0.5, 4.0)
    assert np.allclose(g2, [[9.0, 7.0, 5.0, 3.0]])
    gf = threat.pursuit_gap(np.array([[10.0, 0.0]]), np.zeros((1, 2)), pos, times, u[:1], 0.5, 4.0, front=0.5)
    assert np.allclose(gf, g * 0.5)                                            # he is ahead of the run
    assert np.allclose(threat.pursuit_gap(np.array([[10.0, 0.0]]), np.zeros((1, 2)), pos, times, u[1:], 0.5, 4.0,
                                          front=0.5), g)                       # behind: unchanged
    c = {"b0": -2.0, "b1": -1.0, "c_restart": 0.5, "c_near_goal": 0.3}
    h = threat.carry_hazard2(np.array([0.0, 1.0]), c, restart=1, near_goal=0)
    z = -2.0 - np.log(np.array([0.5, 1.5])) + 0.5
    assert np.allclose(h, 1 / (1 + np.exp(-z))) and h[0] > h[1]
    # cells: per-ray distances
    phis = np.array([0.0, np.pi / 2, np.pi, -np.pi / 2])
    S = np.array([[0.9, 0.8], [1.0, 1.0], [0.5, 0.4], [1.0, 1.0]])
    sd = np.array([[2.0, 4.0], [1.0, 2.0], [3.0, 6.0], [2.0, 4.0]])
    cells = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0], [9.0, 0.0], [-1.5, 0.0]])
    assert np.allclose(threat.carry_cells_var(S, sd, phis, np.zeros(2), cells), [1.0, 0.95, 0.85, 0.8, 0.75])


def test_carry_revision3_against_a_hand_example():
    import numpy as np
    times = np.array([0.5, 1.0, 1.5, 2.0])
    pos = np.zeros((1, 4, 2))                                                   # carrier stays at the origin
    # one defender 10 m away running at him at 2 m/s; tau 0.5 s; closing 1 m/s on top
    g = threat.cv_gap(np.array([[10.0, 0.0]]), np.array([[-2.0, 0.0]]), pos, times, 0.5)
    assert np.allclose(g, [[9.0, 8.0, 7.0, 6.0]])
    gc = threat.cv_gap(np.array([[10.0, 0.0]]), np.array([[-2.0, 0.0]]), pos, times, 0.5, close=1.0)
    assert np.allclose(gc, [[9.0, 7.5, 6.0, 4.5]])
    # constant velocity carries a defender past the carrier (the model as agreed: no turning back)
    assert np.allclose(threat.cv_gap(np.array([[1.0, 0.0]]), np.array([[-4.0, 0.0]]), pos, times, 0.5), [[1, 3, 5, 7]])
    c = {"b0": -2.0, "b1": -1.0, "e1": -3.0, "e2": -1.0, "c_restart": 0.5, "c_near_goal": 0.2, "tau": 0.5}
    h = threat.carry_hazard3(np.ones(4), c, times, restart=1)
    z = -2.0 - np.log(1.5) + np.array([-3.0, -1.0, 0.0, 0.0]) + 0.5
    assert np.allclose(h, 1 / (1 + np.exp(-z)))
    hn = threat.carry_hazard3(np.ones(4), c, np.full(4, np.nan))                # unknown start: no step terms
    assert np.allclose(hn, 1 / (1 + np.exp(-(-2.0 - np.log(1.5)))))
    # field: no defenders near -> about 1 wherever reachable; unreachable cells 0; averaged over speeds
    phis = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    raw = np.array([[0.0, 0.0], [2.0, 0.0], [8.0, 0.0], [30.0, 0.0]])
    far = {"b0": -9.0, "b1": -1.0, "e1": 0.0, "e2": 0.0, "c_restart": 0.0, "c_near_goal": 0.0, "tau": 0.5}
    f = threat.carry_field3(np.zeros(2), np.array([[40.0, 30.0]]), np.zeros((1, 2)), phis, raw, far,
                            speeds=(1.0, 2.0, 5.0))
    assert np.allclose(f[[0, 1]], 1.0, atol=1e-3)                               # 2 m: every speed gets there in 2 s
    assert np.isclose(f[2], 1 / 3, atol=1e-3)                                   # 8 m: only 5 m/s
    assert f[3] == 0.0                                                          # 30 m: nobody in 2 s
    # a defender sitting on the 8-m cell lowers it
    near = dict(far, b0=-1.0, b1=-2.0)
    f2 = threat.carry_field3(np.zeros(2), np.array([[8.0, 0.0]]), np.zeros((1, 2)), phis, raw, near,
                             speeds=(1.0, 2.0, 5.0))
    assert f2[2] < f[2] and f2[0] == 1.0


def test_v3_guard_counts_the_carrier_and_matches_success_field():
    """v3 (design V3-1): a cell only the carrier reaches in time stays; v3_select.guard on the split parts (G, L,
    earliest arrival of receivers + carrier, ground ball's time) equals success_field's own guard."""
    import importlib.util
    import sys
    from pathlib import Path

    import numpy as np
    here = Path(__file__).resolve().parents[1] / "ideas" / "P_openings"
    sys.path.insert(0, str(here))
    spec = importlib.util.spec_from_file_location("v3_select", here / "v3_select.py")
    v3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v3)
    coef_c = {"const": 1.3, "log_d_att": -1.6, "log_d_def": 1.8, "s_att": 0.2, "s_def": -0.1, "t_ball": -0.6}
    coef_s = {"const": 0.9, "logit_c": 0.9, "margin_ground": 0.0, "margin_lofted": 0.0, "lofted": -1.3}
    ball = np.array([0.0, 0.0])
    P_def, V_def = np.array([[40.0, 30.0]]), np.zeros((1, 2))
    P_rec, P_car = np.array([[30.0, -25.0]]), ball[None, :]
    cells = np.array([[8.0, 1.0], [32.0, -24.0], [10.0, 60.0]])   # carrier's (running at 6 m/s); receiver's; nobody's
    PA, VA = np.vstack([P_rec, P_car]), np.array([[0.0, 0.0], [6.0, 0.0]])
    s_rec = threat.success_field(P_def, V_def, P_rec, np.zeros((1, 2)), ball, cells, coef_c, coef_s,
                                 reach_slack=threat.REACH_SLACK)
    s_v3 = threat.success_field(P_def, V_def, PA, VA, ball, cells, coef_c, coef_s, reach_slack=threat.REACH_SLACK)
    assert s_rec[0] == 0 and s_v3[0] > 0                    # the carrier's cell counts only with the carrier in
    assert s_v3[1] > 0 and s_v3[2] == 0
    full = threat.success_field(P_def, V_def, PA, VA, ball, cells, coef_c, coef_s)
    TA = threat.arrival(PA, VA, cells, threat.MOVE["react"], threat.MOVE["vmax"], threat.MOVE["accel"]).min(1)
    TB = np.hypot(cells[:, 0], cells[:, 1]) / threat.SPEED[False]
    g = v3.guard(full[None, :], np.zeros((1, 3)), TA[None, :], TB[None, :])[0]
    np.testing.assert_allclose(g, s_v3, rtol=1e-6)


def _load_idea_p(name):
    import importlib.util
    import sys
    from pathlib import Path
    here = Path(__file__).resolve().parents[1] / "ideas" / "P_openings"
    sys.path.insert(0, str(here))
    spec = importlib.util.spec_from_file_location(name, here / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v3_position_features_against_a_hand_example():
    """Task 13: the defender-position terms recomputed for a moved shape follow third_pass.py's definitions."""
    import numpy as np
    vp = _load_idea_p("v3_position")
    P = np.array([[10.0, -10.0], [12.0, 10.0], [30.0, 0.0], [40.0, 5.0]])   # h from own goal, y
    back = np.array([True, True, False, False])
    ball = np.array([35.0, 3.0])
    A = np.array([[95.0, 4.0], [90.0, 1.0], [60.0, 5.0], [94.0, 0.0]])      # attackers' h (own frame), vx
    f = vp.position_features(P, back, ball, A, 105.0)
    # hd = 10, 15, 45, 11; deepest 10 -> onside hd >= 9: all; back_h 11 -> near line hd <= 16: 10, 15, 11
    assert f["n_goalside"] == 3 and f["block_len"] == 30.0 and f["att_near_line"] == 3
    assert f["att_runners"] == 1                              # vx > 3 and nearer goal than the ball: hd 10 (vx 4)
    assert abs(f["l_press"] - np.log1p(np.hypot(5.0, 2.0))) < 1e-12
    assert f["back_h"] == 11.0                                # B's regain model: mean h of the back line


def test_v3_moves_stay_within_reach_and_spacing_with_eight_defenders():
    """R5: recommended moves never exceed the 0.7 s reach and keep spacing, for a moment with fewer than 10."""
    import numpy as np
    vp = _load_idea_p("v3_position")
    E = vp.load_e()
    rng = np.random.default_rng(1)
    P0 = np.c_[np.linspace(10, 45, 8), np.tile([-15.0, -5.0, 5.0, 15.0], 2)]
    target = np.array([60.0, 0.0])
    score = lambda P: (float(np.hypot(*(P - target).T).sum()), {})     # pull everyone towards a far point
    res = E.optimise_moment(P0, np.array([50.0, 0.0]), score, rng, n_starts=2, reach=2.0, no_retreat=0,
                            same_holes=0)
    moved = np.hypot(*(res["P"] - P0).T)
    assert res["O1"] < res["O0"] and moved.max() <= 2.0 + 1e-3
    assert E.pair_distances(res["P"]).min() >= min(E.SPACING, E.pair_distances(P0).min()) - 1e-3


def test_v3_back_line_moves_as_a_unit_within_reach():
    """7 Dec: with the line-unit constraint, back-line defenders' depth changes stay within UNIT_TOL of the line's
    mean change while the line as a whole may drop; every total move stays within reach."""
    import numpy as np
    vp = _load_idea_p("v3_position")
    E = vp.load_e()
    rng = np.random.default_rng(2)
    P0 = np.array([[20.0, -20.0], [19.0, -7.0], [21.0, 7.0], [20.0, 20.0],
                   [35.0, -15.0], [34.0, 0.0], [36.0, 15.0], [50.0, 0.0]])
    back = np.array([True] * 4 + [False] * 4)
    target = np.array([0.0, -20.0])                   # pulls the left-back alone deep: the unit must hold the line
    score = lambda P: (float(np.hypot(*(P[0] - target))), {})
    res = E.optimise_moment(P0, np.array([45.0, 0.0]), score, rng, n_starts=2, reach=2.0, no_retreat=0,
                            same_holes=0, line=1e3, extra=vp.line_unit(P0, back))
    dh = res["P"][back, 0] - P0[back, 0]
    assert res["O1"] < res["O0"]
    assert np.abs(dh - dh.mean()).max() <= vp.UNIT_TOL + 1e-3
    assert dh.mean() < -0.5                           # the line dropped together, not the full-back alone
    assert np.hypot(*(res["P"] - P0).T).max() <= 2.0 + 1e-3


def test_v3_held_speeds_make_success_continuous_when_the_nearest_defender_changes():
    """7 Dec: with control's speed columns held at the actual shape's values, moving a defender past another (so he
    becomes the nearest to a cell) changes success smoothly; without the hold it jumps (v1's s_def is +0.158)."""
    import json
    import numpy as np
    from pathlib import Path
    vp = _load_idea_p("v3_position")
    v1 = Path(vp.V1)
    if not (v1 / "threat_C_coef.json").exists():
        import pytest
        pytest.skip("v1 coefficients not built")
    coef_c = json.loads((v1 / "threat_C_coef.json").read_text(encoding="utf-8"))
    coef_s = json.loads((v1 / "threat_S_coef.json").read_text(encoding="utf-8"))
    cell = np.array([[10.0, 0.0]])
    ball = np.array([-20.0, 0.0])
    V = np.array([[-5.0, 0.0], [5.0, 0.0]])          # defender 0 runs away from the cell, defender 1 runs at it
    P_att, V_att = np.array([[5.0, 3.0]]), np.zeros((1, 2))
    from ac2 import threat
    F0 = threat.control_features(np.array([[14.0, 0.0], [16.0, 0.0]]), V, P_att, V_att, cell, ball, 11.2)
    speeds = (F0[:, 2], F0[:, 3])

    def succ(x1, held):
        P = np.array([[14.0, 0.0], [x1, 0.0]])
        G, L = vp.success_parts(P, V, P_att, V_att, ball, cell, coef_c, coef_s, speeds if held else None)
        return max(G[0], L[0])
    xs = np.linspace(16.0, 12.0, 41)                 # defender 1 walks past defender 0 towards the cell
    held = np.array([succ(x, True) for x in xs])
    free = np.array([succ(x, False) for x in xs])
    assert np.abs(np.diff(held)).max() < 0.02
    assert np.abs(np.diff(free)).max() > 2 * np.abs(np.diff(held)).max()


def test_onside_uses_the_halfway_line():
    """10 Dec: an attacker in his own half is never offside, even behind a line held in his own half."""
    import numpy as np
    tfd = _load_idea_p("threat_field")
    x = np.array([-5.0, -0.5, 0.5, 3.0])           # attacking direction +x; halfway at 0; tolerance 1 m
    on = tfd.onside_of(x, line=-10.0, ball_da=-20.0)
    assert on.tolist() == [True, True, True, False]
    off = tfd.onside_of(x, line=-10.0, ball_da=-20.0, halfway=False)
    assert off.tolist() == [False, False, False, False]
    deep = tfd.onside_of(np.array([19.0, 22.0]), line=20.0, ball_da=5.0)   # line in the defenders' half: unchanged
    assert deep.tolist() == [True, False]


def test_regain_eta_by_hand_and_refuses_unknown_terms():
    """Option B (10 Dec): the regain model's linear predictor, and a higher back line raises it when its slope is +."""
    from types import SimpleNamespace
    vr = _load_idea_p("v3_regain")
    params = {"Intercept": -0.3, "C(phase)[T.low_block]": -0.5, "C(phase)[T.medium_block]": -0.4, "ball_h": -0.04,
              "back_h": 0.04, "l_press": -0.7, "block_len": 0.02}
    row = SimpleNamespace(phase="medium_block", ball_h=50.0, back_h=30.0, l_press=1.5, block_len=35.0)
    want = -0.3 - 0.4 - 0.04 * 50 + 0.04 * 30 - 0.7 * 1.5 + 0.02 * 35
    assert abs(vr.eta(params, row) - want) < 1e-12
    high = SimpleNamespace(**{**vars(row), "phase": "high_block", "back_h": 31.0})
    assert abs(vr.eta(params, high) - (want + 0.4 + 0.04)) < 1e-12      # high block is the base phase
    with pytest.raises(AssertionError):
        vr.eta({**params, "press": 1.0}, row)


def test_low_priority_takes():
    """10 Dec: the untyped ctypes call returned 0 and runs stayed at normal priority; now it must take or raise."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    if os.name != "nt":
        pytest.skip("Windows priority classes")
    here = Path(__file__).resolve().parents[1] / "ideas" / "P_openings"
    code = ("import sys, ctypes; sys.path.insert(0, r'%s'); import importlib.util as u; "
            "s = u.spec_from_file_location('vp', r'%s'); m = u.module_from_spec(s); s.loader.exec_module(m); "
            "m.low_priority(); k = ctypes.WinDLL('kernel32'); k.GetCurrentProcess.restype = ctypes.c_void_p; "
            "k.GetPriorityClass.argtypes = [ctypes.c_void_p]; print(hex(k.GetPriorityClass(k.GetCurrentProcess())))"
            % (here, here / "v3_position.py"))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "0x4000"


def test_named_moment_runs_never_share_the_slice_files():
    """10 Dec: v3_position.main can run named moments (`only`); they must write under their own tag, and `only`
    without a name (which would overwrite the slice's files) is refused."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ideas" / "P_openings"))
    import v3_position as vp
    assert vp.tag("score_run_regain") == "_score_run_regain"
    assert vp.tag("score_run_regain", "hold") == "_score_run_regain_hold"
    assert vp.tag("rules") == "" and vp.tag("rules", "hold") == "_hold"
    with pytest.raises(AssertionError, match="only and name go together"):
        vp.main("score_run_regain", only=[(1, 2, 3)])
    with pytest.raises(AssertionError, match="only and name go together"):
        vp.main("score_run_regain", name="hold")


def test_require_frozen_checks_the_block_and_its_pinned_files(tmp_path):
    """10 Dec (task 14): the third look refuses to run without its block, with two blocks, or when a pinned file
    has changed since the freeze; strict=False reports instead of raising (a rebuild from scratch)."""
    import hashlib
    proj = tmp_path / "proj"
    (proj / "docs" / "plans").mkdir(parents=True)
    (proj / "out").mkdir()
    f = proj / "out" / "m.json"
    f.write_text('{"a": 1}', encoding="utf-8")
    h = hashlib.sha256(f.read_bytes()).hexdigest()
    doc = proj / "docs" / "plans" / "design.md"
    doc.write_text(f"## Other\n\n## Frozen settings v9\n\n- `out/m.json` sha256 `{h}`\n\n## Next\n", encoding="utf-8")
    assert threat.require_frozen("## Frozen settings v9", doc=doc) == {}
    with pytest.raises(SystemExit, match="0 '## Frozen settings v8' blocks"):
        threat.require_frozen("## Frozen settings v8", doc=doc)
    f.write_text('{"a": 2}', encoding="utf-8")
    with pytest.raises(SystemExit, match="changed since the freeze"):
        threat.require_frozen("## Frozen settings v9", doc=doc)
    assert threat.require_frozen("## Frozen settings v9", strict=False, doc=doc) == {"out/m.json": "changed since the freeze"}
    doc.write_text(doc.read_text(encoding="utf-8") + "\n## Frozen settings v9\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="2 '## Frozen settings v9' blocks"):
        threat.require_frozen("## Frozen settings v9", doc=doc)


def test_frozen_settings_v3_block_pins_every_fitted_file():
    """The real block: present once, pins the seven files the third look uses, and they are unchanged."""
    import re
    text = threat.DESIGN_DOC.read_text(encoding="utf-8")
    body = text.split("## Frozen settings v3", 1)[1].split("\n## ", 1)[0]
    pinned = {p for p, _ in re.findall(threat._HASHED, body)}
    assert {"ideas/P_openings/output/v1/threat_C_coef.json", "ideas/P_openings/output/v1/threat_S_coef.json",
            "ideas/P_openings/output/v1/threat_V_final.npy", "ideas/P_openings/output/v3/v3_pick.json",
            "ideas/P_openings/output/v3/v3_danger_model.pkl", "ideas/P_openings/output/v3/v3_regain.json",
            "ideas/P_openings/split.json"} == pinned
    if not (threat.DESIGN_DOC.parents[2] / "ideas/P_openings/output/v3/v3_pick.json").exists():
        pytest.skip("outputs not built here")
    assert threat.require_frozen("## Frozen settings v3") == {}


def test_v3_test_runs_once(tmp_path, monkeypatch):
    """10 Dec (task 15): the third look refuses once its result file exists, before reading anything."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ideas" / "P_openings"))
    import v3_test
    done = tmp_path / "v3_test_result.txt"
    done.write_text("x", encoding="utf-8")
    monkeypatch.setattr(v3_test, "RESULT", done)
    with pytest.raises(SystemExit, match="the test runs once"):
        v3_test.test()


def _anchor_toy(vp, E, typ, seed=0):
    """Task 18 toy: a back four and six more, a start S0 a few metres from the real shape, the anchored reach and the
    back line as a unit; the score pulls the back line deep."""
    import numpy as np
    P0 = np.array([[20.0, -20.0], [19.0, -7.0], [21.0, 7.0], [20.0, 20.0], [35.0, -15.0], [34.0, 0.0],
                   [36.0, 15.0], [48.0, -8.0], [50.0, 8.0], [45.0, 0.0]])
    back = np.array([True] * 4 + [False] * 6)
    rng = np.random.default_rng(seed)
    S0 = P0 + rng.uniform(-3.0, 3.0, P0.shape)
    went = np.hypot(*(P0 - S0).T)
    reach_i = np.maximum(typ, went)
    c = E.context(P0, np.array([55.0, 0.0]), reach=1e3, no_retreat=0.0, line=1e3,
                  extra=vp.anchor_constraint(S0, reach_i, vp.line_unit(P0, back)))
    ob = {"P0": P0, "score": lambda P: (float(P[back, 0].mean() - P0[back, 0].mean() + 0.01 * P[~back, 0].sum()
                                              - 0.01 * P0[~back, 0].sum()), {})}
    return P0, S0, reach_i, c, ob


def test_v3_anchored_reach_keeps_the_real_shape_legal():
    """Task 18 (decision log 11 Dec): reach_i = max(typical, real distance), so the real shape is always allowed and
    a defender who really went further than typical keeps that distance; a move past reach_i is illegal."""
    import numpy as np
    vp = _load_idea_p("v3_position")
    E = vp.load_e()
    for seed in range(5):
        P0, S0, reach_i, c, _ = _anchor_toy(vp, E, typ=2.0, seed=seed)
        assert E.feasible(P0, c)
        P = P0.copy()
        i = int(np.argmax(reach_i))
        P[i] = S0[i] + (P0[i] - S0[i]) / max(np.hypot(*(P0[i] - S0[i])), 1e-9) * (reach_i[i] + 0.5)
        assert not E.feasible(P, c)


def test_v3_restart_runs_get_all_starts_at_a_large_reach():
    """Restart fix (11 Dec): at a large reach with the back line as a unit, random starts within half the reach
    rarely meet the rules; the shrunk draws still give every run, and the real shape stays a start."""
    import numpy as np
    vp = _load_idea_p("v3_position")
    E = vp.load_e()
    _, _, _, c, ob = _anchor_toy(vp, E, typ=6.4)
    info = {}
    res, _ = vp.restart_runs(E, ob, c, np.random.default_rng(0), radius=3.2, info=info, maxiter=200)
    assert info["starts"] == vp.RULE["runs"] and info["shrunk"] > 0
    assert res[0]["O1"] <= 0 and all(E.feasible(x["P"], c) for x in res)


def test_v3_restart_runs_get_all_starts_with_every_defender_on_his_edge():
    """11 Dec: when every defender really went further than typical, each sits on the edge of his disc and an
    outward nudge breaks it however small; drawn starts pulled into the discs first still give every run."""
    import numpy as np
    vp = _load_idea_p("v3_position")
    E = vp.load_e()
    P0, S0, _, _, ob = _anchor_toy(vp, E, typ=0.1)
    reach_i = np.hypot(*(P0 - S0).T)                            # every defender exactly on his edge
    back = np.array([True] * 4 + [False] * 6)
    c = E.context(P0, np.array([55.0, 0.0]), reach=1e3, no_retreat=0.0, line=1e3,
                  extra=vp.anchor_constraint(S0, reach_i, vp.line_unit(P0, back)))
    info = {}
    vp.restart_runs(E, ob, c, np.random.default_rng(0), radius=3.6, info=info, maxiter=50,
                    project=vp.anchor_project(S0, reach_i))
    assert info["starts"] == vp.RULE["runs"]


def test_v3_larger_reach_warm_started_is_never_worse():
    """Ben, 11 Dec: "the larger reach should always have a better, or at least equal, score to the smaller reach".
    The larger anchored reach contains the smaller one; started also from the smaller reach's best, it can't end
    worse."""
    import numpy as np
    vp = _load_idea_p("v3_position")
    E = vp.load_e()
    *_, c_s, ob = _anchor_toy(vp, E, typ=1.0)
    small, _ = vp.restart_runs(E, ob, c_s, np.random.default_rng(1), radius=0.5, maxiter=100)
    *_, c_l, _ = _anchor_toy(vp, E, typ=4.0)
    assert E.feasible(small[0]["P"], c_l)                       # nested: the small best is legal at the larger reach
    large, _ = vp.restart_runs(E, ob, c_l, np.random.default_rng(1), runs=2, radius=2.0, maxiter=25,
                               extra_starts=[small[0]["P"]])
    assert large[0]["O1"] <= small[0]["O1"] + 1e-12


def test_v3_ball_time_and_start_time():
    """Task 18: time on the ball = frames since the attacking team's possession containing the frame began (same
    period), clipped to [0.7, 2.3] s for the start; none under way -> 0.7 s."""
    import numpy as np
    import pandas as pd
    vp = _load_idea_p("v3_position")
    pp = pd.DataFrame({"team_id": [1, 2, 1], "period": [1, 1, 2], "frame_start": [100, 130, 100],
                       "frame_end": [129, 160, 200]})
    assert vp.ball_time_at(pp, 1, 1, 104) == 0.4 and vp.ball_time_at(pp, 2, 1, 155) == 2.5
    assert np.isnan(vp.ball_time_at(pp, 1, 1, 135))             # team 1 has no possession under way
    assert vp.ball_time_at(pp, 1, 2, 115) == 1.5                # period 2's possession, not period 1's
    assert [vp.start_time(x) for x in (0.4, 1.5, 2.5, np.nan)] == [0.7, 1.5, 2.3, 0.7]
