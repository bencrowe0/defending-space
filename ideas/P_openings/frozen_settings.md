# Frozen settings

The settings fixed on the 6 build matches (`split.json`) before each test on the other 14, copied word for word
from the project's design record. `require_frozen` in `src/ac2/threat.py` refuses a test build unless the block it
names is here and every file pinned in it still has the same SHA-256.

## Frozen settings

Frozen 2026-11-27, fitted on the 6 design matches only, before the test matches were scored. The test (plan Task 6)
uses exactly these and refits nothing.

- **V:** chance of a shot or box reception in the 10 s after a reception, Gaussian kernel, bandwidth **7 m** (held-out
  log loss), all 6 design matches (`ideas/P_openings/output/threat_V_final.npy`). Decile calibration 9/10.
- **Pass type:** lofted = the ball's highest point in the 3 s after release above **1.75 m** (agreement 0.977 with
  SkillCorner's flag on successful passes). Speeds: ground **11.2 m/s**, lofted **13.5 m/s**.
- **Control (option D, Ben):** logistic on log(1 + nearest attacker's distance), log(1 + nearest defender's
  distance), their speeds towards the point, ball flight time: const −0.159, log_d_att +0.041, log_d_def +1.333,
  s_att −0.022, s_def +0.158, t_ball −0.801 (`threat_C_coef.json`). Held-out slope 0.98.
- **Access:** smallest (defender arrival − ball arrival) along the path, defenders moving with reaction 0.5 s, top speed
  7 m/s, acceleration 5 m/s² (stated assumptions, `threat.MOVE`); ground: whole path but the last 2 m; lofted: first
  3 m. Clipped to −2..3 s.
- **Success layer:** const +0.501, logit C +0.894, ground margin +0.435, lofted margin +0.076, lofted −1.360
  (`threat_S_coef.json`); the better of ground and lofted per cell. Held-out AUC 0.855, slope 0.99.
- **Threat per cell:** P(success)^**4** × V^**1** (only the ratio matters with the max). **Moment score:** the max
  over cells (the best option). Cells: 2 m, the defending half plus 10 m; moments with an attacker within 2 m of the
  ball.
- **Danger model (Ben 27 Nov, Q3):** ball position (smooth depth, width) + phase + log moment score + the kept groups:
  defence turned/stretched (defenders running back, back line's speed, block length, defenders goal-side), attackers
  arriving (runners, attackers at or beyond the line), open so far (moment score's minimum over the last 1 s),
  pressure (log(1 + nearest defender to the ball)). Fitted on 14,442 design moments
  (`threat_frozen_models.pkl`: baseline, threat-only and full models). Design held-out AUC 0.8667 (+0.0174 over
  ball position + phase).
- **Bars:** plan `2026-11-27-threat-model.md`, Bars section (primary: bar 1 fair version, bar 2; secondary: the
  original +0.02).

## Frozen settings v1.1

Frozen 2026-11-28 on the 6 design matches, after a structural fix (plan Q5: v1's control never saw empty space, so
its map marked unreachable space as threatening). Differences from v1 only; everything else as "Frozen settings":
- **Control and the success layer refitted at each pass's actual end point** (the ball when the next player touched
  it; 4,596 of 4,758 design passes). Control: const +1.295, log_d_att −1.604, log_d_def +1.839, s_att +0.195,
  s_def −0.079, t_ball −0.583 (held-out slope 0.97, AUC 0.767). Success: const +0.937, logit C +0.870, ground margin
  −0.022, lofted margin −0.110, lofted −1.271 (AUC 0.867, slope 0.99).
- **Reach guard:** a cell scores 0 unless an onside attacker (reaction 0.5 s, 7 m/s, 5 m/s²) reaches it within the
  ground ball's arrival + 1.0 s (added because v1.1 alone left 3.4% of the half threatening-but-unreachable, over the
  2% rule set beforehand).
- **Threat per cell and moment score:** P(success) × V^0.25 (success counts 4× value, as in v1); soft maximum with
  temperature 0.05 (interior of 0.005-0.2). Score alone: design held-out AUC 0.8536 (+0.0042 over ball position).
- **Danger model:** same form and groups as v1 (all four kept again); design held-out AUC 0.8668 (+0.0174).
- Files: `output/threat_C_coef.json`, `threat_S_coef.json`, `threat_pick.json`, `threat_frozen_models.pkl` (v1's in
  `output/v1/`).
- Design-match "where" check worsened for passes (threat 0.520 vs rival 0.672; v1 0.688) and runs (0.660 vs 0.632;
  v1 0.724); the bars are unchanged and the re-test decides.

## Frozen settings v3

Frozen 2026-12-10 (Ben: "Yes, freeze"), on the 6 design matches only, before the 14 test matches were looked at for
v3. The third look (plan task 15) uses exactly these and refits nothing except bar 2's association, a measurement.
`threat.require_frozen("## Frozen settings v3")` refuses the test build unless this block exists and every file pinned
below still has the same SHA-256 (outputs are gitignored, so these hashes are the record of what was frozen).

**Threat score (V3-1, V3-2): open space behind the defence that an attacker, or the carrier, can reach.**
- Moments (D1): 2 fps frames with an attacker within 2 m of the ball; cells 2 m, the defending half plus 10 m.
  Offside line = max(second-last defender, ball, **halfway line**) (10 Dec, `threat_field.HALFWAY = True`; added
  after the settings below were picked on design, which changed 12 of 14,442 design moments; the picks stand).
- V, control C, the success layer and pass speeds: v1's, unchanged ("Frozen settings" above): V bandwidth 7 m;
  ground 11.2 m/s, lofted 13.5 m/s (above 1.75 m); C const −0.159, log_d_att +0.041, log_d_def +1.333, s_att −0.022,
  s_def +0.158, t_ball −0.801; success const +0.501, logit C +0.894, ground margin +0.435, lofted margin +0.076,
  lofted −1.360. Movement: reaction 0.5 s, 7 m/s, 5 m/s² (`threat.MOVE`).
- **Reach guard:** a cell scores 0 unless an onside attacker or the carrier reaches it within the ground ball's
  arrival + **1.0 s** (`threat.REACH_SLACK`).
- **Per cell:** P(success)^**4** × V^**0.5**; **moment score:** soft maximum over cells, temperature **0.05**
  (task 11's re-run selection grid, design held-out log loss).
- Files: `ideas/P_openings/output/v1/threat_C_coef.json` sha256 `c41ccae9a519c3b1a6e210ea9e243194ca32a21a92f6ad24e4beb82921b85926`;
  `ideas/P_openings/output/v1/threat_S_coef.json` sha256 `15faad12d54423253076cc2042697cbde36b1549f13c0b08d90555f101be252a`;
  `ideas/P_openings/output/v1/threat_V_final.npy` sha256 `30132355a68b98498aa3c2682ab9834f7a1609928801eaa25bb660f101a5a7c0`
  (= `output/v3/v3_V_design.npy`, checked identical); `ideas/P_openings/output/v3/v3_pick.json` sha256 `63c64f8ec4dc569bbd26aa28db5159349ce565f38d456833bc0c03a455d16c39`;
  split `ideas/P_openings/split.json` sha256 `f46370a9dc5b530a8d9950b793f4b7d221115d515c6b2420c3f785e64b42c252`.

**Danger model (task 12):** chance of a shot or box reception in 10 s on ball position (smooth depth and width) +
phase + log v3 score + v1's four groups, fixed, not reselected (defence turned or stretched: defenders running back,
back line's speed, block length, defenders goal-side; attackers arriving: runners, attackers at or beyond the line;
open so far = the v3 score's minimum over the last 1 s; pressure = log(1 + nearest defender to the ball)). Fitted on
14,442 design moments; score coefficient 9.75 (SE 1.10), open so far −4.80 (1.00); design full-model log loss
0.23741, AUC 0.8674. File: `ideas/P_openings/output/v3/v3_danger_model.pkl` sha256 `7b8a00418f055cf559ea881bae344b980188bc3c848e6983a7c7f9c89c4b74f7`.

**Positioning advice (V3-5 as revised; shown, not tested: its bar V3-6 was dropped 10 Dec):**
- Objective **B** (`v3_position.py score_run_regain`; Ben 10 Dec "we'll go with B and drop C"):
  O(P) = ([p_d(P) − p_d(P0)] − V_reg × [p_r(P) − p_r(P0)]) / p_d(P0), lower = better. p_d = the danger model's chance
  through the score's coefficient; p_r = the regain model; attack, carrier and ball carried on **0.7 s** by their
  velocities, P0 = the defenders standing still against that attack.
- Regain model: regain within 5 s ~ phase + ball_h + back_h + l_press + block_len (design, 14,442 moments, regain
  rate 13.0%): intercept −0.294, low block −0.559, medium block −0.412, ball_h −0.0365, back_h +0.0397,
  l_press −0.698, block_len +0.0156; **V_reg 0.0244** (shot or box reception within 10 s of a regain). File:
  `ideas/P_openings/output/v3/v3_regain.json` sha256 `610e5b1ec8e773a565d9ab86e3b99109a5b655f652a869126ce050b81340e6b0`.
- Moves: every outfield defender up to **2.35 m** (75th percentile of 0.7 s displacement, 143,050 design
  defender-moments); spacing and no-retreat constraints of E's optimiser (`no_retreat 0`, `line 1e3`); back line as
  a unit (±0.5 m); onside recomputed for each moved shape; extrapolation cap **−0.031** (5th percentile of score now
  − open before); terms that may change: score, open so far, block length, pressure; held: goal-side count,
  attackers near the line, runners.
- Move rule (`RULE`): 10 single-start runs; a unit's move is made if putting it back loses ≥ **2%** of the drop and
  its mean cosine with the near-optimal runs (≥ 90% of the best drop) is ≥ **0.8**; moves needed to keep the shape
  legal are added ("keeps the shape").
- Display: 3 moments per block phase from the v3 score's upper half (seed 0), back line spread ≤ 10 m, moments of a
  match ≥ 10 s apart; C (advice line) off. Figures: three panels (now | 0.7 s on, defenders still | with the moves).
- **Revised 11 Dec, after the freeze; positioning untested** (Ben's call, plan decision log 11 Dec, task 18): the
  entry's advice is variant `score_regain_anchor`. B's objective with the attack where it is (not carried on); each
  defender's reach anchored at his spot when the carrier got the ball, t = time on the ball clipped to 0.7-2.3 s,
  reach = max(75th percentile of t-s displacement, how far he really went); every other rule measured from the real
  final shape; restarts drawn inside the anchored discs so every moment gets 10 runs. Figures: three real panels
  (reception | what happened | where they should have ended up), solid line from real to advised spot. The threat
  score, danger model, regain model and the third look are unchanged.

**Bars for the third look (V3-4, unchanged since 4 Dec):** bars 1 ("where", runs and passes, fair version) and 2
(more threat, more danger wherever the ball is: odds per SD of log score above 1, match-clustered 95% interval
excluding 1, calibrated in ≥ 8 of 10 deciles) and the secondary bar (AUC gain over ball position ≥ 0.02,
match-bootstrap interval above 0; log loss better), exactly as in the plan's "Bars", on the 14 test matches.
**Addition:** bar 2 must also hold under the three fairer forms (log V(ball); depth × width; the low block's depth
curve). **No revision after the third look:** if v3 fails, v1's first-look pass stands as the tested result and the
entry says so. Positioning: no bar (dropped 10 Dec); reported as untested.
