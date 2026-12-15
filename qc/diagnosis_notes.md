# Data cleaning: findings, diagnoses and decisions

The record of what the clean-data run (12 Nov 2026) found and what was done about each finding. The numbers come from
generated reports; this file holds the reasoning.

| File | What |
|---|---|
| `qc/expectations.md` | Cut-offs and the back-line check, written before the diagnosis; notes on expectations that proved wrong |
| `qc/diagnosis_raw.md`, `qc/diagnosis_raw_by_match.csv` | Raw diagnosis (`scripts/diagnose.py`) |
| `qc/cleaning_rules.md` | Rules as coded (generated from `src/ac2/cleaning.py`) |
| `qc/cleaning_log.csv` | One row per rule per match: rows in, affected, out, commit, time |
| `qc/diagnosis_clean.md`, `qc/diagnosis_clean_by_match.csv` | Re-diagnosis of the cleaned data (`scripts/diagnose_clean.py`) |
| `qc/checksums.csv` | SHA-256 of every raw file read |
| `../../notes/data-cleaning.md` (football-analytics) | The standard; football section updated from this run |
| `reference/data-quality/2026-11-12 broadcast tracking evidence review.md` (football-analytics) | Literature search behind the estimated-position decisions |

Rebuild: `python scripts/diagnose.py`, `python scripts/clean.py`, `python scripts/diagnose_clean.py`. Cleaned data
goes to `data/clean/` (gitignored, ~740 MB).

## The cleaned files

Raw files are never written to: they stay in `.cache/skillcorner/4340d27/` (or the clone `SKILLCORNER_DATA_DIR`
points to), with SHA-256 in `qc/checksums.csv`. `scripts/clean.py` writes three parquet files per match to
`data/clean/` (60 files) and replaces them on a rerun; any version can be rebuilt from the raw data and the commit
hash in `qc/cleaning_log.csv`. Inside them, raw columns keep their raw values and cleaning only adds columns (**added**
below); no rows are dropped. Load all three plus the metadata with `cleaning.load_clean(match_id)`. Row counts below
are for match 1874553.

**`<id>_frames.parquet`**: one row per tracking frame, 10 fps, the whole match including empty frames (60,282 rows, 21
columns).

| Columns | What |
|---|---|
| `frame`, `period`, `clock` | Frame number, half, match clock in seconds (period 2 restarts at 2700) |
| `n_players` | Players with a position in the frame (0 = empty frame) |
| `ball_x`, `ball_y`, `ball_z`, `ball_detected` | Ball position in metres (`ball_z` = height) and whether the camera saw it |
| `possession_group` | Team SkillCorner says has the ball |
| `x_top_left` … `y_bottom_left` (8) | Corners of the patch of pitch the camera shows |
| **added** `pitch_length`, `pitch_width` | This match's pitch size (104/105/106 × 68) |
| **added** `period_time_s` | Seconds since the half started |
| **added** `qc_empty_frame` | No players in the frame (replay or close-up) |

**`<id>_players.parquet`**: one row per player per non-empty frame (973,368 rows, 16 columns). Empty frames have no
rows here.

| Columns | What |
|---|---|
| `frame`, `period`, `player_id` | `player_id` = metadata `players[].id` |
| `x`, `y` | Raw position in metres, origin at the centre spot (no height for players) |
| `is_detected` | Seen by the camera (True) or estimated (False) |
| **added** `qc_estimated` | Not `is_detected` |
| **added** `unseen_s` | Seconds since last seen (NaN if unseen since a broadcast cut) |
| **added** `qc_off_pitch` | More than 5 m outside the pitch |
| **added** `qc_speed_jump` | Raw step between frames faster than 12 m/s (a teleport) |
| **added** `x_s`, `y_s` | Smoothed position (Savitzky-Golay, window 7, order 2) |
| **added** `vx`, `vy`, `speed` | Velocity and speed from the smoothed path |
| **added** `qc_speed_high` | Smoothed speed over 12 m/s: leave out of speed measures |

**`<id>_events.parquet`**: one row per dynamic event (4,915 rows; 322 raw columns plus 9 added). SkillCorner's Game
Intelligence events (player possessions, passing options, off-ball runs, on-ball engagements), derived by
SkillCorner from the same tracking. Raw groups: ID and timing (`event_id`, `frame_start`, `frame_end`); type
(`event_type`, `event_subtype`); who (player, player in possession, targeted player, team); where (`x_start` …
`y_end`, channel, third, penalty area: **attacking-direction coordinates**); phase of play in and out of possession;
pass details, `xthreat`, `xpass_completion`, EPV; defensive shape and line breaks (`defensive_structure`,
`n_defensive_lines`, `*_line_break*`, `last_defensive_line_*`); runs; pressing chains and engagement; SkillCorner's
own quality flags (`is_*_matched`, `fully_extrapolated`). Most columns apply to some event types only (NaN otherwise,
by design). Full field list: SkillCorner's data dictionary in the opendata repo.

| Added column | What |
|---|---|
| `x_start_trk`, `y_start_trk`, `x_end_trk`, `y_end_trk` | Event position in the tracking frame |
| `qc_no_tracking` | Event starts in an empty frame |
| `sync_m`, `qc_sync_far` | Distance from event position to the tracked player; flagged over 10 m |
| `player_seen_share` | Share of the event's frames in which its player was seen |
| `qc_player_never_seen` | The player was never seen during the event |

Joins: `players.frame` → `frames.frame`; `events.frame_start` / `frame_end` → `frames.frame` and `players.frame`;
`events.player_id` → `players.player_id`. Phases of play (`data.phases_of_play()`) and the season aggregates aren't in
the cleaned files; load them from `data.py`.

Kept on purpose:
- **Empty frames stay in `frames`**: they cost ~0.5 MB a match (the players table already has no rows for them),
  they mark the cuts explicitly (so gaps don't need inferring from frame numbers), and 3.5% still carry
  `possession_group`.
- **Ball height:** `ball_z` is there for every non-empty frame (median 0.2 m; above 1 m in 18% of frames, above 3 m in
  6% in match 1874553), estimated when `ball_detected` is false. Players have no height.
- **No facing direction** for players. Movement direction (`vx`, `vy`) is a stand-in only when a player is moving
  (above ~2 m/s): defenders jockey and backpedal, and estimated players' velocities are smoothed guesses. SkillCorner's
  body pose (29 joints, 25 fps, detected players only, about a third of player-frames) exists for 2 matches
  (1925299, 1996435), hosted on Hugging Face (~620 MB zipped each); shoulders and hips would give facing. It is
  competition data (the edition page lists "Two games of Body Pose Data (new)"), but two matches can't carry a
  20-match analysis. Not loaded.

## What the data is

SkillCorner broadcast tracking: computer vision on the TV broadcast, 10 fps, all 22 players and the ball in every
non-empty frame. Players off camera are estimated (`is_detected = false`) by SkillCorner's extrapolation model
(temporal and graph-based networks; method and accuracy unpublished). Each frame's `image_corners_projection` gives
the patch of pitch the camera saw. Read raw with `data.tracking_raw()`, because kloppy drops the flag (kloppy
issue #639); fast-forward's `include_is_detected=True` would also keep it.

## Findings, one by one

Diagnosis classes, from the standard: **error**, **true extreme**, **true normal** (the expectation was wrong), **by
design**, **unexplained**.

| # | Finding | Size | Diagnosis | Treatment (rule) |
|---|---|---|---|---|
| 1 | Event x/y are normalised to the attacking direction (both signs flipped when attacking right to left) | half the events | true normal (expectation wrong) | fix: `*_trk` columns (rule 09) |
| 2 | Clock is the match clock: period 2 restarts at 45:00 | every match | true normal | fix: `period_time_s` from frames (02) |
| 3 | Pitch length 104/105/106 m by match | 10 matches not 105 | true normal | fix: per-match size on every frame (01) |
| 4 | Empty frames (replays, close-ups) | 19–34% of in-period frames (11–20k of ~59k per match); runs median 18 s, up to 2.4 min; in match 1874553 only 3 of 4,915 events and ~1% of phase-of-play frames fall in them | by design | flag `qc_empty_frame` (03); players table has no rows for them |
| 5 | Estimated player positions | 34–51% of player rows | by design, see below | flag `qc_estimated`, `unseen_s` (04) |
| 6 | Positions >5 m off the pitch | 1,534 (median 48 per match) | mostly estimated players (error in the estimate); some seen players off the pitch (treatment, subs: true extreme) | flag `qc_off_pitch` (05) |
| 7 | Raw step speed >12 m/s | 522 rows | error (teleport between frames) | flag `qc_speed_jump` (06) |
| 8 | Smoothed speed >12 m/s | 538 rows; 99.9th percentile 8.0 m/s | error: smoothing spreads a teleport, it doesn't remove it | smooth (07), flag `qc_speed_high` (08); exclude from speed measures |
| 9 | Events whose start frame has no tracking | 75 of 94,361 | by design (event during a cut) | flag `qc_no_tracking` (10) |
| 10 | Event start >10 m from the tracked player | 398 (0.4%); median gap 0.00–0.02 m | error or the event refers to another location; unexplained | flag `qc_sync_far`, `sync_m` (11) |
| 11 | `fully_extrapolated` (undocumented) | 7,664 possessions and passing options | **tested: means the event's player was never seen during the event** (98% agreement with tracking) | keep; `player_seen_share` and `qc_player_never_seen` (12) measure it for every event type |
| 12 | SkillCorner's `is_*_matched` flags false | 2–3% of possessions | provider's own match failures; by design | leave, filter in analysis if a question uses those links |
| 13 | Event columns missing for other event types or situations | e.g. line-break fields missing for 45–60% of passes | by design | leave (13) |
| 14 | ID swaps (clean pairwise swaps) | 0 found | SkillCorner states ~97% identity accuracy; the check only catches clean swaps | none; residual risk noted |
| 15 | Ball | seen in 75–85% of frames with players; never missing | estimated when unseen | no rule yet; read `ball_detected` if a question uses the ball's exact position |
| 16 | Camera view missing | 11–19% of frames with players have no view corners | unexplained | none; matters only for view-based checks |
| 17 | `carry` is a flag on a whole player possession, not an event of its own: the player carries, then the possession ends (start to end coordinates are the carry; the pass leaves from the end) | 9,792 of 18,710 possessions (52%); 8,404 of those (86%) end in a pass or shot (pitchside, 17 Nov 2026) | true normal (expectation wrong) | none; a question counting carries must not count them apart from the passes and shots they end in (pitchside's finder reads them as "carry, then pass") |
| 18 | `inside_defensive_shape_start` (no definition found in the open data's docs) | 1,524 of 5,023 player possessions with tracking at the start frame, first 5 matches (19 Nov 2026) | **tested: means the receiver is inside the convex hull of the defending team's 10 outfielders** (99.3% agreement, 34 disagreements, mostly on the hull's edge). A reception level with the block but wide of it (942 between the deepest and highest defender in x, outside their y-range) counts as *not* inside | none; "between the lines" in this data means inside the hull. Check: `scripts/check_inside_shape.py` |
| 19 | `lead_to_goal` on a shot isn't "this shot was scored"; `team_score` changes only at the first event after the restart; a goal near full time can have no later event | per team, the count of `lead_to_goal` shots differs from the final score in 8 of 20 matches, both ways; the score changed 54-102 s after the scoring shot in match 1874553; match 1899585 ends 2-1 but its events never reach 2 (20 Nov 2026) | true normal (definition and timing) | goal labels come from score changes, the team's last shot within 180 s, plus `match.json` for late goals (`ac2.xg.label_goals`): 65 goals attributed, 1 with no shot (an own goal, match 2006229), reconciling in 20 of 20 matches; 61 of the 65 goal shots also carry `lead_to_goal` |

Checks that came back clean: no frame gaps within a period, exact clock steps, no duplicate players or event IDs,
goals reconcile with the score in all 20 matches, tracking IDs match the metadata `players[].id`, no rows lost and no
raw values changed by cleaning (`qc/diagnosis_clean.md`, integrity line).

## Estimated positions (finding 5) in detail

- **Consistent with the camera:** 98.2% of seen players are inside the camera's projected view, and 94.4% of estimated
  players are outside it. The 5.6% estimated inside the view are probably occluded or unidentified players.
- **Missingness mechanism: not random.** Seen share falls with distance from the ball (85% within 10 m, 57% at 20–30 m,
  20% at 40–60 m) and by role (goalkeepers 18%, centre-backs 50%, full-backs 57%, midfielders 71%). That's MAR given
  the camera framing and ball position, which we observe. But the error of an estimate likely depends on where the
  player really is, which we don't observe (Mortensen & Bornn 2020), so treat it as MNAR for sensitivity.
- **Unseen spells:** median 3.6 s, 90th percentile 15 s; 57% of estimated player-frames are in spells over 10 s,
  where published error passes ~10 m (Penn et al. 2025). 16% of estimated rows have been unseen since a broadcast cut
  (`unseen_s` is NaN).
- **The data can't show its own error:** the step when a player is seen again is the same as a normal frame step
  (median 0.17–0.22 m) whether they were unseen for under 1 s or over 30 s. SkillCorner smooths the estimates using
  later frames.
- **Estimates are biased:** imputation pulls off-screen players towards visible teammates and puts the last line too
  high (Choi 2026b). Published error on a TV programme feed: 1.0–3.6 m RMSE seen, 4.6–11.6 m estimated (Crang et al.
  2026: one 2022 World Cup match, three anonymised providers against TRACAB; SkillCorner may or may not be one).
  No published figure for SkillCorner itself or by role. A first check on 4 matches (0.18 vs 0.20 m re-detection
  step) was confirmed on all 20 above.
- **Decision (agreed with Ben 12 Nov):** keep all positions (flagged); main results on all positions; sensitivity on
  moments where every player the measure uses is seen (never drop single players from a team-shape measure); a
  perturbation band with drifting offsets growing with time unseen if estimates matter; bootstrap over matches for
  sampling CIs; report the seen share with every result.

## Back-line check for idea A

Defined in advance (`qc/expectations.md`). The four deepest defending outfielders at each moment:

| Moment | Moments | All four seen | 3 seen | ≤2 seen | All seen ±1 s |
|---|---|---|---|---|---|
| Run in behind | 748 | 55.3% (414) | 17.4% | 27.3% | 39.1% |
| Pass breaking the last line | 369 | 45.0% (164) | 13.6% | 41.5% | 35.6% |
| Pass breaking the second-last line | 1,611 | 30.5% (488) | 12.8% | 56.7% | 24.2% |

- Against the rule set in advance: runs in behind pass (≥50%); both pass types are "workable but thin" (25–50%).
- Near-side wide defender seen 54–82% of moments, far-side 45–74%. Unseen back-line players had been unseen a median
  11 s (90th percentile 30 s), so their estimates are in the high-error range.
- By match: 14–67% of moments fully seen (broadcast style differs).
- **Selection check:** fully-seen moments are not typical. The line sits deeper in them (median 27.6 vs 38.4 m from
  goal for last-line passes; 27.8 vs 40.1 for second-last; 33.1 vs 38.7 for runs in behind). A deep line fits in the
  camera's frame. A fully-seen-only analysis would mostly describe deep blocks.
- **"Back line" definition:** the four deepest outfielders match the line-up's centre-backs and full-backs in only
  45–67% of moments; 74–80% of moments have exactly four role-defenders on the pitch. Back threes, midfielders dropping
  in and full-backs pushing on all break the match. Idea A needs a definition: geometric (deepest four, or
  SkillCorner's `last_defensive_line_x_start`) or by role.

## Open items

- Ben: choose the back-line definition for idea A (geometric vs role) when the question is set.
- Ask SkillCorner (Discord) to confirm `fully_extrapolated` = event player never seen, and whether any position-error
  figure exists. Not required: the tracking test settles the first for our use.
- SkillCorner's 2026 camera-position technical report (HubSpot viewer) not read.
- Rules for the ball (finding 15) and camera-view gaps (16) only if a question needs them. Ball measured on the
  cleaned data 17 Nov (pitchside, its CLAUDE.md 17 Nov ball entry): position noise ~2.4 cm a frame when seen; a
  0.5 m+ jump in 18% of frames where the camera picks the ball up again; lofted balls bend 1.7 m off straight at
  the median (more the higher they go), not obviously a camera artefact. No cleaning rule added.
- `last_defensive_line_x_start` and other event x columns stay in the attacking frame (rule 09 converts only start/end).

## Body pose (2 matches): diagnosis, 13 Nov 2026

Expectations and cut-offs: `qc/expectations.md` ("Body pose", written before looking). Report:
`qc/diagnosis_bodypose.md` and `_by_match.csv` (`scripts/diagnose_bodypose.py`). Loader: `data.pose_archive()`
(Hugging Face revision `a62e1ec`, SHA-256 checked), `data.iter_pose()`, `data.pose_raw()` (lossless parse to parquet
in `.cache/skillcorner_bodypose/a62e1ec/parsed/`, ~540 MB a match; 4.5 min to parse). Matches 1925299 and 1996435.

**Clean checks:** checksums match the manifest; no frame gaps within a period; no duplicate (frame, player);
every ID in the metadata; joints are all-or-nothing (29 or 0, no unknown names); the frame mapping is pose frame =
2.5 × tracking frame (offset 0 fits best of −2…+2); clocks agree exactly; joints sit on the player (midHip 7–8 cm
from the pose x/y; no joint over 1.5 m away); bone lengths plausible (shoulders 0.37 m, thigh 0.38 m, shin 0.42 m
medians; under 0.15% outside the hard limits; per-player variation 5–6%); 97–98% of pose rows pass SkillCorner's
shoulder gates.

Treatments agreed with Ben (13 Nov) and applied by `cleaning.run_pose()` (rules P01–P10 in `qc/cleaning_rules.md`;
log `qc/cleaning_log_pose.csv`, commit 41dd1a5).

| # | Finding | Size | Diagnosis | Treatment |
|---|---|---|---|---|
| P1 | Every squad player has a row in every frame, including substitutes before they come on and after they go off, at a frozen placeholder position | 27–31% of rows (42 and 38 distinct positions) | by design (file lists the whole squad) | flag `qc_not_on_pitch` from each player's span in the tracking; analyses drop these rows |
| P2 | The pose file has positions in broadcast cuts, where the tracking has empty frames | 100% of tracking-empty frames | by design: pose x/y are a separately generated, gap-filled track | flag `qc_cut` (tracking frame empty); no joints there |
| P3 | Pose x/y differ from the tracking's x/y at the same moment | median 0.17–0.20 m when the tracking saw the player (p99 1.4–3.4 m); 0.33–0.46 m when estimated (p99 10–13 m); ball 0.24–0.30 m | true normal for "generated separately" (SkillCorner's README), bigger than expected | leave; for position use the tracking, for body geometry use the pose; flag `qc_pose_xy_far` > 1 m (5–12% of aligned rows) |
| P4 | Pose present ⇔ detected | 99.3% of detected player-frames have joints; 46–50% of on-pitch rows | by design ("only detected players") | none; pose inherits detection's missingness (by distance to the ball, role), so the same selection caveats apply |
| P5 | Joints on a player the pose file marks undetected | 2 and 1,357 rows | minor misalignment (README) | flag `qc_pose_undetected` |
| P6 | `is_detected` in the pose file vs the tracking | 98.1% and 98.9% agree (soft < 99%) | minor misalignment | none; use the tracking's flag |
| P7 | Pose spells break every ~30 s with a 1–2 frame gap | 613 and 687 gaps of ≤ 2 frames, 73–99% right after a 740+ frame spell; longest spell 1,296 frames | processing artefact (pose run in ~30 s chunks) | bridge derived facing across gaps of ≤ 2 frames, flagged `qc_bridged`; joints left as they are |
| P8 | `p90_mae_cm` is a modelled level per joint, not a per-observation measurement: a few values dominate (midHip 10.32 cm on ~62% of rows) and some have floors (right heel never below 15.05 cm, left heel can be) | median 11.6–12.1 cm; 27–29% over 15 cm (hands and feet); 0.3% over 40 cm | undocumented behaviour, tested | flag joints over 40 cm (`qc_joint_err_high` count per row); don't apply SkillCorner's 15 cm gate to hands or feet (it removes every right heel); keep it for shoulders |
| P9 | `z` behaves like height above the pitch (ankle ~0.2 m, nose ~1.6 m), though the docs say it's relative to the centroid | 2% negative | undocumented behaviour | leave; use for posture (crouch, jump) only, not as an exact height |
| P10 | Facing (shoulders) vs movement direction when running > 4 m/s | median gap 14–15°; 92–93% within 45°; ~1% facing opposite (backpedalling) | validates the facing vector and the left/right labels | derive `facing_deg` |
| P11 | Frame-to-frame turn of the shoulders | median 2.6°, 0.01–0.03% over 90°, ≤ 0.01% near 180° | jitter, no left/right swaps | smooth facing (circular) within spells before turn rates |

**Cleaned files** (`data/clean/`, load with `cleaning.load_pose(match_id)`): `<id>_pose_frames`, `<id>_pose_players`,
`<id>_pose_joints` (25 fps; raw columns untouched, plus `tracking_frame`, the flags above, `shoulder_width_m`,
`facing_deg` (shoulders, SkillCorner's convention: 0° = +x, counter-clockwise), `hip_facing_deg`,
`qc_facing_reliable`, `facing_s_deg` (smoothed within spells, bridging ≤ 2-frame gaps)), and `<id>_facing`: one row
per tracking frame and player with reliable pose, `facing_deg` and `qc_bridged`, joining the tracking, events and
phases on `frame` and `player_id` (a separate table rather than a column on the tracking players file, so the tracking
clean stays independent of pose). Facing comes from the two pose frames on or either side of each tracking frame.

**Re-diagnosis** (`qc/diagnosis_bodypose_clean.md`): rows and raw values unchanged in all three tables; facing on
96–98% of seen tracking rows (57–65% of all on-pitch rows); 0.7–0.8% bridged; at 10 fps facing is within 45° of the
movement direction for 92.5–93.7% of runs over 4 m/s (median 14°).

**Inferring facing for the other 18 matches (checked 13 Nov, `scripts/explore_facing_proxies.py`):** against pose
facing on seen players, movement direction is good when running (median gap 14° at 4–7 m/s, 18° at 2–4 m/s) and poor
when near-still (60° below 1 m/s, where facing the ball does better: 25°). The rule "movement above 2 m/s, else the
ball" gives a median gap of 22° (76% within 45°), the same in both matches. A model trained on the two pose matches
could improve the slow cases; it's fitted on competition data, so allowed. Limits: tested on seen players only (pose
exists only there), and estimated players' velocities are themselves guesses.

**What it means for analysis:** facing exists only where the player is seen (about half the time on the pitch, less
far from the ball and for goalkeepers and centre-backs), and only in 2 of 20 matches. It suits examples, a check of a
movement-based proxy, or a two-match illustration; not a 20-match measure.
