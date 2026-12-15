# Diagnosis of the raw data

Written by `scripts/diagnose.py` (raw data, nothing changed). Cut-offs: `qc/expectations.md`. Per-match detail: `qc/diagnosis_raw_by_match.csv`.

## Per match (min / median / max over 20 matches)

| index | min | median | max |
|---|---|---|---|
| frame_gaps_in_period | 0.0 | 0.0 | 0.0 |
| clock_steps_off | 0.0 | 0.0 | 0.0 |
| clock_p1_end_s | 2770.0 | 2867.5 | 3055.0 |
| clock_p2_start_s | 2700.0 | 2700.0 | 2700.0 |
| empty_frames_pct | 18.96 | 25.66 | 34.2 |
| players_detected_pct | 49.1 | 56.22 | 65.8 |
| off_pitch_soft | 722.0 | 1143.0 | 1776.0 |
| off_pitch_hard | 0.0 | 48.5 | 266.0 |
| off_pitch_hard_unseen_pct | 27.27 | 100.0 | 100.0 |
| speed_soft | 13.0 | 47.5 | 251.0 |
| speed_hard | 0.0 | 16.0 | 126.0 |
| speed_hard_unseen_pct | 0.0 | 30.43 | 100.0 |
| id_swaps | 0.0 | 0.0 | 0.0 |
| duplicate_player_frame | 0.0 | 0.0 | 0.0 |
| duplicate_event_id | 0.0 | 0.0 | 0.0 |
| unseen_spells | 5335.0 | 6231.5 | 7170.0 |
| unseen_spell_median_s | 3.3 | 3.6 | 4.1 |
| unseen_spell_p90_s | 12.4 | 14.8 | 16.8 |
| unseen_frames_in_spells_over_10s_pct | 48.2 | 56.5 | 59.55 |
| sync_n | 754.0 | 950.5 | 1139.0 |
| sync_no_tracking | 0.0 | 2.0 | 9.0 |
| sync_median_m | 0.0 | 0.07 | 0.25 |
| sync_soft | 0.0 | 2.5 | 28.0 |
| sync_hard | 0.0 | 1.0 | 17.0 |
| sync_median_seen_m | 0.0 | 0.07 | 0.25 |
| sync_median_unseen_m | 0.0 | 0.19 | 0.88 |
| fully_extrapolated_true | 253.0 | 368.5 | 559.0 |
| fully_extrapolated_missing | 1183.0 | 1381.0 | 1552.0 |
| ball_detected_pct | 75.45 | 80.2 | 85.38 |
| ball_missing_pct | 0.0 | 0.0 | 0.0 |
| frames_with_camera_view_pct | 81.0 | 84.65 | 88.77 |

Booleans: ids_match_metadata_id: 20/20 true, ids_match_trackable_object: 0/20 true, goals_reconcile: 20/20 true

Pitch sizes: 105x68: 10, 106x68: 6, 104x68: 4

Position groups in line-ups: Midfield: 144, Wide Attacker: 137, Other: 136, Center Forward: 104, Central Defender: 100, Full Back: 98

## `fully_extrapolated` by event type (dynamic events, all matches)

| event_type | true | false | missing |
|---|---|---|---|
| off_ball_run | 0 | 0 | 9898 |
| on_ball_engagement | 0 | 0 | 17445 |
| passing_option | 7398 | 40910 | 0 |
| player_possession | 276 | 18434 | 0 |

## Back-line detection check (idea A)

| kind | moments | all4_seen_pct | three_seen_pct | two_or_less_pct | window_all_seen_pct | near_wide_seen_pct | far_wide_seen_pct | roles_agree_pct | four_back_by_role_pct | no_tracking_at_frame |
|---|---|---|---|---|---|---|---|---|---|---|
| pass_breaks_last_line | 369 | 45.0 | 13.6 | 41.5 | 35.6 | 68.8 | 59.9 | 63.7 | 77.0 | 0 |
| pass_breaks_second_last_line | 1611 | 30.5 | 12.8 | 56.7 | 24.2 | 54.4 | 44.8 | 67.3 | 79.5 | 0 |
| run_in_behind | 748 | 55.3 | 17.4 | 27.3 | 39.1 | 81.7 | 74.3 | 45.5 | 74.3 | 1 |

Seconds the longest-unseen back-four player had been unseen, at moments with fewer than four seen (NaN = unseen since a broadcast cut):

| index | unseen_s |
|---|---|
| count | 1479.0 |
| mean | 14.6 |
| std | 13.1 |
| min | 0.1 |
| 50% | 10.9 |
| 90% | 30.4 |
| max | 82.4 |

All four seen, % of moments, per match: 1874553: 34.8, 1886347: 40.0, 1899585: 32.4, 1925299: 29.2, 1927964: 48.9, 1953632: 42.3, 1959846: 38.8, 1986691: 45.3, 1996435: 67.1, 1996436: 55.3, 2006229: 67.1, 2006363: 37.3, 2007448: 21.0, 2007721: 45.2, 2010085: 27.7, 2011166: 34.4, 2013725: 36.2, 2015213: 38.4, 2016236: 14.4, 2017461: 23.9

**Selection check:** median line height (m from own goal, deepest outfielder, all positions) in moments with all four seen vs the rest:

| kind | not all seen | all four seen |
|---|---|---|
| pass_breaks_last_line | 38.4 | 27.6 |
| pass_breaks_second_last_line | 40.1 | 27.8 |
| run_in_behind | 38.7 | 33.1 |

## Detection and the camera's view (every 5th frame)

| is_detected | outside view % | inside view % |
|---|---|---|
| estimated | 94.4 | 5.6 |
| detected | 1.8 | 98.2 |

## Detection by distance to the ball (m)

| dist | detected % |
|---|---|
| 0-10 | 85.4 |
| 10-20 | 76.7 |
| 20-30 | 56.9 |
| 30-40 | 38.2 |
| 40-60 | 19.7 |
| 60+ | 1.4 |

## Detection by role (line-up position group; goalkeepers split out)

| group | detected % |
|---|---|
| Goalkeeper | 17.6 |
| Central Defender | 49.5 |
| Full Back | 57.4 |
| Center Forward | 59.9 |
| Wide Attacker | 64.9 |
| Midfield | 70.5 |

## Step at re-detection, by how long the player had been unseen

If estimates drifted from the truth, the step when a player is seen again would grow with time unseen.

| unseen | n | median step m | p90 step m |
|---|---|---|---|
| a <1 s | 5043 | 0.22 | 0.45 |
| b 1-5 s | 32641 | 0.2 | 0.46 |
| c 5-10 s | 19934 | 0.17 | 0.42 |
| d 10-30 s | 12198 | 0.21 | 0.44 |
| e >30 s | 1528 | 0.21 | 0.47 |
| f seen before (normal step) | 10880271 | 0.2 | 0.45 |

## What `fully_extrapolated` means

Rows: SkillCorner's flag. Columns: how much of the event the event's player was seen in the tracking.

| fully_extrapolated | never seen | partly seen | always seen |
|---|---|---|---|
| False | 263 | 4615 | 54440 |
| True | 7540 | 23 | 101 |

## SkillCorner matching flags (player possessions)

| column | true | false | missing |
|---|---|---|---|
| is_pass_reception_matched | 15355 | 323 | 3032 |
| is_player_possession_end_matched | 18162 | 548 | 0 |
| is_player_possession_start_matched | 18266 | 444 | 0 |
| is_previous_pass_matched | 18142 | 548 | 20 |
