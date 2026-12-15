# Diagnosis of the cleaned data

Written by `scripts/diagnose_clean.py` after `scripts/clean.py`. Rules: `qc/cleaning_rules.md`; log: `qc/cleaning_log.csv`; raw diagnosis: `qc/diagnosis_raw.md`.

Integrity: rows_kept_frames: 20/20, rows_kept_players: 20/20, rows_kept_events: 20/20, raw_x_unchanged: 20/20

## Raw vs clean

| check | raw | clean |
|---|---|---|
| positions >5 m off pitch (flagged, not moved) | 1534.0 | 1534.0 |
| speeds >12 m/s (raw step vs smoothed) | 522.0 | 538.0 |
| possessions >10 m from tracked player | 68.0 | 68.0 |
| median possession sync (m) | 0.07 | 0.07 |

## Per match (min / median / max)

| measure | min | median | max |
|---|---|---|---|
| estimated_pct | 34.20 | 43.78 | 50.90 |
| unseen_s_median | 4.00 | 4.60 | 5.00 |
| unseen_since_cut_pct | 9.79 | 15.58 | 22.32 |
| off_pitch | 0.00 | 48.50 | 266.00 |
| speed_jump_raw | 0.00 | 16.00 | 126.00 |
| speed_high_smoothed | 0.00 | 15.00 | 137.00 |
| speed_p99_9 | 7.38 | 8.01 | 8.59 |
| speed_max | 10.66 | 16.84 | 52.00 |
| smoothing_shift_median_m | 0.00 | 0.00 | 0.00 |
| no_velocity_pct | 0.00 | 0.00 | 0.00 |
| event_no_tracking | 0.00 | 3.00 | 11.00 |
| possession_sync_median_m | 0.00 | 0.07 | 0.25 |
| possession_sync_far | 0.00 | 1.00 | 17.00 |
| events_sync_far | 0.00 | 8.50 | 77.00 |
| events_player_never_seen | 252.00 | 379.00 | 559.00 |
| possessions_player_seen_share_median | 1.00 | 1.00 | 1.00 |
| empty_frames | 11245.00 | 15199.50 | 20277.00 |
