# Expectations and cut-offs (written before the diagnosis)

Written 12 Nov 2026, before running `scripts/diagnose.py`, per `notes/data-cleaning.md` stage 1. Don't edit these
after seeing results; if one turns out wrong, add a dated note underneath saying what and why.

## Provenance

- Source: github.com/SkillCorner/opendata, commit `4340d274572876239c154c90bc507a9b3250a656` (`REF` in
  `src/ac2/data.py`). Licence MIT (repo). SHA-256 of every file read: `qc/checksums.csv` (written by the diagnosis).
- Documentation: the repo README; SkillCorner's Dynamic Events and Phases of Play CSV specifications (20250216).
  Fields the docs don't explain: the extrapolation method; `fully_extrapolated` (dynamic events, col. 310).

## Expected shape

- 20 matches; 2 periods each; 10 frames per second; frames consecutive within a period.
- Timestamps increase by 0.1 s per frame within a period.
- Every non-empty frame: 22 players (fewer only after a red card), each player at most once.
- Every tracked `player_id` is in the match's `players` list.
- Pitch size from `match.json`, close to 105 × 68 m (soft: off by more than 1 m; no hard limit, use the per-match size).
- Goals: per team, the sum of `goal` in `players`, plus the opponent's `own_goal`, equals the final score.

## Cut-offs

| Check | Soft (look at it) | Hard (error) |
|---|---|---|
| Player step speed between consecutive frames (unsmoothed) | > 10 m/s | > 12 m/s |
| Player position beyond touchline or goal line | > 2 m | > 5 m |
| Event start location vs tracked position of the event's player at `frame_start` | > 3 m | > 10 m |
| Identity swap | – | two players of one team both over 12 m/s in the same frame, each landing within 1.5 m of the other's previous position |
| Unseen spell (player `is_detected = false` in consecutive non-empty frames) | > 10 s (published mean error passes ~10 m beyond this; Penn et al. 2025) | none: descriptive |

## Back-line detection check (for idea A)

Defined in advance so the result can't shape the definition.

- **Moments:**
  1. passes that break the defending team's last line (`player_possession`, `last_line_break` true), at the pass
     frame (`frame_end`);
  2. passes that break the second-last line (`second_last_line_break` true), at `frame_end`;
  3. off-ball runs in behind (`off_ball_run`, subtype `behind`), at `frame_start`.
- **Back line:** the defending team's four outfield players deepest towards their own goal at that frame. Cross-check
  with line-up roles (centre-backs and full-backs on the pitch), reported as the share of moments where the two agree.
- **Seen:** `is_detected` at the moment's frame; and over a ±1 s window (all 21 frames seen).
- **Reported:** share of moments with 4 / 3 / ≤2 of the back four seen; near-side vs far-side full-back seen share;
  how long the unseen ones had been unseen; per match.
- **Decision rule (set now, before the diagnosis):** if ≥ 50% of moments have all four seen, idea A can be analysed on fully-seen moments
  with estimates as a check; 25–50%, workable but thin: consider the ball-side three plus the nearest midfielder;
  < 25%, reframe A around the ball-side unit.

## Notes after the diagnosis (12 Nov 2026)

Expectations that turned out wrong (diagnosis: true normal, so the rule changes, not the data):
- **Event coordinates are normalised to the attacking direction**: dynamic-event `x_start`/`y_start` are flipped
  (both signs) when the team in possession attacks right to left. After flipping back, the event start sits on the
  tracked player (median 0.07 m). The first sync check, without the flip, showed a 7.9 m median.
- **The clock is the match clock**: period 2 restarts at 45:00 after period 1 ran to 46–51 min (stoppage time). Use
  `frame` and `period` for durations, not `clock`.
- **Pitch size varies**: 105×68 (10 matches), 106×68 (6), 104×68 (4). Distances from goal use each match's length.

## Body pose (written 13 Nov 2026, before looking at the full files)

**Provenance.** SkillCorner body pose for 2 of the 20 matches (1925299 Brisbane Roar v Perth Glory, 1996435 Sydney FC
v Adelaide United). Listed as provided data on the Cup 2.0 edition page ("Two games of Body Pose Data (new)").
Hugging Face dataset `SkillCorner/opendata-bodypose`, revision `a62e1ec` (8 Sep 2026), licence MIT. Archives
`raw/<id>.jsonl.zip` (623,408,231 and 644,327,811 bytes); SHA-256 match opendata's `data/bodypose/MANIFEST.json`
(checked 13 Nov). One JSON record per 25 fps frame: frame, timestamp, period, ball, possession, camera corners,
`player_data[]` with x, y, is_detected and `joints` (29 named joints, each `xyz` and `p90_mae_cm`) or null.
Loaded with `data.pose_archive()` / `data.iter_pose()` / `data.pose_raw()` (lossless parse to parquet).

**Known from SkillCorner's docs** (`data/bodypose/README.md`, `src/data/pose_loading.py`,
`src/features/pose_orientation.py`, tutorial 05):
- Pose only for detected players; about a third of player-frames carry joints across a full match.
- `z` is relative to the player's centroid, not height above the pitch (can be negative).
- `p90_mae_cm`: 90% of estimates within that radius of the true joint, relative to the player's pose (so it says
  nothing about the player's position on the pitch). Typically 7–15 cm; torso and head better than hands and feet.
- x/y in the pose file are the tracking positions interpolated to 25 fps. Pose frame = 2.5 × tracking frame; every
  5th pose frame sits on an even tracking frame.
- Tracking and pose are generated separately: minor misalignments in x/y and `is_detected` are expected.
- SkillCorner's own shoulder-orientation example gates: pose present, both shoulders present, shoulders not
  coincident, shoulder width 0.15–0.60 m, worse shoulder error ≤ 15 cm. Frame-to-frame jitter makes raw turn rates
  noise: smooth before differentiating, mind the ±180° wrap.

**Expected shape.**
- Frames: about 2.5 × the tracking frames (tracking runs to frame 61,300 and 57,620, so pose to about 153,250 and
  144,050); frames before kick-off have `period` null (as in tracking). Periods 1 and 2 only.
- Same players and IDs as the tracking; 22 per non-empty frame.
- Joints present ⇒ `is_detected` true. 29 joints whenever joints are present (no partial skeletons), names exactly
  the 29 listed.
- No duplicate (frame, player_id).

**Cut-offs.**

| Check | Soft (look at it) | Hard (error) |
|---|---|---|
| Pose x/y vs tracking x/y at aligned frames (pose frame = 2.5 × even tracking frame) | > 0.1 m | > 1 m |
| `is_detected` agreement with tracking at aligned frames | < 99% | < 95% of player-frames |
| Joint (x, y) distance from the player's (x, y) | > 1.5 m | > 3 m (a joint can't be that far from the body) |
| Joint error `p90_mae_cm` | > 15 cm (SkillCorner's gate) | > 40 cm (can't support a direction) |
| Shoulder width (lShoulder–rShoulder, ground plane) | outside 0.25–0.50 m | outside 0.15–0.60 m (SkillCorner's gate) |
| Thigh (hip–knee) and shin (knee–ankle) length, 3D | outside 0.30–0.55 m | outside 0.20–0.70 m |
| A player's bone length over the match | coefficient of variation > 15% | > 30% |
| Shoulder heading change between consecutive pose frames (25 fps) | > 30° | > 90° (a near-180° jump suggests left/right labels swapped) |
| Facing vs movement direction when moving > 4 m/s | median gap > 30° | median gap > 60° (facing or coordinates wrong) |

**What the diagnosis reports beyond the cut-offs.** Coverage (share of player-frames with joints) by match, period,
team, role, distance to the ball, whether the player is near another player (occlusion), and by `is_detected`;
lengths of pose spells and gaps; error by joint; how many player-frames pass SkillCorner's shoulder gates; the
selection check for "pose present" (who and where those rows are vs the rest).
