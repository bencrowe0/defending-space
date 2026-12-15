"""Stage-6 verification: re-diagnose the cleaned data and compare it with the raw diagnosis.

Run after scripts/clean.py, from the project folder:  python scripts/diagnose_clean.py
Writes qc/diagnosis_clean.md and qc/diagnosis_clean_by_match.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from ac2 import cleaning, data

QC = Path(__file__).resolve().parents[1] / "qc"


def check(mid: int) -> dict:
    m = cleaning.load_clean(mid)
    p, e, f = m.players, m.events, m.frames
    raw_frames, raw_players = data.tracking_raw(mid)
    raw_events = data.dynamic_events(mid)
    pp = e[e.event_type == "player_possession"]
    return {
        "match_id": mid,
        "rows_kept_frames": len(f) == len(raw_frames),
        "rows_kept_players": len(p) == len(raw_players),
        "rows_kept_events": len(e) == len(raw_events),
        "raw_x_unchanged": bool(np.allclose(p.sort_values(["frame", "player_id"]).x.to_numpy(),
                                            raw_players.sort_values(["frame", "player_id"]).x.to_numpy())),
        "estimated_pct": 100 * p.qc_estimated.mean(),
        "unseen_s_median": p.unseen_s[p.qc_estimated].median(),
        "unseen_since_cut_pct": 100 * p.unseen_s[p.qc_estimated].isna().mean(),
        "off_pitch": int(p.qc_off_pitch.sum()),
        "speed_jump_raw": int(p.qc_speed_jump.sum()),
        "speed_high_smoothed": int(p.qc_speed_high.sum()),
        "speed_p99_9": p.speed.quantile(0.999),
        "speed_max": p.speed.max(),
        "smoothing_shift_median_m": np.hypot(p.x_s - p.x, p.y_s - p.y).median(),
        "no_velocity_pct": 100 * p.speed.isna().mean(),
        "event_no_tracking": int(e.qc_no_tracking.sum()),
        "possession_sync_median_m": pp.sync_m.median(),
        "possession_sync_far": int(pp.qc_sync_far.sum()),
        "events_sync_far": int(e.qc_sync_far.sum()),
        "events_player_never_seen": int(e.qc_player_never_seen.sum()),
        "possessions_player_seen_share_median": pp.player_seen_share.median(),
        "empty_frames": int(f.qc_empty_frame.sum()),
    }


def main():
    q = pd.DataFrame([check(mid) for mid in data.matches().match_id])
    q.to_csv(QC / "diagnosis_clean_by_match.csv", index=False)
    raw = pd.read_csv(QC / "diagnosis_raw_by_match.csv")
    comp = pd.DataFrame({
        "raw (hard cut-off counts)": [raw.off_pitch_hard.sum(), raw.speed_hard.sum(), raw.sync_hard.sum(),
                                      raw.sync_median_m.median()],
        "clean": [q.off_pitch.sum(), q.speed_high_smoothed.sum(), q.possession_sync_far.sum(),
                  q.possession_sync_median_m.median()],
    }, index=["positions >5 m off pitch (flagged, not moved)", "speeds >12 m/s (raw step vs smoothed)",
              "possessions >10 m from tracked player", "median possession sync (m)"]).round(2)
    num = q.select_dtypes("number").drop(columns="match_id")
    bools = [c for c in q.columns if q[c].dtype == bool]
    md = ["# Diagnosis of the cleaned data", "",
          "Written by `scripts/diagnose_clean.py` after `scripts/clean.py`. Rules: `qc/cleaning_rules.md`; log: "
          "`qc/cleaning_log.csv`; raw diagnosis: `qc/diagnosis_raw.md`.", "",
          "Integrity: " + ", ".join(f"{c}: {int(q[c].sum())}/20" for c in bools), "",
          "## Raw vs clean", "", "| check | raw | clean |", "|---|---|---|",
          *[f"| {i} | {r.iloc[0]} | {r.iloc[1]} |" for i, r in comp.iterrows()], "",
          "## Per match (min / median / max)", "", "| measure | min | median | max |", "|---|---|---|---|",
          *[f"| {c} | {num[c].min():.2f} | {num[c].median():.2f} | {num[c].max():.2f} |" for c in num.columns], ""]
    (QC / "diagnosis_clean.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
