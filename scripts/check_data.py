"""Smoke test: load one match from the public SkillCorner open data and draw one frame.

Run from the project folder:  python scripts/check_data.py [match_id]
Writes output/check_frame.png.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mplsoccer import Pitch

from ac2 import data

OUT = Path(__file__).resolve().parents[1] / "output"


def main():
    games = data.matches()
    print(f"{len(games)} matches in the open data")
    match_id = int(sys.argv[1]) if len(sys.argv) > 1 else int(games.match_id.iloc[0])

    ds = data.tracking(match_id)
    meta = ds.metadata
    home, away = meta.teams
    print(f"Match {match_id}: {home.name} v {away.name}, {len(ds.records)} frames at {meta.frame_rate} fps")
    print(f"Pitch {meta.pitch_dimensions.pitch_length} x {meta.pitch_dimensions.pitch_width} m")

    events = data.dynamic_events(match_id)
    print(f"{len(events)} dynamic events; types: {events.event_type.value_counts().to_dict()}")

    frame = ds.records[len(ds.records) // 2]
    pitch = Pitch(pitch_type="skillcorner", pitch_length=meta.pitch_dimensions.pitch_length,
                  pitch_width=meta.pitch_dimensions.pitch_width, line_color="#888888")
    fig, ax = pitch.draw(figsize=(9, 6))
    for team, colour in ((home, "#1f77b4"), (away, "#d62728")):
        xy = [(d.coordinates.x, d.coordinates.y) for p, d in frame.players_data.items()
              if p.team == team and d.coordinates is not None]
        if xy:
            pitch.scatter(*zip(*xy), ax=ax, s=120, color=colour, edgecolors="white", label=team.name, zorder=3)
    if frame.ball_coordinates is not None:
        pitch.scatter(frame.ball_coordinates.x, frame.ball_coordinates.y, ax=ax, s=50, color="black", zorder=4)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(f"{home.name} v {away.name}: period {frame.period.id}, {frame.timestamp}")
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "check_frame.png", dpi=120, bbox_inches="tight")
    print(f"Saved {OUT / 'check_frame.png'}")


if __name__ == "__main__":
    main()
