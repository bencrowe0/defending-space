"""Load the SkillCorner A-League 2024/25 open data, the only data the Analytics Cup 2.0 allows.

Files come from SkillCorner's public GitHub repo (SkillCorner/opendata), pinned to one commit so results
don't change if the repo is updated. Downloads are cached in `.cache/` next to this project.

For fast local work, set SKILLCORNER_DATA_DIR to a local clone of that repo (the folder holding `data/`),
and nothing is downloaded.
"""
from __future__ import annotations

import json
import os
import shutil
import urllib.request
from pathlib import Path

import pandas as pd
from kloppy import skillcorner

REPO = "SkillCorner/opendata"
REF = "4340d274572876239c154c90bc507a9b3250a656"  # opendata commit of 14 Sep 2026 ("Refresh four matches to dynamic events v3")
RAW_URL = f"https://raw.githubusercontent.com/{REPO}/{REF}/data"
LFS_URL = f"https://media.githubusercontent.com/media/{REPO}/{REF}/data"  # *.jsonl files are stored in Git LFS
ENV_VAR = "SKILLCORNER_DATA_DIR"
CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "skillcorner" / REF[:7]


def _local_root() -> Path | None:
    """The local opendata `data/` folder if SKILLCORNER_DATA_DIR is set, else None."""
    value = os.environ.get(ENV_VAR)
    if not value:
        return None
    root = Path(value).expanduser()
    if (root / "data").is_dir():
        root = root / "data"
    if not (root / "matches.json").is_file():
        raise FileNotFoundError(f"{ENV_VAR}={value} doesn't look like SkillCorner/opendata (no matches.json)")
    return root


def fetch(relpath: str) -> Path:
    """Local path to a file in opendata's `data/` folder, downloading it to the cache if needed."""
    local = _local_root()
    if local is not None:
        return local / relpath
    target = CACHE_DIR / relpath
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"{LFS_URL if relpath.endswith('.jsonl') else RAW_URL}/{relpath}"
        print(f"Downloading {url}")
        tmp = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as out:
            shutil.copyfileobj(response, out)
        tmp.replace(target)
    return target


def matches() -> pd.DataFrame:
    """One row per match in the open data: id, date, home and away team."""
    rows = json.loads(fetch("matches.json").read_text(encoding="utf-8"))
    return pd.DataFrame(
        {
            "match_id": [m["id"] for m in rows],
            "date": pd.to_datetime([m["date_time"] for m in rows]),
            "home": [m["home_team"]["short_name"] for m in rows],
            "away": [m["away_team"]["short_name"] for m in rows],
        }
    ).sort_values("date", ignore_index=True)


def tracking(match_id: int, **kwargs):
    """A kloppy TrackingDataset for one match (10 fps). kwargs go to kloppy, e.g. limit=, sample_rate=,
    coordinates= (default "skillcorner": metres, origin at the centre spot)."""
    kwargs.setdefault("include_empty_frames", False)
    kwargs.setdefault("coordinates", "skillcorner")  # kloppy's own default is 0-1 normalised
    return skillcorner.load(
        meta_data=fetch(f"matches/{match_id}/{match_id}_match.json"),
        raw_data=fetch(f"matches/{match_id}/{match_id}_tracking_extrapolated.jsonl"),
        **kwargs,
    )


def metadata(match_id: int) -> dict:
    """The match's `match.json`: teams, score, pitch size, line-ups with roles and playing time."""
    return json.loads(fetch(f"matches/{match_id}/{match_id}_match.json").read_text(encoding="utf-8"))


def _clock(ts: str | None) -> float:
    """'HH:MM:SS.ff' match clock to seconds."""
    if not ts:
        return float("nan")
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


# The pitch area the broadcast camera saw in each frame (a quadrilateral, pitch metres).
CORNERS = ["x_top_left", "y_top_left", "x_top_right", "y_top_right", "x_bottom_right", "y_bottom_right",
           "x_bottom_left", "y_bottom_left"]


def tracking_raw(match_id: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tracking read straight from the JSONL, keeping SkillCorner's `is_detected` flag (kloppy drops it: kloppy
    issue #639). Returns (frames, players):

    - frames: one row per frame in a period: frame, period, clock (s), n_players, ball x/y/z, ball_detected,
      possession_group, and the camera's view corners (CORNERS).
    - players: one row per player per frame: frame, period, player_id (= `players[].id` in metadata), x, y,
      is_detected. Empty frames (broadcast cuts) have no player rows.
    """
    fr, pl = [], []
    with open(fetch(f"matches/{match_id}/{match_id}_tracking_extrapolated.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            f = json.loads(line)
            if f["period"] is None:
                continue
            b = f["ball_data"] or {}
            c = f.get("image_corners_projection") or {}
            fr.append((f["frame"], f["period"], _clock(f["timestamp"]), len(f["player_data"]), b.get("x"), b.get("y"),
                       b.get("z"), b.get("is_detected"), (f.get("possession") or {}).get("group"),
                       *(c.get(k) for k in CORNERS)))
            for p in f["player_data"]:
                pl.append((f["frame"], f["period"], p["player_id"], p["x"], p["y"], p["is_detected"]))
    frames = pd.DataFrame(fr, columns=["frame", "period", "clock", "n_players", "ball_x", "ball_y", "ball_z",
                                       "ball_detected", "possession_group", *CORNERS])
    players = pd.DataFrame(pl, columns=["frame", "period", "player_id", "x", "y", "is_detected"])
    return frames, players


def dynamic_events(match_id: int) -> pd.DataFrame:
    """SkillCorner Game Intelligence dynamic events for one match (one row per event)."""
    return pd.read_csv(fetch(f"matches/{match_id}/{match_id}_dynamic_events.csv"), low_memory=False)


def phases_of_play(match_id: int) -> pd.DataFrame:
    """SkillCorner phases of play for one match (build-up, create, finish, transitions, ...)."""
    return pd.read_csv(fetch(f"matches/{match_id}/{match_id}_phases_of_play.csv"))


# ---------------------------------------------------------------------------------------------------------------
# Body pose (2 matches). Listed as provided data on the Cup 2.0 edition page ("Two games of Body Pose Data (new)").
# Hosted by SkillCorner on Hugging Face (linked from opendata's data/bodypose/README.md), pinned to one revision and
# checked against the SHA-256 in opendata's data/bodypose/MANIFEST.json. 25 fps; joints only for detected players.
# ---------------------------------------------------------------------------------------------------------------

POSE_REPO = "SkillCorner/opendata-bodypose"
POSE_REV = "a62e1ec1e3b82952042a7f7fa9dafd77c0e0822a"  # Hugging Face dataset revision of 8 Sep 2026
POSE_URL = f"https://huggingface.co/datasets/{POSE_REPO}/resolve/{POSE_REV}/raw"
POSE_FILES = {  # match_id: (size in bytes, sha256), from opendata data/bodypose/MANIFEST.json
    1925299: (623408231, "0415665098d594fb5681815000f7a6312037788a3237910a9f41bb8de5c336a0"),
    1996435: (644327811, "64bcab2be9776172d062521d9a97e0e6f391fc9cacb331f9e42a6fe88cf8434b"),
}
POSE_ENV_VAR = "SKILLCORNER_POSE_DIR"  # optional: a folder already holding <match_id>.jsonl.zip
POSE_CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "skillcorner_bodypose" / POSE_REV[:7]
POSE_FPS = 25
TRACKING_FPS = 10

# The 29 joints, in SkillCorner's order (opendata src/data/pose_loading.py).
JOINTS = ("nose", "neck", "lEye", "rEye", "lEar", "rEar", "lShoulder", "rShoulder", "lElbow", "rElbow", "lWrist",
          "rWrist", "lThumb", "rThumb", "lPinky", "rPinky", "midHip", "lHip", "rHip", "lKnee", "rKnee", "lAnkle",
          "rAnkle", "lHeel", "rHeel", "lBigToe", "rBigToe", "lSmallToe", "rSmallToe")


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def pose_archive(match_id: int, verify: bool = False) -> Path:
    """Path to one match's body pose archive (`<match_id>.jsonl.zip`, ~600 MB), downloading it to the cache if
    needed. A fresh download is always checked against the published SHA-256; pass verify=True to re-check a file
    that's already there (or one in SKILLCORNER_POSE_DIR)."""
    if match_id not in POSE_FILES:
        raise KeyError(f"No body pose for {match_id}; available: {sorted(POSE_FILES)}")
    size, sha = POSE_FILES[match_id]
    local = os.environ.get(POSE_ENV_VAR)
    target = (Path(local).expanduser() if local else POSE_CACHE_DIR) / f"{match_id}.jsonl.zip"
    fresh = False
    if not (target.exists() and target.stat().st_size == size):
        if local:
            raise FileNotFoundError(f"{POSE_ENV_VAR}={local} has no complete {target.name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"{POSE_URL}/{match_id}.jsonl.zip"
        print(f"Downloading {url} (~{size / 1e6:.0f} MB)")
        tmp = target.with_suffix(".zip.part")
        with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
        tmp.replace(target)
        fresh = True
    if (fresh or verify) and _sha256(target) != sha:
        raise ValueError(f"{target} doesn't match the published SHA-256; delete it and download again")
    return target


def iter_pose(match_id: int):
    """Stream one match's pose records (one dict per 25 fps frame) from the zip without extracting 3.3 GB."""
    import zipfile
    with zipfile.ZipFile(pose_archive(match_id)) as zf, zf.open(f"{match_id}.jsonl") as fh:
        for line in fh:
            yield json.loads(line)


POSE_PLAYER_COLS = ["frame", "period", "player_id", "x", "y", "is_detected", "n_joints"]
POSE_JOINT_COLS = [f"{j}_{a}" for j in JOINTS for a in ("x", "y", "z", "err")]


def pose_raw(match_id: int, out_dir: Path | None = None, chunk_frames: int = 5000) -> dict[str, Path]:
    """Parse one match's pose JSONL to parquet, losslessly, without loading it all into memory. Writes three files
    to out_dir (default: next to the archive in the cache, `parsed/`), and returns their paths:

    - frames: one row per 25 fps pose frame with a period: frame, period, clock (s), n_players, ball x/y/z,
      ball_detected, possession_group, the camera view corners (CORNERS).
    - players: one row per player per frame: POSE_PLAYER_COLS (n_joints = joints present, 0 when `joints` is null).
    - joints: one row per player-frame that has joints: frame, player_id, then for each of the 29 joints
      `<joint>_x`, `_y`, `_z` (as given in `xyz`) and `_err` (`p90_mae_cm`); NaN for a joint that's absent.

    Skips the parse if all three files already exist.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_dir = Path(out_dir) if out_dir else POSE_CACHE_DIR / "parsed"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {n: out_dir / f"{match_id}_pose_{n}.parquet" for n in ("frames", "players", "joints")}
    if all(p.exists() for p in paths.values()):
        return paths

    frame_cols = ["frame", "period", "clock", "n_players", "ball_x", "ball_y", "ball_z", "ball_detected",
                  "possession_group", *CORNERS]
    writers: dict[str, pq.ParquetWriter] = {}
    buf: dict[str, list] = {"frames": [], "players": [], "joints": []}
    cols = {"frames": frame_cols, "players": POSE_PLAYER_COLS, "joints": ["frame", "player_id", *POSE_JOINT_COLS]}

    def flush():
        for name, rows in buf.items():
            if not rows:
                continue
            df = pd.DataFrame(rows, columns=cols[name])
            if name == "joints":
                df[POSE_JOINT_COLS] = df[POSE_JOINT_COLS].astype("float32")
            table = pa.Table.from_pandas(df, preserve_index=False)
            if name not in writers:
                writers[name] = pq.ParquetWriter(paths[name].with_suffix(".part"), table.schema)
            writers[name].write_table(table)
            rows.clear()

    n = 0
    nan4 = (float("nan"),) * 4
    for f in iter_pose(match_id):
        if f.get("period") is None:
            continue
        b = f.get("ball_data") or {}
        c = f.get("image_corners_projection") or {}
        pdata = f.get("player_data") or []
        buf["frames"].append((f["frame"], f["period"], _clock(f.get("timestamp")), len(pdata), b.get("x"), b.get("y"),
                              b.get("z"), b.get("is_detected"), (f.get("possession") or {}).get("group"),
                              *(c.get(k) for k in CORNERS)))
        for p in pdata:
            joints = p.get("joints") or {}
            buf["players"].append((f["frame"], f["period"], p["player_id"], p.get("x"), p.get("y"),
                                   p.get("is_detected"), len(joints)))
            if joints:
                row = [f["frame"], p["player_id"]]
                for j in JOINTS:
                    jj = joints.get(j)
                    row.extend((*jj["xyz"], jj.get("p90_mae_cm")) if jj else nan4)
                buf["joints"].append(row)
        n += 1
        if n % chunk_frames == 0:
            flush()
    flush()
    for name, w in writers.items():
        w.close()
        paths[name].with_suffix(".part").replace(paths[name])
    return paths
