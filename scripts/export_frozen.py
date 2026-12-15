"""Write the frozen v3 entry's fitted numbers to ideas/P_openings/frozen/ (committed), so a rebuild from the public
data can be compared with them by value (scripts/run_entry.py). Run once from the freeze's own outputs (10 Dec 2026);
re-running overwrites the record, so it refuses if the record exists unless --force.

    python scripts/export_frozen.py [--force]

What is recorded: v1's control and success coefficients, the value grid's shape and summary, the v3 pick, the kept
danger groups, the frozen danger model's and regain model's coefficients, and the third look's result text.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "ideas" / "P_openings"
OUT = P / "output"
REC = P / "frozen"


def grid_summary(path: Path) -> dict:
    g = np.load(path)
    return {"shape": list(g.shape), "sum": float(np.nansum(g)), "max": float(np.nanmax(g)),
            "min": float(np.nanmin(g)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def danger_params(path: Path) -> dict:
    with open(path, "rb") as fh:
        d = pickle.load(fh)
    return {"params": {k: float(v) for k, v in d["model"].params.items()}, "extra": d["extra"], "pick": d["pick"],
            "lscore_sd": d["lscore_sd"], "n": d["n"]}


def main(force: bool = False) -> None:
    if REC.exists() and not force:
        raise SystemExit(f"refused: {REC} exists (pass --force to overwrite the record)")
    REC.mkdir(exist_ok=True)
    for src in ["v1/threat_C_coef.json", "v1/threat_S_coef.json", "v1/threat_kept.json", "v3/v3_pick.json",
                "v3/v3_regain.json", "v3/v3_test_result.txt"]:
        shutil.copyfile(OUT / src, REC / Path(src).name)
    (REC / "threat_V_final.json").write_text(json.dumps(grid_summary(OUT / "v1" / "threat_V_final.npy"), indent=1)
                                             + "\n", encoding="utf-8", newline="\n")
    (REC / "v3_danger_model.json").write_text(json.dumps(danger_params(OUT / "v3" / "v3_danger_model.pkl"), indent=1)
                                              + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {sorted(p.name for p in REC.iterdir())}")


if __name__ == "__main__":
    main(force="--force" in sys.argv[1:])
