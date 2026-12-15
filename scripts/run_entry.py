"""Rebuild the entry's results from SkillCorner's public data, in order: the threat map (v3), its third look on the
14 test matches, and the positioning advice (anchored at the reception, task 18: its figures and the every-goal
table). One command, from the project folder, in a fresh environment:

    python scripts/run_entry.py              # every step; a step whose outputs exist is skipped (safe to re-run)
    python scripts/run_entry.py --list       # the steps
    python scripts/run_entry.py --from 8     # rerun from step 8 on, even where outputs exist (earlier ones must)
    python scripts/run_entry.py --with-check # also the positioning's 300-moment check (opt-in, below)

Data: downloaded on first use from github.com/SkillCorner/opendata (pinned commit, ~90 MB a match, cached in
`.cache/`); set SKILLCORNER_DATA_DIR to a local clone of that repo to skip the download. Nothing else is read.
Time: about 35 min on a laptop (20-core, measured 10 Dec in a fresh clone; plus the download on first use) for
the threat map and its third look (most of it cleaning, the moment tables and
the threat fields), then about 15 min for the positioning advice (four optimiser runs side by side; 866 s measured
13 Dec in a fresh clone), ~2 GB of RAM a worker. Output: `ideas/P_openings/output/` (gitignored) and a log, `output/run_entry_log.txt`.

What it reproduces. The entry's settings were fitted on the 6 design matches and frozen before the third look
(`docs/plans/2026-11-27-threat-model-design.md`, "Frozen settings v3"). This script refits every one of them from the
public data, as they were fitted then, and compares them by value with the record in `ideas/P_openings/frozen/`
(written from the freeze's own files, `scripts/export_frozen.py`):
- v1's control and success models were fitted at the pass's target (AC2_PASS_POINT=target; later code defaults to the
  pass's end point, v1.1, which the entry does not use);
- the design-side fields were built before the halfway-line offside rule was added (AC2_HALFWAY=0); the test fields
  use it, as frozen;
- AC2_REBUILD=1 lets the test steps run on refitted files (a pickle needn't be byte-identical); the values are compared
  here instead, and the third look's result text must match the record line for line.
Then the third look runs on the 14 test matches (`v3_test.py`) and its figure is drawn.

Positioning (shown, not tested; its settings were revised after the freeze, design doc "Revised 11 Dec"): the
anchored advice (`v3_position.py score_regain_anchor`) on the 9-moment display slice, the 3 goal moments and every
design goal's late and domino moments (picked by `v3_goal_moments.py`), then the every-goal table. Its counts are
compared with the run the entry reports (POSITION_RECORD): a difference is reported, not fatal, since the optimiser's
floating point can differ between machines.

Opt-in, `--with-check` (Ben, 13 Dec): the positioning's 300-moment check (advised against real back line, both from
the start shape; plan Findings 11 Dec). The anchored advice on 300 design moments (`v3_bar_dryrun.py`, about 10.5
CPU-hours: ~1.5 h on 10 workers; `--check-workers N`, default half the cores up to 10, ~2 GB of RAM each), then
`v3_drop_compare.py anchor` -> v3_drop_compare_anchor.txt and fig_v3_drop_compare_anchor.png. Chunks are saved as they
finish, so a stopped run resumes where it was.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "ideas" / "P_openings"
OUT = P / "output"
V1, V3 = OUT / "v1", OUT / "v3"
REC = P / "frozen"
LOG = ROOT / "output" / "run_entry_log.txt"
SPLIT = json.loads((P / "split.json").read_text(encoding="utf-8"))
TOL = 1e-6          # refitted coefficients against the record (same data, same code: should agree to rounding)

DESIGN_SIDE = {"AC2_HALFWAY": "0", "AC2_PASS_POINT": "target", "AC2_REACH_GUARD": "0"}
TEST_SIDE = {"AC2_REBUILD": "1"}


def py(script: str, *args: str) -> list[str]:
    return [sys.executable, str(P / script), *args] if not script.startswith("scripts/") else \
        [sys.executable, str(ROOT / script), *args]


def ids(key: str) -> list[int]:
    for k in (key, f"{key}_ids", f"{key}_matches"):
        if k in SPLIT:
            return [int(m) for m in SPLIT[k]]
    raise KeyError(f"split.json has no '{key}' list: {list(SPLIT)}")


def have(*paths: Path) -> bool:
    return all(p.exists() for p in paths)


def fields(folder: Path, which: str) -> list[Path]:
    return [folder / f"{m}.npz" for m in ids(which)]


def clean_done() -> bool:
    d = ROOT / "data" / "clean"
    return d.exists() and sum(1 for _ in d.glob("*_players.parquet")) >= 20


def copy_v1() -> None:
    """v1's fitted files and fields, as the v3 scripts read them (`output/v1/`, kept apart when v1.1 came later)."""
    V1.mkdir(parents=True, exist_ok=True)
    for f in ["threat_C_coef.json", "threat_S_coef.json", "threat_V_final.npy", "threat_kept.json",
              "threat_pick.json"]:
        shutil.copyfile(OUT / f, V1 / f)
    if (V1 / "field").exists():
        shutil.rmtree(V1 / "field")
    shutil.copytree(OUT / "field", V1 / "field")


def compare_fits() -> None:
    """The refitted frozen numbers against the record. Prints every comparison; stops on a difference."""
    import pickle
    import numpy as np
    bad = []

    def close(name, a, b):
        if isinstance(a, dict):
            for k in b:
                if k not in a:
                    bad.append(f"{name}.{k}: missing")
                else:
                    close(f"{name}.{k}", a[k], b[k])
        elif isinstance(a, list) and a and isinstance(a[0], (int, float)):
            if len(a) != len(b) or max(abs(x - y) for x, y in zip(a, b)) > TOL:
                bad.append(f"{name}: {a} vs {b}")
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if abs(a - b) > TOL * max(1.0, abs(b)):
                bad.append(f"{name}: {a} vs {b}")
        elif a != b:
            bad.append(f"{name}: {a} vs {b}")

    j = lambda p: json.loads(p.read_text(encoding="utf-8"))   # noqa: E731
    for f in ["threat_C_coef.json", "threat_S_coef.json", "threat_kept.json"]:
        close(f, j(V1 / f), j(REC / f))
    for f in ["v3_pick.json", "v3_regain.json"]:
        close(f, j(V3 / f), j(REC / f))
    g = np.load(V1 / "threat_V_final.npy")
    rv = j(REC / "threat_V_final.json")
    close("threat_V_final", {"shape": list(g.shape), "sum": float(np.nansum(g)), "max": float(np.nanmax(g)),
                             "min": float(np.nanmin(g))}, {k: rv[k] for k in ("shape", "sum", "max", "min")})
    with open(V3 / "v3_danger_model.pkl", "rb") as fh:
        d = pickle.load(fh)
    rd = j(REC / "v3_danger_model.json")
    close("v3_danger_model", {"params": {k: float(v) for k, v in d["model"].params.items()}, "extra": d["extra"],
                              "n": d["n"], "lscore_sd": d["lscore_sd"]},
          {k: rd[k] for k in ("params", "extra", "n", "lscore_sd")})
    if bad:
        raise SystemExit("refitted values differ from the frozen record:\n  " + "\n  ".join(bad))
    say("every refitted frozen value matches the record (tolerance %g)" % TOL)


ANCHOR = "score_regain_anchor"
GOAL3P = "1986691:57505:2902,2007448:21650:871,2007721:54205:4177"   # the 3 goal moments drawn for the write-up
# moments the entry's run used (13 Dec), for the check that a rebuild picks the same ones
LATE_RECORD = ("2011166:8200:868,1986691:57505:2902,2007448:21650:871,2007721:54205:4177,1996435:30325:869,"
               "1925299:44265:1802,1996435:21240:866,1996435:50735:866,2011166:4130:867,1996435:45715:866,"
               "2007721:5360:870,2007448:54715:871,1996435:28165:866,2007448:4115:1802")
DOMINO_RECORD = ("1996435:21160:866,1996435:28090:866,1996435:30270:869,1996435:45640:866,1996435:50470:866,"
                 "2007721:46700:870,2007721:54125:4177,2011166:8135:868")
POSITION_RECORD = ["domino pass success: rise 2 (of 2)",
                   "danger at the domino moment: no change 2, drop 1 (of 3)",
                   "danger at the late moment: drop 8, no change 4 (of 12)"]


def goal_moment_lists() -> tuple[str, str]:
    """The late and domino --moments lists, from v3_goal_moments.py's outputs (same order as it prints them)."""
    import pandas as pd
    late = pd.read_csv(V3 / "v3_goal_moments_all.csv")
    dm = pd.read_parquet(V3 / "v3_domino_moments.parquet")
    ok = dm[dm.status == "ok"]
    lt = ",".join(f"{a}:{b}:{c}" for a, b, c in zip(late.match_id, late.frame, late.team_id))
    dom = ",".join(f"{a}:{b}:{c}" for a, b, c in zip(ok.match_id, ok.frame.astype(int), ok.team_id.astype(int)))
    for nm, got, want in (("late", lt, LATE_RECORD), ("domino", dom, DOMINO_RECORD)):
        if got != want:
            say(f"NOTE: the rebuilt {nm} moments differ from the entry's run:\n  rebuilt {got}\n  entry   {want}")
    return lt, dom


def anchored_runs() -> None:
    """The four anchored positioning runs side by side (each one process, ~2 GB); each writes its own log."""
    lt, dom = goal_moment_lists()
    runs = {"slice": [], "goal3p": ["--moments", GOAL3P, "--name", "goal3p"],
            "late": ["--moments", lt, "--name", "late"], "domino": ["--moments", dom, "--name", "domino"]}
    procs = {}
    for nm, extra in runs.items():
        fh = open(V3 / f"run_entry_position_{nm}.log", "w", encoding="utf-8")
        procs[nm] = (subprocess.Popen(py("v3_position.py", ANCHOR, *extra), cwd=ROOT, stdout=fh,
                                      stderr=subprocess.STDOUT), fh)
        say(f"    started positioning run '{nm}' (log output/v3/run_entry_position_{nm}.log)")
    failed = []
    for nm, (pr, fh) in procs.items():
        rc = pr.wait()
        fh.close()
        say(f"    positioning run '{nm}' {'done' if rc == 0 else f'FAILED (exit {rc})'}")
        if rc != 0:
            failed.append(nm)
    if failed:
        raise SystemExit(f"positioning runs failed: {failed}; see output/v3/run_entry_position_<name>.log")


def compare_positioning() -> None:
    got = (V3 / f"v3_goal_table_{ANCHOR}.txt").read_text(encoding="utf-8").splitlines()[-len(POSITION_RECORD):]
    if got == POSITION_RECORD:
        say("every-goal table matches the entry's counts: " + "; ".join(got))
    else:
        say("NOTE: every-goal table counts differ from the entry's (not a stop: positioning is untested and the "
            "optimiser can differ by machine):\n  rebuilt " + "\n          ".join(got)
            + "\n  entry   " + "\n          ".join(POSITION_RECORD))


def compare_result() -> None:
    got = (V3 / "v3_test_result.txt").read_text(encoding="utf-8").splitlines()
    want = (REC / "v3_test_result.txt").read_text(encoding="utf-8").splitlines()
    diff = [(i + 1, a, b) for i, (a, b) in enumerate(zip(got, want)) if a != b]
    if diff or len(got) != len(want):
        raise SystemExit("third look differs from the record:\n" + "\n".join(f"  line {i}: {a!r}\n   record: {b!r}"
                                                                         for i, a, b in diff[:20]))
    say(f"third look matches the record line for line ({len(want)} lines): ideas/P_openings/frozen/v3_test_result.txt")


# (name, command or function, extra env, outputs that mean "done")
STEPS = [
    ("clean the 20 matches (downloads them first)", py("scripts/clean.py"), {}, clean_done),
    ("receptions for the value grid", py("second_pass.py", "receptions"), {},
     lambda: have(OUT / "sp_receptions.parquet")),
    ("moments (2 fps frames with an attacking carrier), 20 matches", py("second_pass.py", "build"), {},
     lambda: have(OUT / "sp_frames.parquet")),
    ("movement features (defence turned, attackers arriving)", py("third_pass.py", "build"), {},
     lambda: have(OUT / "tp_features.parquet")),
    ("value grid V (design)", py("threat_fit.py", "value"), DESIGN_SIDE,
     lambda: have(OUT / "threat_V.npy", OUT / "threat_V_bandwidth.txt")),
    ("control model C (design, at the pass target)", py("threat_fit.py", "control_d"), DESIGN_SIDE,
     lambda: have(OUT / "threat_C_coef.json")),
    ("success model (design, at the pass target)", py("threat_fit.py", "success"), DESIGN_SIDE,
     lambda: have(OUT / "threat_S_coef.json")),
    ("v1 threat fields, design matches", py("threat_field.py", "design"), DESIGN_SIDE,
     lambda: have(*fields(OUT / "field", "design"))),
    ("v1 threat fields, test matches (cells and the halfway check)", py("threat_field.py", "test"),
     {**DESIGN_SIDE, **TEST_SIDE}, lambda: have(*fields(OUT / "field", "test"))),
    ("v1 settings (selection grid, design)", py("threat_select.py"), DESIGN_SIDE,
     lambda: have(OUT / "threat_pick.json")),
    ("danger model groups (design)", py("threat_additions.py", "select"), DESIGN_SIDE,
     lambda: have(OUT / "threat_kept.json")),
    ("v1 freeze: V from all 6 design matches", py("threat_additions.py", "freeze"), DESIGN_SIDE,
     lambda: have(OUT / "threat_V_final.npy")),
    ("copy v1's files to output/v1/", copy_v1, {}, lambda: have(V1 / "threat_V_final.npy", *fields(V1 / "field",
                                                                                                    "test"))),
    ("design fields, ground and lofted apart, + arrival times", py("v1_checks.py", "field"), DESIGN_SIDE,
     lambda: have(*fields(V1 / "field_split", "design"))),
    ("v3 settings (selection grid on the guarded field, design)", py("v3_select.py"), DESIGN_SIDE,
     lambda: have(V3 / "v3_pick.json")),
    ("v3 danger model (design)", py("v3_danger.py", "fit"), DESIGN_SIDE,
     lambda: have(V3 / "v3_danger_model.pkl")),
    ("regain model and its value (design)", py("v3_regain.py"), DESIGN_SIDE, lambda: have(V3 / "v3_regain.json")),
    ("compare every refitted frozen value with the record", compare_fits, {}, lambda: False),
    ("v3 test fields, 14 test matches (halfway offside, as frozen)", py("v3_test.py", "field"), TEST_SIDE,
     lambda: have(*fields(V3 / "field_split_test", "test"))),
    ("THIRD LOOK: bars on the 14 test matches", py("v3_test.py", "test"), TEST_SIDE,
     lambda: have(V3 / "v3_test_result.txt")),
    ("compare the third look with the record", compare_result, {}, lambda: False),
    ("figure: the third look", py("v3_test.py", "figure"), TEST_SIDE, lambda: have(V3 / "fig_v3_test.png")),
    ("goal moments: each design goal's late moment (2-6 s before the shot)", py("v3_goal_moments.py"), {},
     lambda: have(V3 / "v3_goal_moments_all.csv")),
    ("goal moments: each design goal's domino moment (rule A)", py("v3_goal_moments.py", "domino"), {},
     lambda: have(V3 / "v3_domino_moments.parquet")),
    ("positioning advice, anchored: display slice, 3 goal moments, every goal's late and domino moments "
     "(figures in output/v3/)", anchored_runs, {},
     lambda: have(*[V3 / f"v3_position_{ANCHOR}{s}.parquet" for s in ("", "_goal3p", "_late", "_domino")])),
    ("every-goal table, anchored advice", py("v3_goal_moments.py", "table", ANCHOR), {},
     lambda: have(V3 / f"v3_goal_table_{ANCHOR}.txt")),
    ("compare the every-goal counts with the entry's", compare_positioning, {}, lambda: False),
    ("README figure 1: same ball, different shape (docs/figures/fig_readme_1.png; reproduces the 13 Dec and 14 Dec "
     "result files)", py("v3_readme_figs.py", "fig1-same"), {},
     lambda: have(V3 / "writeup" / "fig_readme_1.png", V3 / "writeup" / "fig1_line_pairs.txt")),
    ("README figure 2: where the defending players could have been (docs/figures/fig_readme_2.png)",
     py("v3_readme_figs.py", "fig2"), {}, lambda: have(V3 / "writeup" / "fig_readme_2.png")),
]
CHECK_N = "300"
CHECK_TAG = f"_n{CHECK_N}_{ANCHOR}_rule"


def check_steps(workers: int) -> list:
    """The opt-in steps (--with-check): the positioning's 300-moment check."""
    return [
        (f"CHECK (opt-in): anchored advice on {CHECK_N} design moments, {workers} workers",
         py("v3_bar_dryrun.py", "--n", CHECK_N, "--variant", ANCHOR, "--level", "rule", "--workers", str(workers)),
         {}, lambda: have(V3 / f"v3_bar_dryrun{CHECK_TAG}.parquet")),
        ("CHECK (opt-in): advised vs real back line, from the start shape", py("v3_drop_compare.py", "anchor"), {},
         lambda: have(V3 / "v3_drop_compare_anchor.txt", V3 / "fig_v3_drop_compare_anchor.png")),
    ]


def say(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(line + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--from", dest="start", type=int, default=None,
                    help="rerun from step N, even where its outputs exist (later steps too)")
    ap.add_argument("--with-check", action="store_true",
                    help="also run the positioning's 300-moment check (about 1.5 h on 10 workers)")
    ap.add_argument("--check-workers", type=int, default=max(1, min(10, (os.cpu_count() or 2) // 2)),
                    help="workers for the check (each ~2 GB of RAM)")
    a = ap.parse_args()
    steps = STEPS + check_steps(a.check_workers) if (a.with_check or a.list) else STEPS
    if a.list:
        for i, (name, *_ ) in enumerate(steps, 1):
            print(f"{i:2d}. {name}")
        return
    force, a.start = a.start is not None, a.start or 1
    if not 1 <= a.start <= len(steps):
        raise SystemExit(f"--from {a.start}: there are {len(steps)} steps"
                         + ("" if a.with_check else " (the check's steps need --with-check)"))
    say(f"run_entry: from step {a.start}; SKILLCORNER_DATA_DIR "
        f"{'= ' + os.environ['SKILLCORNER_DATA_DIR'] if os.environ.get('SKILLCORNER_DATA_DIR') else 'unset (public download)'}")
    t_all = time.time()
    for i, (name, cmd, env, done) in enumerate(steps, 1):
        if i < a.start:
            continue
        if not force and done():
            say(f"{i:2d}. {name}: outputs exist, skipped")
            continue
        say(f"{i:2d}. {name} ...")
        t0 = time.time()
        if callable(cmd):
            cmd()
        else:
            r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, **env})
            if r.returncode != 0:
                say(f"{i:2d}. FAILED (exit {r.returncode}): {' '.join(cmd[1:])}")
                raise SystemExit(r.returncode)
        say(f"{i:2d}. done in {time.time() - t0:.0f} s")
    say(f"all steps done in {(time.time() - t_all) / 60:.1f} min; results in ideas/P_openings/output/v3/: "
        "v3_test_result.txt, fig_v3_test.png (threat map's third look); "
        f"fig_v3_position_<phase>_{ANCHOR}_redpale.png and fig_v3_position_low_block_{ANCHOR}_goal3p_redpale.png "
        f"(positioning figures), v3_goal_table_{ANCHOR}.txt (every-goal table)"
        + ("; v3_drop_compare_anchor.txt, fig_v3_drop_compare_anchor.png (300-moment check)" if a.with_check else ""))


if __name__ == "__main__":
    main()
