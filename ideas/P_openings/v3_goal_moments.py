"""Idea P, task 17: goal-sequence moments for the write-up figure and the video, found by a rule set before looking
(plan docs/plans/2026-11-27-threat-model.md, decision log 10 Dec "Task 17: goal-sequence moments"). Design matches
only (positioning runs on design moments). Illustration, not a test: the positioning advice stays untested.

Rule: every goal in the 6 design matches except penalties; candidates = the conceding team's design moments with a
full danger-model row, same period, 2-6 s before the shot; per goal the candidate with the highest v3 score; goals
ranked by it. Writes output/v3/v3_goal_moments.txt and prints the `--moments` argument for the top 3.

    python ideas/P_openings/v3_goal_moments.py
    python ideas/P_openings/v3_position.py score_run_regain --moments <printed> --name goal

Point 1, the domino and one table of every goal (decision log 10 Dec, "Task 17, point 1"; set before drawing):
    python ideas/P_openings/v3_goal_moments.py domino     -> v3_domino_moments.txt/.parquet; prints both --moments
    python ideas/P_openings/v3_position.py score_run_regain --moments <domino> --name domino
    python ideas/P_openings/v3_position.py score_run_regain --moments <late> --name late
    python ideas/P_openings/v3_goal_moments.py table      -> v3_goal_table.txt (every goal: drop / no change / rise)

Anchored positioning (task 18, decision log 11 Dec; the same domino and late moments, advice re-run):
    python ideas/P_openings/v3_position.py score_regain_anchor --moments <domino> --name domino
    python ideas/P_openings/v3_position.py score_regain_anchor --moments <late> --name late
    python ideas/P_openings/v3_goal_moments.py table score_regain_anchor   -> v3_goal_table_score_regain_anchor.txt

Credits: as v3_position.py.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ac2 import data, roles, threat, xg

HERE = Path(__file__).resolve().parent
V3 = HERE / "output" / "v3"
sys.path.insert(0, str(HERE))
import v3_position as vp                                          # noqa: E402

FPS = 10
WINDOW = (2.0, 6.0)        # s before the shot (rule, set before looking)
TOP = 3
RESTARTS = ("throw_in", "goal_kick", "free_kick", "corner")   # an attack is cut at the latest of these
MIN_OPEN = 3.0             # s of open play after a restart, or the goal drops out
PASS_WITHIN = 3.0          # s after the domino moment: the first pass released in this window is the domino pass
NO_CHANGE = 0.01           # under 1 point of change counts as "no change"
LINE_FLAGS = ("first_line_break", "second_last_line_break", "last_line_break")


def main() -> None:
    with open(V3 / "v3_danger_model.pkl", "rb") as fh:
        fit = pickle.load(fh)
    d, _, _ = vp.design_frame()
    d = d[~d[["lscore"] + fit["extra"]].isna().any(axis=1)].reset_index(drop=True)
    g = goals()
    out = [f"Task 17 goal-sequence moments (rule: plan decision log 10 Dec), design matches; {len(g)} goals "
           f"(penalties out); window {WINDOW[0]:g}-{WINDOW[1]:g} s before the shot"]
    rows = []
    for gl in g.itertuples():
        lo, hi = gl.frame_end - WINDOW[1] * FPS, gl.frame_end - WINDOW[0] * FPS
        c = d[(d.match_id == gl.match_id) & (d.period == gl.period) & (d.frame >= lo) & (d.frame <= hi)
              & (d.team_id != gl.team_id)]
        if c.empty:
            out.append(f"  goal m{gl.match_id} f{gl.frame_end} (team {gl.team_id}): no candidate moment")
            continue
        b = c.loc[c.lscore.idxmax()]
        rows.append({"match_id": int(gl.match_id), "frame": int(b.frame), "team_id": int(b.team_id),
                     "shot_frame": int(gl.frame_end), "s_before": (gl.frame_end - b.frame) / FPS,
                     "phase": b.phase, "lscore": float(b.lscore), "xg": float(gl.xg), "n_cand": len(c)})
    r = pd.DataFrame(rows).sort_values("lscore", ascending=False).reset_index(drop=True)
    r.to_csv(V3 / "v3_goal_moments_all.csv", index=False)      # every goal's late moment (point 1 table)
    out.append(r.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    top = r.head(TOP)
    arg = ",".join(f"{a}:{b}:{c}" for a, b, c in zip(top.match_id, top.frame, top.team_id))
    out.append(f"top {TOP} --moments {arg}")
    text = "\n".join(out)
    (V3 / "v3_goal_moments.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


def goals():
    s = xg.shots_with_xg()
    return s[s.match_id.isin(threat.design_ids()) & (s.goal == 1) & ~s.penalty_spot.astype(bool)].copy()


def attack(pp, gl):
    """The scoring team's player possessions back from the shot: same period, after the opponent's last possession,
    cut at the latest restart. Returns (possessions, started from a restart?)."""
    b = pp[(pp.period == gl.period) & (pp.frame_start <= gl.frame_end)]
    other = b[b.team_id != gl.team_id]
    ch = b[(b.team_id == gl.team_id) & (b.frame_start > (other.frame_end.max() if len(other) else -1))]
    rs = ch[ch.start_type.fillna("").str.contains("|".join(RESTARTS))]
    if len(rs):
        ch = ch[ch.frame_start >= rs.frame_start.max()]
    return ch, bool(len(rs))


def domino() -> None:
    """Rule A (decision log 10 Dec): per goal, the attack's last quiet design moment and the first pass after it."""
    with open(V3 / "v3_danger_model.pkl", "rb") as fh:
        fit = pickle.load(fh)
    d, _, _ = vp.design_frame()
    d = d[~d[["lscore"] + fit["extra"]].isna().any(axis=1)].reset_index(drop=True)
    med = float(d.lscore.median())
    g = goals()
    rows, out = [], [f"Task 17 point 1: domino moments (rule A, decision log 10 Dec), design matches; {len(g)} goals; "
                     f"quiet = v3 score <= design median {med:.3f}; pass within {PASS_WITHIN:g} s"]
    for m in threat.design_ids():
        ev = data.dynamic_events(m)
        pp = ev[ev.event_type == "player_possession"].sort_values("frame_start")
        meta = data.metadata(m)
        dirs, L = roles.directions(meta), float(meta["pitch_length"])
        for gl in g[g.match_id == m].itertuples():
            r = {"match_id": int(m), "shot_frame": int(gl.frame_end), "period": int(gl.period), "xg": float(gl.xg)}
            ch, from_restart = attack(pp, gl)
            if ch.empty:
                rows.append({**r, "status": "no attack found"})
                continue
            st = int(ch.frame_start.min())
            r.update(attack_from=ch.iloc[0].start_type, attack_s=(gl.frame_end - st) / FPS)
            if from_restart and r["attack_s"] < MIN_OPEN:
                rows.append({**r, "status": "set piece (under 3 s of open play)"})
                continue
            c = d[(d.match_id == m) & (d.period == gl.period) & (d.team_id != gl.team_id) & (d.frame >= st)
                  & (d.frame <= gl.frame_end)].sort_values("frame")
            q = c[c.lscore <= med]
            if q.empty:
                rows.append({**r, "status": "no quiet moment in the attack", "n_moments": len(c)})
                continue
            mo = q.iloc[-1]
            r.update(status="ok", frame=int(mo.frame), team_id=int(mo.team_id), s_before=(gl.frame_end - mo.frame) / FPS,
                     lscore=float(mo.lscore), phase=mo.phase)
            ps = ch[(ch.end_type == "pass") & (ch.frame_end >= mo.frame) & (ch.frame_end <= mo.frame + PASS_WITHIN * FPS)]
            if ps.empty:
                r["domino"] = "carry"
            else:
                x = ps.iloc[0]
                flip = -1.0 if x.attacking_side == "right_to_left" else 1.0
                dd = dirs[(int(mo.team_id), int(gl.period))]
                tx, ty = x.player_targeted_x_pass * flip, x.player_targeted_y_pass * flip   # tracking frame
                r.update(domino="pass", pass_frame=int(x.frame_end), pass_after_s=(x.frame_end - mo.frame) / FPS,
                         pass_outcome=x.pass_outcome, target_h=tx * dd + L / 2, target_y=ty * dd,
                         line_break=next((f for f in LINE_FLAGS if x[f] is True or x[f] == True), "none"))
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_parquet(V3 / "v3_domino_moments.parquet", index=False)
    out.append(t.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    ok = t[t.status == "ok"]
    out.append(f"\n{len(ok)} of {len(t)} goals have a domino moment; passes {int((ok.domino == 'pass').sum())}, "
               f"carries {int((ok.domino == 'carry').sum())}")
    out.append("domino --moments " + ",".join(f"{a}:{b}:{c}" for a, b, c in zip(ok.match_id, ok.frame.astype(int), ok.team_id.astype(int))))
    late = pd.read_csv(V3 / "v3_goal_moments_all.csv") if (V3 / "v3_goal_moments_all.csv").exists() else None
    if late is not None:
        out.append("late --moments " + ",".join(f"{a}:{b}:{c}" for a, b, c in zip(late.match_id, late.frame, late.team_id)))
    text = "\n".join(out)
    (V3 / "v3_domino_moments.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


def verdict(delta, moved):
    if not moved or abs(delta) < NO_CHANGE:
        return "no change"
    return "drop" if delta < 0 else "rise"


TABLE_VARIANTS = ("score_run_regain", "score_regain_anchor")


def table(variant: str = "score_run_regain") -> None:
    """One table of every goal: danger at both moments, pass success at the domino pass (rule A). `variant` picks
    whose advice: score_run_regain (10 Dec, attack carried on 0.7 s; writes v3_goal_table.*) or score_regain_anchor
    (task 18, attack where it is, reach anchored at the reception; writes v3_goal_table_score_regain_anchor.*)."""
    if variant not in TABLE_VARIANTS:
        raise SystemExit(f"table: variant must be one of {TABLE_VARIANTS}, not {variant!r}")
    dm = pd.read_parquet(V3 / "v3_domino_moments.parquet")
    late = pd.read_csv(V3 / "v3_goal_moments_all.csv")
    attack_txt = ("against the attack 0.7 s on" if variant == "score_run_regain" else
                  "against the attack where it is; each defender's reach anchored at the reception (task 18)")
    out = [f"Task 17 point 1: every design goal, advice B ({variant}, move rule) at the domino and late moments "
           "(decision log 10 Dec). Danger = predicted chance of a shot or box entry in 10 s; success = P(pass "
           f"succeeds) at the receiver's spot at release, {attack_txt}."]
    skip_txt = ("not drawable (back line spread)" if variant == "score_run_regain" else
                "not drawable (back line spread or no start shape)")
    res = {}
    for nm in ("domino", "late"):
        t = pd.read_parquet(V3 / f"v3_position_{variant}_{nm}.parquet")
        a = np.load(V3 / f"v3_position_arrays_{variant}_{nm}.npz")
        res[nm] = {(int(r.match_id), int(r.frame)): (k, r) for k, r in enumerate(t.itertuples())}, a
    rows = []
    for g in dm.itertuples():
        row = {"goal": f"m{g.match_id} f{g.shot_frame}", "attack_s": g.attack_s, "status": g.status}
        idx, a = res["domino"]
        if g.status == "ok":
            row.update(dom_s=g.s_before, dom=g.domino, flag=getattr(g, "line_break", None))
            hit = idx.get((int(g.match_id), int(g.frame)))
            if hit is None:
                row["dom_note"] = skip_txt
            else:
                k, r = hit
                moved = r.rule_n_made > 0
                row.update(dom_danger=r.p_actual, dom_danger_adv=r.p_key_rule, dom_moves=r.rule_n_made,
                           dom_v=verdict(r.p_key_rule - r.p_actual, moved))
                if g.domino == "pass":
                    cells = a[f"m{k}_cells"]
                    j = int(np.argmin(np.hypot(cells[:, 0] - g.target_h, cells[:, 1] - g.target_y)))
                    on_map = np.hypot(cells[j, 0] - g.target_h, cells[j, 1] - g.target_y) <= np.sqrt(2)
                    if on_map:
                        s0, s1 = float(a[f"m{k}_S0"][j]), float(a[f"m{k}_Skey_rule"][j])
                        row.update(pass_succ=s0, pass_succ_adv=s1, pass_v=verdict(s1 - s0, moved),
                                   reach=bool(a[f"m{k}_reach"][j]), reach_adv=bool(a[f"m{k}_reachkey_rule"][j]),
                                   outcome=g.pass_outcome)
                    else:
                        row["dom_note"] = "pass target off the map"
        lt = late[(late.match_id == g.match_id) & (late.shot_frame == g.shot_frame)]
        idx, _ = res["late"]
        if len(lt):
            hit = idx.get((int(g.match_id), int(lt.frame.iloc[0])))
            if hit is None:
                row["late_note"] = skip_txt
            else:
                _, r = hit
                row.update(late_s=float(lt.s_before.iloc[0]), late_danger=r.p_actual, late_danger_adv=r.p_key_rule,
                           late_moves=r.rule_n_made, late_v=verdict(r.p_key_rule - r.p_actual, r.rule_n_made > 0))
        else:
            row["late_note"] = "no candidate 2-6 s before"
        rows.append(row)
    t = pd.DataFrame(rows)
    stem = "v3_goal_table" if variant == "score_run_regain" else f"v3_goal_table_{variant}"
    t.to_csv(V3 / f"{stem}.csv", index=False)
    out.append(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for col, what in (("pass_v", "domino pass success"), ("dom_v", "danger at the domino moment"),
                      ("late_v", "danger at the late moment")):
        if col in t:
            vc = t[col].value_counts()
            out.append(f"{what}: " + ", ".join(f"{k} {v}" for k, v in vc.items()) + f" (of {int(vc.sum())})")
    text = "\n".join(out)
    (V3 / f"{stem}.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "table":
        table(*sys.argv[2:3])
    else:
        {"domino": domino}.get(cmd, main)()
