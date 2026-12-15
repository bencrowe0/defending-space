# The space a defending shape leaves: a threat map from tracking data

Once an attacker has the ball, the game is about space: where around the defending shape the attackers can get to
first, and how likely that is to lead to a shot or box entry. This threat map measures that space and shows where the
defenders should have moved.

An entry to the SkillCorner x PySport Analytics Cup 2.0 (theme: defensive positioning), using only SkillCorner's open
data from 20 A-League 2024/25 matches.

## 1. The space a defence leaves, measured and tested

Twice a second while an attacker has or is about to receive the ball, the map scores every 2 m square. Built on 6
random matches, with its settings and targets fixed in advance, it was tested on the other 14. There it predicts where
runs and passes go better than picking the teammate nearest the ball, and more dangerous open space means more danger
(Figure 1).

![Figure 1](docs/figures/fig_readme_1.png)

*Figure 1. Same ball, similar back line, different shape. In the 14 test matches (32,813 moments), when the shape left
the most dangerous space, a shot or box entry followed within 10 seconds more than twice as often as when it left the
least (11.8% against 5.1%). Each moment is compared only with others where the ball was in a similar place and the
defence sat in the same kind of block.*

## 2. Movement a coach could act on, because it counts the cost

From where the defending players stood when the attacker got the ball, the advice shows where they should have moved
in the time they had. Dropping deeper closes space but makes winning the ball back high up harder; the advice weighs
that cost, so it doesn't just tell every back line to retreat. Take the goals in the 6 build matches: 12 of the 20 had
a moment 2 to 6 seconds before the shot that the advice could be run on. At 8 of the 12, the model says the advice
would have lowered the danger, including 5 of the 6 where the attacker had the ball long enough (over 0.7 s) for
defenders to react. Shown, not tested (see Limitations).

![Figure 2](docs/figures/fig_readme_2.png)

*Figure 2. In the 2.3 s they had, the advised moves would have cut the danger from 49.9% to 43.2%. They close the
space down the flank on the ball's side (green) and open a little in front of the box (red): they trade space rather
than simply close it.*

## 3. What it changes

In a match review, an analyst can find the moments where the shape left the most dangerous space and show the
defenders where they could have been and what that would have saved. It scores all 20 matches and draws the advice for
the 6 build matches; one command for any match comes next. The map's parts are Python functions in `src/ac2/threat.py`
(who gets there first, pass success, square value, moment score) that take players' positions and speeds, so they work
with other tracking data; the advice is `ideas/P_openings/v3_position.py`. The advice's objective could be added to
databallpy's optimisation tools, the 1.0 winner's own work.

## Method

**The map.** Each 2 m square's value is success⁴ × √danger, the powers picked on the build matches so a risky
pass counts for little. Success is the chance a pass there succeeds (who gets there first, given reaction time,
acceleration and top speed, on the ground or in the air; onside attackers only; only space someone can reach in time);
danger is the chance of a shot or box entry within 10 seconds once the ball is there.

A moment's score is a "soft maximum" of its squares, $m + 0.05\ln\sum_i e^{(t_i-m)/0.05}$: the highest square $m$,
plus a little for squares close to it.

**The test.** The map ranks where off-ball runs really ended above 68% of the other options on average (64% by
distance to the ball), and who really got passes above 70% (66%); both leads hold at 95%
confidence. Allowing for where the ball is and the block, each standard deviation up in the score's logarithm
multiplies the odds of a shot or box entry by 4.4 (95% range 3.7 to 5.3).

**The advice.** Each defending player may move the larger of how far three players in four get in the time they had
and how far they really went, so the real positions are always allowed. A search then minimises the danger minus the
value of winning the ball back (both models fitted on the build matches).

**Data cleaning.** Off-pitch points, impossible speeds and events that disagree with the tracking are flagged, not
deleted (`qc/diagnosis_notes.md`).

## Limitations

The map's gain in overall prediction fell just short of its pre-set target (+0.018 against +0.02). The advice is
untested: defenders move with the attack, so the data can't tell following it from simply facing danger. In 27% of
moments the advice goes past what the danger model learned, and gets no credit there. The attackers don't react to the
moves. The tracking comes from TV pictures, so off-camera players are estimated (Crang et al. 2026; Choi 2026b); where
every defending outfielder was seen, the map still adds a little to ball position alone.

## How to run

Needs Python 3.12+, git, about 8 GB of memory and 5 GB of disk:

```bash
git clone https://github.com/bencrowe0/defending-space.git
cd defending-space
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_entry.py
```

Data downloads on first run (~90 MB a match). The full rebuild takes about 50 minutes on a 20-core laptop.

## Credits and licence

Pass success times value: Spearman 2018. Who gets there first: Laurie Shaw's LaurieOnTracking. Valuing space:
Fernández & Bornn 2018, Bischofberger & Baca 2026. Moving defending players within their reach: Amar Shah's 1.0
winning entry. Who is in the back line: Hadi Sotudeh's 1.0 role maps. Libraries and all other sources:
[CREDITS.md](CREDITS.md). MIT licence ([LICENSE.md](LICENSE.md)); the data belongs to SkillCorner.
