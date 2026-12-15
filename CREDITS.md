# Credits and sources

Everything this entry draws on, directly or indirectly: data, libraries, methods, ideas and past entries. Anything
shown publicly from this repo carries these credits. Each module that uses a method credits it again in its docstring.

## Data

- **SkillCorner open data**, A-League 2024/25 (20 matches: broadcast tracking, dynamic events, phases of play,
  season aggregates): https://github.com/SkillCorner/opendata, pinned to commit `4340d27`. The data belongs to
  SkillCorner and is used under its open-data terms; it isn't redistributed here.
- **SkillCorner open body pose data** (2 matches): https://huggingface.co/datasets/SkillCorner/opendata-bodypose
  (MIT), revision `a62e1ec`.

## Libraries

| Library | Used for | Licence |
|---|---|---|
| kloppy (PySport) | Loading SkillCorner tracking | BSD-3-Clause |
| pandas, NumPy | Tables and arrays | BSD-3-Clause |
| SciPy | Savitzky-Golay smoothing, Delaunay triangulation and convex hulls (Qhull), COBYLA optimisation, statistics | BSD-3-Clause |
| statsmodels, patsy | GLMs with spline terms, conditional logit, Bayesian mixed GLM, Wald tests, Holm correction | BSD-3-Clause, BSD-2-Clause |
| scikit-learn | Boosted-tree yardsticks, spline logistic and Poisson models, log loss, AUC | BSD-3-Clause |
| accessible-space (Jonas Bischofberger and co-authors) | Idea B: expected pass completion for passing lanes, time to intercept; idea P threat model v2: the ground-pass simulation, every parameter refitted on the design matches | MIT |
| matplotlib, mplsoccer | Figures and pitch plots | matplotlib licence (PSF-style), MIT |
| plotly (and plotly.js) | Idea A dashboard | MIT |
| pyarrow | Parquet files | Apache-2.0 |
| Barlow Condensed, Inter (Google Fonts) | Idea A dashboard typography | SIL Open Font License |

## Methods and ideas

**Player roles from tracking** (`src/ac2/roles.py`, used by ideas A, B, C, E, J): Hadi Sotudeh, "Positional Player
Scouting with Tracking Data", SkillCorner x PySport Analytics Cup 1.0, research track (2025);
https://github.com/hadisotudeh/analytics_cup_research (MIT). The 5 x 5 team-relative grid with depth weights
0.5 / 1 / 1 / 1 / 0.5, position maps per possession state and phase of play, role templates by SkillCorner position
and nearest template by Hellinger distance (Hellinger 1909) are his. Reimplemented here (no code copied), after the
same reimplementation in Ben's viewer pitchside; changes are listed in the module docstring.

**Optimising defenders' positions:** Amar Shah, "Simulated Annealing for Positional Optimisation", SkillCorner x
PySport Analytics Cup 1.0 winner (2025); https://github.com/amarshah1999/analytics_cup_research. His entry, which
moves defenders in a frame to optimise pitch control and pressure, is the prior work behind this entry's aim of a
model that can be optimised. Idea E's shape optimiser borrows his constraint that each defender's move must be
reachable in about a second.

**Defensive lines and runs on broadcast tracking:** Llana, Burriel, Madrero & Fernández 2022, "Is it worth the
effort? Understanding and contextualizing physical metrics in soccer", arXiv 2204.02313. Their dynamic lines, block
hull and run labels (inside, wing, behind the last line) shaped the definitions in ideas A and E.

**Stepping forward and covering space in behind** (idea J): SkillCorner, "Game Intelligence applied: analyzing
centre-backs' defensive behaviour" (article, n.d.;
https://skillcorner.com/articles/game-intelligence-applied-analyzing-centre-backs-defensive-behaviour). Its step /
drop vocabulary framed idea J's question; J's measure (the whole back line's mean forward speed after a trigger, with
fixed thresholds) is this entry's own.

**Pressing readiness:** Bekkers 2025, "Pressing Intensity: An Intuitive Measure for Pressing in Soccer",
arXiv 2501.04712 (in unravelsports). Its time-to-intercept framing shaped idea B's "who is within reach" measure;
the code uses accessible-space's time to intercept.

**Who reaches a space first** (idea P, `ideas/P_openings/second_pass.py`): arrival time = reaction time (moving on
with current velocity) + straight-line run at top speed, the simple time-to-intercept model of Spearman 2018, "Beyond
Expected Goals" (MIT Sloan Sports Analytics Conference), as coded in Laurie Shaw's LaurieOnTracking (Friends of
Tracking, https://github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking). Reimplemented in a few lines; the 0.7 s
and 5 m/s are stated assumptions, not fitted. Scoring space by the value of what follows a reception there echoes
Fernández & Bornn 2018, "Wide Open Spaces" (MIT SSAC) and Bischofberger & Baca 2026, "Dangerous accessible space"
(J Big Data 13, 76); the value grid (track xG in the 10 s after receptions, leave-one-match-out) is this entry's own.

**Threat model** (idea P, `src/ac2/threat.py`): the structure (a pass's
chance of succeeding × the value of having the ball there) follows Spearman 2018's off-ball scoring opportunity
(control × transition × scoring). Arrival times as above, with an acceleration phase added; the fitted control and
success models, the value grid (shot or box reception in 10 s), the reach guard and the moment score are this
entry's own, fitted only on the 6 design matches. scikit-learn's `HistGradientBoostingClassifier` was used as a
yardstick only.

**Threat model v3 and the positioning advice** (the entry; `ideas/P_openings/v3_*.py`, `ideas/P_openings/frozen_settings.md`,
"Frozen settings v3"): v3 is v1's field with a reach guard, all this entry's own. The positioning step moves defenders with idea E's
optimiser (scipy's COBYLA, Powell 1994 below), keeping Amar Shah's 1.0 constraint that a move must be reachable in
the time allowed (here the carrier's time on the ball, 0.7-2.3 s: 2.35-7.26 m, or as far as the player really went,
anchored at the reception since 11 Dec); his entry optimised pitch control and pressure in one frame, this one
minimises predicted danger minus the regains a deeper line gives away (objective B, this entry's own). Which
recommended moves are shown (the move rule): agreement across several optimiser restarts follows the multi-start
practice of Raue, A. et al. 2013, "Lessons learned from quantitative dynamical modeling in systems biology", PLoS ONE
8(9): e74335, doi:10.1371/journal.pone.0074335; setting the smallest effect worth acting on (2% of the drop) before
looking follows equivalence testing's smallest effect size of interest (Lakens, D. 2017, "Equivalence tests: a
practical primer for t tests, correlations, and meta-analyses", Social Psychological and Personality Science 8(4):
355-362). The "ghost" markers in the positioning figures (where a player was, where they go) are a common
tracking-plot convention, not taken from one source.

**Threat model v2** (idea P, `src/ac2/threat.py` "v2: pass mechanism", `ideas/P_openings/threat2_*.py`): ground passes
use accessible-space's pass simulation (Bischofberger & Baca 2026, above; MIT licence), the ball along the pass's
direction and players' interception integrated along it, with its two-point motion model (Renkin et al. 2022, as
cited in accessible-space). The approach follows Spearman, W., Basye, A., Dick, G., Hotovy, R. & Pop, P. 2017,
"Physics-based modeling of pass probabilities in soccer", 11th MIT Sloan Sports Analytics Conference, Boston, March
2017 (reference confirmed 10 Dec 2026 from works citing it; the paper's own page has moved). None of the package's fitted
default parameters is used: every one is refitted on the 6 design matches or set to a stated value. The calibration,
the lofted part, the run layer and the two-layer moment scores are this entry's own.
The carry layer (`src/ac2/threat.py` "v2: carry layer"; tried 1 Dec 2026, failed its
bar) was designed after reading Fernández, Bornn & Cervone 2021, "A framework for the fine-grained evaluation of the
instantaneous expected value of soccer possessions", Machine Learning (doi:10.1007/s10994-021-05989-6; arXiv
2011.09426), which models a one-second "ball drive" with its own success probability and value. Their drive model is
a neural network on features; the survival-along-the-path mechanism here is this entry's own (no code or numbers
taken). Discrete-time survival (a logistic hazard per step, censored at the release) is a standard method.

**xG model** (`src/ac2/xg.py`): the standard logistic on shot distance and angle, a form going back to Pollard &
Reep 1997, "Measuring the effectiveness of playing strategies at soccer" (The Statistician 46(4)), and Pollard,
Ensum & Taylor 2004, "Estimating the probability of a shot resulting in a goal: the effects of distance, angle and
space" (International Journal of Soccer and Science 2(1)). Fitted only on this data's own shots; goal labels from
score changes are this entry's own.

**Tracking-aware xG** (`src/ac2/xg.py`, the "track" model, the default from 24 Nov 2026): the choice of
features (goalkeeper distance, opponents in the shot's path, closest opponent) follows Iapteff, Le Coz, Rioland,
Houde, Carling & Imbach 2025, "Toward interpretable expected goals modeling using Bayesian mixed models", Frontiers in
Sports and Active Living (doi 10.3389/fspor.2025.1504362; code https://github.com/fimbach/xG_stats, MIT, not used).
Counting defenders softly by how far they are from the shot's path follows the soft-blocker idea in Hudl StatsBomb,
"Upgrading Expected Goals" (blog, 16 May 2022), and Bajons & Harringer 2025, "One xG model to rule them all?" (Hudl
research); the formula here is this entry's own. The ridge-penalised logistic is fitted only on this data's shots.

**Statistics and algorithms:**
- Savitzky-Golay smoothing: Savitzky & Golay 1964, Analytical Chemistry 36(8):1627–1639.
- Holm correction for multiple tests: Holm 1979, Scandinavian Journal of Statistics 6(2):65–70.
- Bootstrap over matches: Efron 1979, Annals of Statistics 7(1):1–26.
- Delaunay triangulation and convex hulls through Qhull: Barber, Dobkin & Huhdanpaa 1996, ACM Transactions on
  Mathematical Software 22(4):469–483.
- COBYLA optimiser: Powell 1994, in Gomez & Hennart (eds.), *Advances in Optimization and Numerical Analysis*.
- Spearman's rank correlation: Spearman 1904, American Journal of Psychology 15(1):72–101.

**Data quality** (`qc/diagnosis_notes.md`, how estimated positions are handled):
- Crang, Z.L., Johnston, R.D., Mills, K., Billingham, J., Robertson, S., Cole, M.H., Weakley, J., Hewitt, A. &
  Duthie, G.M. 2026, "Concurrent validity of computer-vision artificial intelligence player tracking software using
  broadcast footage", Journal of Sports Analytics 12, doi:10.1177/22150218261445834 (open copy
  https://shura.shu.ac.uk/37394/): published positional error of broadcast tracking against TRACAB on one 2022 World
  Cup match.
- Choi 2026b: imputation pulls off-screen players towards visible teammates and puts the last line too high, a
  structured bias against the defending team's deep zone. Choi, Seongjin 2026, "How Much Velocity Does Off-Ball Space
  Value Need? A Broadcast-Viewport Benchmark", arXiv 2609.10801 (9 Sep 2026). Its companion, Choi 2026a, "Training-Free
  Off-Screen Player Imputation for Broadcast-Based Spatial Football Analytics", arXiv 2607.11548, gives error against
  time unseen. (Both checked 10 Dec 2026.)
- The cleaning method (diagnose first, flag rather than overwrite, audit log) is Ben's own standard,
  written for this work.

## Past entries and prior work read

- The Analytics Cup 1.0 finalists' entries were reviewed before picking the question; the one this method draws on,
  Amar Shah's, is credited above.
