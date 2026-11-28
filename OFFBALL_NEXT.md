# Before a Bayesian HELP: what existing tracking adds, holder errors, decision-time leakage, a cost-aware design

Development data only (2025-26 archive, regular season, P1 2026-01-19 – 02-28, P2 03-01 – 03-22, P3 03-23 –
04-12). All of it was already used to build holes, EPV, gravity, BOWEN, NAV and CUT/HELP, and P3 has now served as a
test window three times; results are retrospective development evidence. DUNCAN-2, live forecasts and 2026-27 data
are untouched. Automated checks only.

## 1. What existing tracking adds beyond stats and context (protocol frozen before running)

Question: do the tracking features we already compute per game improve prediction of later lineup results beyond
box statistics, DARKO and context?

- **Unit:** stints (constant ten-man lineups, player_games.pkl). Target: 100 × (home points − away points) /
  possessions, weighted by possessions. P3 stints are the test set.
- **Player features** from earlier games only (window W; DARKO = last value dated before W ends):
  - A (stats + role/context): DARKO o_dpm, d_dpm; box per 36: pts, ast, oreb, dreb, stl, blk, tov, fg3a, fta, pf;
    minutes per game.
  - Tracking groups (existing per-game outputs, summed over W):
    event (tracking_metrics.py): per 36 touches, passes, drives, screens, cuts, help_n; ratios pot_ast_x/passes,
    lost_pass/passes, hold_s/touches, cut_fed/cuts, help_move/help_n, beaten per 36, co_res/co_n, crash/crash_opp,
    collapse/drives_full, drive_kick/drives;
    holes (holes_metrics.py): h_open, h_reach, h_hat per off frame; h_cover per def frame; h_onball_A per on-ball
    frame; h_hold_A per hold frame;
    gravity (epv_gravity.py): off-ball grav per moment;
    offball credit (epv_offball.py): ob_off, ob_def per moment;
    onball credit (epv_credit.py): move, finish per offensive possession.
  - Every rate is shrunk toward the window's minutes-weighted league mean with weight m / (m + 300), m = the
    player's minutes in W (same rule for box and tracking). Players absent from W get the league mean.
- **Stint design:** each feature enters as (sum over the home five) − (sum over the away five); intercept = home
  court. Ridge on standardized features; scaler and penalty ({1, 10, 100, 1,000, 10,000}, 5 game-fold CV, weighted)
  fit on training rows only. Fit on P2 stints with W = P1; test on P3 stints with W = P1+P2.
- **Comparisons:** A; A + each tracking group; A + all tracking groups (B). Primary: B vs A.
  ΔMSE (possession-weighted) on P3, paired bootstrap over P3 games (2,000, seed 0). Minimum useful: −0.1% of
  MSE(A), upper CI < 0. Secondary: game level (sum over a game's tracked stints of predicted per-100 × poss / 100
  vs actual margin of those stints).
- **Negative control preserving team and role:** B with every tracking feature vector swapped between players of
  the same team and minutes-per-game tercile (W), 20 permutations; B must beat the control mean.
- Prior context (not re-tested): metrics2 found tracking style metrics stable (split-half 0.8–0.96) and a
  tracking prior helping a game-winner harness, while off-ball credit and gravity hurt the anchored rating model.

### Results (`tracking_adds.py` → results/tracking_adds/eval.json; run once after the freeze)

5,403 training stints (P2), 5,040 test stints in 163 P3 games. Baseline A beats a constant by 1.8% (MSE 9,350
vs 9,523 per-100 units; single stints are very noisy).

| Model (features) | ΔMSE vs A, stints | 95% CI | game-level MSE (A = 256.4) |
|---|---|---|---|
| A + event rates (29) | −0.13% | −0.34% to +0.07% | 241.5 |
| A + holes (19) | +0.03% | −0.11% to +0.17% | 254.1 |
| A + gravity (14) | +0.01% | −0.03% to +0.06% | 258.6 |
| A + off-ball credit (15) | +0.07% | −0.07% to +0.21% | 257.2 |
| A + on-ball credit (15) | +0.13% | −0.01% to +0.29% | 261.0 |
| **B: A + all tracking (40)** | **−0.08%** | −0.30% to +0.14% | 243.8 |

B does not meet the frozen minimum (−0.1% with CI below 0). It beats the team/role control (control mean +0.07%,
range −0.05% to +0.34%). Post-hoc (not pre-specified) game bootstrap on the game-level secondary: B −4.9% (CI
−12.7% to +2.1%), event rates alone −5.8% (CI −12.5% to +1.0%).

**Reading: inconclusive.** The primary comparison neither shows a useful gain nor rules one out (B −0.08%, CI
−0.30% to +0.14%; the interval includes improvements above the −0.1% bar). The event-rate group is the only one
leaning toward a gain, at stint and at game level, with intervals that include zero. Gravity, holes and both EPV
credits lean toward no gain. A Bayesian HELP should be compared against a baseline that includes the existing
tracking rates, not only box stats.

## 2. Holder errors (`holder_audit.py` → results/holder_audit/)

The holes.py holder is the nearest player of either team within 3.5 ft of a ball below 8 ft. Across 3.28M
regular-season frames: offense holds in 73.4%, a defender in 1.3%. These form 28,671 defender spells inside offensive
possessions (median 0.2 s, p90 0.6 s); in 53% an attacker is also within 3.5 ft of the ball.
- 50%: < 1 s, a different attacker holds next → ball passing near a defender (relabel: no holder).
- 38%: < 1 s, the same attacker before and after → dribble near a defender (relabel: that attacker).
- 9%: possession ends without the offense holding again → steals and deflections (kept).
- 2%: ≥ 1 s, offense regains → ambiguous (kept).
Cleaned holder: `HOLDER_CLEAN=1` (holder_fix.py; default outputs unchanged).

**Downstream:** screens +14 (all raw screens kept; NAV player means r 0.999); cuts +93 (r 0.997); drives +999
(+5.3%: dribble spells had split holding segments; drive player means r 0.994). The 25% "defender holder" share of
holder changes reported earlier is mostly these one-frame pass/dribble spells; they hardly move the measures but
they break pass sequences, so passing-sequence measures remain unreliable without a ball-flight model. Not
re-audited: tracking_metrics.py's own holder sequence (same rule, but drops < 0.2 s contacts), whose
lost_pass/passes counts are exposed to the same mechanism.

## 3. Decision-time leakage inventory and fixes

| Input | Future information | Used in | Fix (opt-in `CAUSAL=1`) | Effect |
|---|---|---|---|---|
| holes velocity | centred ±0.2 s difference | screen detection, NAV speeds, CUT c_speed, HELP drv_speed | backward 0.2 s difference; missing if no earlier frame | HELP driver speed r 0.97 where available, +0.4 ft/s mean look-ahead; 8% missing |
| defender assignment | Viterbi path over the whole possession | NAV DH/DS, CUT defender, HELP man and man features | forward-filtered HMM (same emission model) | 6.5% of helpers get a different man; man_gap r 0.92 |
| interpolated coordinates | linear interpolation uses the next real sample (gaps ≤ 1 s) | all positions with pe > 0.5 | drop actors with pe > 0.5 at the decision frame | 6% of help rows |
| drive duration `dur` | known only when the drive ends | HELP context and outcome model A | remove from decision-time predictors | — |
| holder cleaning | looks up to 1 s ahead for who holds next | HOLDER_CLEAN variant | decision-time variant must carry the last attacker forward instead | — |
| event definitions | drive reaches 10 ft, cut completes, handler keeps ball 0.6 s, response frame held | NAV, CUT, HELP eligibility | define opportunities at decision time; completion becomes an outcome | selection, not a predictor leak |
| holes field (open_i, A) | uses centred velocity | CUT context | recompute with causal velocity if reused | small |
| box, DARKO, scheme, threat, tracking rates | none (earlier games only; DARKO strictly before the cutoff) | all baselines | — | — |

HELP player means are nearly unchanged with cleaned + causal inputs (r 0.995), so the earlier HELP verdict should
not move. It was not re-tested, and the frozen results stand as computed.

## 4. Proposed cost-aware help measure (design only; not built or tested)

**Opportunity (decision time t_d):** a drive threat, defined only from information at t_d: an attacker holding the
ball ≥ 18 ft from the rim with rim-ward speed ≥ 8 ft/s (causal velocity), half-court, all ten located, cleaned holder
carried forward. Whether the drive reaches the paint is an outcome, not a condition.

**Unit:** (opportunity, off-ball defender j), kept per helper, never pooled, so it is always known who helped.

**What is preserved at t_d:**
- *Who helped:* j, the help action h_j = closure toward the driver's path over [t_d, t_d + 1.0 s], plus whether j
  left his man (filtered assignment changes) and when.
- *Threat left:* j's man m_j (filtered assignment at t_d), his spot (corner / wing / dunker / slot), his distance
  from j, and his shooting threat from earlier games only (3PA per 36, shrunk 3P%, catch-and-shoot share).
- *Teammate coverage:* for every other defender k, the distance to m_j and whether k is between m_j and the rim at
  t_d + 0.6 s and t_d + 1.0 s (tag / x-out), and the team's total uncovered threat after the rotation (sum over
  attackers of threat × no defender within 6 ft).

**Value, two channels, both model quantities and labelled as such:** benefit = reduction in the driver's expected
shot value (xFG of a rim attempt × P(attempt) from the shot model, at drive end) associated with h_j; cost =
P(pass to m_j) × catch-and-shoot xFG given his openness, minus the part covered by a teammate. Realized points are
used only as evaluation targets.

**Bayesian model:** for each helper, two parameters with hierarchical priors pooled by role (box-derived position,
blocks, rebounds) and a team random effect (scheme): τ_j help tendency (as in HELP), and κ_j decision quality = the
slope of help on (threat left × no teammate coverage); a good helper helps when it is cheap and stays home when it
is not. Posterior means and intervals are carried into the evaluation, so thin-sample players are discounted.

**Evaluation (to be frozen before any result):** build on 2025-26 only; test on 2026-27 games before the holdout
(2026-10-20 to 11-26) after running holes/matchups with causal inputs; A = the section 1 baseline plus existing
tracking event rates (the group that showed a hint); B = A + posterior τ, κ. Primary target: later games' points
allowed per drive opportunity (realized), with EPV allowed as secondary; claims split into prediction, repeatability
and transfer (opponents, driver types, lineups). Negative controls: helper labels shuffled within each opportunity;
threat labels shuffled within team × role.

**Feasibility (automated, 2025-26 dev):** 76,534 eligible helper rows after cleaning and causal inputs; median 135
per defender for the season, 247 defenders with ≥ 150, 35 with ≥ 300; driver and helper observed at t_d in 94%;
causal driver speed available in 92%; man's openness at drive end available in all rows; man in a corner in 25%.
κ is a slope estimated from the subset where the threat left varies, so for most players it will be weakly
identified within one season; expect wide posteriors and strong shrinkage to role.

**Main confounders:** team help rules (a tag is the scheme's job for one defender), lineup (who else can rotate),
driver quality, possession time, assignment errors at switches (filtered assignment is noisier mid-switch), and
holder errors at drive start. Not addressed: whether the help *should* have happened, an optimal-defense question
this design does not answer.
