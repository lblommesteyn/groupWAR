# Causal inference for player ratings

> **Audit note (2026-12-07, AUDIT.md):** the realised-stint harness added b0 × (home − away possessions) to DUNCAN margins only. Without it, or scored pregame, duncan2 beats DARKO (−0.0044 to −0.0049 log loss) and most realised gains shrink (NEXT3-C1 −0.0037 → −0.0007 pregame, CI includes 0). Verdicts marked not robust in AUDIT.md (block-clustered CI or Holm across 42 arms): W4, M1a, A1, N1, W2.

Started 2026-12-06. A plus-minus rating such as DUNCAN or DARKO is read as a causal quantity: the change in a team's
margin when a player plays instead of a replacement. That reading assumes who plays is as good as random given the
other nine players. Coaches do not pick lineups at random (IGGY Part II: they pick for fit and pull units after runs),
so ordinary held-out stint prediction cannot tell a causally right rating from one that has learned coach behaviour.
This file records the feasibility pass (descriptive) and the pre-registered tests that follow it.

## Feasibility pass (descriptive, 2026-12-06)

Code: `causal_feas.py`, `causal_feas2.py` (PC). Output: `results/causal/feas.json`, `feas2.json`,
`foul_shocks.parquet`, `subs.parquet`. Data: the fixed 2020-26 stint files and their play-by-play, 8,333 games, all
before 2026-11-27. No rating model was fit, and no outcome inside a foul-shock window was looked at.

### A. Foul trouble is a strong, frequent lineup shock

Trouble foul = the foul that takes a player to q+1 personal fouls in quarter q (2 in Q1, 3 in Q2, 4 in Q3, 5 in Q4).
Technical, delay, taunt and defensive-3-seconds fouls are excluded. "Benched" = the player leaves the floor within 30 s
of game clock. The comparison is every other personal foul in the same quarter, which gives the coach the same
dead-ball chance to substitute.

| quarter | trouble fouls | benched ≤30 s | other fouls benched ≤30 s | bench time when benched (min) |
|---|---|---|---|---|
| Q1 | 10,367 | 49.5% | 10.7% | 8.5 |
| Q2 | 8,858 | 70.3% | 15.2% | 6.9 |
| Q3 | 8,525 | 53.5% | 11.6% | 8.5 |
| Q4 | 4,880 | 46.5% | 23.8% | 4.2 (51% never return) |

18,182 trouble benchings in 8,333 games (1.09 per team-game, 2,200–2,860 per season), about 134,800 player-minutes
moved by the shock. 304 players have at least 20 benchings and 98 have at least 50. A trouble foul raises the chance of
an immediate benching by 35–55 points over an ordinary foul, so it is a strong first stage.

### B. Absences of regulars

4,343 spells in which a player with ≥20 minutes in each of his previous 5 games missed games his teammates played
(15,477 missed games), 3,132 of them lasting 1–2 games. Without historical injury reports, a late scratch cannot be
told apart from a planned absence, so this source is parked until the live injury-report archive (from 2026-11-26) is
long enough.

### C. Substitutions follow runs

At each within-period substitution made by one team only (156,336), the subbing team's net points just before the
sub (game-clustered SE in brackets):

| window before the sub | subbing team's net points |
|---|---|
| last 15 s | −0.27 (0.004) |
| 135 s to 15 s before | −0.43 (0.009) |
| 600 s to 15 s before | −0.09 (0.014) |

The last-15-s part is partly mechanical: subs come in at the opponent's free throws after the subbing team's foul.
The 2-minute window before that is not mechanical, and it is negative for every type of stoppage except the opponent's
timeout. Before the team's own timeouts it is −1.24 (0.02). Over 10 minutes the effect mostly disappears. So coaches
react to short runs. Whether this biases ratings is not settled by these numbers. If runs are pure noise, stopping a
lineup after a bad run leaves its total unbiased (optional stopping of a martingale). Ratings are biased only if runs
carry information that the model does not have (fatigue, a hot opposing unit, a matchup), or if the response is
selective by player. Test C1 below answers the practical question directly.

Only 12% of exits fall within 90 s of the player's usual time for that exit (median of his previous 10 games). That
template is too crude to use as an instrument for "planned" substitutions, so IV-RAPM is deferred until IGGY's
rotation model can provide the predicted lineup.

## C1. Causal test set: rating accuracy on foul-shock lineups (pre-registered)

Frozen in this commit, before any foul-shock outcome is computed.

**Question.** Is DUNCAN (duncan2) as accurate as DARKO on lineups created by a near-random shock, compared with
ordinary lineups? A rating that partly encodes coach selection should lose accuracy, relative to its ordinary-stint
accuracy, on shock lineups.

**Shock rows.** For each trouble benching in Q1–Q3 in `foul_shocks.parquet` (Q4 is excluded because endgame
substitution and fouling rules differ), the shock window runs from the player's exit to the earlier of his return and
the end of the period. Shock rows are the stint rows (both offense and defense sides) of the game in which the
benched player's team is on the floor and the stint lies wholly inside the window. Ordinary rows are all other rows of
the same test games. A stint that straddles the window edge belongs to neither set.

**Harness.** This is the DUNCAN_NEXT harness unchanged (`next_common.py`): the 29 test blocks 2022-23 to 2025-26.
Ratings are refit at each block's b0: duncan2 (λ 3000, half luck, 0.5 mover pull) and DARKO (`darko_vec` at b0). The
linear stint map is fit on the validation-window stints, as in `Block.score` and `Block.darko`. Blend = the average of
the two mapped predictions. No parameter is tuned and the tuning blocks are not used.

**Metrics.** These are possession-weighted, with y = points per 100 (raw), and pooled over test blocks.

1. **Primary.** Shock-row MSE, DUNCAN minus DARKO, with a paired game-bootstrap CI (2,000 draws, seed 0, 95%). The
   same quantity on ordinary rows is reported alongside.
2. **Primary contrast (selection test).** (DUNCAN − DARKO MSE on shock rows) minus (DUNCAN − DARKO MSE on ordinary
   rows), with the same bootstrap. Positive = DUNCAN loses ground on shock lineups.
3. **Secondary.** Calibration slope of y on each model's mapped prediction, on shock rows and on ordinary rows. A
   causally right rating has the same slope on both sets.
4. **Secondary, placebo.** The same contrasts for benchings within 30 s of a non-trouble foul. Those are mostly
   ordinary planned or reactive substitutions, so the contrast should be about 0 if the shock design works.

**Reading.** The verdict follows the primary contrast CI. Below 0: DUNCAN is relatively more accurate on shock
lineups. Above 0: DUNCAN's ordinary-stint accuracy partly comes from selection. Spanning 0: no detectable difference.
Shock rows are about 5% of possessions, so a null result is plausible and will be kept.

## C1 results (2026-12-06): no sign that either rating relies on selection

Code: `causal_c1.py` (run on the PC). Output: `results/causal/c1.json`. The test blocks are 4,204 games. The
foul-benching windows in Q1–Q3 number 38,418, of which 15,385 come from trouble fouls.

| rows | possessions | DUNCAN − DARKO MSE (95% CI) | slope DUNCAN | slope DARKO | slope blend |
|---|---|---|---|---|---|
| shock (trouble benchings) | 115,825 | −4.3 (−8.3 to −0.4) | 0.93 | 0.94 | 1.01 |
| ordinary | 594,738 | −3.6 (−5.3 to −1.7) | 0.92 | 0.87 | 0.96 |
| placebo (other benchings) | 107,428 | −0.8 (−4.8 to +3.3) | 1.03 | 1.07 | 1.13 |

Shock rows are 14% of test possessions, not the 5% the protocol guessed. Pooled MSEs are about 5,140 (shock) and 3,730
(ordinary) in (points per 100)².

- **Primary contrast** (shock minus ordinary DUNCAN − DARKO gap): −0.8 (−5.1 to +3.6). The CI spans 0, so there is
  no detectable difference.
- **Blend vs DARKO contrast:** −0.3 (−2.5 to +1.8).
- **Placebo contrast:** +2.8 (−1.7 to +7.5), also spanning 0.

**Verdict:** spans 0. DUNCAN's small stint-level edge over DARKO is just as large on lineups created by foul trouble
as on ordinary lineups. Neither model's slope falls on shock lineups: DUNCAN 0.93 vs 0.92, DARKO 0.94 vs 0.87. So
there is no sign that either rating's accuracy depends on coach selection. Power is limited. The contrast CI is ±4.4
against model gaps of about 4, so a selection effect as large as the whole DUNCAN–DARKO gap cannot be ruled out. Small
effects certainly cannot be.

## Programme after C1 (2026-12-06, user: "look into all of these sequentially")

The tests run in this order. Each one is frozen in a commit before its outcomes are computed.

- **C2:** a player-level causal benchmark.
- **C3:** propensity-weighted DUNCAN.
- **C4:** causal usage–efficiency curves.
- **C5:** referee crews as an instrument.
- **C6:** market-implied player value.
- **C7:** fatigue and rest dose-response.
- **C8:** switches as matchup shocks.

Every test uses the same base: the next_common test blocks (2022-23 to 2025-26, 4,204 games), the paired game
bootstrap (2,000 draws, seed 0, 95%), and only games before 2026-11-27. The one exception is C6, which can only use the
live archive.

## C2. Player-level causal benchmark (pre-registered)

**Events.** Q1–Q3 trouble benchings in test-block games where exactly one player entered for the benched player X at
his exit (this is R, the replacement; code `causal_common.bench_events`). The window runs from the exit to the earlier
of X's return and the end of the period. The event rows are that game's stint rows inside the window in which R is
still on the floor for X's team, on both offense and defense.

**Per event and model M** (DUNCAN = duncan2, DARKO, blend), on the mapped stint scale of C1:

- y: X's team net points over the event rows, i.e. Σ offense rows w·y/100 − Σ defense rows w·y/100.
- P_act: the same sum of M's predictions for the lineups as played.
- D_M: what M says X would have added in place of R over those rows. That is Σ_off w·(off_M[X] − off_M[R])/100 −
  Σ_def w·(def_M[X] − def_M[R])/100.
- P_cf = P_act + D_M, the prediction with X back in.

**Primary.** The slope β_M in a weighted least squares of (y − P_cf) on (P_act − P_cf) = −D_M, with an intercept and
weights 1/(event possessions). If M's player values are causally right, β_M = 1. Report β_M with its CI for each
model, and β_DUNCAN − β_DARKO with its CI.

**Secondary.**

- The same slope without the intercept.
- The mean of −D_M and the mean of (y − P_cf).
- A placebo: the same slopes for non-trouble benchings, which are mostly planned or reactive substitutions.

**Reading.**

- A CI below 1 means M overstates the gap between X and his replacement, i.e. its values are too spread out to be
  causal.
- A CI above 1 means M understates it.
- For the comparison, the model with β nearer 1 wins only if the CI of the difference in |β − 1| excludes 0. That
  difference is reported too.

### C2 results (2026-12-06): inconclusive, with both point slopes near 0.6

Code: `causal_c2.py`. Output: `results/causal/c2.json`, plus the per-event cache `c2_events.pkl` (PC). The trouble
events number 5,237 (96,558 possessions); the placebo events number 6,440.

| model | β (intercept) | 95% CI | β (no intercept) | 95% CI |
|---|---|---|---|---|
| DUNCAN | 0.58 | 0.06 to 1.10 | 0.83 | 0.31 to 1.34 |
| DARKO | 0.61 | −0.04 to 1.24 | 0.90 | 0.24 to 1.54 |
| blend | 0.60 | −0.01 to 1.21 | 0.90 | 0.30 to 1.51 |

- β_DUNCAN − β_DARKO = −0.03 (−0.43 to +0.38).
- |β − 1| difference: +0.03 (−0.38 to +0.39).
- The placebo slopes are similar: DUNCAN 0.68, DARKO 0.73, with CIs of about ±0.5.

**Verdict:** every CI includes 1, so the test cannot say either model's player gaps are mis-scaled. The difference
between the models is far inside its CI. The point estimates of about 0.6 point the same way as the HAPM slope of 0.71,
i.e. player gaps somewhat too spread out, but the test is weak. The predicted swap effect per event has an SD of only
about 0.25–0.3 points, because windows last about 18 possessions, while the outcome noise is about 6 points. To halve
the CI would take about four times as many events. That means pooling all seven seasons with point-in-time ratings,
plus the live season.

## C3. Game-state-adjusted DUNCAN (pre-registered)

**Idea.** Plain RAPM treats each stint as if its lineup were assigned at random. In fact coaches choose lineups in
response to the game state: the score, a run just suffered, the time, garbage time. Those states also move scoring
directly. Trailing teams play faster and shoot more threes, and leading teams slow down. Adding the pre-stint state as
unpenalised control columns (Frisch–Waugh partialling-out) removes that path, so player effects are identified from
lineup variation within a game state.

**Arm `c3_state`.** This is duncan2 (λ 3000, half luck target, SPM prior, 0.5 mover pull) with extra columns in the
final ridge, for the validation fit and the b0 fit alike. They are scaled by `sp.SC` like the intercept, so they are
effectively unpenalised. Every column is offense-perspective and is centred at its all-row mean:

- m = clip(offense margin at stint start, −25, 25)/10, and m²
- Q4/OT indicator, and m × Q4
- seconds into the period / 720
- the offense team's net points in the 120 s before the stint start (within the period), clip ±12, /5
- garbage flag (Q4/OT and |margin| ≥ 20)

The SPM prior's plain-RAPM target is left unchanged. Predictions for test rows use the player part, the intercept and
the home flag, with the state columns at their means (0). This is the counterfactual "average state". The state is
known only in game and would leak, so it is not used.

**There are no free parameters,** so the tuning blocks are not used.

**Metrics.**

- The DUNCAN_NEXT verdict rule, against duncan2, on the 29 test blocks: log loss Δ CI below 0, and stint R² not
  worse.
- Secondary: margin RMSE, and the C1 contrast and C2 slope recomputed with the c3 ratings.

**Prior expectation.** Most likely null. Within-game state is roughly balanced across players over a season. The
exception is garbage-time and blowout specialists, whose ratings should move most.

## C4. Causal usage–efficiency (pre-registered)

**Question.** When player X is removed by foul trouble, how much more do his teammates use, and how much less
efficiently? Is that tradeoff different from the one seen when X sits for ordinary reasons (planned rest), which are
chosen by the coach?

**Units.** Teammate-stints: a teammate T of X (same side, T ≠ X) in a Q1–Q3 stint of a game with at least one trouble
benching of X. Within each (T, X, game) cell there are three conditions:

- **shock:** stints wholly inside X's trouble-benching window.
- **with:** stints in which X is on the floor.
- **rest:** stints in which X is off the floor and not in any foul-benching window. These are ordinary, chosen rests.

Per stint T has usage u = FGA + 0.44 FTA + TOV and points = made FG (2/3) + FTM (from the stint's shot list and the
shooter's FTM). The team's possessions are p. Within a cell, by ratio of sums:

- usage rate = Σu/Σp
- efficiency = Σpoints/Σu (points per used possession)

**Estimates.** These are pooled over cells with weight min(possessions in the two conditions compared), and use all
seven seasons 2019-20 to 2025-26, before 2026-11-27. No rating model is involved.

1. **Shock vs with:** Δ usage rate, Δ efficiency, and the Wald ratio Δeff/Δusage (efficiency change per +10 points of
   usage rate).
2. **Rest vs with:** the same three.
3. **Primary:** the difference between the two Wald ratios. Selection shows up here: if coaches rest X when it costs
   least, the rest ratio is flatter than the shock ratio.

CIs come from a game bootstrap (2,000 draws, seed 0) over all games.

**Per-player curves (secondary).** For teammates T with at least 25 shock cells, the per-T shock Δusage and Δeff
over odd games vs even games, and the correlation of the two halves. Per-player curves are called measurable only if
the split-half correlation of Δeff has a CI above 0.

**Caveat, frozen in advance.** X's absence changes more than his teammates' usage: spacing, passing and matchups all
change too. So the Wald ratio is the efficiency cost of a teammate's absence per unit of shifted usage. It is not a
pure usage curve.

### C1/C2 rerun with c3 ratings (secondary to C3)

- **C1 contrast:** −1.4 (−5.6 to +2.9). Shock-row DUNCAN − DARKO is −4.8 (−8.7 to −1.0).
- **C2 slope:** β_c3 0.64 (0.07 to 1.19), against 0.58 for duncan2. The difference from DARKO is +0.03 (−0.39 to
  +0.45).

Neither benchmark separates c3 from duncan2. On these underpowered tests, c3's player gaps are no worse scaled.

## C7. Fatigue (pre-registered; run before C5/C6, whose data is still being collected)

**Primary: back-to-backs, by quarter.** The schedule is fixed months in advance, so whether a team is on the second
night of a back-to-back is exogenous. Per test-block game and quarter (Q1–Q4), the outcome is the home team's net
residual per 100 possessions. A row's residual is y minus the c3 mapped prediction (`causal_common.Models` with
`RATINGS_DIR=c3_ratings`, `pred_duncan`), and the residual is possession-weighted over that quarter's rows.

b2b_diff = 1[home played the day before] − 1[away played the day before], with dates from `next_common.games_table`.
The model is a WLS of residual on four quarter intercepts plus b2b_diff × quarter dummies, weighted by possessions.

- **Primary:** β_Q4 − β_Q1, where negative means fatigue accumulates through the game.
- **Secondary:** the possession-weighted mean of the four β_q (the overall back-to-back effect).

**Secondary: stint fatigue (observational).** Per row, F = (mean over the offense five of continuous seconds on the
floor at stint start) − (the same for the defense five), in minutes. The continuous time counts from the player's last
entry and is reset at halftime. The model is a WLS of the row residual on F with quarter intercepts, weighted by
possessions. This estimate is biased by selection, because coaches pull players who look tired or are playing badly,
so it is reported only to compare against the primary.

CIs come from a game bootstrap (2,000 draws, seed 0). There are no free parameters.

### C7 results (2026-12-06): back-to-backs cost about 2 points per 100, front-loaded; the observational fatigue gradient has the wrong sign

Code: `causal_c7.py` (RATINGS_DIR=c3_ratings). Output: `results/causal/c7.json`. There are 4,204 test games, 949 of
them with one team on a back-to-back and the other not.

| quarter | back-to-back effect on net residual, points per 100 (95% CI) |
|---|---|
| Q1 | −3.3 (−5.4 to −1.3) |
| Q2 | −2.7 (−4.8 to −0.7) |
| Q3 | −1.2 (−3.4 to +0.9) |
| Q4/OT | −0.5 (−2.6 to +1.6) |
| mean | −2.0 (−2.9 to −1.1) |

- **Primary, Q4 − Q1:** +2.9 (−0.3 to +6.1). The CI spans 0, so there is no evidence that back-to-back fatigue builds
  up through the game. The point estimate goes the other way: the deficit is largest early and fades. That pattern
  looks like a slow start (stiffness, travel) more than fatigue that accumulates. Q4 is also mixed with garbage time
  and rested starters, so a fading pattern is partly expected.
- **Secondary, stint fatigue (observational):** +0.66 points per 100 per extra minute of the offense's mean continuous
  time (0.53 to 0.80). This is positive, i.e. players who have been on longer score more. That is the selection
  pattern: coaches leave in units that are playing well and pull units that are not (see feasibility part C). So
  within-game fatigue cannot be read from observational stint data. A design based on shocks (rest length after a
  foul-trouble benching) would be needed. It was not run, because C2 showed how little power windows of this size
  give.

## C6. Market-implied player value (pre-registered)

**Data limit.** ESPN carries DraftKings opening lines only from 2026-01-19. The usable set is therefore the 2025-26
regular-season games from 2026-01-19 on that have a valid 5:30 PM pregame injury report
(`court-edge/data/ext/verified.json`). All of them fall in the 2025-26 test blocks.

**Measure.** Impact is computed as in `court-edge/injury_test.py`:

- Players listed out, doubtful or questionable are matched by name to those who played for the team in the previous 30
  days.
- Each counts as share × (1 − availability) × net rating. Share is mean minutes over the team's last 10 games / 48.
  Availability is 0 for out, 0.15 for doubtful, 0.6 for questionable.
- x = away impact − home impact, i.e. what the absences are worth to the home team in rating points.
- The line move is open − close home spread, where + means the home team became more favoured.

Net rating comes from each model:

- **DARKO:** `dpm` at the game date, point in time.
- **duncan2 and c3:** offense minus defense rating (θ_o − θ_d) from the latest test block with b0 ≤ the game date. Those
  ratings are fit only on games before b0.

**Primary.** corr(x_M, move) for each model, and corr_c3 − corr_DARKO and corr_duncan2 − corr_DARKO with game-bootstrap
CIs (2,000 draws, seed 0).

**Secondary.**

- The slope of move on x_M: line points per rating point of lost value.
- The same on the games where at least one player who played the team's previous game is listed. That is news more
  likely to have arrived after the open.

**Reading.** The market's open-to-close move is its estimate of what the reported absences are worth. A rating whose
valuations track it more closely is closer to the market's causal valuation of players. That does not make it right,
but the market is the strongest outside benchmark there is.

### C6 results (2026-12-06): the market's reaction to injury news tracks DUNCAN's valuations more closely than DARKO's

Code: `court-edge/causal_c6.py`. Output: `court-edge/results/causal_c6.json`. There are 549 regular-season games
(2026-01-19 to the end of the 2025-26 regular season).

| model | corr(x, open→close move) (95% CI) | slope (line points per rating point) |
|---|---|---|
| DARKO | 0.247 (0.107 to 0.384) | 0.33 |
| duncan2 | 0.308 (0.165 to 0.445) | 0.37 |
| c3 | 0.298 (0.152 to 0.439) | 0.33 |

- **Primary:** c3 − DARKO is +0.051 (+0.009 to +0.092), and duncan2 − DARKO is +0.061 (+0.022 to +0.101). Both CIs are
  above 0.
- **News subset** (443 games, a listed player who played the previous game): c3 − DARKO +0.044 (+0.001 to +0.087),
  duncan2 − DARKO +0.054 (+0.012 to +0.098).

**Verdict:** when injury news moves the line, the size of the move agrees better with what DUNCAN says the missing
players are worth than with what DARKO says. This is the first test here on which DUNCAN beats DARKO against an outside
causal benchmark, the betting market.

Caveats:

- It covers one half-season only.
- The two DUNCAN versions are statistically level with each other.
- A slope of about 0.35 means the market moves about a third of a point per rating point. Part of that is because some
  news was already in the opening line.

## C8. Switches and matchup value (pre-registered)

**Data.** The 27,860 ball screens in `results/pnr/events.pkl` (2025-26 tracking games, January to June 2026). Of
these, 4,117 are labelled switch.

**Caveat, frozen in advance.** A switch is not random. The offense picks the screener to hunt a weak defender, and the
defense picks the scheme. So this is a matchup-value test conditional on the screen happening, not a clean natural
experiment.

**Measure.** For each screen, D_M = the defensive gap between the screener's defender (DS) and the handler's defender
(DH):

- c3: θ_d[DS] − θ_d[DH] from the latest 2025-26 test block with b0 ≤ the game date. Positive means DS is the worse
  defender.
- DARKO: −(d_dpm[DS] − d_dpm[DH]) at the game date.

Players with no rating get the unrated default (c3 −1 net is not used; their defense rating is 0, the prior mean, and
DARKO uses −1 as in `darko_vec`).

**Outcomes.** Possession points (`pts`), and EPV 2 s after the screen (`epv2`).

**Primary.** WLS (equal weights) of pts on D_c3 separately for switch and non-switch screens (drop, show, soft,
blitz), plus the difference β_switch − β_non. If ratings carry matchup value, switching onto a worse defender should
pay off more than a screen in which the original defender stays. Game-bootstrap CI (2,000 draws, seed 0).

**Secondary.**

- The same with epv2.
- The same with D_DARKO.
- Mismatch hunting (descriptive): the mean D_c3 on switch screens against the mean D_c3 a random teammate-screener
  would have produced in the same possession. A positive gap means offenses screen with the player whose defender is
  weaker.

### C8 results (2026-12-06): DUNCAN's defensive ratings carry matchup value on switches

Code: `causal_c8.py` (Mac). Output: `results/causal/c8.json`. There are 27,860 screens (4,117 switches) in 644 games.
The SD of D is 1.97 for c3 and 1.42 for DARKO, in points per 100.

| model | outcome | β switch (95% CI) | β non-switch | difference (95% CI) |
|---|---|---|---|---|
| c3 | possession points | +0.026 (+0.009 to +0.043) | +0.002 (−0.006 to +0.009) | **+0.024 (+0.005 to +0.043)** |
| DARKO | possession points | +0.024 (−0.002 to +0.050) | −0.001 | +0.025 (−0.003 to +0.052) |
| c3 | EPV at +2 s | −0.001 | 0.000 | −0.001 (−0.002 to +0.001) |
| DARKO | EPV at +2 s | −0.002 | 0.000 | −0.001 (−0.003 to +0.000) |

**Verdict (primary, c3 pts):** CI above 0. When a switch puts a defender DUNCAN rates 1 point per 100 worse onto the
ball handler, the possession yields 0.026 more points. A 1-SD worse switch is worth about +0.05 points. When the
original defender stays, the same gap does nothing. DARKO's estimate is the same size, but its CI touches 0.

EPV does not respond at all. That is expected rather than contradictory: the EPV model does not know defender
identity, so it cannot price the mismatch. This also shows that matchup value is missing from our EPV model.

**Deviation.** The mismatch-hunting baseline (a random teammate as screener) needs frame-level matchups and was not
computed. Descriptively, the mean D is less favourable to the defense on switches (c3 −0.35) than on other screens
(−0.76).

## C5. Referee crews as an instrument (pre-registered)

**Data.** Referee crews come from ESPN game summaries (`fetch_officials_espn.py` → `results/causal/officials_espn.jsonl`).
They are matched to stint games by date and home team.

**Strictness.** s_g = the mean, over game g's officials, of each official's leave-one-game-out mean of total personal
fouls per game (both teams; personal fouls as in `causal_feas`). It is standardised over games. Crew assignment is
made by the league, not by the teams, so s_g is as-good-as-random with respect to the matchup.

**Analyses.** All seven seasons are used, with a game bootstrap (2,000 draws, seed 0).

1. **First stage (primary):** OLS of trouble benchings per game (both teams, Q1–Q3) on s_g, with season fixed effects.
   Report the slope, its CI and the F statistic. The instrument is called usable if F > 10.
2. **Exogeneity check (primary):** does s_g predict the pregame quality of the two teams? The outcome is the absolute
   pregame strength gap |Σ prior-season minutes-weighted net| from the stint data. It should be about 0.
3. **Reduced form (secondary):** OLS of game total points and of home margin on s_g, with season fixed effects. The
   home-margin coefficient tests whether stricter crews help the home team.
4. **C2 robustness (secondary):** C2's β for DUNCAN (duncan2 ratings) on trouble events in games with s_g above vs
   below the median. If foul trouble is near-random, β should not depend on why it happened.

### C5 results (2026-12-06): referee crews are a valid but modest instrument

Code: `causal_c5.py` (PC). Crews come from `fetch_officials_espn.py`: 8,777 of 8,918 ESPN games have officials. Output:
`results/causal/c5.json`. The sample is 7,701 regular-season stint games with a matched crew, and 90 officials with ≥21
games. On average there are 38.9 personal fouls and 1.80 Q1–Q3 trouble benchings per game.

| estimate (per 1 SD of crew strictness, season FE) | value (95% CI) |
|---|---|
| personal fouls per game | +0.97 (+0.81 to +1.11) |
| **trouble benchings per game (first stage)** | **+0.13 (+0.10 to +0.17), F = 50.6** |
| pregame strength gap (exogeneity check) | −0.03 (−0.13 to +0.07) |
| total points | +0.68 (+0.25 to +1.14) |
| home margin | +0.13 (−0.23 to +0.48) |
| C2 β, strict-crew games | 0.57 (−0.27 to +1.44) |
| C2 β, lenient-crew games | 0.50 (−0.32 to +1.26) |
| difference | +0.07 (−1.01 to +1.23) |

**Verdict:**

- The instrument is usable: F is 51 against a threshold of 10, and crew strictness does not predict how mismatched
  the two teams are.
- It is modest: a 1-SD stricter crew adds about 7% more foul-trouble benchings.
- Stricter crews raise scoring (+0.7 points per game) but do not detectably favour the home team.
- C2's slope is the same whether the foul trouble came from a strict crew or not. That is consistent with foul trouble
  being near-random, but the CI is very wide.
- Because the first stage is about 0.13 benchings per game, an IV estimate of what a foul-trouble benching costs would
  be far too imprecise to use. The crews are best kept as a validity check, as here.

## C3b. Building on C3 (pre-registered 2026-12-06, before any result)

C3 (`c3_state`) is the new reference: it beat duncan2 on log loss in all four test seasons. C3b asks which parts of it
carry the gain, and whether nearby changes add more. Every arm uses the same harness as C3: the 29 test blocks, the
DUNCAN_NEXT verdict rule, and the paired game bootstrap (2,000 draws, seed 0). **Each arm's verdict is against
`c3_state`, not duncan2.** Code: `causal_c3b.py` (PC).

**Main arms (each judged on its own):**

1. **`c3_prior`: the box prior learns from the state-adjusted target.** The SPM prior's internal plain-RAPM fit gets
   the same seven state columns, unpenalised, so the box-score regression maps onto state-adjusted ratings. Everything
   else is as `c3_state`.
2. **`c3_plus`: more exogenous controls.** `c3_state` plus four offense-perspective columns, centred like the others:
   - `bonus`: the defense is in the penalty at stint start (its non-offensive personal fouls in the period are ≥ 4, or
     ≥ 3 in OT, or it has at least one in the period's last 2 minutes). Offensive fouls (action types 4, 26) and
     technicals are excluded. This is approximate: the source has no team-foul counter.
   - `endgame`: Q4/OT, inside the period's last 120 s, |margin| ≤ 6 (intentional fouling, clock management).
   - `b2b_off`, `b2b_def`: the offense / defense team played the previous day.
   Predictions use the state columns at their means, as in C3.
3. **`c3_plus_b2b`: the same fit as `c3_plus`, but test predictions add the two back-to-back terms.** These are known
   before the game, so they do not leak. This tests whether schedule fatigue (C7: −2.0 per 100) is a usable pregame
   signal.
4. **`c3_gw`: down-weighting garbage time.** Rows with the garbage flag get weight × g in the final ridge. g is picked
   from {1, 0.5, 0.25, 0.1} by pooled log loss on the 15 tuning blocks (2020-21, 2021-22), then frozen and run once on
   the test blocks. If g = 1 is picked, the arm equals `c3_state` and is null by construction.
5. **`c3_darko_blend`: p = 0.5 × (p of `c3_state`) + 0.5 × (darko_cal p).** No fitting. Its verdict is against both
   `c3_state` and darko_cal. This is a product option, not a model change.

**Diagnostic (no verdict): column ablation.** Seven refits of `c3_state`, each dropping one of its seven columns. We
report Δ log loss against `c3_state`, to say which columns carry the gain.

**Freezing duncan-3.** duncan-3 = `c3_state` plus every main arm from 1, 2 and 4 that passes its verdict (arm 3
counts as passing only if arm 2 also passes, since it shares that fit). If no arm passes, duncan-3 = `c3_state`. If
more than one passes, the combination is run once on the test blocks and reported as confirmation only: no further
choices are made from it. duncan-3 is then the model entered in the live test against DARKO on games after
2026-11-27.

**Multiplicity.** There are five arms. With at most one false pass expected at a 5% level per arm, a single pass whose
CI only just clears 0 is reported as weak.

### C3b results (2026-12-06)

Code: `causal_c3b.py` (PC). Outputs: `results/causal/c3b.json`, `c3b_ablation.json`. Test blocks: 29, 4,204 games.
Δ is arm minus reference, with the 95% paired-bootstrap CI.

| arm | Δ log loss vs `c3_state` | Δ log loss vs darko_cal | verdict |
|---|---|---|---|
| **1. `c3_prior`** (box prior on state-adjusted target) | **−0.0009 (−0.0011 to −0.0006)**, all 4 seasons | +0.0002 (−0.0052 to +0.0054) | **improves** |
| 2. `c3_plus` (bonus, endgame, back-to-back controls) | +0.0003 (−0.0001 to +0.0007) | +0.0013 | does not improve |
| 3. `c3_plus_b2b` (back-to-back used pregame) | −0.0014 (−0.0029 to +0.0002) | −0.0003 | does not improve |
| 4. `c3_gw` (g = 0.5 picked on tuning blocks, by 0.000003) | +0.0003 (−0.0000 to +0.0007) | +0.0014 | does not improve |
| **5. `c3_darko_blend`** | **−0.0045 (−0.0072 to −0.0018)**, all 4 seasons | **−0.0035 (−0.0062 to −0.0008)**, all 4 seasons | **improves on both** |

Stint R² vs `c3_state` is unchanged for every arm. Against DARKO, `c3_prior` has better stint R² (+0.0008, CI
+0.0004 to +0.0012) and better margin RMSE (−0.24).

The back-to-back coefficients (offense / defense team on a back-to-back) average about −0.3 / +1.3 per 100. The
defense side carries most of the fatigue effect.

**Ablation (diagnostic, no verdict).** Δ log loss vs `c3_state` from dropping each column:

| dropped | Δ log loss (95% CI) |
|---|---|
| m (margin) | **+0.0009 (+0.0003 to +0.0014)** |
| m × Q4 | +0.0002 (+0.0001 to +0.0003) |
| run120 | +0.0001 (−0.0000 to +0.0002) |
| q4, t in period, garbage | ≈ 0 |
| m² | −0.0003 (−0.0005 to −0.0001) |

The gain comes from score-margin effects: teams play differently ahead and behind, and lineups are chosen by the
score. Garbage time, the clock and Q4 by themselves add nothing once margin is in. Dropping m² helps slightly. That is
recorded here but not acted on: the protocol makes no choice from the ablation.

**duncan-3 (frozen by the rule).** Only arm 1 passed, so **duncan-3 = `c3_prior`**. It is c3_state with the SPM box
prior trained on the state-adjusted RAPM target. No combination run is needed.

- On log loss it ties DARKO (+0.0002, CI ±0.005).
- It beats DARKO on stint R² and margin RMSE.
- The **duncan-3 + DARKO blend direction is the strongest product result to date**: c3 + DARKO 50/50 beats DARKO by
  0.0035 log loss in every test season.
- Next step: put duncan-3, and the duncan-3 + DARKO 50/50 blend, into the live test on games after 2026-11-27.

**Naming (2026-12-06, after the results above).** court-live HOLDOUT.md already reserves "duncan-3" for the
movers rule (2026-11-27). The model frozen above is therefore called **duncan-state**. Its live shadow is
`duncan-state-shadow-1` (`DSTATE_SHADOW.md`).
