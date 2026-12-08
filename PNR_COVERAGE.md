# Pick-and-roll coverage: which coverage to play against which handler — protocol (recorded 2026-12-07, before any result)

## Question

A decision rule a coach could use: **given the ball handler's type and the screener's type, which ball-screen
coverage (drop, switch, show, blitz) gives up the fewest points?** It is learnt from tracking, which the box score
and stint data cannot see, and scored on possessions the rule never saw.

Two claims are tested:
- **A, the rule beats what teams did:** following the rule gives up fewer points per screen than the coverages
  teams actually played.
- **B, the interaction is real:** a rule that depends on handler and screener type beats the best single coverage
  played against everyone. B is the claim that matters: it says the right coverage depends on who you are guarding.

## Data

- **Screens:** `pnr.py` events (`results/pnr/events.pkl`, code unchanged), 27,860 ball screens in 644 tracked
  2025-26 games. Each has the handler, screener, the two defenders, the screen location, the coverage label and the
  possession's points.
- **Coverage labels** come from `pnr.py`'s rules, applied 0.2–1.6 s after the screen while the handler keeps the ball:
  - blitz (both defenders on the handler);
  - switch (the screener's man takes the handler);
  - drop (the screener's man stays deep);
  - show (he steps up, then recovers);
  - soft (anything in between, treated as a label, never recommended).
- **Outcome Y:** points scored on the possession containing the screen (0–4). Screens without a matched possession
  (1.5%) are dropped.
- **Box scores:** `results/latent/gamelogs.parquet`, only games before each window starts.

## Windows

| stage | screens from | used for |
|---|---|---|
| train | regular season 2026-01-19 to 2026-03-31 | types' thresholds, outcome model, propensity model, the rule |
| dev test | 2026-04-01 to 2026-06-13 (regular season, play-in, playoffs) | first held-out check, reported, no changes after |
| confirm | 2026-27 CourtSketch archive, 2026-10-20 to 2026-11-22 (247 games) | the claim |

- **The confirm stage** needs `shot_align`, `epv_data`, `holes`, `matchups` and `pnr` run on the 2026-27 archive with
  code unchanged except the archive path. The port's checks (screens per game, coverage shares, possession points per
  game against the final score) are recorded here before its outcomes are read.
- **The rule for the confirm stage** is refit on all of 2025-26 (train plus dev) with the same recipe and the
  thresholds frozen from train.
- No game on or after 2026-11-27 is used.

## Types (fixed from box scores, before any outcome)

- **Handler.** Regular-season box scores in the 365 days before the window starts; players with at least 500 minutes.
  - Three threat = 3PA per 36 × shrunk 3P%, with (3PM + 150 × league 3P%) / (3PA + 150).
  - Rim pressure = FTA per 36.
  - "Shooter" and "driver" mean above the median among handlers with at least 100 training screens. That gives four
    types: shooter-driver, shooter, driver, neither.
  - Handlers under 500 minutes are typed "unknown". The rule plays drop against them.
- **Screener.** "Popper" means 3PA per 36 above the median among screeners with at least 100 training screens; otherwise
  "roller". Screeners under 500 minutes count as rollers.
- That gives 8 cells (4 handler types × 2 screener types). Thresholds are computed once on the train window and then
  frozen.

## Models (train window only)

- **Outcome model m(c, x).** Ridge (λ = 10) of Y on:
  - cell × coverage indicators (40);
  - handler, offense-team and defense-team indicators;
  - five bins of the screen's distance from the rim.
- **Propensity e(c | x).** Multinomial logistic (C = 1) over the 5 labels on:
  - the cell;
  - the screener's defender's training coverage shares (shrunk to the league with k = 30);
  - the defending team's training coverage shares (k = 100);
  - the rim-distance bin.
  - e is clipped below at 0.02.
- **Rule π.** For each cell, the coverage in {drop, switch, show, blitz} with the lowest fitted cell × coverage effect,
  among coverages with at least 100 training screens in that cell. If none qualifies, drop.
- **Best single coverage.** The coverage with the lowest train-window mean of m(c, x) over all train screens.

## Scoring (held-out windows)

- **Policy value**, doubly robust: ψ_i = m(π_i, x_i) + 1[c_i = π_i] / e_i(π_i) × (Y_i − m(c_i, x_i)).
  V(π) = mean ψ, and V(observed) = mean Y.
- **A** = V(π) − V(observed). **B** = V(π) − V(best single coverage).
- Both are in points per 100 screens, with a game-cluster bootstrap (2,000 draws, seed 0, models held fixed) and Holm
  correction over A and B.
- **A pass** means the Holm-adjusted p < 0.05 with the CI entirely below 0. The claim is made on the confirm stage only.
  The dev test is reported as it comes.
- **Also reported:** the decision table (cell × coverage: n and adjusted points per screen with CIs), the rule itself,
  the share of screens where teams already played the rule's coverage, and the effective sample size of the matched
  screens.

## What a result means

- **B passes:** which coverage works depends on the handler and screener, and the rule says how. That is a decision
  rule from tracking that stint data could not give.
- **B fails but A passes:** one coverage is simply better (or teams under-use it). That is useful, but it is not an
  interaction.
- **Neither passes:** at this sample, coverage choice by type does not measurably change points.
- **Not claimed:**
  - Causality beyond the measured confounders. Teams choose coverage on things we do not see (game plan, personnel
    health).
  - That the labels are right. They are rule-based, not checked by people. The label is read while the handler still
    has the ball, so a coverage that forces a quick pass may be labelled differently from one that does not.
  - Anything about individual defenders.

## Expected size

A typical screen-possession is worth about 0.98 points. Coverage averages differ by up to about 0.09 points before
adjustment (blitz 0.91, switch 1.00). A real type-dependent gain of 2–4 points per 100 screens is plausible. The
confirm stage (about 10,000 screens) can detect roughly 4 or more.

## Dev-test results (2026-12-07; `results/pnr_cov/dev.json`)

- **Data:** 27,444 screens had a matched possession. 343 play-in screens were dropped (the box-score file has no
  play-in team ids).
- **Train:** 17,125 screens. Thresholds: three threat 2.56, FTA/36 4.23, screener 3PA/36 1.48.
- **Dev test:** 9,976 screens in 179 games.

**Rule learnt on train:**
- drop against shooters and shooter-drivers (both screener types) and against drivers with a roller;
- blitz against drivers with a popper;
- show against "neither" handlers with a roller;
- switch against "neither" handlers with a popper.

The best single coverage on train was blitz (0.93 points per screen against drop 0.99, show 0.99, switch 1.02).
Blitz has under 100 training screens in most cells, so the rule could not choose it there.

| | per 100 screens | 95% CI | Holm p |
|---|---|---|---|
| A: rule − what teams did | −1.5 | −7.3 to +4.5 | 0.68 |
| B: rule − always blitz | +6.0 | −7.4 to +20.0 | 0.68 |

Teams already played the rule's coverage on 33% of screens. The effective sample of matched screens is 1,182.

- **Neither passes.** The intervals are about ±6 (A) and ±14 (B) points per 100 screens, wider than the 2–4 point
  effect the protocol called plausible. The confirm stage, at about 10,000 screens, will be no more precise.
  The protocol's "can detect roughly 4" was wrong: it ignored the weighting that matching to the recommended coverage
  needs.
- **Blitz looks better than everything in almost every cell** (−0.15 to −0.20 against drop for drivers and
  shooter-drivers with rollers). Its label needs two defenders on a handler who keeps the ball, so it may partly
  record possessions where the trap already worked. This is a label question, not yet a coaching finding.

---

# Version 2: continuous coverage × continuous skills — protocol (recorded 2026-12-07, before any v2 result)

## Why v2

- Coverage is not five boxes. The labels throw away how deep or how high the defence plays.
- The blitz label is read while the handler still has the ball, so it partly records how the possession went.
- v1 ignored passing, the skill that most decides whether being aggressive pays.
- v2 describes the defence by its early geometry and the offence by continuous skills. It then asks how the payoff of
  each geometry changes with each skill. Slopes need far less data than per-cell policy values.

## Disclosure

Before writing this I saw:
- v1's dev results and decision table;
- a raw train-window split of points by coverage label for handlers above and below the median AST/36 (blitz looked
  best against good passers, 0.83 against 0.96);
- the geometry input checks below (no outcomes).

H3 below is stated from basketball logic and runs against that raw split.

## Inputs

**Defence (pnr_geom.py), at t0 + 0.4 s, before the handler can react to the coverage:**
- **D1 depth** = rim(H) − rim(DS), ft: how far the screener's defender sits below the handler. Median 9.0; 11.1 in
  "drop", 5–6 in "show" and "blitz".
- **D2 attach** = on-ball defender's distance to the handler, ft.
- **D3 tag** = nearest help defender's distance to the screener, ft.

Input checks: an early frame exists for 100% of screens. Positions are directly observed for 96–100% of the four
players. Depth and the big's gap to the handler correlate 0.88, so only depth is used.

**Offence (box scores, regular season, 365 days before the data window starts, ≥ 500 minutes; otherwise the league
mean, with a flag):**
- **O1** handler three threat (as v1);
- **O2** handler FTA per 36 (rim pressure);
- **O3** handler AST per 36 (passing);
- **O4** screener 3PA per 36 (pop threat);
- **O5** screener AST per 36 (short-roll passing).

All D and O are standardised over the 2025-26 screens. Those means and SDs are frozen for the replications.

## Model

- Y = possession points.
- OLS on:
  - D1–D3;
  - the 15 D × O products;
  - context: handler rim distance and speed 0.4 s before the screen (speed capped at 30 ft/s), shot clock, period;
  - handler, screener, offense-team and defense-team indicators. These absorb each player's own level and each
    team's scheme habits.
- Standard errors are clustered by game.
- One row per screen. Duplicate (gid, k, t) keys keep the first. Screens without a matched possession are dropped.

## Hypotheses (signs from basketball, fixed now)

A positive coefficient means more points for the offense.

| | term | predicted sign | meaning |
|---|---|---|---|
| H1 | depth × handler three threat | + | dropping against a pull-up shooter costs |
| H2 | depth × handler rim pressure | − | dropping against a driver helps |
| H3 | depth × handler passing | − | playing up (small depth) against a good passer costs |
| H4 | depth × screener pop threat | + | dropping against a popping big costs |

## Tests

- **2025-26 (all screens, regular season and playoffs):**
  - Each H passes if the Holm-adjusted (over four) two-sided p < 0.05 and the sign matches.
  - All 15 interactions are reported.
  - Game-fold cross-validation (5 folds): held-out squared error with and without the 15 interactions.
- **Replication:**
  - The 2026-27 CourtSketch games (pipeline port, its checks recorded first);
  - SportVU 2015-16 (port).
  - The same model and frozen standardisation. An H counts as replicated if its sign matches in each replication set
    and the pooled replication CI excludes 0.
- **Decision output, descriptive only:** for each handler with ≥ 100 screens, the depth the model says gives up the
  fewest points, within the observed 5th–95th percentile range.

## Limits

- The defence chooses its geometry with information we do not see. Interactions are adjusted associations, not proven
  effects.
- Geometry at 0.4 s can partly react to the handler, D2 most of all.
- Box-score passing (AST/36) mixes skill with role.
- Possession points include everything after the screen.

## Expected size

- The SE of each interaction is about 0.8 points per 100 screens per SD × SD.
- Effects of 1–3 are plausible, so H1–H4 are testable on 2025-26 alone.

## v2 results, 2025-26 (2026-12-07; `results/pnr_cov/v2_2526.json`)

The data were 27,086 screens in 638 games (89% of handlers and 87% of screeners have box-score skills; the rest get league means). Every coefficient below is in points per 100 screens per SD × SD, with
game-clustered SEs.

| | term | predicted | estimate (SE) | Holm p |
|---|---|---|---|---|
| H1 | depth × handler three threat | + | +0.82 (0.77) | 1.00 |
| H2 | depth × handler rim pressure | − | +0.27 (0.81) | 1.00 |
| H3 | depth × handler passing | − | +0.57 (0.87) | 1.00 |
| H4 | depth × screener pop threat | + | +0.22 (0.81) | 1.00 |

- **None passes.** H1 and H4 have the predicted sign. H2 and H3 do not. All are well within noise.
- Of the other 11 interactions, one is nominally below 0.05 (attach × handler three threat, +1.70, p 0.04). About 0.75
  would be expected by chance across 15.
- **Held-out:** adding the 15 interactions makes the game-fold squared error slightly worse (1.5124 against 1.5116,
  difference CI −0.0003 to +0.0020). They do not predict.
- **Main effects:** depth +0.23 (0.83), attach +1.51 (0.82), tag +0.01 (0.77).

**Reading.**
- On whole-possession points, none of the depth interactions is detectable. Each is bounded to roughly ±2.5 points per
  100 screens per SD × SD (95%).
- Either coverage-by-skill effects on the whole possession are small, or possession points (which include everything
  after the screen) are too noisy to see them.
- The protocol's expected size (1–3) was at the edge of what this sample can detect, so this does not show that the
  effects are absent.
- The replications are not run yet.

---

# Version 3: confounding fixes + short-horizon outcome, and Product 1 (the league's policy) — protocol (recorded 2026-12-07, before any v3 result)

## Why

v2's estimates were open to confounding:
- the two defenders were not controlled (depth is largely who the big is);
- the geometry at 0.4 s partly reacts to the handler;
- game state and spacing were not controlled;
- screens counted only if the handler kept the ball.

The outcome (possession points) carried everything after the screen. Coaches also choose coverages on purpose, so the
observed payoffs mostly compare good choices.

v3 fixes what can be fixed. Product 1 learns the choices themselves.

## Data (pnr_v3.py → results/pnr_cov/v3_screens.parquet)

- **Screens:** every ball screen by pnr.py's geometric rules, without its "handler keeps the ball" requirement.
- **Geometry:** depth, attach, under and tag at t0 − 0.4 s (pre), t0 (contact) and t0 + 0.4 s.
- **Context:** handler rim distance and speed before the screen; shot clock; period; seconds left; score margin for the
  offense; spacers (the other three offensive players ≥ 22 ft from the rim) and their ids.
- **Outcome `short`:** the value of what the screen produced within 4 s.
  - The first offensive shot released in the window scores its expected points (cross-fitted xFG × 2 or 3).
  - Otherwise, if the possession ends in the window, its points (free throws, turnovers).
  - Otherwise, the calibrated cross-fit EPV nearest t0 + 4 s.
- `pts` (possession points) is kept as a secondary outcome.
- **Input checks before any outcome model:** screens per game; the share of each `short` kind; the share with a pre
  frame; agreement of contact geometry with pnr.py's labels on the screens both detect.

## Part A: the coverage × skill interactions, fixed

**Model:**
- Y = `short`.
- Key regressors:
  - contact geometry D1 depth_c, D2 attach_c, D3 tag_c (standardised);
  - the 15 D × O products, with O1–O5 as v2 (box scores before 2026-01-19, the same rules).
- Absorbed by fixed effects:
  - handler, screener, on-ball defender, screener's defender;
  - **defense team × game** (scheme, personnel available that night, opponent game plan);
  - offense team.
- Controls:
  - handler rim distance and speed before the screen (capped at 30 ft/s);
  - shot clock;
  - period;
  - clutch (≤ 120 s left in the 4th or OT);
  - score margin (capped at ±20);
  - spacers;
  - the spacers' mean three threat.
- Estimated by Frisch–Waugh: the regressors and Y are residualised on the fixed effects with sparse least squares,
  then OLS on the residuals with SEs clustered by game.

**Hypotheses:** H1–H4 as v2, the same signs, with depth_c.
- Pass = Holm (over four) p < 0.05 with the predicted sign.

**Secondary:**
- the same with pre-contact geometry (_p);
- the same with `pts`;
- all 15 interactions;
- 5-fold game cross-validation of the interaction block on the residualised data. The fixed effects are fit on all
  data, which is stated.

**Reading:** this is still an adjusted association. A pass means the payoff of depth changes with the skill when
comparing the same defenders, the same team on the same night, and the same handler and screener.

## Part B: Product 1, the league's coverage policy (descriptive)

**What it asks:** how does the league set its coverage geometry by the offensive players' skills? And which handlers
get guarded differently from what their skills predict?

**Model:**
- For each of depth_c, attach_c and tag_c: OLS on O1–O5, spacers and their three threat, the context controls, and
  screener's-defender and defense-team fixed effects. SEs are clustered by game.
- The coefficients are the policy. For example, "feet of extra drop per SD of handler three threat, for the same big
  on the same team".

**Off-model handlers:**
- Each handler's mean residual depth over his screens, shrunk with k = 50 screens.
- Split-half reliability: correlation of the residual on odd- against even-numbered games, for handlers with ≥ 100
  screens.
- If the reliability is ≥ 0.5, the list of the most over- and under-dropped handlers is reported as a real,
  stable pattern. Below 0.5 it is reported as noise.

**Predicted signs (stated now):**
- handler three threat → less depth;
- handler rim pressure → more depth;
- handler passing → no strong prediction;
- screener pop threat → less depth.

## Part C: Product 2 (not run yet)

Payoffs from variation the defence did not choose:
- injuries and foul trouble to the starting big;
- rigid-scheme teams;
- cross-matches.

It gets its own protocol after A and B.

**v3 input correction (before any outcome model):** at contact the on-ball defender is by definition beside the
screener, so "tag" (nearest defender other than DS to S) measured the screen, not help. Its median was 2.1 ft for
every label. Tag now excludes both DS and DH. v2's tag had the same flaw at t0 + 0.4 s; its tag results should be
read as "on-ball defender near the screener".

## v3 results (2026-12-07; `results/pnr_cov/v3_A.json`, `v3_B.json`)

**Input checks:**
- 36,295 screens in 638 games (56.9 per game, against pnr.py's 43). The ball-holding requirement had dropped about
  a quarter of screens.
- The short outcome comes from a shot 30% of the time, from the possession ending 22%, and from EPV 48%. It is missing
  for 11% (no EPV frame).
- Its SD is 0.58, against 1.20 for possession points.
- Note: "ended" also catches shots whose release was not aligned, which then score actual points.

### Part A: interactions with the defenders, team-night, handler and screener fixed

Points per 100 screens per SD × SD:

| | short, contact geometry (primary) | short, pre-contact | possession points |
|---|---|---|---|
| H1 depth × handler three (+) | −0.12 (0.35) | −0.44 (0.38) | +0.13 (0.74) |
| H2 depth × handler rim pressure (−) | −0.08 (0.40) | −0.01 (0.43) | +0.20 (0.78) |
| H3 depth × handler passing (−) | −0.19 (0.43) | −0.25 (0.46) | −0.08 (0.78) |
| H4 depth × screener pop (+) | +0.01 (0.40) | −0.41 (0.44) | +0.51 (0.80) |

- **None passes.** None of the other 11 interactions has p < 0.05 on the primary outcome.
- Held-out, the interaction block makes predictions worse (MSE +0.00035, CI +0.00021 to +0.00048).
- With half the standard error of v2, each depth interaction is now bounded to about ±0.8 points per 100 screens per
  SD × SD.
- **Main effects (primary):** a 1-SD looser on-ball defender at contact costs +1.85 (SE 0.39) per 100 screens. Depth
  +0.86 (0.43), help distance +0.40 (0.40).

**Reading:** comparing the same defenders on the same night, how deep the big plays pays about the same whatever the
handler's shooting, driving or passing. That fits teams already setting depth by matchup (an equilibrium). It does not
show that matchups never matter. Staying attached to the handler is the one clear payoff.

### Part B: Product 1, the league's policy

Feet per SD of each skill, same big and same team:

| | depth (SD 3.2 ft) | on-ball attach (SD 2.0) | help distance (SD 4.6) |
|---|---|---|---|
| handler three threat | −0.09 (0.02) | −0.16 (0.01) | +0.29 (0.03) |
| handler rim pressure | −0.20 (0.02) | −0.01 | −0.08 (0.03) |
| handler passing | −0.02 (0.02) | +0.01 | −0.01 |
| screener pop threat | −0.27 (0.02) | +0.01 | +0.02 |
| screener passing | −0.09 (0.02) | +0.03 (0.01) | +0.20 (0.03) |

- **Signs:**
  - Against shooters the league plays up slightly, stays tighter on the ball and keeps help at home.
  - Bigs play higher against popping screeners (as predicted).
  - Against drivers the big plays *higher*, not deeper (prediction wrong).
  - Passing barely moves anything.
- **Size:** all the adjustments are small (tenths of a foot per SD). Most of the variation in coverage is the big, the
  team and where the handler is.
- **Off-model handlers:** 118 handlers have ≥ 100 screens. The split-half reliability of residual depth is 0.55, so
  the pattern is stable.
  - Guarded higher than their box skills predict: Kawhi Leonard (−1.0 ft), Paul George (−0.9), Josh Hart, Ryan Rollins,
    Mikal Bridges, Jamal Murray.
  - Dropped deeper: Jamal Shead (+0.7), Paolo Banchero (+0.7), Will Riley, Immanuel Quickley, Brandon Miller, Josh
    Giddey.
  - The offense team is not controlled here, so Leonard and George may partly share a Clippers effect.

---

# Part D: is the league right about who it dares? — protocol (recorded 2026-12-07, before any Part D result)

## Question

Part B found a stable list of handlers guarded higher or deeper than their box skills predict. This part asks whether
those players' screens produce more or less than their box skills and the coverage they face predict. If the league
knows something the box score does not, dared players should under-produce and respected players over-produce.

## Data

- **Screens:** the v3 table, rebuilt to add the shooter and the actual points of the first shot in the window. Nothing
  else changes.
- **Handlers:** those with ≥ 100 screens (as Part B).

## Measures (each computed separately on odd- and even-numbered games, gid parity as Part B)

- **Respect** = the handler's mean residual depth from Part B's depth model, refit within each half. Higher means
  dropped deeper (dared).
- **Realised value** of each screen: `short`, except that a shot by the handler himself in the window scores its
  actual points instead of its expected points.
- **Production** = the handler's mean residual realised value from an OLS that has:
  - contact geometry (depth, attach, tag);
  - O1–O5;
  - the context controls;
  - on-ball defender, screener's defender, screener and defense-team × game fixed effects;
  - no handler fixed effect.

  Production is what his screens yield beyond his box skills and the coverage he faced.

## Primary

- The cross-half Spearman correlation between respect and production: (respect in odd games vs production in even
  games + the reverse) / 2. Using different halves keeps shared noise out.
- Handler bootstrap (2,000, seed 0) 95% CI.
- **Prediction if the league is informed:** negative (dared players under-produce).
  - A CI entirely below 0 is evidence the league is right.
  - A CI entirely above 0 means the league has it backwards.
  - A CI spanning 0 is inconclusive.

## Secondary

- The same with production split into creation (`short` residual, expected points only) and shot-making (the handler's
  own shots: actual minus expected points).
- The split-half reliability of production.
- A descriptive list of the largest disagreements: dared and over-producing, respected and under-producing, on full
  data with production shrunk at k = 100 screens. It is shown only if production's split-half reliability is ≥ 0.2;
  otherwise it is reported as noise.

## Limits

- One season.
- Production is still adjusted association.
- A handler's screen value depends on teammates beyond the screener and spacers.

## Part D results (2026-12-07; `results/pnr_cov/v3_D.json`)

118 handlers.

| | cross-half Spearman | 95% CI |
|---|---|---|
| **respect vs production (primary)** | **+0.01** | −0.13 to +0.15 |
| respect vs creation (expected points only) | +0.06 | −0.06 to +0.18 |
| respect vs shot-making | −0.10 | −0.24 to +0.03 |

Split-half reliability:
- respect 0.57;
- production 0.05;
- creation −0.18;
- shot-making 0.07.

- **Inconclusive.** A handler's screen production does not repeat from one half-season to the other (r 0.05), so it
  cannot confirm or refute anything. The disagreement list is noise by the protocol's rule (reliability < 0.2) and is
  not reported as findings.
- Shot-making leans the way an informed league predicts (dared handlers make less than expected), but the CI spans 0.
- **What this shows:** within one season, how defences guard a player (respect) is measurable and stable. What his
  screens produce is not. Tracking reads the league's judgement far more reliably than it reads outcomes.
