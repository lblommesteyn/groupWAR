# Who plays when the roster changes? Forecasting NBA rotations after absences, arrivals and new seasons

*First draft, 2026-11-30. For rewriting. [JADEN: author order, affiliations, target venue.] Authors: Luke Blommesteyn, Jaden Majumdar.*

## Abstract

Player-impact models turn ratings into team forecasts by weighting each player by the minutes he is expected to
play. When the roster changes (a rotation player is out, a player arrives by trade, a new season starts), those
minutes must be re-forecast, and simple rules handle this badly. We study the problem "old roster + new roster →
new rotation" on seven NBA regular seasons (2019-20 to 2026-27 to date), conditional on which players are available.
A gradient-boosted baseline using recent minutes and each player's history without the absent teammate (v0) is
improved by node features describing arrivals, returners and season openers, by hand-built "who backs up whom"
pair features from shared floor time, and most of all by a learned pairwise set network, which reduces mean
absolute minutes error from 4.60 to 4.09 in one-absence games and from 6.43 to 3.75 in season-opener games. Every
model, however, spreads an absent player's minutes thinly: the coach gives about 40% of the freed minutes to one
teammate, and the models give that teammate 8–14%. Two architectural changes aimed at this gap (letting the network
see the absent player; a softmax share head) do not close it. A model trained to name the main beneficiary is
calibrated and beats the minutes model's implied pick (top-1 23.8% vs 19.4%), but is right only about one time in
four. A placebo comparison explains why: in games where nobody is out, one player still exceeds his usual minutes by
about 7 minutes and takes 46% of all upward deviation. Most of the apparent concentration is ordinary game-to-game
variation, not a predictable coaching response. Point forecasts should spread freed minutes; the identity of the
main beneficiary is best reported as a calibrated probability alongside them. All protocols were written down
before the corresponding results were computed; the test seasons were re-used across model versions and the results
are exploratory.

## 1. Introduction

Team-level forecasts from player ratings, whether plus-minus models such as DARKO or our own DUNCAN, depend on an
estimate of how many minutes each player will play. Ratings are usually the hard part and receive most of the
attention; the minutes step is often a rule (recent average, renormalised after removing injured players). When the
roster is stable this works. When it changes, the rule has to answer a different question: given the old roster and
the new one, what is the new rotation?

Three situations matter in practice:
1. **Absences.** A rotation player is out. Someone must play his minutes, and the rule "scale everyone up
   proportionally" ignores that coaches tend to replace like with like.
2. **Arrivals and returners.** A player joins by trade or signing, or returns from a long absence. A rule based on
   minutes *for this team* gives him nothing.
3. **Season openers.** The first games of a season start from last season's roster plus offseason moves, before any
   same-season rotation exists.

[JADEN: related work — minutes projection in public models (DARKO projected minutes, FiveThirtyEight RAPTOR's
playing-time model [CHECK whether described publicly]), lineup/rotation literature, set/graph networks for team
sports, "Zoo"-style pairwise interaction networks.]

We build IGGY, a sequence of minutes models, in four pre-registered steps (v0, v1, v2, and a follow-up on predicting
the main beneficiary), and evaluate each on held-out seasons. Our contributions:
- A benchmark for rotation forecasting under roster change, with strata for one absence, multiple absences,
  arrivals/returners and season openers (Section 2).
- Evidence that node features for arrivals and openers, hand-built substitution features, and a learned pairwise
  set network each reduce error, the last by the most (Section 4.1–4.3).
- A negative result with an explanation: models do not concentrate freed minutes on one player as coaches appear to,
  and changes to the architecture do not fix it (4.4); the beneficiary is only weakly predictable (4.5), because most
  of the concentration is ordinary game-to-game noise (4.6).

## 2. Data and setup

**Unit.** A (game, team) pair in the regular season. Candidates are players with a game for the team in the previous
30 days, plus (from v1) anyone who plays for the team in the game without having played for it in the previous
30 days. Target: each candidate's minutes, rescaled to 240 team minutes (overtime games rescaled).

**Rotation and absence.** A rotation player averages ≥ 10 minutes over the team's previous 10 games of the same
season (0 for games missed). An absence is a rotation player who did not play.

**Arrivals, returners, openers.** An arrival has no game for this team in the previous 365 days; a returner played
for the team in the previous 365 days but not the previous 30. Each counts as such for his first 10 games. The
season-opener window is a team's first 10 games; base minutes then come from the player's last 10 games for the team
in the previous season, and everyone else is treated as an arrival.

**Conditional on participation.** The set of absent players, and the set of arrivals, come from realised
participation, not from pregame injury reports. Every result here is therefore conditional: it asks "given who is
available, how are minutes distributed?", not "what will happen pregame?". The pregame version is specified
(Section 6) but not yet run.

**Feasible rotations.** Predictions are projected onto the feasible set: absent players 0;
0 ≤ m ≤ min(44, max(recent, 10) + 14); total 240 minutes (water-filling projection).

**Data size.** 274,802 candidate-games over the 2019-20 to 2026-27 seasons (to 2026-11-26), 16,818 team-games with
pair features. [CHECK: the v1 doc says "2020–2027 seasons" in season end years; confirm 2019-20 is the first season.]

**Splits.** Season over season, by season end year: train ≤ 2024, validate 2025 (early stopping and model choice),
test 2026 (2025-26) and 2027 (2026-27 to 2026-11-26). v0 used train 2021–2024. Games from 2026-11-27 on are a
reserved holdout and are never used.

**Strata (test, non-absent candidates).** (a) team-games with one rotation absence; (b) two or more; (c) team-games
with an in-season arrival or returner (all players); (d) the arrival/returner rows themselves; (e) the season-opener
window.

**Metric.** Minutes mean absolute error (MAE) per non-absent candidate. Differences between models use a paired
team-game bootstrap (2,000 draws, seed 0), 95% intervals. A model "improves" a stratum only if the upper bound of its
difference is below 0.

**Pre-registration and re-use.** Each version's protocol (questions, arms, metrics, decision rules) was committed to
the repository before its results were computed. The follow-ups in Sections 4.5–4.7 were written after earlier
results had been seen (but before their own). The 2026 and 2027 seasons served as test data for every version, so
results after v0 are on re-used test data and should be read as exploratory development evidence, not confirmation.

## 3. Methods

### 3.1 v0: absence baseline

Gradient boosting (scikit-learn HistGradientBoosting) on per-candidate features:
- **B0** recent minutes, renormalised after removing absent players;
- **B1** + availability, start rate, minutes rank, absent minutes, number absent;
- **B2** + the player's own past change in minutes in earlier games without the same absent teammate;
- **B3** + box-score role similarity.

B2 is the working baseline (B3 was statistically indistinguishable and needs role vectors).

### 3.2 v1: gains, substitutes and learned pairs

| Arm | Model | Features |
|---|---|---|
| V0 | gradient boosting, v0 hyperparameters | B2 features; arrivals and openers get base 0 or last season's base |
| P1 | same | V0 + node additions: arrival / returner / opener flags; games since arrival; minutes per game over last 10 games anywhere; previous-team rank; last season's minutes per game |
| P2 | same | P1 + pooled hand-built pair features |
| Z | pairwise set network | P1 node features + raw pair features |

**Hand-built pair features.** From stint data, the shared minutes of each pair over the team's previous 10 games
relative to independence, `sub_ij = 1 − shared_ij / expected_ij` (high = they rarely share the floor, so one tends to
back up the other); box-role similarity; and i's past response when j was out. For P2 these are pooled into node
features (e.g. absent teammates' base minutes weighted by `sub_ij`).

**Pairwise set network (Z).** A node MLP embeds each candidate; a pair MLP, shared across all ordered pairs, maps
[node_i, node_j, pair_ij] to a message; messages are summed and max-pooled over teammates j; an output MLP predicts
minutes. The model is invariant to player order. Pair inputs: `sub_ij`, a has-data flag, role similarity, i's past
response to j's absence, j absent, j arrival, j's base minutes and j's recent minutes. Width 64, AdamW, L1 loss on
available candidates, early stopping on the validation season. In v1, absent teammates are masked out of message
passing (they contribute only through pooled pair features).

### 3.3 v2: two attempts at concentration, and archetypes

| Arm | Change from v1 Z |
|---|---|
| Z1 | none (refit; reproduces v1 Z exactly) |
| Z2 | absent teammates included in message passing (still no prediction or loss for them) |
| Z3 | Z2 + share head: pred_i = b_i + F · softmax_i(s) over available players, F = sum of absent players' base minutes |

A second question asked whether BORIS archetype mixes (6 offensive and 5 defensive shares per player, from
player-tracking data, point in time) help for arrivals and openers. Tracking exists only for 2025-26 and 2026-27, so
this used a separate design: train January–March 2026, validate April 2026 to season end, test 2026-27. Arms A0
(Z2 inputs), A1 (+ archetype mixes and pair mix similarities), A1s (archetypes shuffled across players; a placebo
for "more inputs").

### 3.4 Predicting the main beneficiary

**Units.** One-absence team-games with freed gain (sum of positive actual − base minutes over available candidates)
≥ 5 minutes and ≥ 5 available candidates. **Label:** the available candidate with the largest gain (the "top
gainer"). Train 3,408 games, validate 683, test 765.

| Arm | Kind | Pick / probability |
|---|---|---|
| U | baseline | uniform over candidates |
| Hsub | heuristic | highest `sub_ij` to the absent player (least shared floor time) |
| Hresp | heuristic | largest past response to this player's absences |
| Z2 | point model | argmax of Z2's predicted gain |
| CL | learned | conditional logit (softmax over candidates, linear) on node and pair features |
| G | learned | gradient-boosted binary classifier, normalised within team-game |
| T | learned | pairwise set network (Z2 architecture) with one logit per candidate, softmax, cross-entropy |

### 3.5 Placebo and calibration

To ask how much "concentration" exists without any absence, we compute the same statistics on regular-season
team-games with no absent rotation player and ≥ 5 candidates. For T we report reliability tables, expected
calibration error (ECE) and mean top probability vs top-1 accuracy.

## 4. Results

### 4.1 Gains: arrivals, returners and openers

![v1 results](fig/iggy_v1_results.png)

**Table 1.** Minutes MAE per non-absent candidate, test seasons (v1).

| Stratum | rows | V0 | P1 | P2 | Z |
|---|---|---|---|---|---|
| (a) one rotation absence | 11,535 | 4.60 | 4.49 | 4.43 | **4.09** |
| (b) two or more | 15,550 | 5.83 | 5.52 | 5.33 | **4.86** |
| (c) team-games with an arrival / returner | 33,080 | 5.05 | 4.85 | 4.73 | **4.34** |
| (d) arrival / returner rows | 8,482 | 5.17 | 4.76 | 4.63 | **3.89** |
| (e) season opener window | 9,263 | 6.43 | 4.73 | 4.45 | **3.75** |

All pre-registered comparisons pass. Node features from a player's previous team and last season (P1 − V0) reduce
error in every stratum, from −0.11 in (a) to −1.70 in season openers (6.43 → 4.73), which were v0's blind spot.

### 4.2 Substitutes

Hand-built pair features (P2 − P1) reduce error in absence games: −0.06 (a), −0.19 (b). They shift predicted gains
toward the actual replacement, but only slightly (Section 4.4).

### 4.3 Learned pairs

The pairwise set network beats the hand-built pair features in every stratum (Z − P2: −0.34 (a), −0.47 (b),
−0.39 (c), −0.74 (d), −0.70 (e)); both test seasons agree. A post-hoc check (not pre-specified) addressed a loss
confound: Z uses absolute-error loss and the boosting arms squared error. P2 refit with absolute error (P2-L1) is
still beaten by Z in every stratum (−0.13 to −0.81, all intervals below 0).

Where Z's edge comes from: 24–27% of test rows (53% in stratum d) are candidates who did not play. On those rows
(stratum a) MAE is 3.40 for P2, 2.23 for P2-L1 and 1.56 for Z. On rows where the player played, P2 is as good or
better (a: 4.80 / 4.94 / 4.99), except at season openers, where Z is better (5.16 / 5.33 / 4.82). Most of the learned
model's advantage is therefore recognising which fringe players will not play given who else is available.

### 4.4 The concentration gap, and two attempts to close it

In one-absence games the actual top gainer takes about 40% of the freed minutes. The share of each model's predicted
gain given to that same player is 8.5% (V0), 10% (P1), 12% (P2) and 14% (Z).

![Minutes redistribution example](fig/minutes_redistribution.png)
[JADEN: keep this example figure or replace with an aggregate one.]

**Table 2.** v2, test seasons (765 one-absence games for concentration; actual 40.4%).

| | Z1 (v1) | Z2 sees absent | Z3 share head | P2 |
|---|---|---|---|---|
| Share of predicted gain to the actual top gainer | 14.0% | 14.5% | 14.1% | 12.3% |
| vs Z1 (95% CI) | | +0.5 pt (−0.3, +1.2) | +0.1 pt (−0.7, +0.8) | |
| MAE (a) one absence | 4.091 | **4.060** | 4.075 | 4.428 |
| MAE (b) two or more | 4.855 | **4.819** | 4.839 | 5.328 |
| MAE (d) arrival / returner rows | 3.889 | **3.811** | 3.863 | 4.631 |
| MAE (e) season openers | 3.751 | 3.770 | 3.804 | 4.452 |
| MAE on the top gainer / everyone else | 9.66 / 3.71 | 9.54 / 3.69 | 9.71 / 3.69 | 10.16 / 4.04 |

Neither change fixes concentration (both intervals include 0), so neither is adopted under the pre-registered rule.
Letting the network see the absent player (Z2) slightly improves MAE in strata (a), (b) and (d) (intervals below 0;
secondary). The share head is worse on season openers (+0.053, CI +0.017..+0.090).

The error is concentrated almost entirely on one player per game: MAE about 9.6 minutes on the top gainer against
about 3.7 on everyone else. This was suggested as a diagnostic by [JADEN: credit as appropriate] and is the key clue:
the rest of the rotation is predicted well; the models do not pick out the player who gets the big increase.

**Archetypes.** BORIS mixes cover 58% of training rows and 78% of test rows. On the primary stratum (arrivals and
openers, 6,233 rows), A1 − A0 = +0.015 (CI −0.014..+0.044) and A1 − A1s = +0.010 (CI −0.013..+0.035): archetypes do
not help. A design flaw found after the results limits this test: the January–March training window contains no
season-opener rows, so no arm learned openers (opener MAE about 11.3 for all three). The only usable evidence is
the arrival rows (1,522 rows; A1 4.20 vs A0 4.14, CI −0.05..+0.18): no sign of help, but weak.

### 4.5 Can the main beneficiary be predicted?

![Who gets the minutes](fig/who_gets_minutes.png)

**Table 3.** Predicting the top gainer, test (765 games).

| | U | Hsub | Hresp | Z2 | CL | G | T |
|---|---|---|---|---|---|---|---|
| Top-1 | 5.9% | 9.9% | 10.2% | 19.4% | 17.0% | 19.6% | **23.8%** |
| Top-3 | 17.6% | 27.6% | 29.9% | 38.2% | 36.2% | 41.7% | **47.5%** |
| Log loss | 2.690 | | | | 2.511 | 2.421 | **2.375** |
| Mean probability on the top gainer | 6.8% | | | | 10.9% | 11.1% | **14.1%** |

Primary comparison (top-1 minus Z2, Bonferroni 98.33% intervals): CL −2.4 pt (−5.8, +1.3), G +0.3 pt (−3.3, +4.3),
**T +4.4 pt (+0.9, +8.0)**. Under the pre-registered rule the beneficiary is predictable beyond the point model.
But the level is low: the best model names the right player about one time in four. The intuitive like-for-like
backup (least shared floor time with the absent player) is right 10% of the time, against 6% by chance. The top
gainer is a starter in 34% of test games.

Using T's probabilities to reallocate Z2's predicted total gain (pred_i = base_i + Ĝ · p_i) is worse on every
measure: concentration 9.7% vs 14.5%, MAE (a) 5.71 vs 4.07 (+1.64, CI +1.52..+1.77). This was expected: an
expected-value allocation of a diffuse probability spreads minutes further.

### 4.6 Placebo: concentration without an absence

**Table 4.** One-absence games (4,856, 2019-20 to 2026-27) vs games with nobody out (3,129).

| | One player out | Nobody out |
|---|---|---|
| Total positive gain vs base (min) | 24.2 | 16.7 |
| Top gainer's gain (min, mean / median) | 9.7 / 8.7 | 7.2 / 6.4 |
| Top gainer's share of positive gain | 41.5% | 46.3% |
| Top-2 share | 66% | 72% |
| Players gaining ≥ 3 min | 3.1 | 2.2 |
| Share of positive gain to starters | 41% | 46% |
| Top gainer is a starter | 32% | 41% |

Even when nobody is out, one player exceeds his usual minutes by about 7 minutes and takes 46% of all upward
deviation, through foul trouble, blowouts, matchups and similar causes. An absence adds about 7.5 minutes of positive
gain in total and about 2.5 minutes to the top gainer on top of that. The top share is stable across seasons (41–43%
in every full season). By role of the absent player: when a starter is out (2,699 games), starters receive 34% of
the gain and the top gainer is a starter 24% of the time; when a bench player is out (2,157), 50% and 43%.

### 4.7 Calibration of the beneficiary model

**Table 5.** T reliability, test.

| Predicted probability | rows | mean predicted | observed |
|---|---|---|---|
| 0–5% | 5,744 | 2.1% | 2.8% |
| 5–10% | 3,107 | 7.2% | 7.4% |
| 10–20% | 1,965 | 13.6% | 12.0% |
| 20–30% | 373 | 23.7% | 23.1% |
| 30–50% | 100 | 36.7% | 32.0% |
| 50–100% | 33 | 81.4% | 72.7% |

Test ECE 0.0075 (validation 0.0043); mean top probability 25.2% vs top-1 accuracy 23.8%. The pre-registered rule
(ECE ≤ 0.02, no bin with ≥ 100 rows off by more than 5 points) is met; the highest bin is slightly overconfident on
few rows.

## 5. Discussion

**The concentration gap is mostly noise.** The headline puzzle from v1 (coaches give ~40% of freed minutes to one
player, models give ~14%) looked like a modelling failure. Architecture changes did not move it (4.4), a model built to
name the beneficiary does so only one time in four (4.5), and the same pattern of concentration exists in games with
no absence at all (4.6). The most consistent reading is that the identity of the player who gets the big night is
largely determined by in-game events that are not knowable before the game. A point forecast that minimises absolute
error *should* spread an absent player's minutes over the plausible replacements; matching the realised 40% would
require knowing who has the hot hand or avoids foul trouble.

**Coaches replace by role, not by a predictable individual.** When a starter is out, the extra minutes lean toward
the bench (starters' share of the positive deviation falls from 46% to 34%), so there is a role-level response. But
the hand-built like-for-like pick is barely better than chance, and the learned beneficiary model's advantage is
modest. [JADEN: is there a coaching-literature framing for "next man up" vs rotation reshuffling?]

**What to report.** For a minutes model feeding a ratings model, the spread point forecast is the right input. The
calibrated beneficiary probability (T) is a separate, useful output for anyone asking "who benefits from this
absence?" (e.g. lineup or fantasy questions), and should be shown next to the minutes forecast, not folded into it.

**Learned pairs.** The pairwise set network is the best minutes model, but much of its gain comes from predicting
which fringe players will not play. For players who do play, hand-built substitution features are about as good,
except at season openers. [CHECK: whether this changes with the Z2 variant; only v1 Z was decomposed.]

**For player-impact models.** [JADEN: link to DUNCAN/GroupWAR. v0 showed that better minutes improve team log loss
conditional on absences (0.57718 → 0.57086 with B2 and point-in-time DUNCAN ratings, 2025-26, 822 games); v1–v2
models have not yet been pushed through the team forecast.]

## 6. Limitations

- **Conditional on participation.** Absent players and arrivals come from realised participation. A genuinely
  pregame version (injury report status instead of known absences) is specified (`AVAIL_BENCH.md`) but has not been
  run; the size of the conditioning advantage is unknown. A prospective shadow test of the v0 B2 recipe is running
  (`IGGY_SHADOW.md`; decisive analysis at 400 scored games) [CHECK: current count].
- **Re-used test data.** The 2025-26 and 2026-27 seasons were the test seasons for every version; later versions
  were designed after earlier results on the same data.
- **Post-hoc elements.** The loss-confound decomposition in 4.3 was not pre-specified. The follow-ups in 4.5–4.7
  were registered after the v2 results.
- **Archetype test.** The tracking-era design had no season openers in training (a flaw found after the results), and
  one partial test season; the null on archetypes is weak.
- **Noisy label.** The "top gainer" can be incidental (blowouts, foul trouble); top-1 accuracy has a ceiling well
  below 100%, which is part of the finding but also limits what the pick model can show.
- **Placebo comparability.** The no-absence placebo uses all such games with ≥ 5 candidates, without the ≥ 5-minute
  freed-gain filter applied to absence games. [CHECK: re-run the placebo with a matched filter.]

## 7. Future work

- Run the pregame availability benchmark and push v1/v2 minutes through the DUNCAN team forecast.
- Score the IGGY shadow prospectively at 400 games.
- Re-test archetypes with a season that includes openers in training.
- Model the minutes distribution directly (e.g. quantiles or a mixture over "who gets the big night"), so that
  scenario simulations draw realistic concentrated rotations instead of spread means.
- [JADEN: hockey comparison as a separate paper; line deployment is a different coaching regime.]

## Reproducibility

Code and protocols in the `court-model` repository: `iggy_minutes.py` (v0), `iggy_v1.py`, `iggy_v2.py`,
`iggy_pick.py`, `iggy_reshuffle.py`; protocol and result documents `IGGY_MINUTES.md`, `IGGY_V1.md`, `IGGY_V2.md`,
`IGGY_PICK.md`. Results JSONs in `results/iggy*/`. [JADEN: data availability statement for stint data.]
