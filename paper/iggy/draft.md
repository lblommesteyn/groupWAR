# IGGY: Incremental Gain Given Your roster

### Forecasting NBA rotations under roster change, and why "next man up" is hard to predict

*Luke Blommesteyn, Jaden Majumdar. [JADEN: affiliations, order.] First draft, 30 November 2026. This file mirrors
`tex/iggy.tex` and `tex/related.tex`, which are the primary version.*

## Abstract

Rating-based team forecasts need minutes, which simple rules forecast poorly after roster changes. We propose IGGY
(Incremental Gain Given Your roster), which values players relative to the roster they join. Its first component
forecasts NBA rotations under absences, arrivals and season openers on eight regular seasons (2019-20 to 2026-27 to
date), conditional on who is available. Arrival and opener features and a learned pairwise set network cut minutes
error substantially (season openers: 6.43 → 3.75 minutes per player). When a rotation player is out, the teammate who
gains the most takes about 40% of the freed minutes. Every model we built gives him 8–14%, and neither exposing the
absent player to the network nor a softmax share head moves the 14%. A dedicated beneficiary model is calibrated and
beats the minutes model's implied pick, but is right about one time in four, and the like-for-like backup is barely
better than chance. In a placebo with nobody out, one player still beats his usual minutes by 7.5 minutes and takes
45% of the upward deviation; an absence adds only 2.2 minutes (95% CI 2.0–2.4). The "next man up" pattern is mostly
ordinary night-to-night variation, stable across seven seasons. Point forecasts should therefore spread freed minutes
and report the main beneficiary as a separate calibrated probability. Results after the baseline use re-used test
seasons and are exploratory.

## 1. Introduction

Plus-minus ratings such as RAPM, DARKO or our own DUNCAN estimate how good each player is per possession. A team
forecast, whether for a game, a season, a trade or a fantasy lineup, weights those ratings by the minutes each player
is expected to play. The ratings receive most of the attention. The minutes are usually a rule: recent average,
renormalised after removing the injured. That rule is fine while the roster is stable and wrong exactly when the
forecast matters most, after an injury, a trade or an offseason of moves (Figure 1). When Joel Embiid sits, somebody
plays his minutes, and the forecast has to say who.

We propose IGGY (*Incremental Gain Given Your roster*), a framework for asking what a player is worth to a particular
team rather than in a vacuum. The name honours Andre Iguodala, a Finals MVP off the bench whose value depended on fit.
Before a player's value can depend on his teammates, a model has to know whose minutes he takes, so the first
component of IGGY treats the minutes step as a forecasting problem of its own: *old roster + roster change → new
rotation*. We build a benchmark that covers the three ways rosters change (absences, arrivals and returners, and season
openers) and a sequence of models, from gradient boosting on recent minutes to a pairwise set network that reasons
over every teammate pair. The models improve error everywhere, most of all at season openers.

One pattern resisted every model. When a rotation player is out, the teammate who gains the most minutes takes about
40% of everything that was freed, and our models give him 8–14%. Basketball intuition offers an explanation, that
coaches use a like-for-like backup ("next man up"), and suggests a fix: teach the model who backs up whom. We tried
that three ways, with hand-built substitution features, by letting the network see the absent player, and with a head
that can put most of the freed minutes on one player. We then trained a model whose only job is to name the main
beneficiary. None closes the gap. A placebo resolves it, because the same concentration exists in games where nobody
is out.

Our contributions are as follows.
- We build a benchmark for rotation forecasting under roster change, with separate strata for one absence, multiple
  absences, arrivals and returners, and season openers, season-over-season splits and paired bootstrap comparisons
  (Section 3).
- We show that features for a player's previous team and last season, together with a pairwise set network, work
  where simple rules fail. They cut error by 11% in one-absence games and 42% at season openers (Sections 5.1–5.2).
- We explain the "next man up" gap. Architecture changes do not move it (Section 5.3), the beneficiary is only weakly
  predictable (Section 5.5), and a placebo shows that most of the concentration is ordinary game-to-game variation,
  stable across seven seasons (Section 5.6).
- We recommend spread point forecasts for ratings models, plus a calibrated probability of being the main beneficiary
  (Section 5.7).

Every analysis after the baseline had its questions, arms and decision rules committed to the repository before its
results were computed (Table 1). Exceptions are labelled.

*Figure 1. The task (schematic). (a) A team's minutes over its last 10 games; player C is out for the next game.
(b) The model predicts every available player's minutes (bars) under the constraint that they sum to 240; the realised
minutes (orange ticks) typically give most of C's minutes to one or two players, here E and G.*

## 2. Related work

### 2.1 Player-impact models and the minutes step

Adjusted plus-minus regresses stint-level scoring margins on indicators for the ten players on the floor (Rosenbaum,
2004); ridge regularisation and out-of-sample evaluation made it a usable forecasting tool (Sill, 2010), and
possession-based variants are reviewed by Engelmann (2017). Box Plus/Minus estimates the same per-100-possession
quantity from the box score and is explicitly a rate that ignores playing time (Myers, 2020). RAPTOR blends box-score,
tracking and on/off data (Silver, 2019), and DARKO publishes daily-updated player projections (Medvedovsky and Patton, 2026); see
Terner and Franks (2021) for a broader review. All of these are rates. To become a team forecast they have to be
weighted by minutes. FiveThirtyEight's published method is one of the few that documents this step. It blends an
algorithmic depth chart, adjusted by staff, with a recent-minutes average whose weight falls as the game gets further
away (Paine, 2018). We are not aware of a published evaluation of that step on its own, and in particular of how well
it handles the games right after a roster change.

### 2.2 Rotations, substitutions and absences

Academic work on playing time mostly models substitutions within games. Bhat et al. (2015) fit a continuous-time
Markov chain over five-man lineups from play-by-play data, and Chu and Swartz (2020) model foul accumulation to inform when
players should sit. Kalman and Bosch (2020) cluster players into roles and predict lineup net rating to support
rotation choices. Absences have been used mainly as natural experiments. In-game injuries to high performers lower team
performance and change how teammates play (Wegelin et al., 2022); injuries and foul-outs of team leaders show
spillovers only for players who are both captains and All-Stars (Kocsoy, 2024); and Krishna et al. (2026) use teammate
absences as an instrument for workload and find that coaches rest players after injury-risk shocks. These studies
estimate effects on performance or workload; none forecasts the next game's full rotation, which is the target here.

### 2.3 Chemistry and complementarity

A player's value depends on who he plays with. Maymin et al. (2013) measure lineup synergies from skill-level
plus-minus, Kuehn (2017) estimates lineup-specific marginal value from complementary skills, and Arcidiacono et al.
(2017) separate own productivity from spillovers onto teammates. Our pairwise network asks a related but narrower
question, whether one player replaces the other in the rotation, rather than whether two players play well together.

### 2.4 Set and graph networks

A function of a roster should not depend on player order. Deep Sets (Zaheer et al., 2017) give the sum-pooled form we
use, and graph networks (Battaglia et al., 2018) generalise it to explicit pairwise messages. In sports, relational
models are mostly applied to tracking data. Neural relational inference recovers interaction graphs from trajectories
(Kipf et al., 2018), and Yeh et al. (2019) combine graph networks with variational recurrent models to generate
basketball and soccer trajectories. The winning NFL Big Data Bowl 2020 solution built its features from the relative
locations and speeds of player pairs (Singer and Gordeev, 2020); our set network follows the same pair-then-pool
pattern, applied to rosters and minutes rather than positions.

### 2.5 Calibration and scoring

We score minutes with absolute error and the beneficiary model with proper scoring rules (Gneiting and Raftery, 2007),
and report reliability and expected calibration error (Guo et al., 2017). The distinction between a sharp point
forecast and a calibrated probability matters for our main result. A forecast that spreads minutes can be the right
point forecast while still understating how concentrated any single realised rotation is.

### 2.6 Pre-registration

Each model version after the baseline was evaluated against a protocol written before its results were computed,
following the argument that separating prediction from postdiction is what makes a test informative (Nosek et al.,
2018). Sports data reward many analysis choices, and Gelman and Loken (2014) show how such choices inflate apparent
effects even without deliberate searching. We mark which analyses were post hoc.

### 2.7 Our contribution

Relative to this work, we offer a benchmark for rotation forecasting under roster change (absences, arrivals and
season openers), a placebo showing that most of the apparent concentration of an absent player's minutes is ordinary
game-to-game variance, and a calibrated probability for which player gains most.

## 3. Data and setup

### 3.1 Task

The unit is a (game, team) pair in the regular season. Candidates are players with a game for the team in the
previous 30 days, plus anyone who plays for the team in the game without having played for it in the previous 30
days. The target is each candidate's minutes, rescaled to 240 team minutes.

A rotation player averages at least 10 minutes over the team's previous 10 games of the season, and an absence is a
rotation player who did not play. An *arrival* has no game for this team in the previous 365 days. A *returner* played
for it in the previous 365 days but not the previous 30. Each counts as such for his first 10 games. The
*season-opener window* is a team's first 10 games. Base minutes then come from the player's last 10 games for the team
in the previous season, and everyone else is treated as an arrival.

Absent players and arrivals come from realised participation, not pregame injury reports. Every result is therefore
conditional and answers the question *given who is available, how are minutes distributed?* The pregame version is
specified but not yet run (Section 7).

### 3.2 Feasible rotations

We project every prediction onto the feasible set by water-filling. With A the available candidates,

    m_i = 0 (i not in A),   0 ≤ m_i ≤ min(44, max(recent_i, 10) + 14) (i in A),   Σ_i m_i = 240.   (1)

We write Π_240 for this projection.

### 3.3 Data and splits

The data contain 274,802 candidate-games over the 2019-20 to 2026-27 seasons (to 26 November 2026) and 16,818
team-games with pair features. Splits are season over season. We train through 2023-24, validate on 2024-25 (early
stopping and model choice) and test on 2025-26 and 2026-27. Games from 27 November 2026 on are a reserved holdout and
are never used.

### 3.4 Strata and metric

We evaluate on test non-absent candidates in five strata: (a) team-games with one rotation absence; (b) two or more;
(c) team-games with an in-season arrival or returner; (d) the arrival and returner rows themselves; (e) the
season-opener window. The metric is minutes mean absolute error (MAE) per candidate. Model differences use a paired
team-game bootstrap (2,000 draws) with 95% intervals, and a model "improves" a stratum only if the upper bound of its
difference is below zero.

### 3.5 Pre-registration and re-use

For v1, v2 and every follow-up, the questions, arms, metrics and decision rules were committed to the repository
before the run that produced the results. v0 was written up together with its results. The follow-ups in Sections
5.5–5.7 were registered after earlier results had been seen, but before their own. The test seasons served every
version, so results after v0 are on re-used test data and should be read as exploratory. Table 1 lists the order of
registration and results.

**Table 1.** Registration and reporting order (repository commit times, 2026). Each protocol fixed the questions,
arms, metrics and decision rules before the run that produced its results. All analyses share the 2025-26 and 2026-27
test seasons.

| Analysis | Protocol committed | Results committed | Decisive comparison |
|---|---|---|---|
| v0 absence baseline | none (written up with results) | 27 Nov 03:27 | B2 vs renormalised recent minutes |
| v1 gains, substitutes, pairs | 29 Nov 21:56 | 29 Nov 22:36 | P1 − V0, P2 − P1, Z − P2 by stratum |
| v2 concentration, archetypes | 30 Nov 00:44 | 30 Nov 01:06 | concentration Z2/Z3 − Z1; A1 − A0 |
| Beneficiary model | 30 Nov 17:11 | 30 Nov 17:15 | top-1, learned arm − Z2 |
| Placebo, calibration | 30 Nov 20:01 | 30 Nov 20:04 | descriptive; ECE ≤ 0.02 |
| Matched placebo | none (post hoc) | 30 Nov 20:44 | same filters in both groups |

## 4. Methods

### 4.1 v0: absence baseline

The baseline is gradient boosting on per-candidate features. B0 uses recent minutes renormalised after removing absent
players. B1 adds availability, start rate, minutes rank, absent minutes and number absent. B2, the working baseline,
adds the player's own past change in minutes in earlier games without the same absent teammate.

### 4.2 v1: hand-built pair features

Four arms share the split and the projection (Table 2). Hand-built pair features come from stint data. The first is
the shared minutes of each pair over the team's previous 10 games relative to independence,

    sub_ij = 1 − shared_ij / (on_i · on_j / T),   (2)

which is high when i and j rarely share the floor, so that one tends to back up the other. The others are box-role
similarity and i's past response when j was out. For P2 these are pooled into node features.

**Table 2.** v1 arms.

| Arm | Model | Features |
|---|---|---|
| V0 | gradient boosting | B2 (arrivals and openers get base 0 or last season's base) |
| P1 | gradient boosting | V0 + arrival/returner/opener flags, games since arrival, minutes last 10 anywhere, previous-team rank, last season's minutes per game |
| P2 | gradient boosting | P1 + pooled hand-built pair features |
| Z | pairwise set network | P1 node features + raw pair features |

### 4.3 v1: pairwise set network

Figure 2 shows the pairwise set network Z. A node MLP embeds each candidate, h_i = φ_node(x_i). A pair MLP shared
across all ordered pairs maps [h_i, h_j, e_ij] to a message μ_ij. Messages are sum- and max-pooled over teammates, and
an output MLP predicts raw minutes, which are projected onto the feasible set (Eq. 1):

    m̂ = Π_240( φ_out[ h_i, Σ_{j≠i} μ_ij, max_{j≠i} μ_ij ] ),   μ_ij = φ_pair(h_i, h_j, e_ij).   (3)

The model is invariant to player order (Zaheer et al., 2017). The pair inputs e_ij are sub_ij and a has-data flag,
role similarity, i's past response to j's absence, and j's absent flag, arrival flag, base and recent minutes. We use
width 64, AdamW and an L1 loss on available candidates, with early stopping on the validation season. In v1, absent
teammates are masked out of message passing.

*Figure 2. The pairwise set network. (a) Each team-game is a set of candidates; absent teammates (dashed) are masked
from message passing in v1 and visible in v2. (b) A shared pair network maps [φ_node(x_i), φ_node(x_j), e_ij] to a
message μ_ij. (c) Messages are sum- and max-pooled over j ≠ i, combined with h_i, and the raw outputs are projected
onto the feasible rotation (Π_240: caps, absent players at zero, total 240 minutes). The prediction is invariant to
player order.*

### 4.4 v2: absent-player messages and a share head

Z1 refits v1's Z and reproduces it exactly. Z2 lets absent teammates send messages, though they still receive no
prediction or loss. Z3 adds a share head over available players,

    m̂_i = b_i + F · softmax_i(s),   (4)

where F is the sum of absent players' base minutes. A softmax can put most of F on one player directly.

### 4.5 v2: archetypes

A second question asked whether BORIS archetype mixes (6 offensive and 5 defensive shares per player, from tracking
data, point in time) help for arrivals and openers. Tracking exists only for 2025-26 and 2026-27, so this used a
separate design (train January–March 2026, validate April 2026 to season end, test 2026-27) with a shuffled-archetype
placebo arm.

### 4.6 Predicting the main beneficiary

The units are one-absence team-games with at least 5 minutes of freed gain and at least 5 available candidates. With
b_i the base minutes, the freed gain G and the label y are

    G = Σ_{i in A} max(m_i − b_i, 0),   y = argmax_{i in A} (m_i − b_i).   (5)

We call y the *top gainer*. There are 3,408 training games, 683 validation games and 765 test games. The arms are
uniform (U); the candidate with the highest sub_ij to the absent player, i.e. the like-for-like backup (Hsub); the
largest past response to this player's absences (Hresp); the argmax of Z2's predicted gain; a conditional logit (CL);
a gradient-boosted classifier normalised within team-game (G); and the pairwise set network with one logit per
candidate, softmax and cross-entropy (T). The primary comparison is top-1 accuracy of each learned arm minus Z2,
Bonferroni-adjusted.

### 4.7 Placebo and calibration

To measure concentration without an absence we compute the same statistics on team-games with no absent rotation
player, with the same filters. For T we report reliability and expected calibration error (ECE) (Guo et al., 2017).

## 5. Results

### 5.1 Gains: arrivals, returners and openers

![v1 results](fig/iggy_v1_results.png)

*Figure 3. Minutes error on the test seasons (v1). (a) Mean absolute error per player by stratum for the four arms: V0
baseline, P1 adds arrival and opener features, P2 adds hand-built pair features, Z is the pairwise set network. (b)
Paired differences between successive arms with 95% team-game bootstrap intervals (2,000 draws); every pre-registered
interval lies below zero.*

**Table 3.** Minutes MAE per non-absent candidate, test seasons (v1). Bold: best.

| Stratum | Rows | V0 | P1 | P2 | Z |
|---|---|---|---|---|---|
| (a) one rotation absence | 11,535 | 4.60 | 4.49 | 4.43 | **4.09** |
| (b) two or more | 15,550 | 5.83 | 5.52 | 5.33 | **4.86** |
| (c) team-games with an arrival or returner | 33,080 | 5.05 | 4.85 | 4.73 | **4.34** |
| (d) arrival and returner rows | 8,482 | 5.17 | 4.76 | 4.63 | **3.89** |
| (e) season-opener window | 9,263 | 6.43 | 4.73 | 4.45 | **3.75** |

Table 3 and Figure 3 report minutes error for the four v1 arms. Node features from a player's previous team and last
season (P1 against V0) reduce error in every stratum, from −0.11 minutes in one-absence games to −1.70 at season
openers.

### 5.2 Substitutes and learned pairs

Hand-built pair features reduce error in absence games (−0.06 in (a), −0.19 in (b)). The pairwise set network beats
them in every stratum (Z − P2: −0.34, −0.47, −0.39, −0.74, −0.70), and both test seasons agree. A post-hoc check
addressed a loss confound, since Z uses absolute error and the boosting arms squared error. P2 refit with absolute
error is still beaten by Z in every stratum (−0.13 to −0.81, all intervals below zero).

We locate Z's edge by splitting rows on whether the candidate played. Of the test rows, 24–27% (53% in stratum d) are
candidates who did not play. On those rows MAE is 3.40 for P2, 2.23 for P2 with absolute error and 1.56 for Z. On rows
where the player played, P2 is as good or better (4.80 / 4.94 / 4.99 in stratum a), except at season openers, where Z
is better (5.16 / 5.33 / 4.82). Most of the learned model's advantage is recognising which fringe players will not
play given who else is available.

### 5.3 The concentration gap

![Minutes redistribution example](fig/minutes_redistribution.png)
[JADEN: keep this example figure or replace with an aggregate one.]

*Figure 4. The concentration gap, 765 one-absence test games. (a) Share of each model's predicted minutes gain given
to the player who actually gained most; the dashed line is that player's realised share. Neither v2 change (Z2, Z3)
moves it: differences from Z1 are +0.5 (95% CI −0.3 to +1.2) and +0.1 (−0.7 to +0.8) points. (b) Error on the top
gainer against all other available players.*

**Table 4.** v2 arms, test seasons. Concentration: 765 one-absence games (actual 40.4%).

| | Z1 (v1) | Z2 sees absent | Z3 share head | P2 |
|---|---|---|---|---|
| Share of predicted gain to the top gainer | 14.0% | 14.5% | 14.1% | 12.3% |
| vs Z1 (95% CI) | | +0.5 (−0.3, +1.2) | +0.1 (−0.7, +0.8) | |
| MAE (a) one absence | 4.091 | **4.060** | 4.075 | 4.428 |
| MAE (b) two or more | 4.855 | **4.819** | 4.839 | 5.328 |
| MAE (d) arrival / returner rows | 3.889 | **3.811** | 3.863 | 4.631 |
| MAE (e) season openers | **3.751** | 3.770 | 3.804 | 4.452 |
| MAE top gainer / everyone else | 9.66 / 3.71 | 9.54 / 3.69 | 9.71 / 3.69 | 10.16 / 4.04 |

In one-absence games the actual top gainer takes about 40% of the freed minutes, while each model gives that same
player 8–14% of its predicted gain (Figure 4a). Neither v2 change closes the gap (Table 4). Letting the network see the
absent player moves the share by +0.5 points (CI −0.3 to +1.2), and the softmax share head by +0.1 (−0.7 to +0.8). Z2
slightly improves MAE in strata (a), (b) and (d), with intervals below zero. The share head is worse at openers
(+0.053, CI +0.017 to +0.090).

The error is concentrated on one player per game (Figure 4b). MAE is about 9.6 minutes on the top gainer against about
3.7 on everyone else. [JADEN: credit for suggesting this diagnostic.] The models predict the rest of the rotation well
and do not pick out the player who gets the big increase.

### 5.4 Archetypes

BORIS mixes cover 58% of training and 78% of test rows. On arrivals and openers combined (6,233 rows), archetypes minus
no archetypes is +0.015 (CI −0.014 to +0.044), and minus shuffled archetypes +0.010 (−0.013 to +0.035), so archetypes
do not help. A design flaw found after the results limits this test. The January–March training window contains no
season openers, so no arm learned them (opener MAE about 11.3 for all three). The usable evidence is the 1,522 arrival
rows (4.20 vs 4.14, CI −0.05 to +0.18), which show no sign of help, though the evidence is weak.

### 5.5 Can the main beneficiary be predicted?

![Who gets the minutes](fig/who_gets_minutes.png)

*Figure 5. Naming the player who gains most minutes, 765 one-absence test games (95% Wilson intervals). The pick
network beats the minutes model's implied pick by 4.4 points (Bonferroni 98.3% paired CI +0.9 to +8.0) but names the
right player about one time in four. The like-for-like backup, the teammate who least often shares the floor with the
absent player, is barely better than chance.*

Figure 5 data (top gainer named, % of 765 test games):

| | Random (U) | Like-for-like backup (Hsub) | Past response (Hresp) | Conditional logit (CL) | Minutes model (Z2) | Boosted classifier (G) | Pick network (T) |
|---|---|---|---|---|---|---|---|
| First pick | 5.9% | 9.9% | 10.2% | 17.0% | 19.4% | 19.6% | **23.8%** |
| In top 3 | 17.6% | 27.6% | 29.9% | 36.2% | 38.2% | 41.7% | **47.5%** |

Figure 5 compares the beneficiary arms. Under the pre-registered rule the beneficiary is predictable beyond the point
model. Top-1 accuracy minus Z2 is +4.4 points for T (+0.9, +8.0), against −2.4 (−5.8, +1.3) for CL and +0.3 (−3.3,
+4.3) for G. The level is low. T puts on average 14.1% probability on the actual top gainer (log loss 2.375 vs 2.690
uniform). The like-for-like backup, the player who least often shares the floor with the absent one, is right 10% of
the time against 6% by chance. Using T's probabilities to reallocate Z2's predicted total gain is worse on every
measure (concentration 9.7% vs 14.5%; MAE 5.71 vs 4.07), because an expected-value allocation of a diffuse
probability spreads minutes further.

### 5.6 Placebo: concentration without an absence

*Figure 6. Concentration without an absence. Team-games with one rotation player out (n = 4,856, orange line) and with
nobody out (n = 2,929, gray), both with at least 5 available candidates and 5 minutes of upward deviation. (a) The top
gainer's minutes above his recent average; vertical lines are group means (7.5 and 9.7). (b) His share of all upward
deviation (means 44.6% and 41.5%). An absence shifts the top gainer up by 2.2 minutes (95% CI 2.0 to 2.4); most of
the concentration is present without one.*

**Table 5.** Concentration with and without an absence (2019-20 to 2026-27; both groups: at least 5 available
candidates and at least 5 minutes of upward deviation).

| | One player out | Nobody out |
|---|---|---|
| Team-games | 4,856 | 2,929 |
| Total upward deviation (min) | 24.2 | 17.6 |
| Top gainer's gain (min, mean / median) | 9.7 / 8.7 | 7.5 / 6.7 |
| Top gainer's share of upward deviation | 41.5% | 44.6% |
| Top-2 share | 66% | 70% |
| Players gaining at least 3 min | 3.1 | 2.4 |
| Share of upward deviation to starters | 41% | 46% |
| Top gainer is a starter | 32% | 41% |

Figure 6 and Table 5 compare one-absence games with games where nobody is out, applying the same filters to both. Even
when nobody is out, one player exceeds his usual minutes by 7.5 minutes and takes 45% of all upward deviation, through
foul trouble, blowouts, matchups and similar causes. An absence adds 6.6 minutes of upward deviation in total and 2.2
minutes (CI 2.0 to 2.4) to the top gainer. The top share is stable across seasons, at 41–43% in every full season
(Figure 7). The absent player's role shapes where the minutes go. When a starter is out (2,699 games), starters
receive 34% of the gain and the top gainer is a starter 24% of the time. When a bench player is out (2,157), the
figures are 50% and 43%.

*Figure 7. Stability across seasons (matched filters as in Figure 6; 95% bootstrap intervals). (a) The top gainer's
minutes above usual. (b) His share of upward deviation. In every season an absence raises the top gainer by about
2–2.5 minutes and slightly lowers his share, because the extra minutes are spread over more players.*

### 5.7 Calibration of the beneficiary model

*Figure 8. Calibration of the pick network on the test seasons. Top: observed frequency of being the top gainer
against predicted probability in twelve equal-count bins (943–944 candidate rows each; 95% Wilson intervals); the
dashed line is perfect calibration. Bottom: distribution of predictions (133 rows above 0.3 not shown). Expected
calibration error 0.0075 (validation 0.0043); mean top probability 25.2% against top-1 accuracy 23.8%.*

T meets the pre-registered criterion of ECE at most 0.02 with no bin of at least 100 rows off by more than 5 points
(Figure 8). Its probabilities can be reported as they are.

## 6. Discussion

### 6.1 "Next man up" is mostly noise

The concentration gap looked like a modelling failure, with coaches giving about 40% of freed minutes to one player
and models about 14%. Three lines of evidence say otherwise. Architecture changes aimed directly at the gap do not move
it (Section 5.3). A model built only to name the beneficiary does so one time in four (Section 5.5). The same shape,
one player with a big night taking 40–45% of all upward deviation, appears in games with no absence at all, in every
season (Figures 6 and 7). An absence adds about two minutes to the top gainer. The other seven and a half are the
normal spread of minutes around their usual level (foul trouble, blowouts, matchups, hot hands), which no pregame
model can foresee. A point forecast that minimises absolute error *should* spread an absent player's minutes over the
plausible replacements. Matching the realised 40% would require knowing who gets the big night.

### 6.2 Coaches replace by role, not by a predictable individual

There is a role-level response. When a starter is out, the extra minutes lean to the bench, and starters' share of
upward deviation falls from 46% to 34%. The individual like-for-like backup, the player who least often shares the
floor with the absent one, is right 10% of the time against 6% by chance. Rotation reshuffling, not one-for-one
substitution, is the better description. [JADEN: coaching-literature framing.]

### 6.3 What to report

For a minutes model feeding a ratings model, the spread point forecast is the right input. The calibrated beneficiary
probability is a separate output for anyone asking "who benefits from this absence?", such as lineup planning, fantasy
or player props. It should sit next to the minutes forecast, not be folded into it, since folding it in made minutes
error worse on every measure.

### 6.4 What the learned model learns

The pairwise network is the best minutes model, but much of its gain is recognising which fringe players will not play
given who else is available. For players who do play, hand-built substitution features are about as good, except at
season openers, where pair information about a new roster helps most. [CHECK: whether this changes for Z2; only v1's Z
was decomposed.]

### 6.5 Implications for player-impact models

In v0, better minutes improved team log loss conditional on absences (0.57718 → 0.57086 with point-in-time DUNCAN
ratings, 2025-26, 822 games). v1 and v2 have not yet been pushed through the team forecast. [JADEN: link to DUNCAN and
GroupWAR.]

## 7. Limitations

- All results are conditional on participation. A genuinely pregame version, using injury-report status, is specified
  but not run, and the size of the conditioning advantage is unknown. A prospective shadow test of the v0 recipe is
  running [CHECK: scored-game count].
- The 2025-26 and 2026-27 seasons were the test seasons for every version, so results after v0 are on re-used test
  data.
- Some elements are post hoc. The loss-confound decomposition (Section 5.2) and the matched placebo filter (Section
  5.6) were not pre-specified, and the beneficiary, placebo and calibration analyses were registered after the v2
  results. An earlier, unmatched placebo (no gain filter on the no-absence games) gave the same reading (7.2 vs 9.7
  minutes).
- The archetype test had no season openers in the tracking-era training window, so its null is weak.
- The top-gainer label is noisy, since the top gainer can be incidental. Top-1 accuracy has a ceiling well below 100%,
  which is part of the finding but also limits what the pick model can show.

## 8. Future work

We plan to run the pregame availability benchmark and push v1/v2 minutes through the team forecast, to score the
shadow test prospectively, and to re-test archetypes with openers in training. We also plan to model the minutes
distribution directly, with quantiles or a mixture over who gets the big night, so that scenario simulations draw
realistically concentrated rotations instead of spread means. [JADEN: hockey comparison as a separate paper.]

## 9. Conclusion

Forecasting minutes after a roster change is a problem worth modelling directly. In IGGY, features for arrivals and
openers and a pairwise set network cut error by 11–42% against a strong boosted baseline. The best-known feature of
real rotations, one player absorbing most of a missing teammate's minutes, is mostly the ordinary shape of
game-to-game variation rather than a predictable coaching decision. Minutes forecasts should spread, and who benefits
most is a calibrated probability, not a point forecast.

## Reproducibility

Code and protocols are in the `court-model` repository: `iggy_minutes.py`, `iggy_v1.py`, `iggy_v2.py`,
`iggy_pick.py`, `iggy_reshuffle.py`, `iggy_placebo_matched.py`; protocol and result documents `IGGY_MINUTES.md`,
`IGGY_V1.md`, `IGGY_V2.md`, `IGGY_PICK.md`. [JADEN: data availability statement.]

## References

See `tex/refs.bib`.
