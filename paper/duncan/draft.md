# DUNCAN: Daily-Updated, Noise-Cancelled Adjusted Net
## A box-prior plus-minus rating that ties DARKO, and the many additions that did not help

*First draft, 2026-11-30. For rewriting. Authors: Luke Blommesteyn, Jaden Majumdar. [JADEN: author order,
affiliations, and whether you want to be a co-author on this one or only on IGGY.] LaTeX version in `tex/` (the
primary version; this file follows its text); figure data in `tex/data/`, derived from saved results by
`scripts/make_data.py`.*

## Abstract

Public NBA plus-minus ratings with box-score priors rarely report which choices matter out of sample. We propose
DUNCAN (Daily-Updated, Noise-Cancelled Adjusted Net), an offense and defense rating in points per 100 possessions.
DUNCAN is a ridge regression on stint outcomes, refit daily from earlier data, with a box-score prior relearned at each
cutoff, half of the three-point and free-throw shooting luck removed from the target, and a one-year recency half-life.
On 6,057 games over six seasons (2020-21 to 2025-26), scored from realised lineups under identical calibration, DUNCAN
ties DARKO on win log loss (0.6178 against 0.6143; block-bootstrap 95% interval of the difference −0.0014 to +0.0081)
and beats it on correlation with the final margin (0.438 against 0.417; +0.009 to +0.031) and on held-out stint
prediction. A Kalman filter, physical and draft priors, a shot-quality luck target, lineup-fit terms, sequence-model
priors and about a dozen uses of two seasons of player tracking (about 900 games) do not help. Averaging the DUNCAN and
DARKO logits beats DARKO alone (−0.0029, CI −0.0053 to −0.0004), and a pregame version is level with DARKO. A
prospective test with timestamped receipts began on 27 November 2026, and a registered test of a tracking-informed
mover adjustment will be judged at the 2027 trade deadline. All backtests reused the same seasons for many choices and
are exploratory, and the blend was found post hoc.

## 1. Introduction

Public NBA player ratings have converged on a common recipe. They regress points scored on the players on the floor
and shrink each player toward the value his box score predicts. RAPM, EPM, LEBRON, RAPTOR and DARKO differ in the
prior, the target, the time weighting and the bookkeeping, and they publish their numbers every day. They publish much
less about how each choice matters out of sample, or about the changes that did not work.

We propose DUNCAN (Daily-Updated, Noise-Cancelled Adjusted Net), our version of the recipe, and test it against DARKO,
a widely used public projection system. The name honours Tim Duncan, whose value was steady from season to season
and easy to undersell from a box score. We chose DARKO as the bar because it is updated daily, it is point in time by
design, and its full player histories can be downloaded, so it can be scored on exactly the games and calibration we
use for our own model. We set out to learn whether a small team, with two seasons of player-tracking data that DARKO
does not use, could beat it.

The answer is no for DUNCAN by itself. A carefully built box-prior plus-minus model ties DARKO on game outcomes and
beats it on margins and on stint-level prediction, tracking adds nothing measurable as an input to the rating, and the
clearest gain comes from averaging the two systems. We also tried a state-space (Kalman) version of the ratings, a
physical and draft prior for thin samples, a luck adjustment over all shots rather than only threes and free throws,
lineup-fit corrections, transformer priors over each player's game log, per-statistic decay in the box prior, and
about a dozen uses of tracking data, each scored on the same harness. We report all of them (Figures 2 and 6).

Our contributions are as follows.
- We specify DUNCAN, a documented, point-in-time box-prior plus-minus rating, and state its target, prior, shrinkage
  and treatment of players who change teams exactly (Section 4).
- We compare DUNCAN with DARKO over six seasons, ablate the ingredients one by one, use intervals that respect time
  correlation, and keep given-lineup backtests separate from pregame forecasts (5.1, 5.2).
- We report negative results. Physical priors, state-space ratings, shot-quality targets, lineup-fit terms,
  sequence-model priors and tracking inputs do not improve the rating out of sample at this data size (5.4, 5.6).
- We run a public prospective test against DARKO with receipted forecasts and a frozen model, and register a test of a
  tracking-informed mover adjustment (5.10, 5.5).

Most of the backtest development was exploratory, on the same six seasons. Table 1 lists what was written down before
its results and what was not.

## 2. Related work

See `tex/related.tex` (all references checked 2026-11-30): adjusted plus-minus (Rosenbaum 2004; Sill 2010; ridge,
Hoerl & Kennard 1970; Engelmann 2017; Terner & Franks 2021; Deshpande & Jensen 2016), box priors (BPM, Myers;
EPM, Snarr; LEBRON, BBall Index; RAPTOR, Silver 2019), time-varying ratings (DARKO, Medvedovsky & Patton, with per-stat
exponential decay plus a modified Kalman filter; Glickman & Stern 1998; Kalman 1960), from ratings to forecasts
(FiveThirtyEight, Paine 2018; forecast combination, Bates & Granger 1969, Clemen 1989), evaluation (Gneiting &
Raftery 2007; block bootstrap, Künsch 1989; Gelman & Loken 2014; Nosek et al. 2018).

## 3. Data and evaluation

### 3.1 Stints

A stint is a stretch of a game with the same ten players on the floor. We build stints from NBA play-by-play
substitution events and record possessions, points, and three-point and free-throw attempts and makes by shooter for
each side. Each stint contributes two rows, one per team on offense, with target y_s equal to points per 100
possessions and weight equal to possessions. The backtest data hold 470,894 rows from 8,333 games and 1,171 players,
regular season and playoffs, through the 2025-26 season [CHECK: first season of the stint files; the gamelogs start in
2019-20]. Stint scores reconcile with final scores [CHECK: the 100% reconciliation was checked for the 2025-26
tracking-era RAPM baseline; confirm for all seasons]. The live system adds 2026-27.

### 3.2 Box scores and DARKO

The prior is built from player game logs, which give minutes and eleven counting statistics (points, field-goal,
three-point and free-throw attempts, offensive and defensive rebounds, assists, steals, blocks, turnovers, fouls). We
use only games before each cutoff.

We take point-in-time DARKO offense and defense DPM for all 1,171 players from the per-game histories on darko.app
(downloaded 23 November 2026). Each test game uses each player's latest value dated before the block start. Section 5.9
examines whether these histories are what DARKO published at the time.

### 3.3 Six-season harness

We split test games into 44 rolling 30-day blocks from 2020-21 to 2025-26, 6,057 games in all. For a block starting on
day b₀, every model is (1) fit on data before b₀ − 30 days, (2) used to predict the 30 validation days before b₀, where
we fit a one-feature logistic calibration of the predicted margin (and, for DUNCAN-1, choose the ridge penalty), and
(3) refit on data before b₀ and used to predict the block. DARKO goes through the same calibration. The primary metric
is win log loss. We also report AUC and the correlation of the predicted logit with the final margin.

In this harness we predict each test game from its *realised* stints, that is, from who actually played and for how
long. Both models get the same playing time, so the comparison of ratings is fair, but no one could have made these
forecasts before the game. We call these results *given-lineup*. Section 5.8 reports two pregame variants separately,
and the live test is fully pregame (5.10).

### 3.4 Stint prediction

A second metric, less dominated by who played how long, is the held-out R² of points per 100 possessions on individual
test stints, using a linear map from summed ratings to outcome fit on the validation stints. Stint R² is tiny for every
model because a three-minute stint is mostly noise, so only differences matter. The two metrics can disagree, since
heavier shrinkage predicts stints better and games worse (5.5), so we report both.

### 3.5 Intervals and registration

Differences use a paired bootstrap over games (2,000 draws, seed 0) with 95% intervals. Games in the same block share
ratings, so for the headline comparison we also resample whole 30-day blocks (Künsch 1989). The two schemes give nearly
the same intervals (Table 2). Neither accounts for the selection of the model on these same games. We call a difference
a *tie* when its interval includes zero, which means inconclusive, not equivalent.

The six seasons were used for every development choice, including luck strength, prior, penalty grid, shrinkage, mover
pull and every ablation, so all backtest results are exploratory. Table 1 marks each rule that was written before its
analysis, and the remaining analyses are labelled as such. The clean test is the live season (5.10).

**Table 1. Order of registration and results (repository commit times, 2026; court-live for the holdout protocol).**
Most of the backtest development had no written protocol; it is listed so that the reader can see which results
shaped which choices.

| Analysis | Protocol | Results | Decisive comparison |
|---|---|---|---|
| 6-season benchmark, DARKO components | (exploratory) | 24 Nov 02:07 | stint models vs DARKO |
| Box prior, luck target, stint R² (DUNCAN-1) | (exploratory) | 24 Nov 02:38 | arm vs DARKO |
| Kalman, bio, shot quality, lineup fit | (exploratory) | 24 Nov 18:05 | arm vs DUNCAN-1 |
| DUNCAN-2 shrinkage and mover pull | (exploratory) | 26 Nov 21:45 | grid on games and stints |
| Live head-to-head (court-live HOLDOUT.md) | 26 Nov 21:38 | running | DUNCAN-2 vs DARKO at season end |
| duncan-3 candidate | 27 Nov 01:40 (same minute as its development evidence) | 2027 deadline | gain over flat pull, CI > 0 |
| Tracking harness; 6-season defense test | in script headers, committed with results | 27 Nov 02:24 | stint R² CI > 0, LL not worse |
| Evidence audit, corrected reruns | (post hoc) | 27 Nov 03:04 | |
| Rating ablation | 28 Nov 19:48 | 28 Nov 20:51 | arm vs "duncan2" (λ 10,000, k 0.7; not deployed) |
| DARKO as-published rescore | 30 Nov 17:11 | 30 Nov 18:34 | published vs recomputed DARKO |

## 4. The model

### 4.1 Stint regression

Each offense row s has the five offensive players O_s, five defensive players D_s, a home indicator h_s, and
possessions w_s. Player j has an offense rating o_j and a defense rating d_j, the points per 100 allowed relative to
average (lower is better; the public score flips its sign). With θ = (o, d) and a prior mean m, we solve

  θ̂ = argmin_{θ,b} Σ_{s: t_s < c} w_s · 2^{−(c − t_s)/365} (ỹ_s − b₀ − b_h h_s − Σ_{j∈O_s} o_j − Σ_{j∈D_s} d_j)² + λ‖θ − m‖²   (1)

where c is the cutoff day and t_s the stint's day, so a year-old stint counts half. The intercepts are effectively
unpenalised, and we solve the system by sparse least squares.

### 4.2 Half-strength, point-in-time luck removal

Three-point and free-throw makes are mostly noise at the stint level. In our data the standard deviation of the luck
component is 63.4 points per 100 possessions, against 104.0 for the raw target. For each offensive row we compute the
makes expected from the shooters on the floor and remove a fraction α of the difference,

  ỹ_s = y_s − α · 100 · [3(3PM_s − Σ_j 3PA_js p̂_3,j) + (FTM_s − Σ_j FTA_js p̂_FT,j)] / poss_s   (2)

where p̂_3,j and p̂_FT,j are player j's three-point and free-throw percentages from all attempts before the cutoff,
shrunk toward the league rates (0.360 and 0.779) with 300 and 100 pseudo-attempts. Unattributed attempts get league
rates. DUNCAN uses α = ½. Full removal (α = 1) and full removal with percentages from earlier seasons only were both
worse (Figure 2).

### 4.3 A box-score prior relearned at every cutoff

At each cutoff we fit plain RAPM (Eq. 1 with m = 0, λ = 3000) on the same luck-adjusted target. For each player we
compute recency-decayed box-score rates with the same 365-day half-life. These are the eleven counting statistics per
36 minutes, each shrunk toward the league rate with 250 pseudo-minutes, plus true-shooting percentage, points times
true shooting, minutes per game and log total minutes. Separately for offense and defense, a minutes-weighted ridge
regression (penalty 10 on standardised features, weights capped at 3,000 minutes, players with more than 50 decayed
minutes) maps the box features to the RAPM ratings, and its prediction is the prior m. Players with no usable box
history get the weighted mean prediction of low-minute players. This is a statistical plus-minus in the sense of Myers
(BPM), except that the weights are relearned point in time at every cutoff rather than fixed.

### 4.4 Shrinkage: DUNCAN-1 and DUNCAN-2

DUNCAN-1 (code arm `spm_lpit_h`, earlier called LAPM) chooses λ ∈ {1000, 3000, 10000, 30000} per block on the
validation window. It chose 1,000 in 22 of the 44 blocks, 3,000 in 11, 10,000 in 7 and 30,000 in 4.

Diagnostics on held-out stints show that DUNCAN-1's ratings are too extreme. Regressing stint outcomes on predictions
for players after trade deadlines and offseasons gives a slope of 0.72 for players who stayed and 0.61 for players who
moved, against 0.95 and 1.02 for DARKO (Table 3). Game log loss hides this because the logistic calibration rescales
the margin. DUNCAN-2 therefore fixes λ from a joint look at game log loss and stint R² (Figure 4), with λ = 3000 and no
global pull toward the prior (k = 1).

### 4.5 Players who change teams

Part of a lineup rating belongs to the system around the player. DUNCAN-2 therefore pulls each player whose current
team differs from his team over the last 120 days halfway back to his prior,

  θ_j ← m_j + ½(θ_j − m_j).   (3)

Live, the current team is DARKO's team field on the forecast date, which is known pregame. We chose the pull of 0.5 on
the 2021-2023 trade deadlines and evaluate it on later events (5.5).

### 4.6 Forecasts

In the backtest, a game's predicted margin is the possession-weighted sum of the ten players' ratings over its stints.
Live, it is a minutes-share-weighted sum that uses DARKO's projected minutes for both models. The `_inj` arms adjust
these minutes by the official injury report (out 0, doubtful 0.15, questionable 0.6, probable 0.95 of normal minutes).
A frozen logistic calibration fitted on 2025-26 maps the margin to a home-win probability, with slope 0.146 for
DUNCAN-2 and 0.149 for DARKO.

### 4.7 The DUNCAN score and wins above replacement

The published per-player numbers are O-DUNCAN, D-DUNCAN (sign flipped, so higher is better) and DUNCAN = O + D,
centred so that the possession-weighted average player in the season is zero, and

  WAR_j = (DUNCAN_j − r) · poss_j / 100 / ppw.   (4)

The replacement level r is the possession-weighted mean DUNCAN of players outside the top 390 (13 per team) by
possessions over two seasons (r = −1.69). Points per win, ppw = 36.0, is the inverse slope of win percentage on average
margin over 210 team-seasons. A rest-of-season projection uses each player's minutes over his last ten games. These
quantities are definitions and have not been validated (5.11).

## 5. Results

### 5.1 DUNCAN against DARKO

**Table 2. Six-season benchmark (6,057 games, given realised lineups, both models calibrated identically).** Stint R²
in units of 10⁻³. The DUNCAN-2 column is the deployed λ without the mover pull, which is evaluated separately. The
blend averages the DUNCAN-1 and DARKO logits and was evaluated post hoc.

| | DUNCAN-1 | DUNCAN-2 | DARKO | Blend |
|---|---|---|---|---|
| Win log loss | 0.6183 | 0.6178 | 0.6143 | **0.6114** |
| minus DARKO, game CI | (−0.001, +0.009) | (−0.0012, +0.0083) | | (−0.0053, −0.0004) |
| minus DARKO, block CI | | (−0.0014, +0.0081) | | |
| Margin correlation | 0.437 | 0.438 | 0.417 | 0.441 |
| minus DARKO, CI | (+0.009, +0.032) | block (+0.009, +0.031) | | |
| AUC | 0.710 | | 0.716 | |
| Held-out stint R² | 6.19 | 6.40 | 5.98–5.99 | |
| minus DARKO, CI | (−0.10, +0.52) | (+0.14, +0.72) | | |

Table 2 compares DUNCAN with DARKO on the six-season benchmark. On win log loss DUNCAN is a little behind DARKO, and
the difference is not distinguishable from zero for either version. Resampling whole blocks barely changes the
interval. On margin correlation DUNCAN is ahead (0.438 against 0.417 for DUNCAN-2), and the interval excludes zero under
both resampling schemes. DUNCAN's ratings rank games' final margins better, even though DARKO's probabilities are
slightly sharper where it matters for log loss. On held-out stints DUNCAN-2 is ahead of DARKO, and DUNCAN-1 is ahead
but not significantly. DARKO's AUC is higher (0.716 against 0.710). At the player level, after the 2026 trade
deadline, the correlation of each rating with players' on-court net rating over the rest of the season was 0.693 for
DUNCAN-1 and 0.695 for DARKO (392 players).

On six seasons of given-lineup backtests, DUNCAN and DARKO are therefore level on the primary metric, DUNCAN is better
at ranking margins and stints, and none of this is confirmatory.

Scoring DARKO's published components separately on the same games shows where its edge lies. Its Bayesian RAPM
component alone scores 0.6113 (better than full DPM, interval of the difference −0.0071 to +0.0015) and its box
component alone 0.6251. Before we added the box prior, our own pure plus-minus models (0.6212 to 0.6252) lost to DARKO
by about 0.007–0.011. An early diagnostic found that they underrated high-minute stars and overrated low-minute role
players, the classic pure plus-minus failure. The box prior closed most of that gap (Figure 2).

### 5.2 What each ingredient is worth

**Figure 2** (`tex/figs/ablation.tex`). Log loss minus DARKO (×10⁻³, 95% CI): RAPM +9.0 (4.0, 14.2); box prior alone
+27.0 (20.7, 33.7); box prior + RAPM +4.7 (0.2, 9.6); + full luck, earlier seasons +12.7 (6.5, 18.7); + full luck,
point in time +9.3 (3.6, 15.1); DUNCAN-1 (half luck, point in time) +4.1 (−0.7, 9.1); + bio +4.7; + shot-quality luck
+8.8; Kalman +5.0; Kalman + bio +5.4; Kalman + shot quality +9.7; + lineup fit +7.2; DUNCAN-2 +3.5 (−1.2, 8.4); blend
−2.9 (−5.3, −0.4). (Recomputed from saved per-game predictions; the published CIs in the repo differ in the third
decimal.)

Figure 2 builds DUNCAN up on the same games. Plain RAPM is 0.009 behind DARKO, and the box prior alone, with no
plus-minus update, is far worse (0.027 behind). Together they reach 0.0047 behind. Removing all of the three-point and
free-throw luck *hurts*, leaving the model 0.0093 to 0.0127 behind depending on whether shooting percentages come from
earlier seasons or are point in time. Removing half of it with point-in-time percentages helps slightly and gives
DUNCAN-1, 0.0041 behind with an interval that includes zero. Full removal is too aggressive at the stint level because
a player's three-point percentage from a few hundred attempts is itself noisy, so the expectation substituted for the
makes carries its own error.

### 5.3 By season

**Figure 3.** DUNCAN-2 minus DARKO (×10⁻³): 2020-21 +11.7, 2021-22 −4.8, 2022-23 +3.9, 2023-24 +7.3, 2024-25 +5.4,
2025-26 −1.3; no season's interval excludes zero. Blend: +2.3, −7.8 (interval below zero), −0.5, −1.3, −2.9, −6.3.

Figure 3 breaks the comparison down by season. DUNCAN does worst in 2020-21, the first test season, where it has the
least history behind it. It is ahead of DARKO on log loss in 2021-22 and 2025-26, neither significantly. On stint R² it
is ahead from 2022-23 on and behind in 2020-21 and 2021-22, where its history is thin (Figure 3b). The blend is at or
below DARKO in five of six seasons.

### 5.4 Additions that did not help

#### State-space ratings

A full-covariance Kalman filter over every player's offense and defense, with the box prior as
the mean the ratings revert to (an Ornstein-Uhlenbeck process between game days) and the same luck-adjusted target,
scores 0.6192. This is no better than recency-weighted ridge, and it is worse on stints (R² 5.61 against 6.19 ×10⁻³;
interval of the difference −0.76 to −0.41). DARKO's documentation describes a modified Kalman filter. In our pipeline
the simpler exponential weighting is at least as good.

#### Bio and draft prior

We add age, height, weight, wingspan, draft position and years since the draft as a
second-stage prior, weighted toward players with few minutes. This prior gives 0.6189, worse than DUNCAN-1 by 0.0006
(interval 0.0000 to +0.0011), and lowers stint R².

#### Shot-quality luck

Replacing every field goal's points by its expected value at half strength gives 0.6231, worse
than DUNCAN-1 by 0.0047 (interval +0.0028 to +0.0065). The expected value comes from a cell model of distance, two or
three, and shot class, plus the shooter's shrunk residual. With tracking-based expected field-goal percentage the same
idea is also worse (5.6).

#### Lineup fit

We fit a ridge or boosted model of lineup composition (usage concentration, number of volume shooters,
weakest shooter, rebounding and rim-protection balance, size gap, passing × spacing) to the Kalman filter's honest
one-step-ahead residuals. It improves its base from 0.6240 to 0.6215 and adds about 0.3 ×10⁻³ to stint R². Its base,
however, is the weaker shot-quality Kalman arm, and the result is still 0.0032 behind DUNCAN-1. A later interaction
transformer over the ten players on the floor, predicting the residual of the rating model, improved its base in all
six seasons (−0.0025, interval −0.0035 to −0.0015). That base was an over-shrunk configuration (described below), and
the result still trails DUNCAN-1 by 0.0048.

#### Sequence-model and per-statistic priors (pre-registered ablation, ABLATE.md)

A frozen protocol replaced only the
box prior. A causal transformer world model of each player's game log made the prior worse (+0.0037, interval +0.001 to
+0.007), and a masked (BERT-style) transformer made it worse still (+0.0057). DARKO-style per-statistic decay and
shrinkage helped a little (−0.0016, interval −0.0031 to −0.0002; better in 5 of 6 seasons) but again trails DUNCAN-1. A
stacked logistic combination scored 0.6179. One caveat applies to this whole ablation. Its reference "duncan2" arm is
λ = 10,000 with a global pull k = 0.7 (0.6256), an intermediate setting from the shrinkage study, not the deployed
λ = 3000, k = 1. Its gains are gains over that weaker reference.

### 5.5 Shrinkage and players who change teams

**Figure 4** (grid, log loss / stint R² ×10⁻³): λ1000 0.6173/6.05; λ1000 k.85 0.6176/6.17; λ3000 0.6178/6.40 (chosen);
λ3000 k.85 0.6187/6.46; λ10000 0.6223/6.39; λ30000 0.6291/6.11; DARKO 0.6143/5.99.

**Table 3. Held-out stint calibration and accuracy for players around trade deadlines and offseasons** (held-out
events: 2024-26 deadlines, 2025 and 2026 offseasons; 349 movers, 400 sampled stayers). Slope = regression of stint
outcome on prediction for the evaluated players' stints; 1 is ideal. Stint R² in units of 10⁻³.

| | Movers slope | Movers R² | Stayers slope | Stayers R² |
|---|---|---|---|---|
| DUNCAN-1 | 0.61 | 1.12 | 0.72 | 2.45 |
| DUNCAN-1, movers pulled halfway to prior | 0.65 | 1.76 | 0.72 | 2.74 |
| Held-out adjusted plus-minus (HAPM), shrink 3000 | 0.63 | 1.64 | 0.77 | 2.94 |
| DARKO | 1.02 | 2.22 | 0.95 | 3.47 |

#### Shrinkage

Figure 4 shows the shrinkage grid on games and stints. Tuned on stints alone, the penalty would be very
heavy (λ 10,000 to 30,000, with a global pull toward the prior), but that costs game log loss. λ 10,000 scores 0.6223
and 30,000 scores 0.6291. λ 1,000 is best on games (0.6173) and worst on stints, and λ = 3000 gives most of the stint
gain at a small game cost. A held-out plus-minus variant, which fits without player j and credits j with the gap (an
idea from public discussion [CHECK: attribution, Starro / lumahoops, November 2026]), also improved stints and was best
at its heaviest shrinkage. This points the same way, toward ratings that were too spread out. Even DUNCAN-2 remains far
from DARKO's slope near 1 (Table 3).

#### The mover pull

We identify movers from transactions at the cutoff, not from later playing time. An audit found that
the first version used later playing time (Section 7). On held-out events, pulling movers halfway to the prior raises
stint R² on stints with a mover from 3.09 to 3.26 ×10⁻³ (interval of the gain +0.26 to +3.16 ×10⁻⁴; Figure 5). On all
stints the gain is small and its interval just touches zero. DUNCAN-2 is ahead of DARKO on these mover stints (3.26
against 2.43), but the interval spans zero. With a point-in-time penalty instead of the fixed 3,000, DUNCAN beats DARKO
on held-out mover stints (3.56, interval of the gain +2.7 to +20.4 ×10⁻⁴) and on all stints. We did not change the
deployed λ.

#### The duncan-3 candidate

Two tracking models suggest when a rating should not travel. BOWEN models where the
defensive scheme expects each defender to be, and BORIS describes each player's mix of offensive roles. Together they
flag a defender moving to a team with a different scheme depth and a creator joining a team that already has one. The
candidate gives each mover his own pull,

  k_off = clip(0.5 − b·z_role, 0.05, 0.95),  k_def = clip(0.5 − b·z_scheme, 0.05, 0.95),   (5)

with b = 0.15 and z the standardised change in role crowding or scheme depth among that event's movers. On the 2026
deadline and 2026 offseason (168 movers from transactions; BOWEN and BORIS refit on games before each cutoff), it beats
the flat pull (3.43 against 3.31 ×10⁻³; gain +0.62 to +1.88 ×10⁻⁴), and the reversed rule is worse (−2.05 to −0.76). On
these two events DARKO is ahead of both (4.31; interval of flat minus DARKO −22.5 to +2.2 ×10⁻⁴). Two events are too
few for a verdict, so we registered the rule with b = 0.15 fixed. It will be judged on the 2027 trade deadline and
promoted only if its gain over DUNCAN-2's flat pull has an interval above zero.

### 5.6 Tracking

The project started from the hypothesis that player tracking (two seasons, about 900 games, with 666 tracked games in
2025-26 and 247 in 2026-27) would give a rating edge. We find no such edge (Figure 6).

#### Tracking prior

At each cutoff of the 2025-26 tracking era (493 test games), we regress what the box prior misses
(multi-season RAPM minus box prior) on per-player tracking descriptions (shot making and quality, drives, passing,
contests, rim protection, closeouts, help and others). This regression explains 12–26% of that residual across players.
Added to DUNCAN-1's prior, it raises stint R² by 0.08 ×10⁻³ (interval −0.14 to +0.28). On a plain box prior without the
luck adjustment it did help, so its signal overlaps with the luck adjustment. In the second tracking season (209 games,
2026-27) the same prior adds 0.03 ×10⁻³ (−0.10 to +0.16). The BOWEN positioning deviations, used as a defensive prior,
add 0.05 ×10⁻³ (−0.07 to +0.17).

#### Tracking target

Replacing each tracked shot's points with its tracking expected points (expected field-goal
percentage from defender geometry at release) made game predictions worse, with log loss 0.5615 against 0.5546 for the
box-prior base and 0.5501 for DUNCAN-1.

#### Every angle

A harness on six tracking-era cutoffs (21-day test windows, 663 games) tried nine kinds of use in about
20 arms (Figure 6). A rule declared in the script's header made an arm a candidate only if its stint-R² gain over
DUNCAN-2 had an interval above zero and its log loss was not worse. Shot-quality targets, offensive involvement
weights, a role-aware box prior and a similarity prior for thin samples did not qualify. Defensive involvement
weights, which give more of each stint's defensive credit to players who anchor the interior, did qualify. A box-score
proxy (blocks and defensive rebounds) qualified as well, and tracking added nothing on top of the proxy (gain over the
proxy −0.88 to +0.38 ×10⁻⁴). We then tested the box version on all six seasons with a pre-declared primary setting
(g = 0.6). Log loss improved slightly (0.61716 against 0.61778, interval −0.0012 to −0.00007), but stint R² did not
move (interval −0.47 to +0.48 ×10⁻⁴), so it failed its rule. In the tracking window DUNCAN-2 scores 0.5527 against
0.5667 for DARKO (−0.0279, +0.0008).

#### Interpretation

With about 900 tracked games, the information tracking adds to a rating is already in the box
score, or is too noisy to estimate. Separate work (not reported here) found tracking-derived style descriptions stable
from season to season (correlations about 0.8–0.95) and outcome-skill descriptions much less so (0.1–0.4), which fits
this reading. Within this paper, tracking's only surviving role is the movers adjustment above.

### 5.7 Blending with DARKO

The mean of the DUNCAN-1 and DARKO logits, with nothing fitted, scores 0.6114. This is better than DARKO by 0.0029
(interval −0.0053 to −0.0004) and at or below DARKO in five of six seasons (Figure 3a), the best backtest number in the
project. We found it post hoc, after the frozen ablation, whose pre-specified blend used the over-shrunk reference and
tied DARKO exactly (0.6143). The two systems make different errors, with DUNCAN ranking margins better and DARKO
sharper, which is the usual condition for a combination to win (Bates & Granger 1969). The live test logs a blend of
DUNCAN-2 and DARKO alongside both.

### 5.8 Pregame

Two backtests replace realised stints with projected minutes. (1) With availability known (players who actually
played, each projected at his mean minutes over his previous ten games), DUNCAN-1 scores 0.6123 against 0.6145 for
DARKO, interval of the difference −0.0061 to +0.0017 (6,057 games). (2) Availability-blind (every player with a game
for the team in the previous 30 days, same projection; DUNCAN-2 settings; calibration fit on 2024-25, scored on
2025-26, 1,079 games), the scores are 0.6073 against 0.6115, interval −0.011 to +0.002. Both are slightly in DUNCAN's
favour and both are ties. In (2), realised rosters improve both models by 0.013–0.017, a measure of how much the
given-lineup harness flatters both. The frozen live calibration, fit with realised rosters, is well calibrated on
availability-blind margins (reliability bins within ±0.04).

### 5.9 Is DARKO's history what DARKO published?

Our DARKO histories were downloaded in November 2026. Archived darko.app player pages (Internet Archive, March to
August 2026) show that the whole history was recomputed after the fact. In samples of 24–30 snapshots per month, no
month has more than 0.1% of rows identical to our copy, and the value DARKO displayed on a day differs from our copy's
value for that day by a median 0.25–0.43 DPM. DARKO also re-estimates past values on ordinary runs within a season (24%
of rows identical between March, April and May pages for the same player). Whether a recomputed value for day t uses
games after t is not shown either way.

A registered rescore rebuilt the as-published values where archives allow. Only one window qualifies (from 20 March
2026, 168 games, 533 players). There, the as-published DARKO scored slightly *better* than our recomputed copy
(difference −0.0021, interval −0.013 to +0.008). This shows no sign that recomputation flatters DARKO, but the interval
is as wide as the whole six-season gap. The six-season comparison stands with this caveat. The live test records DARKO
as published each day and is unaffected.

### 5.10 Live head-to-head

Since 27 November 2026 a scheduled job fits DUNCAN-2 each morning (11:00 ET) and evening (17:45 ET, after the injury
report) on all games before the day. It writes forecasts for that day's games for DUNCAN-2, DARKO (as published that
day) and their blend, with and without the injury report. A forecast counts only if a GitHub workflow receipt for the
exact committed file was created before tip-off. The protocol was committed before the first forecast. Any change to the
model is a new version scored separately, and the verdict is the pooled fixed-version series at the end of the 2026-27
regular season.

The live ratings did not advance with new games during the first four days. On 30 November 2026 we found and fixed the
cause. The script `fetch_pbp.py` reused a saved game list, so new games never entered the ratings. The fix is commit
`843f0b1` in the `court-model` repository. Every forecast from 27 to 30 November used ratings through 25 November 2026,
and the fix takes effect from the 1 December 2026 morning run.

**Table 4. Live test as of 29 November 2026 (morning run, 17 games; evening run, 15 games; court-live SCOREBOARD.md).**
Lower is better. All of these forecasts used ratings through 25 November 2026. The intervals are as wide as anything
this test will ever need to detect, so nothing can be read from them yet.

| | Morning log loss | Morning Brier | Evening log loss | Evening Brier |
|---|---|---|---|---|
| DUNCAN-2 | 0.7926 | 0.2922 | 0.8087 | 0.2991 |
| DARKO | 0.7788 | 0.2867 | 0.7999 | 0.2960 |
| Blend | 0.7841 | 0.2889 | 0.8025 | 0.2969 |
| DUNCAN-2 with injury report | 0.7501 | 0.2727 | 0.7484 | 0.2733 |
| DARKO with injury report | 0.7490 | 0.2724 | 0.7449 | 0.2716 |
| DUNCAN-2 minus DARKO (95% CI) | +0.0138 (−0.039, +0.066) | | +0.0088 (−0.050, +0.069) | |

Table 4 shows the first three days. Both models have been poor, with log loss above 0.69, the value of a coin flip. The
injury report helps both, and the DUNCAN-minus-DARKO interval is about ±0.05 wide. For scale, the whole six-season
backtest gap is 0.0035. Scaling the backtest's game-level interval (±0.005 on 6,057 games) by the square root of the
sample size gives roughly ±0.011 for a season of about 1,100 games [CHECK: games remaining in 2026-27 from 27
November], three times the backtest gap. The live test can show that the backtest was badly optimistic, but it is
unlikely to separate two models this close.

### 5.11 The DUNCAN score

**Table 5. Top three by DUNCAN, 30 November 2026 (ratings through 25 November; points per 100 possessions above
average).** WAR to date and projected for the season.

| Player | Possessions | O-DUNCAN | D-DUNCAN | DUNCAN | WAR | WAR (season) |
|---|---|---|---|---|---|---|
| Victor Wembanyama | 1,104 | 3.15 | 6.75 | 9.90 | 3.55 | 15.65 |
| Nikola Jokić | 1,064 | 5.48 | 1.76 | 7.25 | 2.64 | 14.97 |
| Shai Gilgeous-Alexander | 1,212 | 5.03 | 1.27 | 6.29 | 2.68 | 12.17 |

Table 5 shows the published numbers. They are definitions, not validated estimates. WAR ignores rating uncertainty and
availability, and the projected season total over all 476 rated players is 637.8 wins on 27 November (627.3 on 30
November) against about 570 implied by the replacement level [CHECK: derivation of the 570 in AUDIT.md], so the
projection over-allocates wins. Because of the saved game list described in 5.10, the ratings in these files run
through 25 November 2026 on every day from 27 to 30 November.

## 6. Discussion

The gap between our first stint models and DARKO was closed by standard ingredients done carefully, namely a box prior
relearned at each cutoff, a modest point-in-time luck adjustment, and enough shrinkage. The edge comes from the recipe,
not from the data. Everything more ambitious (state-space dynamics, physical priors, learned sequence priors, lineup
interactions, tracking) added nothing or made things worse. DARKO's own components point the same way, since its
plus-minus engine, not its box score, carries its accuracy on these games.

The two metrics give two answers. Game log loss rewards light shrinkage, and stint prediction rewards heavy shrinkage.
The logistic calibration absorbs a ratings scale that is too wide, so log loss cannot see it, while stints can. A
rating that will be used for things other than win probabilities, such as lineup questions, trades and WAR, should be
judged on both, and DUNCAN-2's λ is a compromise between them. Even so, DUNCAN's held-out slopes (0.6–0.8) say its
ratings are still more spread out than the evidence supports, while DARKO's are close to 1.

Tracking does not help yet because about 900 tracked games give a few hundred players with enough possessions, and each
tracking feature has to beat a box score that already encodes much of the same information (blocks and defensive
rebounds for interior defense, shooting splits for shot quality). Tracking's measured value here is in describing
players (BORIS, BOWEN) and possibly in deciding how much of a rating travels with a player who moves. The duncan-3 test
will say whether the latter holds.

The blend's gain is the most practical result, since two ratings that are level on their own are better together. It
needs prospective confirmation, which the live test will provide.

## 7. Limitations

- Every backtest number comes from the six seasons used to develop DUNCAN. The penalty grid, luck strength and mover
  pull were chosen on them, and the paired bootstrap does not account for this selection. Only the live test is clean.
- The six-season comparisons use realised stints, which flatter both models (by 0.013–0.017 log loss in 2025-26) and
  need not flatter them equally. The pregame results are ties.
- DARKO's history was recomputed, so the backtests compare against a later DARKO. The one window we could check showed
  no advantage to the recomputed version, but the check is small.
- The blend and the comparison of the ablation's arms with DUNCAN-1 were not pre-specified, and the shrinkage choice was
  made after seeing the grid.
- An internal audit found that the first movers analyses selected movers using their later playing time and that
  tracking models used in the duncan-3 evidence were trained partly on games after the cutoff. The corrected reruns
  (transaction-time movers, models refit before each cutoff) are the ones reported here, and they gave the same
  conclusions.
- The duncan-3 evidence rests on two events, and the game-level bootstrap does not reflect event-level variation.
- Tracking covers about 900 games across two seasons, the second partial and from a different source. The null on
  tracking is a null at this sample size.
- The live test will be underpowered for differences of the size the backtests suggest.
- Every live forecast from 27 to 30 November 2026 used ratings through 25 November 2026, because `fetch_pbp.py` reused a
  saved game list and new games never entered the ratings. The fix (commit `843f0b1`) takes effect from the 1 December
  2026 morning run.
- The DUNCAN score's WAR is a definition, unvalidated, and over-allocates projected wins.

## 8. Future work

We will score the live test at season end and run the duncan-3 test at the 2027 deadline. We will register the
DUNCAN-DARKO blend (and per-statistic decay plus lineup interactions on the DUNCAN-1 base) as prospective candidates,
calibrate WAR against team wins and add rating uncertainty, rerun the tracking harness when live tracking accumulates,
and rebuild an as-published DARKO series from all parseable archives. [JADEN: whether the 2015-16 SportVU conversion
gives a third tracking season worth rerunning the tracking harness on.]

## 9. Conclusion

We presented DUNCAN, a box-prior plus-minus rating refit point in time every day with a half-strength luck adjustment
and moderate shrinkage. It is level with DARKO on six seasons of game outcomes and better on margins and stint
prediction, and averaged with DARKO it beats both. Two seasons of tracking data did not improve it as an input. These
are exploratory results on reused data, and the season-long prospective test will decide whether they hold.

## Reproducibility

Code is in the `court-model` repository. The main files are `ms_spm.py` (data, luck target, box prior, ridge; DUNCAN-1
is arm `spm_lpit_h`), `ms_bench.py` (six-season harness), `ms_duncan2.py` (shrinkage grid), `ms_shrink_d2.py` and
`corrected_movers.py` (mover pull), `ms_kalman.py`, `ms_fit.py`, `ablate_bench.py`, `trk_bench.py`, `ms_defw.py`,
`ms_movers_trk.py` and `corrected_movers_trk.py` (duncan-3), `darko_published.py`, `live_forecast.py` and
`duncan_score.py`, with the documents ABLATE.md, AUDIT.md and DARKO_HISTORY.md. The live protocol and scoreboard are
HOLDOUT.md and SCOREBOARD.md in the `court-live` repository. Figure data are derived from saved results by
`paper/duncan/scripts/make_data.py` (reads copies of PC results: `results/latent/msb_*.npz`, `duncan2_*.npz`,
`results/trk/bench*.json`). [JADEN: data availability statement (play-by-play, DARKO histories, tracking).]
