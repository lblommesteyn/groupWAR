# DUNCAN next, round 3: win probability, new architectures, causal checks — protocol (recorded 2026-12-06, before any of these results)

Same rules as `DUNCAN_NEXT.md` (2e5eb53) and `DUNCAN_NEXT2.md` (0c803d0) unless stated: no game on or after
2026-11-27 is used to fit, tune, select or calibrate anything; duncan-2, its forecasts, calibration and the season-end
verdict are unchanged. Results go in `DUNCAN_NEXT3_RESULTS.md`; negative results are kept.

**Motivation (already seen, rounds 1–2).** On the test blocks duncan2 has lower margin RMSE than darko_cal (14.09 vs
14.25) and higher stint R², but higher log loss (0.61494 vs 0.61111). The fixed 50/50 probability blend gains −0.0065;
no change to the ratings gained more than −0.0011. Round 3 therefore targets the step from margin to probability
(W items), tries different model structures (A items), and adds causal checks (C items).

## Harness (identical to rounds 1–2)

`next_common.py`: the 44 `ms_bench` blocks; tuning blocks 2020-21 and 2021-22 (15), test blocks 2022-23 to 2025-26
(29, 4,204 games); reference arm `duncan2` (test log loss 0.61494). Margins in this harness aggregate each game's
realised stints. Free parameters are chosen by pooled calibrated game log loss on the tuning blocks, written to
`results/next3/{item}_frozen.json`, committed and pushed before that item's test blocks are computed.
**Primary:** pooled test log loss, arm − duncan2, paired game bootstrap (2,000 draws, seed 0), 95% CI.
**Secondary:** arm − darko_cal, per-season differences, margin RMSE, stint R² where the item changes ratings.
**Verdict:** *improves* only if the primary CI is entirely below 0 and (for items that change ratings) the stint R²
change is not significantly negative. No re-tuning after test results.

## W. From margin to probability (ratings unchanged)

**W0. Diagnostic (descriptive, decides nothing).** On the saved test-block predictions of duncan2, darko_cal and the
50/50 blend: (a) discrimination vs calibration — log loss after refitting each model's logistic map on the test
games themselves (in-sample, an upper bound that removes calibration error), and AUC; (b) the log-loss gap and the
blend's gain by |calibrated margin| bin (0–3, 3–6, 6–10, 10+), by block month (1–7 within the season), and by the
share of the game's possessions played by players with under 1,000 decayed minutes at the cutoff; (c) reliability
curves (10 bins) and the fitted calibration slopes per block (spread across blocks).

**W1. Steadier calibration.** The block's logistic map (intercept, slope on the raw game margin) is fit on its
validation games plus the test games of the previous K blocks, K ∈ {0 (= duncan2), 1, 3, 6}, chosen on tuning
blocks. Blocks are 30 days apart, so a previous block's test games can fall inside this block's validation window;
each game is used once, games on or after this block's b0 never, and each game carries the raw margin its own block
saved for it (its own point-in-time ratings). Previous blocks may be from the previous season. The same K is applied
to DARKO as a secondary arm (`darko_w1`) to see whether DARKO gains too.

**W2. Rating uncertainty in the probability.** `p = Φ((a + β·x) / sqrt(1 + c·v))`, x = raw game margin, v = the
posterior variance of x from duncan2's ridge: the diagonal posterior variances of the player ratings (as
`duncan_explain.py`), times each player's squared possession exposure in the game (possessions / 100, signed by side),
summed over players (covariances and intercept uncertainty ignored), divided by its mean over the validation games. a, β fit by maximum likelihood on the validation games with c
fixed; c ∈ {0, 0.5, 1, 2}, chosen on tuning blocks.

**W3. Game-specific noise.** Heteroscedastic probit: `p = Φ((a + β·x) / exp(δ·z))`, z = standardised expected
possessions plus standardised expected three-point attempt share of the two teams (each team's mean over its stints in
the 60 days before the cutoff, offense and defense averaged), a, β, δ fit by maximum likelihood on all games in the 365
days before the block's validation cutoff, then a and β refit on the validation games with δ fixed. No free
parameter.

**W4. Average of the near-misses.** Raw game margins x averaged with equal weights over N1, N4 and N5h (round 2,
frozen arms), then the block's usual logistic map on the validation games. No free parameter.

## A. Different model structures

**A1. Train on game outcomes too.** duncan2's ratings are refit by minimising
`Σ_rows w (y − ŷ)² / s² + κ · Σ_games w_g · logloss(σ(a + β·M_g(θ)), win_g) + lam·|θ − m|²` jointly in θ, the
intercepts and (a, β), where M_g(θ) is the game's raw margin (possession-weighted sum of its stint predictions, linear
in θ), w and w_g the usual recency weights (365-day half-life), s² the residual variance of the duncan2 fit, lam 3000,
prior m and mover pull as duncan2, all rows and games before the cutoff. κ ∈ {0.25, 1, 4, 16} (in units of one game's
log loss per average stint row's weighted squared error), chosen on tuning blocks. Solved by L-BFGS from the duncan2
solution. The block calibration is then fit as usual.

**A3. Shared-skill mechanism ratings (N5 with shared noise).** N5's six mechanism rating vectors per side are
constrained to rank r: Θ (players × 6) = U Vᵀ + prior, U players × r, V 6 × r, fit by alternating ridge (U step with
N5's frozen per-mechanism lambdas scaled to the factor, V step unpenalised), initialised from N5's SVD, 20 iterations.
r ∈ {1, 2, 3}, chosen on tuning blocks. Composition, calibration and mover pull as N5. Compared as full replacement
(A3) and at half weight (A3h, duncan2 + 0.5 (A3 − duncan2)).

**A4. Archetype pooling.** Each block's players (≥ 300 decayed minutes before the cutoff) are clustered by k-means
(k = 10, seed 0) on their standardised box features at the cutoff; age bands < 23, 23–27, 28–31, ≥ 32 (bio.parquet as
N2; unknown = its own band). The prior gets a cell term: m_i += (n_c / (n_c + K)) · mean over cell c of the RAPM
target minus the box prior (possession-weighted, rows before the cutoff), n_c = the cell's possessions / 1000,
K ∈ {1, 5, 25}, chosen on tuning blocks. Players under 300 minutes are assigned to the nearest centroid.

**A2 (possession-level likelihood) is not run this round:** the stint files aggregate possessions, so it needs a
play-by-play rebuild. Recorded as a deferred idea.

## C. Causal checks

**C1. Game-state adjustment.** The ridges (prior RAPM target and final fit) get stint covariates for game state:
the offense's lead at the stint start clipped to ±20 and divided by 10; the same times a 4th-quarter-or-OT flag; and
a flag for |lead| ≥ 15 in the 4th quarter or OT. Covariate coefficients get a small ridge penalty (1, on the same scale
as the intercepts) and are fit jointly with the ratings. Test-block predictions set every covariate to 0 (a neutral
state), so ratings are compared as state-free player values. No free parameter. Diagnostic: mean rating change
(C1 − duncan2) for each team's top-5 players by minutes vs the rest; the fitted state coefficients.

**C2. Surprise-absence benchmark (descriptive comparison of DUNCAN and DARKO; no model change).** On test-block games
(2022-23 to 2025-26, before 2026-11-27): a player is a surprise absence in a team-game if he played ≥ 24 minutes in each
of his team's previous 3 games, the most recent within 4 days, and has no game-log row for this game. For each team-
game with at least one surprise absence and for each model (duncan2 ratings at the block's b0 from
`results/next/duncan2_ratings`, DARKO at b0): expected margin with the usual rotation = each team's mean minutes shares
over its previous 3 games × ratings (both teams), and without = the same with the absent players' shares removed and
the remaining shares rescaled to 5 per team. Predicted absence effect D = with − without. Outcomes: the regression
slope of (final margin − with-margin) on D per model (1 = the model values the player right; < 1 overvalues),
with game-bootstrap CI; and MSE of final margin minus the without-margin, DUNCAN − DARKO, paired bootstrap. Home edge
as each model's block calibration (intercept / slope). Also reported for players in the top 50 by minutes.

## T. Prospective only

**T1. Tracking-based defense** from the live positions capture (court-live `data/positions*`) can only use games from
2026-11-27 on, so it is not built in this round. If built later, it will be frozen and registered in court-live
HOLDOUT.md before scoring, and scored only on games after its freeze date.

## Order

W0 first; then W1–W4 (saved predictions; cheap), C1, A4, C2; then A1 and A3. One heavy PC job at a time; the light
ones may overlap. Shadow rules as `DUNCAN_NEXT.md` for any arm that improves.
