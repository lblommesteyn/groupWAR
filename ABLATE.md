# Rating-model ablation: can a new approach beat DUNCAN-2 on the 6-season benchmark?

**Scope.** Historical backtest only: the `ms_bench.py` benchmark (2020-21 to 2025-26, 44 rolling 30-day blocks,
6,057 games). DUNCAN-2 (the frozen live model), its live forecasts and every reserved holdout are untouched; nothing
here is deployed. These seasons were used to develop DUNCAN-2 itself (its shrinkage λ = 10,000 and pull K = 0.7 were
chosen on these same games), so DUNCAN-2 has an in-sample advantage and every result is **exploratory**. Any arm that
looks better would need its own pre-registered prospective test.

## Common scoring path (identical for every arm)

For each block starting b0: validation window = the 30 days before b0. Ratings are fit with data before vcut (b0 − 30
days); a one-feature logistic calibration of the predicted game margin is fit on the validation games; ratings are
refit with data before b0; each test game is predicted from its realised stints (who played and for how long), as for
`duncan2` and `darko_cal`. Shared code: `ms_spm.Data` (stints, luck target, ridge, margins).

## Arms

Reference arms (already in the block files): **duncan2** (box SPM prior + half-luck ridge, λ 10,000, pulled 0.7
toward the prior), **darko_cal** (DARKO DPM, same calibration).

New "prior" arms keep DUNCAN-2's ridge, λ, K and target, and replace only the prior m (each player's expected
offense/defense rating from his box-score history). In every prior arm, m = ridge (α 10, minutes-weighted, standardized
features) of the plain RAPM offense/defense at the same cutoff on that arm's player features, exactly as DUNCAN-2's
SPM step. Only the features differ:
- **dup**: DUNCAN-2's own features recomputed in this code. Must reproduce duncan2 (pipeline check).
- **comp** (DARKO-style components): each box stat gets its own exponential decay half-life and shrinkage toward
  the league rate (grid: half-life 30, 60, 120, 240, 480 days; pseudo-minutes 50, 150, 400, 1,000), chosen per stat
  once, before any test data, by how well the rate at cutoffs during 2019-20 (Jan 1, Feb 1, Mar 1) forecasts that
  stat's per-36 rate over the next 30 days (minutes-weighted squared error). Plus minutes per game and log minutes.
- **wm** (world model): a causal transformer over each player's sequence of game lines (minutes, 11 box stats per 36,
  days of rest, home), trained to predict the next game's line (masked MSE on the box rates, weighted by minutes).
  Features = its predicted next-game line from all games before the cutoff (12 dims).
- **mask** (masked transformer): the same sequences, bidirectional, 20% of games masked and reconstructed
  (BERT-style). Features = the mean final-layer embedding over the player's last ≤ 40 games before the cutoff,
  projected to 16 principal components fit on that cutoff's players.
- **comp_wm**: comp + wm features together.
Sequence models: D 64, 2 layers, 4 heads, context 64 games, AdamW lr 1e-3, 6 epochs, trained separately for each
test season on games before that season's first validation cutoff (so a season's blocks never see that season's
training signal from later games; inference at each cutoff uses only games before it). Game logs: 2019-20 to 2025-26
only.

Non-prior arms:
- **lineup_res** (interaction correction): a small transformer over the 10 players on the floor (tokens = DUNCAN-2
  offense/defense ratings and standardized box features at the cutoff, team flag; 2 layers, D 32) predicting the
  residual of the luck target after DUNCAN-2's stint prediction; trained on rows from the 365 days before the cutoff
  (3 epochs, CPU), added to DUNCAN-2's stint predictions, then calibrated like every arm.
- **blend_dd**: mean of the duncan2 and darko_cal logits (nothing fitted).
- **stack**: L2 logistic regression (C = 1) of the win on the logits of duncan2, darko_cal, comp, wm, mask, comp_wm,
  fit on each block's validation window, applied to the block.

## Evaluation (frozen before any new arm is scored)

**Primary:** pooled log loss over the 6,057 games; each arm vs duncan2, paired bootstrap over games (2,000, seed 0),
95% CI. **Secondary:** log loss vs darko_cal; correlation of the predicted logit with the final margin (paired
bootstrap); per-season log loss.
**An arm counts as promising** only if its log loss is below duncan2's with the CI upper bound < 0 **and** it is
lower in at least 4 of the 6 seasons. With ~9 arms, a single CI excluding zero by a hair is weak evidence.
**Pipeline check:** dup must match duncan2 (max |Δp| < 0.01); otherwise the comparison is invalid and stops.
Compute: CPU on the PC (via `pcslurm --cpu-only`) for the benchmark; sequence models on the Mac's GPU (MPS).

## Results (`ablate_bench.py` on the PC; results/ablate/summary.json; run once after the freeze)

Pipeline check passed: `dup` reproduces duncan2 exactly (max |Δp| = 0.0). Comp tuning (2019-20 cutoffs only) chose
short memories for most stats (half-life 60 days, light shrinkage), 120 days for 3PA and blocks, 480 days for
offensive rebounds, steals and fouls, with heavy shrinkage only for steals (400 pseudo-minutes); 2019-20 offers at
most a few months of history, so long half-lives could not show their value.

| Arm | Log loss | vs duncan2 (95% CI) | vs darko_cal | Seasons better than duncan2 | Margin r | Promising |
|---|---|---|---|---|---|---|
| duncan2 | 0.6256 | — | +0.0113 (+0.006, +0.017) | — | 0.419 | — |
| darko_cal | 0.6143 | −0.0113 (−0.017, −0.006) | — | 6 | 0.417 | (reference) |
| wm (world model) | 0.6293 | +0.0037 (+0.001, +0.007) | +0.015 | 1 | 0.412 | no, worse |
| mask (masked transformer) | 0.6313 | +0.0057 (+0.004, +0.008) | +0.017 | 0 | 0.410 | no, worse |
| comp (per-stat decay) | 0.6240 | −0.0016 (−0.0031, −0.0002) | +0.0097 | 5 | 0.425 | yes, small |
| comp_wm | 0.6239 | −0.0017 (−0.0033, −0.0000) | +0.0096 | 3 | 0.425 | no |
| lineup_res (interactions) | 0.6231 | −0.0025 (−0.0035, −0.0015) | +0.0088 | 6 | 0.423 | yes, small |
| blend_dd | 0.6143 | −0.0113 (−0.014, −0.009) | −0.0000 (−0.003, +0.003) | 6 | 0.434 | yes |
| stack | 0.6179 | −0.0077 (−0.0125, −0.0031) | +0.0036 | 5 | 0.422 | yes |

**Post-hoc comparison (not pre-specified):** the older `spm_lpit_h` arm (same box prior and target, λ chosen per
block on the validation window, no pull toward the prior) scores 0.6183: better than duncan2 by 0.0072 (CI +0.004,
+0.010 in duncan2's disfavour) and within the CI of DARKO (−0.0041, CI −0.009 to +0.001). DUNCAN-2's fixed heavy
shrinkage (λ 10,000, K 0.7) was chosen for stint-level accuracy and costs game-level log loss. Every new prior arm here
was built on the DUNCAN-2 recipe, so comp and lineup_res still trail spm_lpit_h (+0.0056 and +0.0048). The mean of
spm_lpit_h and DARKO logits scores **0.6114, better than DARKO alone by 0.0029 (CI −0.0053 to −0.0004)**, the best
of everything tested.

## Reading

- **The fancy sequence priors lose.** A transformer world model of each player's game log and a masked transformer
  both make the prior worse than simple decayed box rates. With ~190k player-games, a learned sequence summary is
  noisier than the box arithmetic it replaces, and the plus-minus step cannot undo a noisier prior.
- **What helps is small and specific.** DARKO-style per-stat memories (comp) and a learned lineup-interaction
  correction (lineup_res, better in all 6 seasons) each shave 0.002–0.003, consistent with the interaction pilot,
  but neither closes the gap to DARKO on their own.
- **Ensembling is the real win.** DUNCAN-type and DARKO ratings make different errors; averaging them beats either.
  The live test already logs a DUNCAN-2 + DARKO blend.
- **DARKO caveat:** its history was downloaded in November 2026 and may have been recomputed after the fact
  (`darko_hindsight.py` exists but its result is not recorded), which would flatter darko_cal in every backtest.
- Exploratory: these seasons shaped DUNCAN-2 and spm_lpit_h; 9 arms were tested. Nothing here changes the frozen live
  model. Candidates for a pre-registered prospective test: spm_lpit_h + comp + lineup_res, blended with DARKO.
