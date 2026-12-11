# EPV v3 as the plus-minus target: protocol (recorded 2026-12-11, before any result)

## Why

With one or two seasons, the noise in the stint target limits every rating. duncan-2's target is points per 100
with half of the three-point and free-throw luck removed. EPV v3 values each possession by its expected points:
it is identity-blind, removes shot luck through its luck-free training label, and is cross-fit by game. Swapping in
an EPV target on tracked stints removes more noise: shot-making on twos, turnover and rebound bounces. An EPV v1
target failed in November (rolling_epv.py), but v1 was a much weaker value model. This tests v3.

## Design (fixed now)

- **Data:** NData stints (2020-21 to 2025-26). Tracked window: 2025-26 games with EPV v3 (January to June 2026,
  `results/epv/out3/epv3_cf.npz`, cross-fit by game, so no game's EPV comes from a model trained on it).
- **Possession value:** EPV at the last sample where the offense holds the ball (as rolling_epv.py), calibrated by
  one line fit of possession points on EPV over all non-kind-2 samples. Possessions are mapped to stint sides by
  game and the two five-man units.
- **Arms**, each one ridge exactly as duncan-2 (λ 3000, one-year half-life, mover pull, intercept columns):
  - **L (reference):** duncan-2's target (luck_target α 0.5) on every row.
  - **E:** on stint sides where tracked possessions cover ≥ 60% of the side's possessions, 100 × mean calibrated EPV;
    elsewhere the L target.
- **Prior:** the box SPM prior at 2026-01-01 (before the tracked window), the same for both arms, so no held-out
  outcome reaches the prior.
- **Evaluation:** 5 folds of the tracked games, assigned by game.
  - For each fold, fit both arms on all rows before 2026-07-01 except the fold's games (row weight 0), decay from
    2026-07-01.
  - Predict the fold's stint sides. The outcome is always the actual points per 100.
  - A linear calibration (prediction, home) is fit on the training tracked rows and applied to the fold.

## Primary

Δ stint R² ×10⁻³ (E − L) on all held-out tracked stint sides, with a game-cluster bootstrap CI. Pass if the CI is
above 0.

**Secondary:**
- the same with the outcome replaced by the luck target (whether E predicts the less noisy outcome better);
- the rating scale: SD of net ratings in each arm;
- the share of tracked stint sides covered.

## Not claimed

- This is a stint-level cross-validation inside the tracked half-season, not pregame forecasting. Every NData block
  that could test it pregame is a diagnostic test block, so a pass makes a candidate for a 2026-27 live shadow,
  scored on games after 2026-11-27 only. DUNCAN-2 is not changed.
- The EPV models were trained on other 2025-26 games, including later ones, so they know the league's shot values
  for the whole half-season. That is position value, not team or player information, and it is the same for every
  fold.

## Results

To be added below this line after the run, without changing anything above.

## Results (2026-12-11, after the protocol above; `results/epv_target/summary.json`)

636 tracked games and 37,197 tracked stint sides; 79% are covered by tracked possessions and take the EPV target in
arm E.

| outcome | R² L (duncan-2 target) | R² E (EPV target) | Δ ×10⁻³ (E − L) | 95% CI |
|---|---|---|---|---|
| **actual points (primary)** | 0.0082 | 0.0065 | **−1.69** | −2.78 to −0.56 |
| luck target | 0.0091 | 0.0081 | −1.01 | −2.38 to +0.28 |

**E fails, in the wrong direction.** Ratings fit to EPV predict held-out stints worse than duncan-2's target, by
about a fifth of the small R² there is to explain. They are also more compressed: the SD of net ratings is 1.65
against 1.95.

**Reading.**
- EPV is identity-blind: it values a possession by what an average player does from that spot. Fitting ratings to
  it removes luck, but it also removes the part of a player's value that is his own shot-making and finishing beyond
  the average for those spots.
- That part is real skill, not noise. A shooter who makes more than the average from his spots is underrated by
  an EPV target, and held-out points show it.
- The same reason explains why the EPV v1 target failed. A better value model does not fix it, because the problem
  is the identity-blindness, not the accuracy.
- An identity-aware EPV (the shooter's own make rates in the value) would be a different test and is not run here.
  DUNCAN-2 is unchanged.
