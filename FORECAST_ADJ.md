# Wiring the star-absence findings into pregame forecasts: protocol (recorded 2026-12-11, before any result)

## Why

STAR_ABSENCE found two effects, robust to tanking and opponent strength:
- **S2:** a team whose star sits plays about 0.5 pts/100 worse than its remaining players' ratings add up to.
- **P2c:** teammates whose skills resemble the star's step up more.

The pregame forecast uses additive ratings, so it uses neither. Both are known before tip-off, because the
pregame harness's minute shares only include players who play.

## Arms (pregame margin in the next5 harness; the logistic map is refit on each block's validation games)

- **R0:** duncan-2 pregame margin (reference).
- **R1, depleted penalty:** margin − c × [home star out] + c × [away star out].
- **R2, role vacancy:** for each team with its star out, add β × (V − V̄).
  - V is the share-weighted mean box-score similarity to the star of the players who play:
    Σ (share/5) × cosine(skill z, star skill z). Players with no box history count as 0.
  - V̄ is the mean of V over star-out team-games in the tuning seasons.
- **R3:** R1 + R2.

c and β are estimated once, from tuning-season (2020-21, 2021-22) STAR_ABSENCE rows only, with the same
definitions:
- c = −(S2 difference) on the tuning seasons;
- β = P2c's similarity coefficient on the tuning seasons, rescaled from the player to the team (×1, since V is
  a weighted mean of player similarities).

The star, the star-out flag and the skills are as STAR_ABSENCE Part 1.

## Primary

On tuning blocks, Δ pregame log loss vs R0 below 0 with a block-bootstrap CI below 0, Holm across R1–R3. The CI
must exclude 0 for a pass. c and β are fit on these seasons, so the tuning gain is in-sample for two parameters.
The test blocks (2022-26) are therefore reported next to it as the out-of-sample check. A pass needs the test-block
point estimate ≤ 0 as well. A pass makes a live-shadow candidate. DUNCAN-2 is not changed.

## Not claimed

- Star-out games are about 14% of team-games, so the effect on overall log loss is diluted. Log loss is also
  reported on star-out games only.
- Speed-decline availability (TRACK_CLIMB A) is not in this test: the harness knows who plays. It belongs in the
  availability benchmark (AVAIL_BENCH) and is queued separately.

## Results

To be added below this line after the run, without changing anything above.

## Results (2026-12-11, after the protocol above, d7c0224; `results/forecast_adj/summary.json`)

The parameters were estimated on the tuning seasons only:
- c = 0.61 pts/100;
- β = 0.27 per unit of team similarity;
- V̄ = −0.04.

| arm | tuning Δ log loss (CI) | Holm p | tuning, star-out games only | test Δ log loss | test, star-out games only |
|---|---|---|---|---|---|
| R1 depleted penalty | −0.00036 (−0.00090, +0.00048) | 0.57 | −0.0014 (410 games) | −0.000004 | −0.0002 (1,149 games) |
| R2 role vacancy | −0.00005 (−0.00009, −0.00001) | 0.036 | −0.0002 | +0.0000003 | −0.00001 |
| R3 both | −0.00040 (−0.00094, +0.00041) | 0.57 | −0.0016 | −0.000004 | −0.0002 |

**No arm passes.**
- R2 clears the tuning bar, but by an amount too small to matter: −0.00005 log loss. It is level on the test
  blocks (+0.0000003 > 0), which fails the pre-registered out-of-sample condition.
- R1 and R3 lean the right way on star-out games in both periods (−0.0014 and −0.0002), but their CIs include 0.

**Reading.** The star-absence effects are real at the stint level, but at about 0.5 pts/100 on roughly 14% of
games they are too small to move pregame win probabilities measurably. The forecast is unchanged; the findings
stay descriptive.
