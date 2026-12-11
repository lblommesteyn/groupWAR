# DUNCAN usage crowding: protocol (recorded 2026-12-10, before any result)

## Why

FLOOR_CEILING Part D found one skill whose interaction with lineup quality clears zero: usage, a floor skill
(γ_net −0.38 pts/100, CI −0.75 to −0.03). High-usage players add less next to other good players, which is
diminishing returns on the ball. duncan-2 is additive, so it cannot represent that. This tests one learned crowding
term, fit jointly with the ratings on stints from 2013-14 on (the H1 data), and scores it pregame.

## Model (fixed now)

- u_p = z-scored usage per 36 ((FGA + 0.44 FTA + TOV) × 36 / min) over the three seasons before the cut, players with
  ≥ 500 minutes (floor_ceiling.block_skills, exactly as Part D); others 0.
- For each stint row, offense five O: C = Σ_{i<j ∈ O} u_i u_j (pairwise usage overlap).
- **U1**: duncan-2's ridge with C as one extra column, penalty 1 (effectively unpenalised), fit jointly with the
  ratings; mover pull unchanged. Row prediction = duncan-2 prediction + e · C.
- Pregame: expected overlap per team from ms_fit.Pregame minute shares s (Σ s = 5),
  E[C] = ((Σ s u)² − Σ s² u²) / 2; margin += e (E[C_home] − E[C_away]).
- Reference: duncan-2 fit on the same H1 data in the same run (so both use 2013-14 onward).

## Harness and primary

next5 harness, 44 blocks; tuning blocks 2020-22 decide, test blocks diagnostic. U1 passes if on tuning blocks
Δ stint R² vs the reference > 0 with block-bootstrap p < 0.05 and Δ pregame log loss ≤ 0 (point estimate).
One arm, no Holm. **Expected sign of e: negative** (overlap costs points). A positive e that passes is reported
as such but contradicts Part D, so it would need a replication before any shadow.

**Secondary:** e per block (its sign and stability across the 44 fits); the high-usage stratum (rows with ≥ 2
players at u > 1).

## Not claimed

Part D's skill interactions did not improve held-out stint prediction (−0.17, CI −0.52 to +0.19), so a null here
is the likely outcome and will be reported as such. A pass makes a live-shadow candidate; DUNCAN-2 stays frozen.

## Results

To be added below this line after the run, without changing anything above.
