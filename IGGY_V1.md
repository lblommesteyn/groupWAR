# IGGY v1: roster changes in both directions (protocol, recorded 2026-11-29 before any v1 result)

Development benchmark only. DUNCAN-2, live forecasts, the IGGY shadow (`IGGY_SHADOW.md`) and every reserved holdout
(games from 2026-11-27) are untouched. Code: `iggy_v1.py` (PC: needs the stint files). Output `results/iggy_v1/`.

## Question

IGGY's goal is "old roster + new roster → new rotation". v0 only handled losing players, and only from game 11 of a
season. v1 asks three things:
1. **Gains:** can we predict minutes when players *arrive* (trades, signings, returns from long absences) and at the
   start of a season (old roster → new roster)? v0 gives an arrival no minutes at all.
2. **Substitutes:** the v0 examples show coaches give a missing starter's minutes mostly to his like-for-like backup
   (Ware for Adebayo, Drummond for Embiid), while v0 spreads them thinly. Does a hand-built "who backs up whom"
   signal fix that?
3. **Learned pairs (Zoo-style):** does a pairwise network (same small network on every teammate pair, pooled, so order
   independent) beat the hand-built pair features? (Same question as INTERACT section 8, for rotations.)

## Data and scenario

Unit: (game, team), regular season, games before 2026-11-27. **Scenario input** (as v0): who is out and who is in.
- Candidates: v0 candidates (played for the team in the previous 30 days) **plus** anyone who plays for the team in the
  game without having played for it in the previous 30 days. The second group is known to play (it comes from realised
  participation, like v0's absent set); this is conditional evaluation, not a pregame forecast.
- **Arrival:** no game for this team in the previous 365 days (trade, signing, call-up). **Returner:** played for this
  team in the previous 365 days but not the previous 30. Each counts as such for his first 10 games back/with the team.
- **Season opener window:** a team's first 10 games of a season (v0 skipped them). Base minutes come from the player's
  last 10 games for this team in the previous season when he has them; everyone else is an arrival.
- Target: minutes rescaled to 240 (as v0); projection onto the feasible set as v0 (cap min(44, max(base, 10) + 14)).

## Features

- **V0 features** (frozen B2 recipe): base, availability, start rate, rank, absent minutes, number absent, own past
  response when the absent teammate was out.
- **Node additions (P1):** arrival / returner / opener flags; games with the team since arrival or return; minutes per
  game over his last 10 games anywhere (previous team included); his previous-team rank; minutes per game last season.
- **Hand-built pair features (P2):** from the stints, each pair's shared minutes over the team's previous 10 games
  relative to independence (`sub_ij` = 1 − shared_ij / expected_ij, high = they rarely play together = substitutes);
  box-role similarity of i and j (v0's per-36 vectors). Pooled into node features: absent teammates' base minutes
  weighted by `sub_ij`, by role similarity, and by both; the maximum `sub_ij` to any absent teammate; the same three
  for arrivals (minutes an arrival is likely to take from i).

## Arms

| Arm | Model | Features |
|---|---|---|
| V0 | gradient boosting, v0 hyperparameters | V0 features (arrivals and openers get base 0 or last season's base, as defined above) |
| P1 | same | V0 + node additions |
| P2 | same | P1 + pooled hand-built pair features |
| Z | pairwise set network (torch): node MLP + pair MLP on [node_i, node_j, pair_ij] shared across all pairs, summed / maxed over teammates j, output MLP; L1 loss; trained ≤ 2024, epochs chosen on 2025 | P1 node features + raw pair features (sub_ij, role similarity, j absent, j arrival, j's base, i's past response to j's absence) |

All arms: train seasons ≤ 2024 (end years), validate 2025, test 2026 and 2027 (to 2026-11-26). Season over season:
no test-season game is used for fitting.

## Comparisons (fixed now)

Metric: minutes MAE per non-absent candidate, test seasons, paired team-game bootstrap (2,000 draws, seed 0), 95% CI.
Strata: (a) one rotation absence, (b) two or more, (c) team-games with an in-season arrival or returner (all players),
(d) the arrival/returner rows themselves, (e) season opener window.
1. **Gains fixed:** P1 − V0 on (c), (d), (e).
2. **Substitutes:** P2 − P1 on (a) and (b).
3. **Learned pairs:** Z − P2 on (a)–(e).
An arm "improves" a stratum only if its MAE difference has CI upper bound < 0. Secondary (not decisive): concentration
(share of freed minutes taken by the actual top gainer vs the predicted share; rank correlation of predicted and
actual gains in absence games), team-game total absolute error, per-season results.

## Limitations

- Conditional on realised participation (who is out and who is in), as v0; not an end-to-end pregame forecast. The
  pregame version is `AVAIL_BENCH.md` (separate, not run here).
- The 2026 and 2027 test seasons were already used for v0's absence results, so strata (a)–(b) are re-used test data;
  (c)–(e) are new. Everything here is exploratory development work.
- Arrival rows are known to play (> 0 minutes), which flatters every arm equally on stratum (d).
