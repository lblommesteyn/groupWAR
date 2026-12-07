# DUNCAN next, round 5: the places DARKO beats DUNCAN — protocol (recorded 2026-12-07, before any result)

Rules as DUNCAN_NEXT4.md, MODEL_LINEAGE.md and AUDIT.md:
- No game on or after 2026-11-27 is used.
- duncan-2 and its live series are unchanged.
- The 2022-26 test blocks are diagnostic only.
- Scoring is pregame (`nc.score_pregame` logic) and stint-level.
- Anything that passes becomes part of one new frozen version (duncan-3). It is scored prospectively as a live shadow,
  and on 2015-16 as a secondary check (that season was used once, FRESH1516.md, so it is no longer untouched).

Results go in `DUNCAN_NEXT5_RESULTS.md`; negative results are kept.

## Part A: diagnostics first (no pass/fail; they decide what Part B means)

Earlier write-ups made two claims that may come from older model versions, and one was later misstated:
- Movers: held-out slope about 0.6 for DUNCAN vs 1.0 for DARKO.
- Spread: slopes 0.6 to 0.8 overall.

A slope below 1 means the ratings are too spread out (too extreme), not too bunched. The later transaction-time mover
evaluation (`results/corrected/movers.json`) has duncan-2 at or above DARKO on mover stints. So we re-measure both on
duncan-2, point in time, on all 44 ms_bench blocks.

**A1. Calibration slopes.**
- For each model M (duncan-2 ratings saved by next_ref.py; DARKO o/d at the cutoff), on the test block's stints:
  weighted least squares (weight = possessions) of y (points per 100) on an intercept, the home flag and the raw rating
  sums of each player group G: P_M,G = Σ offense ratings − Σ defense ratings of the group's players on court.
  DUNCAN's defense ratings are on the "points allowed" scale, so its sign is handled accordingly.
- The slope β_M,G = 1 means group G's ratings are the right size. Below 1 means too extreme; above 1 means too timid.
- Partitions:
  - all players;
  - movers vs everyone else (mover = test-block team ≠ main team in the 120 days before the cutoff: a hindsight
    stratum for evaluation only);
  - high-usage (top 20% of rotation players by box usage per 36, FGA + 0.44 FTA + TOV, at the cutoff) vs the rest.

**A2. Who is right where they disagree.**
- On the same stints: y on an intercept, home, and, for each group, both models' rating sums together (P_D,G and
  P_K,G), each standardised by its model's player-level SD among rotation players.
- For group G, the DUNCAN weight share = β_D,G / (β_D,G + β_K,G). Above 0.5 means DUNCAN's view of these players
  predicts better.
- Groups:
  - high-usage vs the rest;
  - by disagreement: DUNCAN higher (standardised net gap > 0.5), DARKO higher (< −0.5), close.
- Block-cluster bootstrap (2,000 draws, seed 0) for every slope and share.

## Part B: candidate changes (each a change to duncan-2, refit at each block's validation and test cutoff)

- **M1. Player × team deviations** (movers). For every player, extra columns δ(player, team) on his offense rows and
  on his defense rows, with penalty P on top of the usual λ. A rating learned with one team's teammates and scheme can
  then partly stay with that team.
  - Prediction for a stint or game uses θ + δ for the team he plays for; δ is 0 for a team he has no rows with.
  - The mover pull is kept.
  - P ∈ {3,000, 10,000}.
- **S1. Less shrinkage for players with more minutes.** Column penalty λ / (1 + m/M), where m = the player's decayed
  box minutes at the cutoff. M ∈ {1,000, 3,000}.
- **S2. Global shrinkage** (the "too spread" direction). λ ∈ {6,000, 10,000} (duncan-2: 3,000; λ was chosen on
  game log loss in the realised harness).
- **B1. Draft and physical prior.** The SPM prior's second stage on bio features (age, height, weight, wingspan, draft
  pick, years since draft, each also weighted toward low-minute players), as `ms_spm` arm spm_bio. Aimed at rookies and
  short histories.
- **H1. Longer history.** duncan-2 unchanged, but fit on stints from 2013-14 onward (2013-16 and 2016-19 fetched,
  scores rebuilt as FRESH1516 Amendment 1), box prior from game logs from 2013-14. The 44 blocks and their games are
  the same. Runs once the 2016-19 fetch is ready. If that fetch fails, H1 is reported as not run.

## Scoring (as NEXT4)

- **Primary screen:** held-out stint R² gain over duncan2 on the tuning blocks (2020-21, 2021-22), pooled, block
  bootstrap over the 15 tuning blocks.
- Each arm's value is chosen on tuning Δ stint R² and frozen in `results/next5/frozen.json` (committed before the
  test summary is printed).
- **Pass:** Holm-adjusted (over M1, S1, S2, B1, H1) p < 0.05 for Δ stint R² > 0, and pregame log loss on the tuning
  blocks ≤ duncan2's (point estimate).
- **Secondary:**
  - pregame log loss vs duncan2 and DARKO;
  - stint R² on the stratum each arm targets: rows with a mover (M1), rows with a player under 1,500 career box
    minutes at the cutoff (B1, H1), all rows (S1, S2);
  - the A1 slopes recomputed for each arm.
- **Diagnostic only:** the 29 test blocks.

## Not in this round

- **Our own minutes in place of DARKO's projected minutes:** already running live as `iggy-b2-shadow-1`
  (court-live HOLDOUT.md, IGGY_SHADOW.md). A retrospective test is not possible, because DARKO's past projected
  minutes were not archived.
- **Data checks:** engineering, not a model change. `stint_checks.py` runs after every stint build and stops on
  failure.
