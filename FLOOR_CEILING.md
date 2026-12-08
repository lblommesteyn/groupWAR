# Floor raisers vs ceiling raisers — protocol (recorded 2026-12-08, before any result)

## Question

Is a player's value constant, or does it depend on how good the players around him are?
- **Floor raiser:** adds more when his teammates are weak (substitutes for missing talent).
- **Ceiling raiser:** adds more when his teammates are strong (multiplies talent).

There are three parts:
- **(A)** Do player-specific slopes exist and repeat?
- **(B)** Is lineup talent convex or concave league-wide?
- **(C)** Which skills mark each type?

## Data

- Stints and blocks as LINEUP.md and ms_bench: 44 blocks in 2020-21 to 2025-26.
- duncan-2 ratings saved at each block's start (`results/next/duncan2_ratings`). Nothing is fit on the block being
  scored.
- One row per stint per side (offense, defense):
  - y = offense points per 100 possessions;
  - weight = offense possessions;
  - pred = Σ offense o + Σ defense d (points scale), from the block-start ratings;
  - home flag.

## Quality measures (block-start ratings)

- **Player net n = o − d.**
- For player p in a lineup: **Q_mates(p)** = the sum of the other four teammates' n.
- **Q_lineup** = the sum of all five teammates' n.
- Both are standardised over all rows.

## Part A: player slopes

- **Model**, on all 44 blocks' test stints:

  y = a + b·pred + c·home + Σ_{p on offense} s_p^O · z(Q_mates(p)) + Σ_{p on defense} s_p^D · z(Q_mates(p))

  The defense terms enter with the sign that lowers points when his teammates are strong. The model is weighted ridge
  on the s, with a, b and c unpenalised. λ is chosen by 5-fold game cross-validation on the tuning blocks from
  {300, 1000, 3000, 10000, 30000}.
- **Player slope** s_p = s_p^O − s_p^D (net, in points per 100 per SD of teammate quality).
  - Negative means floor raiser.
  - Positive means ceiling raiser.
- **Gate A (does the trait exist?):** split-half reliability of s_p. The model is refit separately on odd- and
  even-numbered games, and the correlation is taken over players with ≥ 3,000 possessions in each half. It must be
  ≥ 0.3, with a player bootstrap CI above 0.
  - Below that, player-level floor and ceiling are reported as not measurable at this sample, and Part C uses only
    Part B's population shape.
- **Held-out check:** 5-fold game cross-validation weighted squared error with and without the s terms (difference and
  CI).

## Part B: league-wide shape

- The same rows. **Model:** y = a + b·pred + c·home + γ_O · z(Q_off lineup)² + γ_D · z(Q_def lineup)².
- γ_O > 0 means offensive talent is convex (stars stack). γ_O < 0 means diminishing returns.
- CIs come from a block bootstrap (2,000 draws).
- **Secondary:** the same with the opponents' lineup quality interacted (z(Q_off) × z(Q_def)), i.e. does talent matter
  more against good opponents.

## Part C: skills (run only if Gate A passes)

- Player slopes (≥ 3,000 possessions overall) are regressed on standardised career-window box rates per 36: usage
  (FGA + 0.44 FTA + TOV), AST, TOV, 3PA, shrunk 3P%, FTA, OREB, DREB, BLK, STL, plus minutes-weighted net rating n.
- The coefficients and the partial R² of each skill are reported.
- For 2025-26 players, the tracking traits from DECISIONS (shot-vs-pass DQ, cut DQ, pass DQ) and respect are added as
  a secondary model.

## Not claimed

- Slopes are adjusted associations. Coaches choose lineups (strong mates often come with strong opponents), which the
  opponent term in pred and Part B's secondary only partly address.

**Implementation note (before results):** "a, b, c unpenalised" is done in two steps. y is first residualised on
[1, pred, home] by weighted least squares, then the slope terms are fit by ridge on that residual. The lineup sums
used for Q are the block-start duncan-2 ratings of the five on the floor.

## Results (2026-12-08; `results/floor_ceiling/summary.json`)

The data were 337,619 stint-sides across 44 blocks. λ chose the largest value in the grid (30,000), i.e. the most
shrinkage.

### Part A: player slopes are not measurable

- **Split-half reliability of net slopes: 0.08 (CI −0.02 to +0.17)**, over 490 players with ≥ 3,000 possessions in
  each half. Offense alone is 0.13 and defense alone 0.11. **Gate A fails.**
- Held-out, the slope terms change weighted MSE by −0.04 (CI −0.47 to +0.40) on a base of 4,190: nothing.
- The slope SD across players is 0.36 points per 100 per SD of teammate quality, shrunk heavily.
- The floor and ceiling lists (e.g. Franz Wagner and LaVine as "floor", Vassell and Nembhard as "ceiling") are noise
  by the gate and are not findings.
- Part C (skills of each type) was not run, as the protocol requires.

### Part B: the league-wide shape

Points per 100 per SD²:

| model | offensive talent² (γ_O) | defensive talent² (γ_D) | offense × defense quality |
|---|---|---|---|
| **protocol** | **−0.23 (−0.41, −0.05)** | −0.04 (−0.21, +0.12) | |
| + linear terms | −0.24 (−0.42, −0.06) | −0.04 (−0.22, +0.11) | |
| + opponent interaction | −0.12 (−0.29, +0.05) | +0.07 (−0.10, +0.23) | **−0.51 (−0.74, −0.28)** |

- **Offensive talent shows mild diminishing returns.** A lineup 2 SD above average scores about 0.9 points per 100
  fewer than additive.
- Most of that is explained by **who they play against**. The offense × defense term is clearly negative, with
  Q_D = the *defending* lineup's net quality.
  - A strong lineup against a weak one does *better* than additive, and evenly matched strong-vs-strong or
    weak-vs-weak does worse. Talent gaps compound.
  - With that term in, the offense's own concavity is no longer clear.
- The effects are small next to the stint-level noise.

---

# Part D: skill-implied floor vs ceiling — protocol (recorded 2026-12-08, before any Part D result)

## Idea

Free player slopes were noise (Part A). Instead, a player's slope is built from his skills: s_p = Σ_k γ_k · z_pk. The γ
are a few league-wide numbers, so they can be estimated, tested held-out, and read as "which skills make a floor or
ceiling raiser".

## Data and base

- The same rows as Parts A–B.
- **Base model** (weighted least squares), whose residual r is used: y on 1, pred, home, zQ_O, zQ_D, zQ_O², zQ_D²,
  zQ_O·zQ_D. Part B's opponent effects are removed first so they cannot pose as player skills.

## Skills (before each block)

- Box rates per 36 over regular-season games in the 3 seasons before the block's start: usage
  (FGA + 0.44 FTA + TOV), AST, TOV, 3PA, shrunk 3P% (k = 150), FTA, OREB, DREB, BLK, STL.
- They are standardised over players with ≥ 500 minutes in that window. Players under 500 minutes get 0 (the mean).

## Terms

- For each skill k:
  - X_k^O = Σ_{p on offense} z_pk · zQ_mates(p);
  - X_k^D = Σ_{p on defense} z_pk · zQ_mates(p).
- That gives 20 terms. They are fit by weighted least squares on r.
- **γ_k^O > 0:** that offensive skill is worth more with better teammates (ceiling).
- **γ_k^D < 0:** that skill on defense allows fewer points with better teammates (ceiling on defense).
- **Net ceiling direction of skill k** = γ_k^O − γ_k^D.

## Primary

- **Held-out:** 5-fold game cross-validation weighted squared error of r, with the 20 terms against without them.
- The CI is from a bootstrap over games of the per-game differences.
- **Pass** = CI entirely below 0 (the skill-implied slopes predict).

## Secondary

- Each γ with a block bootstrap (2,000 draws) 95% CI.
- **Predicted signs (stated now):**
  - ceiling (positive net): 3PA, 3P%, AST;
  - floor (negative net): usage, FTA;
  - no prediction for the rest.
- **Skill-implied slope for each player** = Σ_k (γ_k^O − γ_k^D) · z_pk at the latest block, in points per 100 per SD of
  teammate quality. The lists of the strongest floor and ceiling raisers are reported **only if the primary passes**.
- **Stability:** the correlation of the γ vectors fit separately on tuning and test seasons.

## Part D results (2026-12-08; `results/floor_ceiling/partD.json`)

- **Primary fails.** Held-out weighted MSE changes by −0.17 (CI −0.52 to +0.19) on a base of 4,190. The skill-implied
  slopes do not measurably predict held-out stints. By the protocol, no player lists are reported.
- **The pattern is stable, though.** The net γ vectors fit on tuning and on test seasons correlate 0.74 (0.23 for all
  20 terms separately).

Net γ (offense − defense), points per 100 per SD of skill per SD of teammate quality:

| skill | net (95% CI) | predicted |
|---|---|---|
| **usage** | **−0.38 (−0.75, −0.03)**, floor | floor ✅ |
| assists | +0.18 (−0.11, +0.48) | ceiling, direction ✅ |
| turnovers | −0.21 (−0.52, +0.14) | — |
| offensive rebounds | −0.19 (−0.46, +0.09) | — |
| 3PA | +0.12 (−0.15, +0.39) | ceiling, direction ✅ |
| 3P% | +0.04 (−0.12, +0.22) | ceiling, direction ✅ |
| FTA | +0.07 (−0.18, +0.32) | floor ✗ |
| DREB, BLK, STL | about 0 | — |

**Reading:**
- One skill clears its CI: **usage is a floor skill.** High-usage players add more when their teammates are weak and
  less when they are strong, which is diminishing returns on the ball.
- Passing and shooting lean towards ceiling (worth more with good teammates), as predicted, but are not established.
- Together the terms are too small to improve stint prediction, so floor and ceiling stay a lean, not a usable player
  label.

---

# Part E: tracking skills for floor vs ceiling (2025-26 pilot) — protocol (recorded 2026-12-08, before any Part E result)

**Why:** box skills are crude proxies. Tracking measures the likely mechanisms directly. This is a **pilot**: one
tracked season gives about a sixth of Part D's rows, so the claims are reserved for a rerun when 2026-27 tracking is
processed. BORIS roles are excluded at the user's request.

**Tracking traits (2025-26 tracked games, per player, each with its measured split-half reliability):**
- **gravity:** off-ball location-adjusted defensive lean (`results/epv/gravity.json`, `adj_off`; reliability 0.77);
- **shot_dq:** shot-vs-pass decision quality, fixed version as registered (reliability 0.89);
- **cut_dq:** cut-or-stay decision quality, learned values (0.81);
- **pass_dq:** pass-target decision quality, learned values (0.65);
- **respect:** residual coverage depth against him as a ball-screen handler (Part B / RESPECT model; 0.57), sign
  flipped so higher = more respected.

The per-player DQ means are taken from the same pipelines (`decisions_q.py`), with the per-decision tables now saved.
Players with fewer than 100 decisions of a type, or no trait, get 0 for it (the mean after standardising over players
who have it).

**Data:** the 2025-26 blocks of Parts A–D (b0 2025-11-20 to 2026-05-19), the same rows, base model and residual as
Part D. Traits are season-level, so they are measured partly over the same games as the stints. They are decision and
positioning traits, not outcomes, and this is stated as a limit.

**Model:** Part D's 10 box skills plus the 5 tracking traits, as offense and defense terms (30 terms), weighted least
squares on the base residual.

**Pilot primary:**
- **Held-out:** game 5-fold cross-validation, box + tracking terms against box terms only (difference and per-game
  bootstrap CI).
- **Pass** = CI below 0. A pass is reported as a pilot result only.

**Secondary:**
- Each tracking trait's net γ (offense − defense) with a game-bootstrap 95% CI.
- **Predicted directions:**
  - gravity → ceiling (+);
  - shot_dq, pass_dq → ceiling (+): better decisions fit good teammates;
  - cut_dq → ceiling (+);
  - respect → floor (−): defences key on a handler who carries a weak team.

## Part E results (pilot; 2026-12-08; `results/floor_ceiling/partE.json`)

- **Data:** 63,284 stint-sides in 2025-26. Players with each trait: gravity 326, shot_dq 214, cut_dq 524, pass_dq 380,
  respect 181.
- **Pilot primary fails.** Adding the tracking terms to the box terms changes held-out weighted MSE by −0.52
  (CI −1.93 to +0.94) on a base of 4,529.

Net γ, points per 100 per SD of trait per SD of teammate quality:

| trait | net (95% CI) | predicted | direction |
|---|---|---|---|
| gravity | −0.01 (−0.36, +0.31) | ceiling | none |
| shot_dq | −0.31 (−0.69, +0.12) | ceiling | opposite (floor) |
| cut_dq | +0.07 (−0.40, +0.50) | ceiling | same, tiny |
| pass_dq | −0.21 (−0.48, +0.07) | ceiling | opposite (floor) |
| respect | −0.12 (−0.51, +0.27) | floor | same |

- **Nothing is established.** Gravity, the most plausible ceiling skill, shows no lean at all.
- The two decision-quality traits lean *floor*, opposite to the prediction: players who pick the better option add
  slightly more with weak teammates.
- On the same 2025-26 rows the box terms are also inconclusive (usage −0.25, CI −1.07 to +0.58). One season is too
  little for these terms, as the protocol expected.
- The claim waits for the rerun with 2026-27 tracking.

## Correction to Part B's reading (2026-12-08; `results/floor_ceiling/partB2.json`)

**The Part B reading above ("talent gaps compound … a strong lineup against a weak one does better than additive") is
wrong.**
- Every stint contributes two rows (each team's offense). The offense × defense term β·z_A·z_B appears in both rows
  with the same value, so it **cancels in the scoring margin**. It changes how many points *both* teams score: fewer
  when strong meets strong or weak meets weak, more in mismatches. It does not change who outscores whom.
- Only the squared terms reach the margin: margin(A − B) − additive = (γ_O − γ_D)·(z_A² − z_B²).

| model | γ_O − γ_D | 95% block-bootstrap CI |
|---|---|---|
| protocol | −0.19 | −0.39 to +0.02 |
| + O × D term | −0.19 | −0.38 to +0.02 |

- **The margin-relevant curvature is not established.** It leans towards lineups far from average, strong or weak,
  doing slightly worse than additive. For a lineup 2 SD from average against an average one, that is about
  −0.75 points per 100.
- The "staggering stars is underrated" advice given earlier does not follow and is withdrawn.
