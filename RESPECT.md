# Does how a player is guarded predict his shooting better than his box score? — protocol (recorded 2026-12-07, before any result)

## Why

In PNR_COVERAGE Part B, a handler's "respect" was stable across halves of the season (split-half 0.57). Respect is how
much higher or deeper the screener's defender plays against him than his box skills predict. What his screens produce
was not stable (0.05). Respect is the league's scouting judgement, read from tracking. This tests whether that judgement
knows something about shooting that the box score does not yet show.

## Windows

- **Information:** regular season 2026-01-19 to 2026-03-31. Tracked screens give respect; box scores in the 365 days
  to 2026-03-31 give the baseline.
- **Outcome:** every game from 2026-04-01 to the end of 2025-26 (regular season, play-in, playoffs), from box scores.
- No game on or after 2026-11-27.

## Respect

- Part B's depth model (same big, same defending team; box skills from before 2026-01-19; context controls) is fit on
  information-window screens only.
- A player's respect = his mean residual depth, shrunk with k = 50 screens. Higher means dropped deeper (less respected).
- **Secondary respect:** the same for the on-ball defender's attachment at contact (residual attach_c, same model with
  attach_c as the target). Lower means guarded tighter (more respected).

## Players

- At least 50 screens as handler in the information window.
- At least 50 three-point attempts in the outcome window.

## Primary

- Outcome-window 3P%, regressed (weighted by outcome-window 3PA) on:
  - baseline: shrunk 3P% (k = 150 attempts at the league rate), 3PA per 36 and FT% (k = 50 attempts), all from the
    365 days to 2026-03-31;
  - plus respect.
- **Predicted sign: negative** (players dropped deeper shoot worse later).
- **Test:** the coefficient on respect, with a player bootstrap (2,000, seed 0) 95% CI. Pass if the CI is entirely
  below 0.
- **Also reported:** leave-one-out weighted squared error with and without respect (the gain and its bootstrap CI).

## Secondary

- Respect from attachment (predicted sign positive: looser now, worse shooting later).
- Outcome = the outcome window's tracked pull-up threes (touch ≥ 1.2 s before release), made minus expected (xFG),
  for players with ≥ 30 such attempts. This is only from tracked games.
- The same primary test, with the outcome restricted to regular season and play-in.

## Not claimed

- A coefficient that passes means the league's coverage carried information that box shooting did not. It does not
  show why: it could be scouting, injury knowledge, or shot types the box score mixes together.
- One season; the outcome window is about 2.5 months.

## Results (2026-12-08; `results/pnr_cov/respect.json`)

There are 56 players with ≥ 50 information-window screens and ≥ 50 outcome-window 3PA.

| respect measure | later 3P%, percentage points per SD of respect | 95% CI | held-out error change |
|---|---|---|---|
| **depth (primary)** | **−0.9** | −2.5 to +0.6 | +0.00004 (−0.00019 to +0.00031) |
| attachment | −1.3 | −2.7 to +0.1 | −0.00008 (−0.00047 to +0.00032) |

- **The primary fails:** the CI spans 0. The sign is the predicted one: players dropped deeper than their box
  shooting predicts shot about 1 point worse from three afterwards.
- **Attachment:** the protocol's stated sign ("positive") was a mistake in writing. A looser on-ball defender is less
  respect, which predicts *worse* later shooting, a negative coefficient, the same logic as depth. The estimate is
  −1.3, consistent with the logical direction, but its CI spans 0. This is recorded as the error it is, not as a pass.
- **Pull-up made minus expected (22 players):** −1.1 per SD, CI −5.8 to +2.5.
- **Regular season and play-in only:** 5 players qualify (the regular season ended 12 April), so this test is not
  informative.
- **Reading:** both coverage measures lean the right way by about 1 point of 3P% per SD, with 56 players and 2.5
  months of outcome. Not established.

---

## Test 2: 2025-26 respect → 2026-27 shooting — protocol (recorded 2026-12-08, before any Test 2 result)

- **Respect:** the same model and shrinkage as above, fit on all 2025-26 regular-season tracked screens
  (2026-01-19 to 2026-04-12).
- **Baseline:** box-score shooting over the 2025-26 regular season (shrunk 3P%, 3PA per 36, shrunk FT%; the same
  shrinkage).
- **Outcome:** 3P% in 2026-27 games from 2026-10-20 to 2026-11-26 (before the holdout date), weighted by 3PA.
- **Players:** ≥ 50 screens as handler in 2025-26 and ≥ 40 3PA in the outcome window.
- **Primary:** the depth-respect coefficient. The predicted sign is negative. Pass if the player-bootstrap CI is
  entirely below 0.
- **Secondary:** attachment respect, also predicted **negative** (looser = less respect = worse later shooting);
  leave-one-out error change.
- The new season gives the box score a full season of the player's shooting, so this is a harder test than Test 1.

## Test 2 results (2026-12-08; `results/pnr_cov/respect_test2.json`)

120 players.

| respect | 2026-27 3P%, percentage points per SD | 95% CI | held-out error change |
|---|---|---|---|
| **depth (primary)** | **−0.48** | −1.5 to +0.6 | +0.00003 (−0.00007 to +0.00013) |
| attachment | −0.40 | −1.4 to +0.6 | +0.00003 (−0.00004 to +0.00010) |

- **Fails.** The sign is right again, but the estimate is half Test 1's and does not improve held-out prediction.
- **Both tests together:** how a player is guarded carries at most about 1 point of 3P% per SD beyond a full season of
  box-score shooting, and probably less. The league's coverage judgement looks mostly like what the box score already
  says.
