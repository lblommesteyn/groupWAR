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
