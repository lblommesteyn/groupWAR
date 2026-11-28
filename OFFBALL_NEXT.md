# Before a Bayesian HELP: what existing tracking adds, holder errors, decision-time leakage, a cost-aware design

Development data only (2025-26 archive, regular season, P1 2026-01-19 – 02-28, P2 03-01 – 03-22, P3 03-23 –
04-12). All of it was already used to build holes, EPV, gravity, BOWEN, NAV and CUT/HELP, and P3 has now served as a
test window three times; results are retrospective development evidence. DUNCAN-2, live forecasts and 2026-27 data
are untouched. Automated checks only.

## 1. What existing tracking adds beyond stats and context (protocol frozen before running)

Question: do the tracking features we already compute per game improve prediction of later lineup results beyond
box statistics, DARKO and context?

- **Unit:** stints (constant ten-man lineups, player_games.pkl). Target: 100 × (home points − away points) /
  possessions, weighted by possessions. P3 stints are the test set.
- **Player features** from earlier games only (window W; DARKO = last value dated before W ends):
  - A (stats + role/context): DARKO o_dpm, d_dpm; box per 36: pts, ast, oreb, dreb, stl, blk, tov, fg3a, fta, pf;
    minutes per game.
  - Tracking groups (existing per-game outputs, summed over W):
    event (tracking_metrics.py): per 36 touches, passes, drives, screens, cuts, help_n; ratios pot_ast_x/passes,
    lost_pass/passes, hold_s/touches, cut_fed/cuts, help_move/help_n, beaten per 36, co_res/co_n, crash/crash_opp,
    collapse/drives_full, drive_kick/drives;
    holes (holes_metrics.py): h_open, h_reach, h_hat per off frame; h_cover per def frame; h_onball_A per on-ball
    frame; h_hold_A per hold frame;
    gravity (epv_gravity.py): off-ball grav per moment;
    offball credit (epv_offball.py): ob_off, ob_def per moment;
    onball credit (epv_credit.py): move, finish per offensive possession.
  - Every rate is shrunk toward the window's minutes-weighted league mean with weight m / (m + 300), m = the
    player's minutes in W (same rule for box and tracking). Players absent from W get the league mean.
- **Stint design:** each feature enters as (sum over the home five) − (sum over the away five); intercept = home
  court. Ridge on standardized features; scaler and penalty ({1, 10, 100, 1,000, 10,000}, 5 game-fold CV, weighted)
  fit on training rows only. Fit on P2 stints with W = P1; test on P3 stints with W = P1+P2.
- **Comparisons:** A; A + each tracking group; A + all tracking groups (B). Primary: B vs A.
  ΔMSE (possession-weighted) on P3, paired bootstrap over P3 games (2,000, seed 0). Minimum useful: −0.1% of
  MSE(A), upper CI < 0. Secondary: game level (sum over a game's tracked stints of predicted per-100 × poss / 100
  vs actual margin of those stints).
- **Negative control preserving team and role:** B with every tracking feature vector swapped between players of
  the same team and minutes-per-game tercile (W), 20 permutations; B must beat the control mean.
- Prior context (not re-tested): metrics2 found tracking style metrics stable (split-half 0.8–0.96) and a
  tracking prior helping a game-winner harness, while off-ball credit and gravity hurt the anchored rating model.
