## C2. Surprise-absence benchmark

Test-block regular-season games 2022-23 to 2025-26. A surprise absence is a player with at least 24 minutes in each of
his team's previous 3 games (the last within 4 days) who has no minutes in this game and is still with the team. Games
with at least one: 1179 (1557 absences; 71 candidates excluded as moves: 70 whose next appearance was for another team, 1 with a trade or waiver in between). Expected margins use
each team's previous-3-game minutes shares, with and without the absent players, ratings at the block's b0. D is the
predicted cost of the absence (with minus without, toward the team missing the player). Slope is the regression of the
realised shortfall (with-margin minus final margin) on D: 1 means the model values the absent players right, below 1
that it overvalues them, above 1 that it undervalues them. MSE difference is DUNCAN minus DARKO for final margin minus
the without-margin (negative favours DUNCAN), paired game bootstrap, 2,000 draws.

| set | games | DUNCAN slope [95% CI] | DARKO slope [95% CI] | DUNCAN mean D | DARKO mean D | MSE diff [95% CI] |
|---|---|---|---|---|---|---|
| all | 1179 | 1.15 [0.69, 1.63] | 1.01 [0.52, 1.50] | 0.75 | 0.93 | -4.00 [-7.95, -0.06] |
| top 50 by minutes | 459 | 1.50 [0.79, 2.22] | 1.14 [0.40, 1.86] | 1.18 | 1.44 | -6.78 [-13.16, -0.34] |
| placebo (player played) | 1179 | -0.02 [-0.62, 0.55] | -0.14 [-0.74, 0.48] | 0.30 | 0.39 | -7.37 [-11.04, -3.33] |
| season 2023 | 269 | 0.47 [-0.44, 1.42] | 0.32 [-0.58, 1.29] | 0.95 | 1.14 | 5.00 [-3.79, 13.71] |
| season 2024 | 296 | 1.44 [0.51, 2.35] | 1.33 [0.36, 2.28] | 0.69 | 0.89 | -6.84 [-15.50, 1.96] |
| season 2025 | 324 | 1.25 [0.36, 2.13] | 1.60 [0.74, 2.48] | 0.78 | 0.93 | -3.02 [-9.20, 3.55] |
| season 2026 | 290 | 1.53 [0.37, 2.78] | 0.81 [-0.40, 2.00] | 0.59 | 0.78 | -10.57 [-18.84, -2.22] |

| set | DUNCAN MSE without | DARKO MSE without | DUNCAN MSE with | DARKO MSE with | MSE diff, same home edge [95% CI] |
|---|---|---|---|---|---|
| all | 197.00 | 201.00 | 203.23 | 206.58 | -4.09 [-7.98, -0.25] |
| top 50 by minutes | 194.64 | 201.41 | 207.08 | 210.64 | -6.06 [-12.32, 0.25] |
| placebo (player played) | 195.36 | 202.73 | 193.85 | 201.20 | -6.46 [-10.00, -2.80] |
| season 2023 | 181.78 | 176.77 | 184.84 | 179.67 | 0.40 [-7.78, 8.21] |
| season 2024 | 206.31 | 213.15 | 214.15 | 220.67 | -5.88 [-14.21, 2.51] |
| season 2025 | 194.49 | 197.50 | 200.23 | 204.55 | -1.50 [-7.56, 4.85] |
| season 2026 | 204.42 | 214.99 | 212.48 | 219.41 | -9.34 [-17.47, -0.90] |

### Interpretation

Both models value absent players about right on average. The slope of the realised shortfall on the predicted cost is
1.15 for DUNCAN and 1.01 for DARKO, and both 95% intervals (about 0.5 to 1.6) contain 1 and overlap almost entirely,
so this test cannot tell the two apart on how much a missing player matters. The placebo behaves as it should: when
the same kind of player did play, the cost either model would have assigned him does not predict the result (slopes
-0.02 and -0.14, both intervals around 0).

DARKO assigns larger costs to absences (mean 0.93 points against 0.75 for DUNCAN; absent players' mean net rating 1.25
under DARKO, 1.62 under DUNCAN, but DUNCAN's ratings of their replacements are also higher). Neither model overvalues
stars: for absences of top-50-minutes players the slopes are 1.50 (DUNCAN) and 1.14 (DARKO), above 1 for both, with
intervals that still include 1. If anything both models undervalue the loss of a heavy-minutes player, DUNCAN
slightly more, but the evidence for that is weak.

DUNCAN's expected margin after removing the absent players has lower squared error than DARKO's (-4.0, CI -8.0 to
-0.1; -6.8 for top-50 absences, CI -13.2 to -0.3; similar with the same home edge for both models). This is not
specific to absences: on the placebo games DUNCAN's advantage is as large or larger (-7.4), and the season-by-season
differences vary in sign. The gain from accounting for the absence (MSE with minus MSE without) is 6.2 for DUNCAN and
5.6 for DARKO, close to each other. So the lower error is DUNCAN's general margin advantage carried over, not a better
read of missing players. The intercepts (about 0.7 to 0.8 points) appear in the placebo too, so they reflect a general
offset of these share-weighted margins rather than an extra absence effect.
