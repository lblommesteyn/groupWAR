# DUNCAN: Daily-Updated, Noise-Cancelled Adjusted Net
## A box-prior plus-minus rating that ties DARKO, and the many additions that did not help

*First draft, 2026-11-30. For rewriting. Authors: Luke Blommesteyn, Jaden Majumdar. [JADEN: author order,
affiliations, and whether you want to be a co-author on this one or only on IGGY.] LaTeX version in `tex/`; figure
data in `tex/data/`, derived from saved results by `scripts/make_data.py`.*

## Abstract

DUNCAN (Daily-Updated, Noise-Cancelled Adjusted Net) is an NBA player rating in points per 100 possessions, split into
offense and defense. It is a ridge regression on stint outcomes, refit every day from data before that day, with three
ingredients: a box-score prior relearned at each cutoff, a target from which half of the three-point and free-throw
shooting luck has been removed, and a one-year recency half-life. We compare it with DARKO on 6,057 games over six
seasons (2020-21 to 2025-26), both calibrated identically and scored from the realised stints of each game. DUNCAN
ties DARKO on win log loss (0.6178 vs 0.6143; block-bootstrap 95% interval of the difference −0.0014 to +0.0081) and
beats it on correlation with the final margin (0.438 vs 0.417; +0.009 to +0.031) and on held-out stint prediction.
Most of what we added on top did not help: a full-covariance Kalman filter, physical and draft priors, a shot-quality
luck target, lineup-fit terms, sequence-model priors, and about a dozen ways of using two seasons of player tracking
(about 900 games). The tracking signal that looked real on development blocks was matched by a box-score proxy and then
failed a pre-declared test on six seasons. The averaged logits of DUNCAN and DARKO beat DARKO alone (−0.0029, CI
−0.0053 to −0.0004), found post hoc. A pregame version is level with DARKO. All of these backtests reused the same
seasons for many choices and are exploratory. The confirmatory test is prospective: since 27 November 2026 both models
forecast every game before tip-off with independently timestamped receipts, under a protocol written before the first
forecast; it has scored 17 games so far and says nothing yet. A second registered test, of a tracking-informed
adjustment for players who change teams, will be judged at the 2027 trade deadline.

## 1. Introduction

Public NBA player ratings have converged on one recipe: regress points scored on who was on the floor, and shrink each
player toward what his box score says he should be. RAPM, EPM, LEBRON, RAPTOR and DARKO differ in the prior, the target,
the time weighting and the bookkeeping. They publish much less about how each choice matters out of sample, or about
the changes that did not work.

This paper describes DUNCAN and tests it against DARKO. We chose DARKO as the bar because it is updated daily, point in
time by design, and its full player histories can be downloaded, so it can be scored on exactly our games and
calibration. The question was whether a small team with two seasons of tracking data DARKO does not use could beat it.
Not by itself: a carefully built box-prior plus-minus model ties DARKO on game outcomes and beats it on margins and
stints, tracking adds nothing measurable as a rating input, and the clearest gain comes from averaging the two systems.

Contributions:
- A documented, point-in-time box-prior plus-minus rating (Section 4).
- A six-season head-to-head with DARKO, ingredients ablated one by one, given-lineup and pregame results kept apart (5.1-5.3).
- Negative results: state-space ratings, physical priors, shot-quality targets, lineup fit, sequence-model priors and
  tracking inputs do not improve the rating at this data size (5.4, 5.6).
- A public prospective test with receipted forecasts, and a registered mover test (5.5, 5.10).

## 2. Related work

See `tex/related.tex` (all references checked 2026-11-30): adjusted plus-minus (Rosenbaum 2004; Sill 2010; ridge,
Hoerl & Kennard 1970; Engelmann 2017; Terner & Franks 2021; Deshpande & Jensen 2016), box priors (BPM, Myers;
EPM, Snarr; LEBRON, BBall Index; RAPTOR, Silver 2019), time-varying ratings (DARKO, Medvedovsky & Patton: per-stat
exponential decay plus a modified Kalman filter; Glickman & Stern 1998; Kalman 1960), from ratings to forecasts
(FiveThirtyEight, Paine 2018; forecast combination, Bates & Granger 1969, Clemen 1989), evaluation (Gneiting &
Raftery 2007; block bootstrap, Künsch 1989; Gelman & Loken 2014; Nosek et al. 2018).

## 3. Data and evaluation

**Stints.** Same ten players on the floor; two rows per stint (each team on offense), target = points per 100
possessions, weight = possessions. Backtest data: 470,894 rows, 8,333 games, 1,171 players, regular season and
playoffs, through 2025-26. [CHECK: first season of the stint files; gamelogs start 2019-20.] [CHECK: stint/final-score
reconciliation was shown for the 2025-26 RAPM baseline; confirm for all seasons.] Live adds 2026-27.

**Box scores.** Minutes and eleven counting stats per player-game, only games before each cutoff.

**DARKO.** Point-in-time offense/defense DPM for all 1,171 players from darko.app histories (downloaded 2026-11-23);
latest value before the block start. See 5.9 on whether these are as published.

**Harness.** 44 rolling 30-day blocks, 2020-21 to 2025-26, 6,057 games. Per block: fit before b0 − 30 d, calibrate a
one-feature logistic on the 30 validation days (DUNCAN-1 also picks λ there), refit before b0, predict the block.
DARKO gets the same calibration. Metrics: win log loss (primary), AUC, margin correlation.

**Given lineups, not pregame.** Each test game is predicted from its realised stints. Fair between ratings, not a
forecast. Pregame variants in 5.8; the live test is pregame.

**Stint prediction.** Held-out R² of points per 100 on test stints (linear map fit on validation stints). Tiny for every
model; only differences matter. Shrinkage trades the two metrics against each other (5.5).

**Intervals.** Paired game bootstrap (2,000, seed 0), 95%; block bootstrap for the headline. Neither accounts for model
selection on these games. "Tie" = interval includes zero (inconclusive, not equivalent).

**Re-use and registration.** The six seasons shaped every development choice; all backtests are exploratory.

**Table 1. Registration and results order (commit times, 2026).**

| Analysis | Protocol | Results | Decisive comparison |
|---|---|---|---|
| 6-season benchmark, DARKO components | — (exploratory) | 24 Nov 02:07 | stint models vs DARKO |
| Box prior, luck target, stint R² (DUNCAN-1) | — | 24 Nov 02:38 | arm vs DARKO |
| Kalman, bio, shot quality, lineup fit | — | 24 Nov 18:05 | arm vs DUNCAN-1 |
| DUNCAN-2 shrinkage and mover pull | — | 26 Nov 21:45 | grid on games and stints |
| Live head-to-head (court-live HOLDOUT.md) | 26 Nov 21:38 | running | DUNCAN-2 vs DARKO at season end |
| duncan-3 candidate | 27 Nov 01:40 (same minute as its development evidence) | 2027 deadline | gain over flat pull, CI > 0 |
| Tracking harness; 6-season defense test | in script headers, committed with results | 27 Nov 02:24 | stint R² CI > 0, LL not worse |
| Evidence audit, corrected reruns | — (post hoc) | 27 Nov 03:04 | |
| Rating ablation | 28 Nov 19:48 | 28 Nov 20:51 | arm vs "duncan2" (λ 10,000, k 0.7; not deployed) |
| DARKO as-published rescore | 30 Nov 17:11 | 30 Nov 18:34 | published vs recomputed DARKO |

## 4. The model

**Stint regression.** With o, d the offense and defense ratings, prior mean m, cutoff c:

θ̂ = argmin Σ_{s: t_s < c} w_s · 2^{−(c − t_s)/365} (ỹ_s − b₀ − b_h h_s − Σ_{O_s} o_j − Σ_{D_s} d_j)² + λ‖θ − m‖²

Intercepts effectively unpenalised; sparse least squares.

**Half-strength, point-in-time luck.** Luck component sd 63.4 vs raw target sd 104.0 (per 100 possessions).
ỹ_s = y_s − α·100·[3(3PM − Σ 3PA_j p̂3_j) + (FTM − Σ FTA_j p̂FT_j)]/poss, with p̂ from all attempts before the cutoff
shrunk to league (0.360, 0.779) with 300 / 100 pseudo-attempts; α = ½. Full removal was worse.

**Box prior relearned at each cutoff.** Plain RAPM (m = 0, λ 3000) on the same target; box features with the same
half-life (11 per-36 rates shrunk with 250 pseudo-minutes, true shooting, points × TS, minutes per game, log minutes);
minutes-weighted ridge (penalty 10, weights capped at 3,000 min, players > 50 decayed min) from box features to RAPM o
and d. No box history: weighted mean of low-minute players.

**DUNCAN-1** (`spm_lpit_h`, formerly LAPM): λ ∈ {1000, 3000, 10000, 30000} chosen per block (1,000 in 22 of 44 blocks,
3,000 in 11, 10,000 in 7, 30,000 in 4). Held-out slopes showed its ratings too extreme (Table 3). **DUNCAN-2**: λ fixed
at 3000, k_all 1 (Figure 4).

**Movers.** Players whose current team differs from their team over the last 120 days: θ ← m + ½(θ − m). Live, current
team = DARKO's team field on the day.

**Forecasts.** Backtest: possession-weighted sum over realised stints. Live: minutes shares from DARKO's projected
minutes for both models; `_inj` arms scale by the injury report (out 0, doubtful 0.15, questionable 0.6, probable
0.95). Frozen logistic calibration fit on 2025-26 (slope 0.146 DUNCAN-2, 0.149 DARKO).

**DUNCAN score, WAR.** O, D (flipped), net = O + D, centred on the season's possession-weighted average.
WAR = (DUNCAN − r) × poss/100 / ppw; r = −1.69 (players outside the top 390 by two-season possessions), ppw = 36.0
(210 team-seasons). Rest-of-season projection from last-10 minutes. Definitions, not validated.

## 5. Results

### 5.1 DUNCAN against DARKO

**Table 2.** 6,057 games, given lineups. Stint R² × 10⁻³. DUNCAN-2 column = deployed λ without the mover pull. Blend
= mean of DUNCAN-1 and DARKO logits (post hoc).

| | DUNCAN-1 | DUNCAN-2 | DARKO | Blend |
|---|---|---|---|---|
| Win log loss | 0.6183 | 0.6178 | 0.6143 | **0.6114** |
| minus DARKO, game CI | (−0.001, +0.009) | (−0.0012, +0.0083) | | (−0.0053, −0.0004) |
| minus DARKO, block CI | | (−0.0014, +0.0081) | | |
| Margin correlation | 0.437 | 0.438 | 0.417 | 0.441 |
| minus DARKO, CI | (+0.009, +0.032) | block (+0.009, +0.031) | | |
| AUC | 0.710 | | 0.716 | |
| Held-out stint R² | 6.19 | 6.40 | 5.98–5.99 | |
| minus DARKO, CI | (−0.10, +0.52) | (+0.14, +0.72) | | |

Level on the primary metric; DUNCAN better on margins and stints; DARKO higher AUC. Player level after the 2026
deadline: correlation with rest-of-season on-court net 0.693 (DUNCAN-1) vs 0.695 (DARKO), 392 players.

**What DARKO's edge is.** DARKO's Bayesian RAPM component alone 0.6113 (vs full DPM, −0.0071 to +0.0015); box
component alone 0.6251. Our pure plus-minus models before the box prior scored 0.6212–0.6252 (0.007–0.011 behind) and
underrated high-minute stars, overrated low-minute role players. The box prior closed most of that gap.

### 5.2 What each ingredient is worth (Figure 2, `tex/figs/ablation.tex`)

Log loss minus DARKO (×10⁻³, 95% CI): RAPM +9.0 (4.0, 14.2); box prior alone +27.0 (20.7, 33.7); box prior + RAPM
+4.7 (0.2, 9.6); + full luck, earlier seasons +12.7 (6.5, 18.7); + full luck, point in time +9.3 (3.6, 15.1);
**DUNCAN-1 (half luck, point in time) +4.1 (−0.7, 9.1)**; + bio +4.7; + shot-quality luck +8.8; Kalman +5.0;
Kalman + bio +5.4; Kalman + shot quality +9.7; + lineup fit +7.2; **DUNCAN-2 +3.5 (−1.2, 8.4)**; blend −2.9 (−5.3,
−0.4). (Recomputed from saved per-game predictions; the published CIs in the repo differ in the third decimal.)

Removing all shooting luck hurts: a few hundred attempts give a noisy percentage, so the substituted expectation
carries its own error. Half removal helps slightly.

### 5.3 By season (Figure 3)

DUNCAN-2 minus DARKO (×10⁻³): 2020-21 +11.7, 2021-22 −4.8, 2022-23 +3.9, 2023-24 +7.3, 2024-25 +5.4, 2025-26 −1.3; no
season's interval excludes zero. Blend: +2.3, −7.8 (interval below zero), −0.5, −1.3, −2.9, −6.3. DUNCAN-1 stint R² is
ahead of DARKO from 2022-23 on, behind in 2020-21 and 2021-22 (thin history).

### 5.4 Additions that did not help

- **Kalman filter** (full covariance, OU reversion to the box prior): 0.6192; stint R² 5.61 vs 6.19 ×10⁻³ (−0.76 to −0.41).
- **Bio/draft prior:** 0.6189 (+0.0006 vs DUNCAN-1, 0.0000 to +0.0011), lower stint R².
- **Shot-quality luck** (all field goals): 0.6231 (+0.0047, +0.0028 to +0.0065).
- **Lineup fit** on Kalman residuals: improves its base (0.6240 → 0.6215, +0.3 ×10⁻³ stint R²) but stays 0.0032 behind
  DUNCAN-1. Interaction transformer (ablation): −0.0025 (−0.0035, −0.0015) vs its over-shrunk base, all six seasons,
  still 0.0048 behind DUNCAN-1.
- **Pre-registered ablation (ABLATE.md):** world-model transformer prior +0.0037 (+0.001, +0.007); masked transformer
  +0.0057; per-stat decay −0.0016 (−0.0031, −0.0002), 5/6 seasons; stack 0.6179. **Caveat:** the ablation's "duncan2"
  reference is λ 10,000, k 0.7 (0.6256), not the deployed DUNCAN-2.

### 5.5 Shrinkage and movers (Figures 4, 5; Table 3)

Grid (log loss / stint R² ×10⁻³): λ1000 0.6173/6.05; λ1000 k.85 0.6176/6.17; **λ3000 0.6178/6.40**; λ3000 k.85
0.6187/6.46; λ10000 0.6223/6.39; λ30000 0.6291/6.11; DARKO 0.6143/5.99. Stint-only tuning wanted λ 10,000–30,000.

**Table 3.** Held-out events (2024-26 deadlines, 2025/2026 offseasons; 349 movers, 400 stayers).

| | Movers slope | Movers R² ×10⁻³ | Stayers slope | Stayers R² |
|---|---|---|---|---|
| DUNCAN-1 | 0.61 | 1.12 | 0.72 | 2.45 |
| DUNCAN-1, movers pulled halfway | 0.65 | 1.76 | 0.72 | 2.74 |
| HAPM, shrink 3000 | 0.63 | 1.64 | 0.77 | 2.94 |
| DARKO | 1.02 | 2.22 | 0.95 | 3.47 |

HAPM idea: [CHECK: attribution, Starro / lumahoops, Nov 2026].

**Mover pull (corrected: transaction-time movers).** On mover stints, held-out events: flat 0.5 pull 3.26 vs no pull
3.09 ×10⁻³ (gain +0.26 to +3.16 ×10⁻⁴); all stints: interval just touches zero. vs DARKO 2.43: interval spans zero.
Point-in-time λ: 3.56, beats DARKO (+2.7 to +20.4 ×10⁻⁴); deployed λ unchanged.

**duncan-3 candidate.** k_off = clip(0.5 − 0.15 z(role crowding change), 0.05, 0.95), k_def = clip(0.5 − 0.15 z(BOWEN
scheme-depth change), 0.05, 0.95). 2026 deadline + 2026 offseason (168 transaction movers; BOWEN/BORIS refit before each
cutoff): 3.43 vs flat 3.31 ×10⁻³ (+0.62 to +1.88 ×10⁻⁴); reversed rule worse (−2.05 to −0.76); DARKO 4.31 ahead
of both (flat minus DARKO −22.5 to +2.2). Registered with b = 0.15; judged at the 2027 deadline.

### 5.6 Tracking (Figure 6)

About 900 tracked games (666 in 2025-26, 247 in 2026-27).
- Tracking prior (2025-26, 493 games): explains 12–26% of RAPM-minus-box residual; on DUNCAN-1 +0.08 ×10⁻³ stint R²
  (−0.14, +0.28); helped only on the base without the luck adjustment. 2026-27 (209 games): +0.03 (−0.10, +0.16).
  BOWEN as defensive prior: +0.05 (−0.07, +0.17).
- Tracking expected-points target: worse (0.5615 vs 0.5546 base, 0.5501 DUNCAN-1).
- Every-angle harness (6 cutoffs, 663 games, ~20 arms, rule in script header): shot-quality targets, offense
  involvement, role-aware prior, similarity prior: no. Defensive involvement weights qualified, but the box proxy
  (blk + dreb) did as well, and tracking on top of the proxy: −0.88 to +0.38 ×10⁻⁴. Box version on six seasons
  (pre-declared g 0.6): log loss 0.61716 vs 0.61778 (−0.0012, −0.00007) but stint R² flat (−0.47 to +0.48 ×10⁻⁴):
  fails its rule. In this window DUNCAN-2 0.5527 vs DARKO 0.5667 (−0.0279, +0.0008).

### 5.7 Blending

Mean of DUNCAN-1 and DARKO logits: 0.6114, −0.0029 (−0.0053, −0.0004), at or below DARKO in 5 of 6 seasons. Post hoc;
the ablation's pre-specified blend (with the over-shrunk reference) tied DARKO exactly (0.6143).

### 5.8 Pregame

Availability known, previous-10 minutes: DUNCAN-1 0.6123 vs DARKO 0.6145 (−0.0061, +0.0017). Availability-blind
(DUNCAN-2 settings, calib 2024-25, test 2025-26, 1,079 games): 0.6073 vs 0.6115 (−0.011, +0.002). Realised rosters
flatter both by 0.013–0.017. Frozen live calibration on availability-blind margins: bins within ±0.04.

### 5.9 DARKO's history

Archived darko.app pages (Mar–Aug 2026, 24–30 per month): ≤ 0.1% of rows identical to our copy; displayed value vs
our copy median 0.25–0.43 DPM; in-season re-estimation (24% of rows identical across months). Registered rescore,
only qualifying window from 2026-03-20 (168 games): as-published minus recomputed −0.0021 (−0.013, +0.008). No sign
recomputation flatters DARKO; interval as wide as the whole gap.

### 5.10 Live head-to-head

**Table 4.** As of 2026-11-29 (court-live SCOREBOARD.md).

| | Morning LL | Brier | Evening LL | Brier |
|---|---|---|---|---|
| DUNCAN-2 | 0.7926 | 0.2922 | 0.8087 | 0.2991 |
| DARKO | 0.7788 | 0.2867 | 0.7999 | 0.2960 |
| Blend | 0.7841 | 0.2889 | 0.8025 | 0.2969 |
| DUNCAN-2 + injuries | 0.7501 | 0.2727 | 0.7484 | 0.2733 |
| DARKO + injuries | 0.7490 | 0.2724 | 0.7449 | 0.2716 |
| DUNCAN-2 minus DARKO | +0.0138 (−0.039, +0.066), 17 games | | +0.0088 (−0.050, +0.069), 15 games | |

Scaling the backtest interval (±0.005 on 6,057 games) gives about ±0.011 for ~1,100 games [CHECK: games remaining in
2026-27 from 27 Nov]: three times the backtest gap. The live test can catch a badly optimistic backtest; it is unlikely
to separate two models this close.

### 5.11 DUNCAN score

**Table 5.** 30 Nov 2026 (ratings through 25 Nov).

| Player | Poss | O | D | DUNCAN | WAR | WAR season |
|---|---|---|---|---|---|---|
| Victor Wembanyama | 1,104 | 3.15 | 6.75 | 9.90 | 3.55 | 15.65 |
| Nikola Jokić | 1,064 | 5.48 | 1.76 | 7.25 | 2.64 | 14.97 |
| Shai Gilgeous-Alexander | 1,212 | 5.03 | 1.27 | 6.29 | 2.68 | 12.17 |

League projected total 637.8 (27 Nov) / 627.3 (30 Nov) vs ~570 implied [CHECK: derivation in AUDIT.md]: over-allocates.
Ratings stuck at 25 Nov from 27 to 30 Nov [CHECK: why the daily refit stopped advancing].

## 6. Discussion

- **The recipe is the edge, not the data.** Standard ingredients done carefully closed the gap; everything more
  ambitious added nothing. DARKO's own components agree: its plus-minus engine carries it.
- **Two metrics, two answers.** Log loss rewards light shrinkage, stints heavy; calibration hides an over-wide scale.
  DUNCAN's held-out slopes (0.6–0.8) say its ratings are still too spread out.
- **Why tracking does not help yet.** ~900 games, and the box score already carries much of the same information.
  Tracking's surviving role: description (BORIS, BOWEN) and perhaps the mover pull.
- **Use both.** The blend is the most practical result; it needs prospective confirmation.

## 7. Limitations

- Re-used seasons; selection not in the intervals; only the live test is clean.
- Given lineups flatter both models (0.013–0.017 in 2025-26).
- DARKO's history was recomputed; one checkable window, small.
- Post-hoc: blend, comparisons of ablation arms with DUNCAN-1, shrinkage choice.
- Audit corrections (movers by later playing time; tracking models trained on post-cutoff games): corrected reruns
  reported, same conclusions.
- Movers evidence for duncan-3 rests on two events.
- Tracking covers ~900 games; null at this size.
- Live test underpowered for differences this small.
- WAR unvalidated and over-allocates.

## 8. Future work

Score the live test at season end; duncan-3 at the 2027 deadline; register the blend and per-stat decay + lineup
interactions on the DUNCAN-1 base; calibrate WAR and add uncertainty; rerun the tracking harness as live tracking
accumulates; as-published DARKO series from all parseable archives. [JADEN: 2015-16 SportVU as a third tracking season?]

## 9. Conclusion

A box-prior plus-minus rating, refit point in time every day with a half-strength luck adjustment and moderate
shrinkage, is level with DARKO on six seasons of game outcomes and better on margins and stint prediction; averaged with
DARKO it beats both. Two seasons of tracking did not improve it as an input. Exploratory; the season-long prospective
test will decide.

## Reproducibility

`ms_spm.py`, `ms_bench.py`, `ms_duncan2.py`, `ms_shrink_d2.py`, `corrected_movers.py`, `ms_kalman.py`, `ms_fit.py`,
`ablate_bench.py`, `trk_bench.py`, `ms_defw.py`, `ms_movers_trk.py`, `corrected_movers_trk.py`, `darko_published.py`,
`live_forecast.py`, `duncan_score.py`; ABLATE.md, AUDIT.md, DARKO_HISTORY.md; court-live HOLDOUT.md and SCOREBOARD.md.
Figure data: `paper/duncan/scripts/make_data.py` (reads copies of PC results: `results/latent/msb_*.npz`,
`duncan2_*.npz`, `results/trk/bench*.json`). [JADEN: data availability statement.]
