# BORIS: Blended Occupation of Roles, In Sequence
## Possession-level role mixes for NBA players from tracking data: reliable to describe, hard to use

*First draft, 2026-11-30. For rewriting. Authors: Luke Blommesteyn, Jaden Majumdar. [JADEN: author order,
affiliations, and whether you want to co-author this one at all, given the plan to move the tracking work to your
2015 SportVU conversion (Section 8).] The LaTeX version is in `tex/`; figure data come from `scripts/make_data.py`.*

## Abstract

Positions describe NBA players badly, and data-driven roles are usually clusters of player-season statistics, so
they describe a player's average. BORIS (Blended Occupation of Roles, In Sequence) describes a player instead as a
mix over archetypes assigned possession by possession. From 5 Hz player tracking of 900 games over two seasons
(2025-26 and 2026-27 to date) we cut 167,649 half-court possessions, describe each player on each possession by a few
positional features, and fit Gaussian mixtures with six offensive and five defensive archetypes. The player mixes
are reliable: archetype shares correlate 0.74–0.97 between odd and even games, and 0.64–0.93 between seasons. They
are also broad (median largest share 35% on offense, 32% on defense), and the sequence adds almost nothing: a player
repeats his archetype on the next possession 25.6% of the time against 24.2% expected from his mix alone. The idea
that motivated soft roles, that a player's mix moves with his teammates, mostly fails to replicate. When another
ball-dominant teammate is on the floor, a player's lead-handler share falls by 4.5 points, but teammate-specific
shifts correlate only 0.13–0.47 across halves of a season and −0.04 to 0.29 across seasons on offense, and 0.00–0.10
across seasons on defense. As inputs, BORIS mixes did not improve a plus-minus rating prior or a minutes model. The
one use with a positive result is as a role-crowding signal for players who change teams, combined with a
defensive-scheme signal: on two transaction events the combined rule improves held-out stint prediction slightly
(95% CI +0.6 to +1.9 × 10⁻⁴ stint R²), neither signal alone clears zero, and a prospective test is pre-registered for
the 2027 trade deadline. We read BORIS as a reliable descriptive vocabulary, not yet a predictive feature, and report
the negative results in full.

## 1. Introduction

Traditional positions describe modern NBA players badly, and the data-driven alternatives cluster players on season
statistics and call each cluster a role (Alagappan 2012; Lutz 2012; Kalman & Bosch 2020), sometimes with soft weights
over clusters (Kalman & Bosch 2020). Either way the unit is the player-season. Draymond Green screens, handles, cuts
and spaces in the same game; a centre who sets a screen on one possession may sit in the dunker spot on the next.
Tracking records this directly, so roles can be measured where they happen: on each possession.

BORIS (formerly "Flux") does this. Every (player, half-court possession) is described by a few positional features
and softly assigned to archetypes by a Gaussian mixture; a player is the average of his possession-level memberships.
This is a mixed-membership view of roles, closer to topic models (Blei et al. 2003; Erosheva et al. 2004) than to
clustering players; the model family is the same as in earlier player clustering (Lutz 2012; Kalman & Bosch 2020),
applied to a different unit. It promises three things a player-season cluster cannot give: *how much* of each role a
player occupies, a way to see that mix *change with context* ("he becomes more of a spacer next to a second
ball-handler"), and a vocabulary in which a player's fit on a new roster can be expressed.

BORIS was built as part of a larger stack: a plus-minus rating (DUNCAN), a defensive-positioning model (BOWEN), and
a roster-fit framework (IGGY) whose first component forecasts minutes. The answer to "what is BORIS good for" is
narrower than we expected. The mixes are reliable and look right. But the "in sequence" part reduces to
independence, the context shifts mostly do not replicate, and as inputs to ratings and minutes models the mixes add
nothing. One use survives, as part of a rule for how much to trust a traded player's rating on his new team, and it
awaits a pre-registered prospective test.

**Contributions.**
- A possession-level, soft role model from tracking data: six offensive and five defensive archetypes, per-player
  mixes by season, month and teammate context (Sections 4, 5.1).
- Reliability evidence: split-half and season-to-season correlations of every share, and a direct test of whether
  roles persist from one possession to the next (5.2, 5.3).
- A replication test of context effects (teammate shifts, pair effects, role combinations), most of which do not
  replicate (5.4).
- An accounting of downstream uses: five tests with no gain and one that passed on two events (5.5, 5.6).

Most BORIS analyses are descriptive and had no written protocol; Table 4 lists the order of rules and results.

## 2. Related work

**Data-driven positions.** Alagappan (2012) proposed 13 positions from per-player statistics; Lutz (2012) fitted a
Gaussian mixture by EM to box-score and shot-selection statistics (ten clusters by BIC) and related cluster
combinations to winning; Bianchi, Facchinetti & Zuccolotto (2017) used self-organising maps and fuzzy clustering to
derive five roles; Muniz & Flamand (2022) found eight archetypes by community detection on a player-similarity
network. Kalman & Bosch (2020) came closest to a soft description: a Gaussian mixture on playing-tendency metrics gives
each player probabilistic weights over nine style clusters, used to model lineup efficiency. In all of these the unit
is the player-season. BORIS uses the same model family at a different unit, the player-possession, so the mix is a
measured frequency of roles, which can be split by teammate context or followed between possessions.

**Roles and structure from tracking.** Roles have mostly been used to align players across frames: Lucey et al.
(2013) represent a team by dynamically assigned roles to compare formations, Bialkowski et al. (2014) scale role
assignment to a soccer season, and Le et al. (2017) infer latent role assignments jointly with per-role policies. In
basketball, tracking has been used to factorise shooting into spatial bases (Miller et al. 2014), infer defensive
matchups and defensive skill (Franks et al. 2015), value possessions (Cervone et al. 2016), detect screens, drives and
post-ups (Keshri et al. 2019), classify plays (Wang & Zemel 2016), retrieve plays by sketch (Sha et al. 2016), and
group possessions by their actions with a topic-model-style hierarchy (Miller & Bornn 2017). The last is closest in
spirit: a mixed-membership description of *possessions*; BORIS is one of *players*, built from possession units.

**Mixed membership.** Grade-of-membership models (Woodbury, Clive & Garson 1978), topic models (Blei, Ng & Jordan
2003) and mixed-membership models of documents and networks (Erosheva et al. 2004; Airoldi et al. 2008). BORIS is a
simple two-stage version: an ordinary finite mixture (McLachlan & Peel 2000) over player-possessions, with a player's
membership vector estimated afterwards as the average posterior; no player-level prior and no sequence model.

**Context, chemistry, ratings.** Skill-level lineup synergies (Maymin, Maymin & Shen 2013), complementary skills
(Kuehn 2017), productivity spillovers (Arcidiacono, Kinsler & Price 2017); adjusted plus-minus (Rosenbaum 2004; Sill
2010), DARKO (Medvedovsky & Patton), review by Terner & Franks (2021). Pre-registration: Nosek et al. (2018); Gelman &
Loken (2014).

All references were checked against publisher, proceedings, Crossref, arXiv or original pages (see `tex/refs.bib`).

## 3. Data

**Tracking.** Two seasons of optical tracking at 5 Hz in one common format (`TRACKING_FORMAT.md`): 2025-26 from
2026-01-19 to 2026-06-13 (654 games yield possessions) and 2026-27 from 2026-10-20 to 2026-11-22 (246 games).
[CHECK: whether the 2025-26 range includes playoff games, and whether to drop them.] The two seasons come from
different public feeds; the 2025-26 feed sends positions in fragments, so a missing player keeps his last position
for up to 1 s. [CHECK: source attribution and terms of use for both feeds before submission.]

**Possessions.** Frames thinned to 2.5 Hz. Ball holder = nearest on-court player within 4 ft of a ball below 8 ft. A
possession is a run where every holder is on one team (holder-less gaps ≤ 3 s bridged; ends at a lineup change),
cropped to its half-court part and kept if that lasts ≥ 4 s. 167,649 half-court possessions: 117,040 in 2025-26 and
50,609 in 2026-27 (median half-court duration 8.0 s and 6.8 s).

**Features.** Offense (per attacker): on-ball share, touches (clipped at 3), mean distance to ball and to rim, paint /
corner / above-the-break shares, share within 6 ft of the handler while off the ball, speed. Defense: distance to own
rim, paint share, share as the handler's nearest defender, distance to nearest attacker, share "between man and
basket", speed. Distances log-transformed; all standardised.

## 4. Method

- **Archetypes.** Diagonal-covariance Gaussian mixture per side, fitted on a random 200,000 player-possessions (4
  initialisations, scikit-learn), K = 6 offense and 5 defense, chosen by hand for interpretability. [CHECK: whether
  any BIC or held-out comparison of K was run; none is saved.]
- **Player mix.** Mean soft membership over a player's half-court possessions, for players with ≥ 400 (445 offense,
  448 defense; median about 1,680). Also by season (≥ 150) and month (≥ 60), and the normalised entropy.
- **Context.** Mix with minus without each of the three most frequent teammates (≥ 120 possessions each way), and,
  on offense, with minus without any other ball-dominant teammate (own mix ≥ 35% lead handler).
- **Sequence.** Share of consecutive same-game possessions with the same most likely archetype, against the
  independence rate Σ h², h = his hard-assignment shares.
- **Validation** (`boris_validate.py`). Mix reliability: odd vs even game ids, and season vs season. Context
  replication: (player, teammate) contexts with ≥ 60 possessions in each of the four cells; correlation of the shift
  between halves and between seasons.

## 5. Results

### 5.1 The archetypes (Table 1)

| Offense | Share | On ball | Touches | To rim (ft) | Paint | Corner | Above break | Speed |
|---|---|---|---|---|---|---|---|---|
| One-touch swing | 18.9% | 0.29 | 1.0 | 22.7 | 0.20 | 0.21 | 0.30 | 6.7 |
| Second-side creator | 4.9% | 0.30 | 1.9 | 24.1 | 0.10 | 0.29 | 0.39 | 6.3 |
| Interior off-ball | 21.5% | 0.00 | 0.0 | 19.5 | 0.33 | 0.11 | 0.20 | 5.9 |
| Spacer | 29.2% | 0.00 | 0.0 | 29.7 | 0.00 | 0.36 | 0.37 | 4.5 |
| Interior hub | 11.3% | 0.34 | 1.4 | 17.2 | 0.48 | 0.00 | 0.28 | 5.0 |
| Lead handler | 14.2% | 0.46 | 1.3 | 30.7 | 0.04 | 0.00 | 0.84 | 6.0 |

| Defense | Share | To rim | Paint | On handler | To man | Between | Speed |
|---|---|---|---|---|---|---|---|
| Low man / interior help | 26.4% | 14.5 | 0.48 | 0.00 | 8.5 | 0.76 | 4.2 |
| Ball pressure (chasing) | 10.9% | 29.3 | 0.14 | 0.38 | 8.6 | 0.42 | 6.7 |
| Rim protector | 16.0% | 12.1 | 0.68 | 0.24 | 6.8 | 0.71 | 4.5 |
| Perimeter stay-home | 17.8% | 29.3 | 0.00 | 0.00 | 10.4 | 0.63 | 3.9 |
| Point-of-attack contain | 28.8% | 20.2 | 0.18 | 0.32 | 7.1 | 0.83 | 5.0 |

Names are ours. Offense separates by touches and distance to the rim; defense by depth and whether the defender is on
the ball.

### 5.2 Player mixes are broad and reliable (Figures 2, 3)

Orderings match intuition: Gobert (49%) and Allen (47%) are mostly interior off-ball, Jokić is the most interior-hub
player in a 12-player set (37%), Robinson the most spacer (39%), Brunson the most lead handler (36%). But the mixes are
broad: the median player's largest offensive share is 35% (10th–90th percentile 27–45%); median normalised entropy
0.89 offense, 0.95 defense (uniform = 1). High-usage guards are lead handlers on about a third of their half-court
possessions (Gilgeous-Alexander 32%, Dončić 35%, Brunson 36%); the one-touch-swing share is 15–23% for 80% of players.
Defensive mixes are near uniform (median largest share 32% vs 20% uniform).

Reliability: split-half r ≥ 0.74 offense (interior off-ball 0.97, spacer 0.95, interior hub 0.96, lead handler
0.97; one-touch swing 0.74, second-side creator 0.83) and 0.81–0.96 defense. Season to season (311 players,
derived for this draft from `mix.json` by_season): 0.64–0.93 offense, 0.74–0.93 defense. The least reliable shares
have the least spread between players (SD 2–3 points vs 7–11 for the others). The mixture was fitted on both seasons,
so the cross-season figure is not fully out of sample.

### 5.3 "In sequence": roles barely persist between possessions (Figure 4)

Same most-likely archetype on consecutive possessions: offense 25.6% observed vs 24.2% expected from the player's
own mix; defense 26.2% vs 24.5%. Median excess 1.4 points (offense; 10th–90th −0.1 to 3.1). Given the mix,
possession-level roles are close to independent draws (in-sample, hard assignments). The name's "in sequence"
currently describes the unit of measurement, not a finding. [JADEN: keep the name, or rename the last word?]

### 5.4 Context: teammate shifts mostly do not replicate (Figure 5)

- **Second ball-handler on the floor** (120 players): lead handler −4.5 points (±1.1 across players), interior hub
  −1.2, spacer +3.5, interior off-ball +2.9. In-sample; intervals ignore within-game dependence.
- **Teammate-specific shifts.** Within season (odd/even games): offense r 0.13–0.47 (n 1,283 contexts), defense
  0.14–0.19 (1,281). Across seasons: offense −0.04 to 0.29 (619): lead handler 0.29, spacer 0.17, interior off-ball
  and interior hub 0.13, one-touch 0.06, second-side −0.04; defense 0.00–0.10 (616). Naive Fisher intervals treat
  contexts as independent (each player supplies up to three) and 11 shares were tested. Reading: lead-handler and
  spacer shifts partly persist, the interior shifts may, defensive shifts do not. [CHECK: cluster-robust (by player)
  intervals; not computed.]
- **Pair effects** (ridge of rating-model stint residuals on teammate-pair indicators, per season): cross-season r
  first reported as −0.06; rerun on 2026-11-27 with more data gave 0.007 (282 pairs with 300+ possessions in both
  seasons) and −0.15 (19 pairs, 800+). 95% interval at n = 282 about ±0.12. Removed from the player page.
- **Role-combination grid**: used a separate player-level clustering of season style features (not BORIS); fit
  2025-26, scored 2026-27: held-out stint R² change −0.0007 (15,757 rows). Removed.

### 5.5 Downstream uses (Table 2)

| Use | Test | Result | Verdict |
|---|---|---|---|
| Role-aware box prior (C) | 6 dev blocks, 663 games | stint R² .005923 vs .006022 (CI −.000289, +.000078); log loss .55426 vs .55269 | no gain |
| Similarity prior (D) | same | .005864 (CI −.000289, −.000030); log loss worse (CI +.00115, +.00505) | worse |
| Involvement weights (B_off, g 0.3) | same | .005986 (CI −.000152, +.000076) | no gain |
| IGGY minutes, arrivals + openers | 2026-27, 6,233 rows | +0.015 min MAE (CI −0.014, +0.044); vs shuffled +0.010 | no gain (weak) |
| Mover pull (H) | same dev blocks, all stints | .006048 (CI −.000006, +.000058) | not a candidate |
| Mover pull, two events | mover stints | Section 5.6 | positive, combined only |
| IGGY skill synergy | — | uses 8 box-score skills, not BORIS | not BORIS |
| IGGY rotation model | — | specified, not built | untested |

IGGY minutes test is weak: no season openers in the tracking-era training window; 1,522 arrival rows give +0.060
(CI −0.054, +0.180). IGGY's skill synergy (+0.015% stint SSE, CI +0.009..+0.021%) uses usage, 3PA, rim attempts,
assists, OREB, DREB, blocks and steals, not BORIS. [JADEN: the rotation model is where BORIS was supposed to matter
most; build it on box-score roles instead?]

**Trade composition** (descriptive, `trade_skill.py`): over 72 receiving teams (44 in-season, 28 offseason), total
variation between the on-court offensive mix 10 games before vs after an arrival is 0.028, vs 0.021 for two
consecutive pre-move windows (difference CI +0.004..+0.011). Mixes are measured before the move, so this is about who
plays, not role change; letting arrivals take exactly the departed players' seconds predicts the post-move
composition better than no change (TV 0.020; CI of difference −0.011..−0.005).

### 5.6 Role crowding for players who change teams (Figure 6, Table 3)

DUNCAN-2 pulls every mover halfway to his box prior: θ ← m + k(θ − m), k = 0.5. Role-crowding change
Δᵢ = |r̄ᵢ·occ(T_new) − r̄ᵢ·occ(T_old)|, r̄ᵢ = his pre-cutoff offensive mix, occ(T) = possession-weighted mean mix of T's
other players. z-scored within event; k_off = clip(0.5 − b_off·z, 0.05, 0.95); BOWEN scheme change sets k_def the same
way. Pre-declared arm b_off = b_def = 0.15; negative b = placebo.

| | Original | Corrected |
|---|---|---|
| Movers (deadline / offseason) | 58 / 93 | 61 / 107 |
| with a pre-cutoff BORIS mix | 25 / 86 | 35 / 104 |
| Flat pull (DUNCAN-2) | 0.003343 | 0.003306 |
| Combined (0.15, 0.15) | 0.003430; +0.87 (+0.25, +1.46) ×10⁻⁴ | 0.003432; +1.26 (+0.62, +1.88) |
| Placebo (−0.15, −0.15) | 0.003240; −1.03 (−1.62, −0.43) | 0.003166; −1.40 (−2.05, −0.76) |
| BORIS only (0.15, 0) | 0.003390; +0.47 (−0.04, +0.95) | not run |
| DARKO | 0.004267 | 0.004311 |

Original grid (gain ×10⁻⁴ on mover stints): BORIS only (0.30, 0) +0.86 (−0.01, +1.66); BOWEN only (0, 0.15) +0.40
(−0.03, +0.84), (0, 0.30) +0.53 (−0.23, +1.31); both (0.30, 0.30) +1.37 (+0.34, +2.38); BORIS placebo (−0.15, 0)
−0.58 (−1.05, −0.08). Only combined arms clear zero; BORIS supports the result through a monotone pattern and a
significantly worse reversed arm, not a significant gain of its own. The corrected rerun (transaction-time movers;
BORIS refit and BOWEN retrained on pre-cutoff data only) keeps the combined arm, slightly stronger, mostly from the
offseason event, but did not report the BORIS-only arm. DARKO remains ahead. The rule was written into the script
and `court-live/HOLDOUT.md` only after the retrospective results file existed, so the retrospective result is
exploratory; the prospective test is the 2027 trade deadline.

### Table 4. Registration and reporting order (2026, US Eastern)

| Analysis | Rule recorded | Results | Decisive comparison |
|---|---|---|---|
| Archetypes and mixes | none | 26 Nov 18:30 | — |
| Reliability, teammate shifts | none | 26 Nov 21:35 | split-half, cross-season r |
| Pair-effect replication | none | 26 Nov (printed); rerun 27 Nov | cross-season r |
| Mover pull, retrospective | script header, committed 27 Nov 01:40 | 27 Nov 01:39 | (0.15, 0.15) − DUNCAN-2 |
| Mover pull, prospective | HOLDOUT.md, 27 Nov 01:40 | pending (2027 deadline) | same arm, no retuning |
| Rating-input arms (C, D, B_off, H) | script header, committed 27 Nov 02:24 | 27 Nov 02:13 | candidate rule |
| Chronological correction | AUDIT.md plan, 27 Nov 02:57 | 27 Nov 12:49 | same arm, pre-cutoff models |
| Trade composition | none | 30 Nov 00:11 | move vs placebo drift |
| IGGY minutes, archetype arms | IGGY_V2.md, 30 Nov 00:44 | 30 Nov 01:06 | A1 − A0, A1 − A1s |

## 6. Discussion

**A good vocabulary.** Shares are stable within and across seasons and recognisable; the mix says something a label
cannot (a "lead handler" spends two thirds of his half-court possessions doing something else). Defensive archetypes
separate players less than offensive ones. [JADEN: does the broadness match your SportVU-era intuition, or is it a
symptom of coarse possession-level features?]

**Not (yet) a sequence model.** Either roles are assigned afresh each trip, or possession averages are too coarse to
see persistence at the action level. Untested.

**Context is the weak link.** The average response to a second ball-handler is real, but teammate-specific shifts
mostly do not reproduce across seasons, and on defense not at all. The same pattern recurs across the project:
per-pair margin effects, role-pair synergy and teammate role shifts fail to replicate in two seasons, while
low-dimensional pooled structure survives.

**Predictive use.** No gain as a rating or minutes input, matching the project-wide finding of no tracking
rating-input edge at about 900 games. The movers result is modest: monotone across two events, significant only with
the defensive signal, prospective test pending.

## 7. Limitations

- Two partial seasons from two feeds of different completeness.
- Mixture fitted on both seasons (only the corrected movers run refits pre-cutoff).
- K chosen by hand; diagonal covariance.
- Possession averages blur within-possession actions; likely limit on the sequence analysis.
- Optimistic context intervals (within-game dependence, shared players, 11 shares tested); no protocol for 5.1–5.4.
- Movers: two events, game-resampled CIs, BORIS component not significant alone, rule recorded after results.
- Downstream tests were development tests (about 20 arms on 6 blocks; IGGY archetype test without openers).

## 8. Future work

Move the tracking and archetype work to the public 2015-16 SportVU release (25 Hz) [CHECK: number of games in the
release], whose conversion to our format Jaden owns (`TRACKING_FORMAT.md`); more games and teammate contexts would
replace the two-event, two-season tests here. [JADEN: timeline for the conversion; does this paper wait for it?]
Also: refit point in time; compare K by held-out likelihood; test sequence structure at the action level or with an
HMM; score the pre-registered mover rule at the 2027 deadline; if IGGY's rotation model is built, compare BORIS and
box-score roles there.

## 9. Conclusion

Measuring roles possession by possession, and describing a player as a mix, gives a reliable and readable picture of
how players are used. Persistence across possessions, teammate-specific adaptation and value as a predictive input
did not hold up in two seasons. BORIS is best used as a description; its one predictive role, flagging movers whose
roles are crowded or freed, is small and awaits a prospective test.

**Reproducibility.** `archetypes.py`, `archetype_mix.py`, `boris_validate.py`, `pair_validate.py`, `trade_skill.py`,
`ms_movers_trk.py`, `chrono_reps.py`, `corrected_movers_trk.py`, `trk_bench.py`, `iggy_v2.py`; results
`results/archetypes/{mix,validate}.json`, `results/corrected/movers_trk.json`, `results/iggy_v2/eval.json`,
`results/trade_skill/trade_skill.json`; PC-only `results/latent/ms_movers_trk.json` and `results/trk/bench*.json`
(copies in `paper/boris/sources/`); `AUDIT.md`. [JADEN: data availability statement.]
