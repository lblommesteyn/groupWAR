# BOWEN: Benchmark Of Where Each defender Needs-to-be. Separating league, scheme and player in NBA defensive positioning, and what the player part is not

*First draft, 2026-11-30. For rewriting. [JADEN: author order; co-author on this one or acknowledged? affiliations,
target venue.] Authors: Luke Blommesteyn, Jaden Majumdar.*

## Abstract

Where a defender stands depends on three things: what any NBA defender would do in that situation, what his team's
scheme asks for, and the player himself. BOWEN (Benchmark Of Where Each defender Needs-to-be) is a transformer world
model trained on player tracking from 900 games of the 2025-26 and 2026-27 seasons that separates the three. For every
defender and frame it predicts his position from everything except his own position, twice: with a "no scheme" token
(the league baseline) and conditioned on a possession-level scheme code and a team-season embedding. Across 17.2
million out-of-fold defender-frames, knowing the scheme lowers mean error from 5.81 to 5.59 ft. The player residual
(the positioning deviation) is stable: a player's mean signed depth deviation correlates 0.83 and 0.72 across split
halves and 0.75 across seasons, and keeps r = 0.67 for 72 players who changed teams, while scheme depth follows the
team. A three-component mixture improves the density by 0.31 nats per frame, and adding a learned defender level is
worth about five times as much as a team hierarchy (0.052 vs 0.011 nats), so much of the deviation is a modelled player
habit. Three results bound what the deviation means. It is not linked to points: in 43,541 shot possessions, deviation
coefficients are near zero and change sign between folds. It does not improve a plus-minus rating as a defensive prior
(stint R² gain +0.00005, CI −0.00007 to +0.00017). And the scheme code is inferred from the whole possession, so the
expected spot partly sees the future. BOWEN is therefore a scouting description of how a defender positions relative
to his team, not a measure of defensive quality. A blinded human review and a prospective test on games captured
after training are specified, with decision rules fixed in advance, and have not yet been scored.

## 1. Introduction

Watch a possession and ask where the weak-side corner defender should be. The answer depends on the league (everyone
sinks toward the paint when the ball is driven), on the team (some schemes stay attached to shooters, some send help
early), and on the player (some always lean a step deeper). Box-score and plus-minus metrics mix the three, and
tracking-based metrics usually grade outcomes near a defender (how open his shots were) rather than where he stood
(FiveThirtyEight's DRAYMOND, Silver 2019; Franks et al. 2015).

BOWEN models position directly. A transformer predicts where defender k stands at each frame from the five attackers,
the ball, the shot clock and the other four defenders, never from k's own position or (in v1) identity. A
conditioning token carries his team's scheme; with probability 0.3 in training it is replaced by a "no scheme" token,
so the same network also gives a league baseline. The identity

    y = μ_league + (μ_scheme − μ_league) + (y − μ_scheme)
        league      scheme shift (team)     positioning deviation (player)

attributes each defender's spot to three sources. The model is named for Bruce Bowen; it was briefly called
DRAYMOND, a name FiveThirtyEight had already given to an unrelated 2019 defensive metric.

The obvious hope is that the third term measures execution. This paper tests that hope from several directions and
mostly does not find support for it. The deviation is a stable property of the player that travels with him to a new
team, which is what a skill would do; it is also what a habit or a role would do. It has no detectable link to points
and does not help a rating.

Contributions:
- A one-network decomposition of defensive position into league, scheme and player parts, with conditioning dropout
  and two-fold cross-fitting by game, so every residual is out of sample (Section 4).
- Evidence that the parts behave as labelled: the scheme lowers error; the player part is reliable and follows movers;
  the scheme part follows the team (5.1, 5.2).
- v2/v3 refinements: a mixture head and a hierarchical team/defender model; after the mixture, the defender level is
  the largest gain and the team levels add little (5.3).
- Negative results and a diagnosis of the misses: no link to points, no rating gain, hindsight in the expected spot,
  and where large misses come from (5.4, 5.5, 6).
- Pre-specified tests still to run: a blinded human review and a prospective test, rules committed before any result (7).

## 2. Related work

- **Individual defense.** Plus-minus (Rosenbaum 2004; Sill 2010), RAPTOR (Silver 2019), DARKO. FiveThirtyEight's
  DRAYMOND (Defensive Rating Accounting for Yielding Minimal Openness by Nearest Defender; Silver, July 2019) credits
  each shot to its nearest defender and rewards contested shots; BOWEN instead asks where a defender stands relative to
  his team's scheme on every frame, shot or not. Franks et al. (2015, AoAS) infer matchups and build spatial defensive
  skill measures; Keshri et al. (2019, JQAS) infer defensive assignments for event detection. BOWEN uses no matchup model.
- **Ghosting and generative defense.** Le et al. (Sloan 2017; ICML 2017) imitation-learning "ghosts"; Seidl et al.
  (Sloan 2018) synthesised defenses; Felsen et al. (ECCV 2018) CVAEs; Zhan et al. (ICLR 2019); Yeh et al. (CVPR 2019);
  Kipf et al. (ICML 2018). BOWEN predicts a per-frame density with an explicit league/team/player identity from one
  network. "World model" borrowed loosely from Ha & Schmidhuber (2018).
- **Value.** EPV (Cervone et al. 2016, JASA), DeepHoops (Sicilia et al., KDD 2019), soccer space (Fernández & Bornn,
  Sloan 2018). Our shot-level value model finds nothing; an EPV link is future work.
- **Scheme and coverage.** Ball-screen coverage recognition from tracking (McIntyre et al., Sloan 2016). Whether our
  unsupervised scheme code matches coverage labels is untested.
- **Methods.** Transformers (Vaswani et al. 2017), VAE (Kingma & Welling 2014), cross-fitting (Chernozhukov et al. 2018),
  proper scoring (Gneiting & Raftery 2007), pre-registration (Nosek et al. 2018; Gelman & Loken 2014), Krippendorff's
  alpha (Krippendorff 2019).

All references were checked against a publisher, proceedings, Crossref or arXiv record (see tex/refs.bib comments).

## 3. Data

- **Tracking.** 2025-26 from 19 January 2026 (654 games to 13 June 2026: 563 regular season, 6 play-in, 85 playoff) and
  2026-27 to 22 November 2026 (246 games), two public web feeds converted to one format. 5 Hz, thinned to 2.5 Hz.
  [CHECK: the explainer site says "25 Hz positions"; the repo's format notes say 5 Hz.] [JADEN: data availability; the
  2026-27 feed's robots.txt disallows automated access, the games were a one-off download.]
- **Possessions.** Holder = nearest player within 4 ft of a ball below 8 ft; half-court part of a same-team holder run,
  at least 4 s, at most 24 s; offense attacks (41.75, 0). 167,649 possessions (117,040 + 50,609), 60 team-seasons,
  17,241,100 defender-frames with all ten players located.
- **Live/dead ball.** Dead if the shot clock has not moved over the last two frames: 13,439,165 live, 3,801,935 dead.
  "Early season" = a team's first 10 tracked games (4,143,255 live frames; January for 2025-26).
- **Attacker descriptors.** 11 numbers per player-season (3PA/36, shrunk 3P% with K = 150, FTA/36, AST/36, rim
  attempts/36, six BORIS offensive role shares), from full seasons (a leak; see Limitations).
- **Situations.** On ball (guards the handler ≥ 40%), else interior (paint ≥ 50%), else perimeter stay-home (mean
  distance to rim ≥ 22 ft), else help/rotation: 16%, 24%, 18%, 42% of frames.
- **Cross-fitting.** Games split at random into two folds (seed 0); every prediction is out of fold by game.

## 4. Model

- **Decoder.** Tokens for 5 attackers (x, y, vx, vy, holder, 11-dim descriptor), the other 4 defenders (x, y, vx, vy),
  ball (x, y, z), clock (shot clock, time in possession), and a query token carrying the conditioning vector; 3-layer
  transformer, width 128, 4 heads; output a 2-D Gaussian (v1) or 3-component mixture (v2, v3; expected spot = mean of
  the most likely component).
- **Scheme code.** Same tokens over the whole possession (without k), per-frame encoder + bidirectional GRU, 8-dim
  Gaussian posterior, KL weight 0.01. k is excluded so a player cannot define his own scheme; the GRU is bidirectional
  so z sees the future (Section 6).
- **Conditioning.** Linear map of [z, team-season embedding]; replaced by a learned "no scheme" vector with p = 0.3 in
  training. Both readouts from the same weights.
- **v3.** team + team-season + defender embeddings with learned Gaussian spreads (MAP penalty); defender term dropped
  with p = 0.5 → readouts league / scheme / scheme + player. Learned σ: team 0.111, team-season 0.114, defender 0.089.
- **Training.** AdamW, one-cycle to 1e-3, 12,000 steps × 192 possessions, 6 frames per possession, random target
  defender, NLL loss. v1 on a local GPU; v2/v3 on cloud A10Gs, same seed and folds.

| Model | Training frames | Head and conditioning |
|---|---|---|
| v1 | all | one Gaussian; z + team-season |
| A (v2) | live only | one Gaussian; z + team-season |
| B (v2) | live only | 3-component mixture; z + team-season |
| v3 | live only | mixture; z + team + team-season, + defender (dropped w.p. 0.5) |

**Labels.** Scheme shift = μ_scheme − μ_league; positioning deviation = y − μ_scheme, as distance and as signed depth
(distance to rim minus the expected spot's; + = higher). The v1 scripts called it "execution"; after an internal audit
we use "positioning deviation".

## 5. Results

### 5.1 Knowing the scheme helps, modestly

**Table 1.** v1 out-of-fold error, all 17,241,100 defender-frames, ft.

| | Mean | p10 | p25 | Median | p75 | p90 | p99 |
|---|---|---|---|---|---|---|---|
| League baseline | 5.81 | 1.05 | 1.86 | 3.40 | 7.10 | 14.27 | 30.35 |
| Scheme-conditioned | **5.59** | 1.03 | 1.81 | 3.27 | 6.67 | 13.67 | 30.08 |

Scheme gain 0.29 ft near the rim (expected spot within 12 ft), 0.20 ft elsewhere; mean scheme shift 1.01 ft. Folds
agree (live-only refit logs: 5.82 → 5.61, 5.83 → 5.62). About 4%: the scheme matters, but most of position is the
situation any defender faces.

**Table 2.** v1 miss by situation (all frames).

| Situation | Share | Median | Median (league) | p90 | > 10 ft | Mean signed depth |
|---|---|---|---|---|---|---|
| On ball | 15.6% | 3.09 | 3.21 | 14.00 | 16.6% | −0.97 |
| Interior | 23.9% | 3.31 | 3.40 | 10.97 | 12.0% | −1.29 |
| Help / rotation | 42.0% | 2.73 | 2.86 | 9.19 | 8.8% | +0.28 |
| Perimeter stay-home | 18.5% | 6.46 | 6.66 | 22.10 | 36.7% | +4.87 |

The model expects perimeter defenders to sink more than they do. About two thirds of squared miss is along the court
(67% in live play), about half in help/rotation.

### 5.2 The player part is stable and travels; the scheme part follows the team

Per player-season (≥ 4,000 defender-frames), signed depth deviation: split-half r 0.83 (448, 2025-26), 0.72 (342,
2026-27), across seasons 0.75 (294). Unsigned distance: 0.66, 0.45, 0.47.

Movers (72 of 294 changed teams): depth deviation r 0.67 across seasons (stayers 0.78). Scheme depth: mover's own
previous vs new r −0.31 (stayers +0.62); with the new team's mean 0.89 leave-self-out (bootstrap CI 0.83–0.93), with the
old team's −0.36 (−0.55 to −0.14). Team mean scheme depth across seasons 0.65 (30 teams). The scheme result is partly by
construction (team-season embedding); the player result is not (v1 has no identity).

Cross-situation (same season): on-ball vs help 0.38 (0.32–0.44), perimeter vs help 0.20, on-ball vs perimeter 0.01,
help vs interior −0.02. Possession level: situation features explain 17.1% of deviation variance on held-out games,
+ identity 17.7% (823,115 defender-possessions).

Face check (2025-26): most negative depth deviation Donovan Clingan (−1.89), Neemias Queta (−1.84), Ryan Kalkbrenner
(−1.70); most positive Darius Garland (+2.31), Trae Young (+2.20), Stephen Curry (+2.06), Tyrese Maxey (+2.00). Several
extremes shrink in 2026-27 (Clingan −0.48). [Figure: players.tex]

### 5.3 v2 and v3

**Table 3.** Same 13,439,165 live defender-frames.

| Model | Median | p90 | p99 | > 15 ft | depth x p90 | across y p90 | NLL |
|---|---|---|---|---|---|---|---|
| v1 all frames, one spot | 2.95 | 10.77 | 26.8 | 5.6% | 7.95 | 5.99 | 3.434 |
| A live-only, one spot | 2.95 | 10.65 | 27.2 | 5.5% | 7.83 | 6.00 | 3.447 |
| B live-only, 3-mixture | 2.94 | 11.30 | 33.1 | 6.6% | 8.20 | 6.26 | 3.120 |
| v3 scheme | 2.97 | 11.21 | 33.1 | 6.5% | 8.14 | 6.23 | 3.109 |
| v3 scheme + player | **2.90** | 10.86 | 32.8 | 6.3% | 7.85 | 6.07 | **3.057** |

NLL differences (95% game bootstrap, 900 games): A − v1 +0.013 (+0.011, +0.015); B − v1 −0.314 (−0.325, −0.303);
v3 scheme − B −0.011 (−0.012, −0.010); v3 scheme + player − B −0.064 (−0.065, −0.062); defender level −0.052 over v3
scheme, largest on interior frames (3.122 → 3.009). Early season: 3.173 → 3.164 → 3.113. Live-only training does
nothing; the mixture is a much better density but worse in the point tail (p99 33.1 vs 26.8); perimeter depth p90
18.9–20.1 ft for the mixtures (16.3 for v1).

### 5.4 Where the misses come from

v1, misses > 15 ft: 1.45M defender-frames (8.4%). First-matching-rule attribution: dead ball 47.2%, other/unexplained
30.2%, defense not set (first 2 s) 16.0%, ball in the air 2.9%, assignment swap/switch 2.8%, tracking glitch 1.0%. In a
sample of big misses 1.4% of defenders were on the floor (none in ordinary frames). Big misses (> 6 ft): toward rim
33%, away 29%, sideways 38%. Median miss lowest 4–8 ft from the ball (2.69), highest beyond 36 ft (5.17); falls over the
first 8–10 s of a possession and rises late.

### 5.5 No link to points, no rating gain

**Value model** (43,541 shot possessions; deviation 3.0–0.8 s before release; ridge on points with location xPts,
cross-fit by game halves):

| Fold | on: distance | on: too far | on: too close | help: distance | help: too far | help: too close |
|---|---|---|---|---|---|---|
| 0 | −0.0004 | −0.0016 | −0.0031 | +0.0008 | −0.0008 | −0.0004 |
| 1 | +0.0046 | −0.0038 | −0.0077 | −0.0002 | +0.0012 | −0.0025 |

Per-player "value" is reliable (split-half 0.63/0.43, cross-season 0.73, 275 players), most likely inherited from the
deviations; it carries no information about points.

**Rating prior.** Five cutoffs; BOWEN features regressed on what the box prior misses on defense, added to the prior,
DUNCAN refit, next 30 days of stints: stint R² 0.006363 → 0.006410 (+0.00005; CI −0.00007 to +0.00017); CV R² of the
feature regression 0.001–0.057. Not in the rating. [CHECK: the saved PC result was written before the rename (key
duncan2_draymond); confirm it matches ms_bowen_prior.py.]

**Where BOWEN does enter.** Mover pull set by team BOWEN scheme-depth distance + BORIS role crowding; with BOWEN
retrained only on pre-cutoff games (out-of-fold 5.42–5.54 ft scheme vs 5.65–5.76 baseline), gain over a flat pull CI
+0.000062 to +0.000188, reversed placebo worse; two events; pre-registered for the 2027 deadline.

## 6. What the positioning deviation can be called

- **Hindsight.** The bidirectional scheme encoder sees later frames, including teammates' reactions to k's mistakes;
  part of the scheme gain may be hindsight. Causal encoder not run.
- **No identity (v1).** Habits and assignments land in the residual; v3's defender term is the largest refinement
  after the mixture. Stable ≠ quality.
- **No assignment, call, score or clock.** A deviation can be an error, an acceptable alternative, an unseen
  assignment, or a habit.

Outputs are labelled *expected positioning* and *positioning deviation*, not "execution quality".

## 7. Pre-specified tests not yet scored

| Analysis | Rule committed | Results | Decisive comparison |
|---|---|---|---|
| v1 decomposition checks | — (with results) | 26 Nov 21:27 | descriptive |
| Rating prior, value model | — (with results) | 26 Nov 21:45 | stint R² CI; coefficients |
| Chronological retrains | audit plan, 27 Nov | 27 Nov 17:49 UTC | mover pull, pre-cutoff nets |
| Human review | 27 Nov 03:13 | pending (no labels) | Spearman, AUC CIs; ≥ 3 of 4 situations |
| v2 (A, B), v3 | metrics 27 Nov 14:24 | 27 Nov 18:37 | none fixed |
| Prospective test | 28 Nov 02:13 | pending (150 games) | v3 scheme+player − B scheme NLL CI < 0 |

**Human review.** 100 blinded out-of-fold possessions (4 situations × 3 deviation tertiles × 8, + 4 random). Rule:
"execution quality" only if Spearman(quality, −deviation) CI > 0 and breakdown AUC CI > 0.5, overall and in ≥ 3 of 4
situations; Krippendorff's alpha for agreement. No labels yet. [JADEN: would you review the 100 possessions (2–3 h)?
need ≥ 2 reviewers, ideally a coach or scout.]

**Prospective.** A, B, v3 frozen (SHA-256), data through 22 Nov; scored on live captures from 27 Nov. Reproduction gate
passed (30,335 rows per model matched; max 0.031 ft, 0.008 nats). Decisive analysis at 150 eligible games. Input check on
11 games: 198.4 vs 205.7 possessions per game, holder known 85% vs 87%, all defenders/teams embedded. [CHECK:
eligible-game count at submission.]

## 8. Discussion

- **A decomposition that behaves**: scheme part team-like, player part player-like, and knowing the defender helps more
  than a richer team hierarchy. As a description of how a defender positions, BOWEN is consistent and recognisable.
- **A residual is not a grade**: no points link, no rating gain, coefficients flip sign. A scouting tool: "he sits two
  feet higher than his scheme's average defender there"; a coach says whether that is wanted.
- **Mixture changes what a deviation is**: score by mixture likelihood, not distance to the top component.
- **Perimeter stay-home is the open problem**: assignment matters most there.

## 9. Limitations

- Hindsight in the encoder; causal ablation not run.
- Leakage: full-season descriptors; random game folds across seasons (positions only); chronological retrains are the
  exception.
- One partial season (from mid-January, including 91 play-in/playoff games) plus five weeks; two feeds.
- No pre-registration for v1–v3 or the value/prior tests; only the review and the prospective test have fixed rules,
  both unscored.
- Correlation CIs (Fisher z) ignore model uncertainty; split-halves not Spearman–Brown corrected.
- Weak value model (shot-level, 2.2-s window, location-only xPts).
- Situation labels are thresholds, not coverage labels.

## 10. Future work

Score the review and prospective test; causal encoder; mixture-likelihood deviation scores; EPV link; check whether
scheme codes separate pick-and-roll coverages already detected by `pnr.py`; matchup inputs for perimeter defenders.
[JADEN: 2015-16 SportVU conversion as a third, independent season?]

## 11. Conclusion

BOWEN separates where an NBA defender stands into league, scheme and player from one network with conditioning dropout
and out-of-fold predictions. The scheme helps modestly, follows the team and has one downstream use for movers. The
player residual is stable and follows the player, but has no detectable link to points or a better rating, partly sees
the future, and is partly captured by a learned defender term, i.e. a habit. It describes how a defender positions; it does not
yet say who defends well.

## Reproducibility

Code: `traj_export.py`, `world_desc.py`, `world_model.py` (WM_LIVE, WM_MIX, WM_HIER), `bowen_modal.py`, `bowen_eval.py`,
`bowen_v2_eval.py`, `bowen_v2_boot.py`, `bowen_diagnostics.py`, `bowen_miss_report.py`, `bowen_value.py`,
`ms_bowen_prior.py`, `bowen_review.py`, `bowen_review_compare.py`, `bowen_prospective.py`. Documents: `BOWEN_V2.md`,
`BOWEN_REVIEW.md`, `BOWEN_PROSPECTIVE.md`, `AUDIT.md`. Results: `results/world/bowen_*`, `results/bowen_review/`,
`results/latent/ms_bowen_prior.json` (PC). Figure data: `paper/bowen/make_data.py`. [JADEN: data availability statement.]
