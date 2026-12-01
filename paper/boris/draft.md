# BORIS: Blended Occupation of Roles, In Sequence
## Possession-level role mixes for NBA players from tracking data: reliable to describe, hard to use

*First draft, 2026-11-30. Authors: Luke Blommesteyn, Jaden Majumdar. [JADEN: author order, affiliations, and
whether you want to co-author this one at all, given the plan to move the tracking work to your 2015 SportVU
conversion (Section 8).] The LaTeX version in `tex/` is primary; this file mirrors its text and keeps a few extra
details. Figure data come from `scripts/make_data.py`.*

## Abstract

Positions describe NBA players badly, and data-driven roles are usually clusters of player-season statistics, so
they describe a player's average. We propose BORIS (Blended Occupation of Roles, In Sequence), which describes a
player as a mix over archetypes assigned possession by possession. From 5 Hz tracking of 900 games over two seasons
we extract 167,649 half-court possessions and fit Gaussian mixtures with six offensive and five defensive archetypes.
Player mixes are reliable, with archetype shares correlating 0.74–0.97 between odd and even games and 0.64–0.93
between seasons, and broad, with a median largest share of 35% on offense. Roles barely persist between possessions:
a player repeats his archetype 25.6% of the time against 24.2% expected from his mix. A second ball-dominant teammate
lowers a player's lead-handler share by 4.5 points, but teammate-specific shifts mostly fail to replicate across
seasons (−0.04 to 0.29 on offense, 0.00–0.10 on defense). BORIS mixes did not improve a plus-minus rating prior or a
minutes model. Combined with a defensive-scheme signal, a role-crowding signal for players who change teams improves
held-out stint prediction on two transaction events (95% CI +0.6 to +1.9 × 10⁻⁴ stint R²), although neither signal
alone clears zero; a prospective test is pre-registered for the 2027 trade deadline. BORIS is a reliable descriptive
vocabulary, not yet a predictive feature, and we report the negative results in full.

## 1. Introduction

Traditional positions, from point guard to centre, describe modern NBA players badly. The data-driven alternatives
cluster players on season statistics and call each cluster a role (Alagappan 2012; Lutz 2012; Kalman & Bosch 2020),
sometimes with soft weights over clusters (Kalman & Bosch 2020). In both cases the unit is the player-season, a
coarse summary of what a player does. Draymond Green screens, handles, cuts and spaces in the same game, and a centre
who sets a screen on one possession may sit in the dunker spot on the next. Player tracking records this directly,
so roles can be measured on each possession, where they happen.

We propose BORIS (*Blended Occupation of Roles, In Sequence*; formerly "Flux"), a possession-level model of player
roles. The name honours Boris Diaw, who played every position and fit no single role. Every (player, half-court possession) is described by a few positional features and softly assigned to
archetypes by a Gaussian mixture, and a player is the average of his possession-level memberships (Figure 1). This
is a mixed-membership view of roles, closer to topic models (Blei et al. 2003; Erosheva et al. 2004) than to
clustering players. The model family (a Gaussian mixture) is the same as in earlier player clustering (Lutz 2012;
Kalman & Bosch 2020), applied to a different unit. A possession-level mix promises three things a player-season
cluster cannot give: a measure of *how much* of each role a player occupies, a way to see that mix *change with
context* ("he becomes more of a spacer next to a second ball-handler"), and a vocabulary in which a player's fit on a
new roster can be expressed.

We built BORIS as part of a larger player-evaluation stack with a plus-minus rating (DUNCAN), a defensive-positioning
model (BOWEN), and a roster-fit framework (IGGY) whose first component forecasts minutes. In this paper we study the
roles alone and what they turned out to be good for, which is less than we expected. The mixes are reliable and look
right. The "in sequence" part reduces to independence, the context shifts mostly do not replicate, and the mixes add
nothing as inputs to ratings and minutes models. One use survives, as part of a rule for how much to trust a traded
player's rating on his new team, and it awaits a pre-registered prospective test.

Our contributions are as follows.
- We propose a possession-level, soft role model from tracking data with six offensive and five defensive archetypes
  and per-player mixes by season, month and teammate context (Sections 4, 5.1).
- We report split-half and season-to-season correlations of every archetype share, and we test directly whether
  roles persist from one possession to the next (Sections 5.2, 5.3).
- We test whether context effects replicate, covering teammate-specific shifts, pair effects and role-combination
  effects, and find that most do not (Section 5.4).
- We account for every downstream use, including five tests with no gain and one that passed on two events
  (Sections 5.5, 5.6).

Most BORIS analyses are descriptive and were run without a written protocol. Table 4 lists the downstream tests and
their order and marks the cases where a rule was written down.

## 2. Related work

Several studies replace the five traditional positions with clusters of players built from season statistics.
Alagappan (2012) proposed 13 positions from per-player box-score statistics; Lutz (2012) fitted a Gaussian mixture
by EM to box-score and shot-selection statistics, chose ten clusters by BIC, and related cluster combinations to team
winning; Bianchi, Facchinetti & Zuccolotto (2017) used self-organising maps and fuzzy clustering to derive five new
roles; and Muniz & Flamand (2022) found eight archetypes by community detection on a player-similarity network.
Kalman & Bosch (2020) came closest to a soft description. Their Gaussian mixture on playing-tendency metrics gives
each player probabilistic weights over nine style clusters, which they use to model lineup efficiency. In all of
these the unit is the player-season, so a soft weight expresses uncertainty about, or a blend of, a player's
*average* profile. BORIS uses the same model family (a Gaussian mixture) at a different unit, the player-possession,
so the mix is a measured frequency of roles occupied on the floor, and it can be split by teammate context or
followed from one possession to the next.

With tracking data, roles have mostly been used to align players across frames. Lucey et al. (2013) showed that
representing a team by dynamically assigned roles rather than identities makes formations comparable, Bialkowski et
al. (2014) scaled role assignment to a full soccer season, and Le et al. (2017) infer latent role assignments jointly
with per-role movement policies. In basketball, tracking has been used to factorise shooting into spatial bases
(Miller et al. 2014), infer defensive matchups and the spatial structure of defensive skill (Franks et al. 2015),
value possessions (Cervone et al. 2016), detect screens, drives and post-ups with defensive assignments (Keshri et
al. 2019), classify play calls (Wang & Zemel 2016), retrieve plays by sketch (Sha et al. 2016), and group possessions
by their sequence of actions with a topic-model-style hierarchy (Miller & Bornn 2017). The last is the closest in
spirit. It is a mixed-membership description of *possessions*, whereas BORIS is a mixed-membership description of
*players*, built from possession-level units.

Grade-of-membership models gave each individual partial membership in several pure types (Woodbury, Clive & Garson
1978), and topic models (Blei, Ng & Jordan 2003) and mixed-membership models of documents and networks (Erosheva et
al. 2004; Airoldi et al. 2008) made the idea standard. BORIS is a simple, two-stage version, an ordinary finite
mixture (McLachlan & Peel 2000) over player-possessions with a player's membership vector estimated afterwards as the
average posterior. It has no player-level prior and no sequence model; Section 5.3 asks whether the latter is needed.

Whether a player's value depends on his teammates has been studied with skill-level lineup synergies (Maymin, Maymin
& Shen 2013), complementary skill sets (Kuehn 2017) and productivity spillovers (Arcidiacono, Kinsler & Price 2017),
and Lutz (2012) and Kalman & Bosch (2020) relate role combinations to winning and lineup net rating. Player ratings
that BORIS might inform include adjusted plus-minus models (Rosenbaum 2004; Sill 2010), DARKO (Medvedovsky & Patton)
and our own DUNCAN; Terner & Franks (2021) review the area. Our replication tests of teammate shifts and role pairs
bear on how much of this context structure two seasons of data can identify.

Where a decision rule existed, we report when it was recorded relative to the results (Nosek et al. 2018). Most of
this paper is exploratory, and Gelman & Loken (2014) explain why analyses chosen after seeing data overstate effects.

All references were checked against publisher, proceedings, Crossref, arXiv or original pages (see `tex/refs.bib`).

## 3. Data

### 3.1 Tracking

We use two seasons of optical tracking at 5 Hz in one common format (`TRACKING_FORMAT.md`), with player and ball
positions in feet, the origin at centre court, and the ten players on court in every frame. The 2025-26 data run from
19 January 2026 to 13 June 2026 (654 games yield possessions) and the 2026-27 data from 20 October to 22 November
2026 (246 games). [CHECK: whether the 2025-26 range includes playoff games, and whether to drop them.] The two
seasons come from different public feeds. The 2025-26 feed sends positions in fragments, so a player missing from a
frame keeps his last position for up to one second; in the 2026-27 feed all ten players are observed in far more
frames. [CHECK: source attribution and terms of use for both feeds before submission.] Player identifiers are NBA
person ids, so tracking joins to box scores and play-by-play.

### 3.2 Possessions

We thin frames to 2.5 Hz. The ball holder is the on-court player nearest the ball if he is within 4 ft and the ball
is below 8 ft. A possession is a run of frames in which every holder is on one team; it bridges holder-less gaps of
up to 3 s and ends at a lineup change. We crop each possession to its half-court part, which starts when the ball
crosses into the half where the possession ends, and keep it if that part lasts at least 4 s. This yields 167,649
half-court possessions, 117,040 in 2025-26 and 50,609 in 2026-27, with median half-court durations of 8.0 s and
6.8 s.

### 3.3 Features

For each of the five attackers on a possession we compute the share of frames on the ball, the number of touches
(clipped at 3), the mean distance to the ball and to the attacked rim, the shares of frames in the paint, in the
corners and above the break, the share of frames within 6 ft of the ball handler while off the ball (screens and
handoffs), and the mean speed. For each defender we compute the mean distance to his own rim, the paint share, the
share of frames as the handler's nearest defender, the mean distance to the nearest attacker, the share of frames
closer to the rim than that attacker ("between man and basket"), and the mean speed. Distances are log-transformed
and all features standardised.

## 4. Method

### 4.1 Archetypes

For each side of the ball we fit a Gaussian mixture with diagonal covariances (McLachlan & Peel 2000) to a random
sample of 200,000 player-possessions, with four initialisations in scikit-learn (Pedregosa et al. 2011) and K = 6
components on offense and K = 5 on defense. Let x_ip be the standardised feature vector of player i on possession p.
Each player-possession receives soft memberships r_ip in the simplex Δ^(K−1), equal to the posterior component
probabilities,

    r_ipk = π_k N(x_ip | μ_k, Σ_k) / Σ_j π_j N(x_ip | μ_j, Σ_j),          (1)

where Σ_k is diagonal. We set K by hand for interpretability rather than selecting it by a criterion. [CHECK: whether
any BIC or held-out likelihood comparison of K was run; none is saved.]

### 4.2 Player mixes

A player's mix is his mean membership over his half-court possessions P_i on that side,

    r̄_i = (1 / |P_i|) Σ_{p ∈ P_i} r_ip,                                    (2)

reported for players with at least 400 possessions (445 on offense, 448 on defense; median about 1,680). We compute
the same average by season (at least 150 possessions) and by calendar month (at least 60). We also report the
normalised entropy of the mix,

    H_i = −(1 / log K) Σ_k r̄_ik log r̄_ik.                                  (3)

### 4.3 Context

For each player i and each of his three most frequent teammates j, the context shift is

    δ_ij = r̄_i^(+j) − r̄_i^(−j),                                            (4)

where r̄_i^(+j) and r̄_i^(−j) average over possessions with and without j on the floor (each at least 120
possessions). On offense we compute the same shift for possessions with *any* other ball-dominant teammate on the
floor, where a ball-dominant player is one whose own mix is at least 35% lead handler.

### 4.4 Sequence

Let a_ip = argmax_k r_ipk be the most likely archetype and h_ik the share of player i's possessions with a_ip = k. We
compare the observed share s_i of consecutive possessions in the same game on which a_ip is the same with the rate
implied by independent draws from his own hard-assignment shares,

    e_i = Σ_k h_ik².                                                         (5)

If roles carried over from one possession to the next, s_i would exceed e_i.

### 4.5 Validation

We measure the reliability of mixes by the correlation of each archetype share between odd- and even-numbered games
(by game id) and between seasons. For context replication we take every (player, teammate) context with at least 60
possessions in each of the four cells (with or without × two halves) and correlate the shift δ_ij between odd and
even games and between 2025-26 and 2026-27 (`boris_validate.py`). For validation the mixture is refitted
identically, with the same seed and sample.

## 5. Results

### 5.1 The archetypes

Table 1 lists the archetypes with their mean feature profiles; the names are ours. Offensive archetypes separate
mainly by touches and distance to the rim. Two off-ball archetypes have no touches (interior off-ball, spacer), two
perimeter archetypes have about one touch (one-touch swing) or two (second-side creator), and two are ball-dominant
(interior hub near the rim and handler, lead handler above the break). Defensive archetypes separate by depth and by
whether the defender is guarding the ball.

**Table 1.** BORIS archetypes: share of all player-possessions and membership-weighted mean features (`mix.json`).
Distances in feet, speed in ft/s; the other columns are shares of frames.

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

### 5.2 Player mixes are broad and reliable

Figure 2 shows offensive mixes for twelve familiar players, and Figure 3 shows the reliability of all mixes. The
orderings match basketball intuition. Gobert (49%) and Allen (47%) are about half interior off-ball, Jokić is the
most interior-hub player in the set (37%), Robinson the most spacer (39%), and Brunson the most lead handler (36%).

The mixes are broad. The median player's largest offensive share is 35% (10th–90th percentile 27–45%), and the
median normalised entropy (Equation 3) is 0.89 on offense and 0.95 on defense, where a uniform mix would be 1. The
league's highest-usage guards are in the lead-handler archetype on only about a third of their half-court possessions
(Gilgeous-Alexander 32%, Dončić 35%, Brunson 36%), and the one-touch-swing share lies between 15% and 23% for 80% of
players. Defensive mixes are closer still to uniform, with a median largest share of 32% against 20% for a uniform
five-way mix.

Broad mixes are not noisy (Figure 3). Every archetype share correlates at least 0.74 between a player's odd and even
games on offense and at least 0.81 on defense (0.81–0.96), and the interior, spacer and lead-handler shares are above
0.95 (interior off-ball 0.97, spacer 0.95, interior hub 0.96, lead handler 0.97; one-touch swing 0.74, second-side
creator 0.83). Between seasons the correlations are 0.64–0.93 on offense and 0.74–0.93 on defense (311 players,
derived for this draft from the `by_season` mixes in `mix.json`). The least reliable shares are those with the least
spread between players, namely one-touch swing and second-side creator on offense (standard deviation across players
2–3 points, against 7–11 for the others) and ball pressure on defense. Because the mixture was fitted on both seasons
together, the between-season figure is not fully out of sample.

### 5.3 "In sequence": roles barely persist between possessions

If a player's possession-level role carried information beyond his mix, for example a stretch of possessions as a
screener followed by a stretch spacing, his archetype on consecutive possessions would agree more often than his mix
implies (Equation 5). Figure 4 shows that it barely does. On offense, a player's most likely archetype repeats on
25.6% of consecutive possessions against 24.2% expected from his own mix; on defense the rates are 26.2% and 24.5%.
The excess is positive for most players but small, with a median of 1.4 points on offense (10th–90th percentile −0.1
to 3.1). Given the mix, possession-level roles are close to independent draws. This in-sample summary uses hard
assignments and does not rule out sequence structure in the soft memberships or at the level of plays, but it means
that "in sequence" in the name currently describes the unit of measurement rather than a finding. [JADEN: keep the
name, or rename the last word?]

### 5.4 Context: teammate shifts mostly do not replicate

Figure 5 summarises the context analyses. When another ball-dominant teammate is on the floor, a player's offensive
mix moves in the expected direction (Figure 5a; 120 players). His lead-handler share falls by 4.5 points (95%
interval across players ±1.1) and his interior-hub share by 1.2, while his spacer share rises by 3.5 and his interior
off-ball share by 2.9. Two ball-handlers share the ball, and the one without it spaces or cuts. This is an in-sample
average, and its intervals ignore the dependence of possessions within a game.

Teammate-specific shifts, of the form "player A becomes more of a spacer next to teammate B", are what a soft-role
model would be most useful for, and they are what fails. Within a season, shifts for a given teammate correlate
0.13–0.47 between odd and even games on offense (1,283 contexts) and 0.14–0.19 on defense (1,281) (Figure 5b,c).
Across seasons the offensive correlations fall to −0.04 to 0.29 (619 contexts). Lead handler (0.29) and spacer (0.17)
carry over best, interior off-ball and interior hub reach 0.13, one-touch swing 0.06 and second-side creator −0.04.
Defensive shifts are essentially zero across seasons (0.00–0.10; 616 contexts). The naive Fisher intervals in Figure
5 treat the 619 cross-season contexts as independent, although each player contributes up to three, and eleven
archetype shares were tested. A fair reading is that the size of the lead-handler and spacer shifts partly persists,
the interior shifts may, and defensive shifts do not. [CHECK: cluster-robust (by player) intervals for the
replication correlations; not computed.]

We tried two further context ideas on the player page that displays BORIS and removed both. Teammate-pair effects on
scoring margin, estimated by a ridge regression of the rating model's stint residuals on pair indicators fitted
separately in each season, did not replicate. Their cross-season correlation was first reported as −0.06; a rerun a
day later (2026-11-27), with more 2026-27 data, gave 0.007 over 282 pairs with at least 300 shared possessions in
both seasons (−0.15 over 19 pairs with 800 or more). The 95% interval at n = 282 is about ±0.12, so small real
effects are not excluded, but per-pair effects are not usable. A grid of role-combination effects (which pairs of
roles beat their parts) used a separate, player-level clustering of season style features rather than BORIS. Fitted
on 2025-26 and scored on 2026-27, it changed held-out stint R² by −0.0007 (15,757 test rows).

### 5.5 Downstream uses

Table 2 lists every place BORIS has been used as an input. Five tests found no gain; we treat the mover pull in
Section 5.6.

In a development harness for tracking-based inputs to the DUNCAN rating (six 21-day test blocks, 663 games, every fit
point in time), two arms used BORIS mixes. A role-aware box-score prior interacts box statistics with the player's
mix, and a similarity prior for thin-sample players fits a ridge from mix to rating residual. Neither met the
pre-stated candidate rule, and the similarity prior was worse on both stint R² and game log loss. An involvement
weighting from BORIS possession features (on-ball share) also failed.

In IGGY's minutes model, six offensive and five defensive shares plus mix-similarity pair features did not help
arrivals or season openers (+0.015 minutes MAE on arrivals and openers, 95% CI −0.014 to +0.044; +0.010 against
shuffled mixes). The test is weak. The tracking-era training window had no season openers, and the 1,522 arrival rows
give a wide interval (+0.060, CI −0.054 to +0.180).

Two IGGY components are not evidence for BORIS. IGGY's skill-synergy terms, which improve held-out stint error
slightly (0.015%, CI 0.009–0.021%), are built from eight *box-score* skills (usage, three-point attempts, rim
attempts, assists, offensive and defensive rebounds, blocks, steals), not from BORIS. IGGY's rotation model, which is
meant to describe coaches' staggering and composition rules in terms of BORIS roles, is specified but not built.
[JADEN: the rotation model is where BORIS was supposed to matter most; worth deciding whether it gets built on
box-score roles instead.]

Descriptively, real moves change the role composition of a team's on-court time (`trade_skill.py`). Across 72
receiving teams (44 in-season, 28 offseason), the total-variation distance between the possession-weighted offensive
mix in the 10 games before and after an arrival is 0.028, against 0.021 between two consecutive 10-game windows
before it (difference CI +0.004 to +0.011). Because the mixes are measured before the move, this result concerns who
plays, not players changing roles. Letting arrivals take exactly the departed players' seconds predicts the post-move
composition better than no change (TV 0.020; CI of the difference −0.011 to −0.005).

**Table 2.** Every downstream use of BORIS. Stint R² and log loss are given realised lineups. CIs are 95% from
resampling games (team-games for IGGY).

| Use | Test | Result | Verdict |
|---|---|---|---|
| Role-aware box prior (C) | 6 dev blocks, 663 games | stint R² .005923 vs .006022 (CI −.000289, +.000078); log loss .55426 vs .55269 | no gain |
| Similarity prior (D) | same | .005864 (CI −.000289, −.000030); log loss worse (CI +.00115, +.00505) | worse |
| Involvement weights (B_off, g 0.3) | same | .005986 (CI −.000152, +.000076) | no gain |
| IGGY minutes, arrivals + openers | 2026-27, 6,233 rows | +0.015 min MAE (CI −0.014, +0.044); vs shuffled +0.010 | no gain (weak) |
| Mover pull (H) | same dev blocks, all stints | .006048 (CI −.000006, +.000058) | not a candidate |
| Mover pull, two events | mover stints | see Table 3 | positive, combined only |
| IGGY skill synergy | — | uses 8 box-score skills, not BORIS | not BORIS |
| IGGY rotation model | — | specified, not built | untested |

### 5.6 Role crowding for players who change teams

Table 3 and Figure 6 report the one positive result. Because plus-minus ratings travel imperfectly, DUNCAN-2 pulls
every player who changes teams halfway back to his box-score prior m,

    θ ← m + k(θ − m),   k = 0.5.                                             (6)

We define the *role-crowding change* of mover i as how much more or less of his roles his new team already covers,

    Δ_i = | r̄_i · occ(T_new) − r̄_i · occ(T_old) |,                          (7)

where r̄_i is his offensive mix from months before the cutoff and occ(T) the possession-weighted mean mix of T's
other players. Within each event we z-score Δ_i across movers and set the offensive pull

    k_i^off = clip(0.5 − b_off · z_i, 0.05, 0.95).                           (8)

BOWEN's change in team scheme depth sets k_i^def the same way. The average pull stays 0.5, and only its allocation
changes. The pre-declared arm is b_off = b_def = 0.15; negative b is the placebo direction.

On the 2026 trade deadline and 2026 offseason (151 movers in the original run), the combined arm improved stint R²
on stints with a mover from 0.003343 to 0.003430 (CI of the gain +0.25 to +1.46 × 10⁻⁴). Stronger arms did better,
and the placebo did worse (Figure 6). Taken alone, the BORIS component does not clear zero. The (0.15, 0) arm gains
+0.47 × 10⁻⁴ (CI −0.04 to +0.95) and the (0.30, 0) arm +0.86 (CI −0.01 to +1.66). The BOWEN component alone does not
clear zero either ((0, 0.15) +0.40, CI −0.03 to +0.84; (0, 0.30) +0.53, CI −0.23 to +1.31). The support for BORIS
here is the monotone pattern across the grid, including a significantly worse reversed arm ((−0.15, 0): −0.58, CI
−1.05 to −0.08), not a significant gain of its own. The strongest combined arm, (0.30, 0.30), gains +1.37 (CI +0.34
to +2.38). Only 25 of 58 deadline movers had a pre-cutoff mix, because tracking starts in January.

An audit found two problems with the original run. Movers were selected using their later playing time, and the
BORIS mixture (and BOWEN's network) had been fitted on data that included post-cutoff games. The corrected rerun
selects movers from transactions at the cutoff and refits the mixture (and retrains BOWEN) on pre-cutoff data only
(Table 3). The combined arm survives and is slightly stronger, at +1.26 × 10⁻⁴ (CI +0.62 to +1.88), and the placebo
is worse. Most of the gain comes from the offseason event. The corrected run did not report the BORIS-only arm. DARKO
(Medvedovsky & Patton) remains ahead on these stints. Because the rule was written into the script and
`court-live/HOLDOUT.md` only after the retrospective numbers existed (Table 4), the retrospective result is
exploratory. The prospective test, with the rule frozen, is the 2027 trade deadline.

**Table 3.** Mover pull, original and corrected runs. Stint R² on post-cutoff stints with a mover (given realised
lineups); gains ×10⁻⁴ with 95% CIs from resampling games.

| | Original | Corrected |
|---|---|---|
| Movers (deadline / offseason) | 58 / 93 | 61 / 107 |
| with a pre-cutoff BORIS mix | 25 / 86 | 35 / 104 |
| Flat pull 0.5 (DUNCAN-2) | 0.003343 | 0.003306 |
| Combined rule (0.15, 0.15) | 0.003430; +0.87 (+0.25, +1.46) | 0.003432; +1.26 (+0.62, +1.88) |
| Placebo (−0.15, −0.15) | 0.003240; −1.03 (−1.62, −0.43) | 0.003166; −1.40 (−2.05, −0.76) |
| BORIS only (0.15, 0) | 0.003390; +0.47 (−0.04, +0.95) | not run |
| DARKO | 0.004267 | 0.004311 |

**Table 4.** Registration and reporting order (repository commit times and result-file times, 2026, US Eastern).
Most BORIS analyses are descriptive and had no protocol. Where a rule was written into a script header, the script
was committed after its results file was written, so the order cannot be shown from the repository.

| Analysis | Rule recorded | Results | Decisive comparison |
|---|---|---|---|
| Archetypes and mixes | none (descriptive) | 26 Nov 18:30 | — |
| Reliability, teammate shifts | none | 26 Nov 21:35 | split-half and cross-season r |
| Pair-effect replication | none | 26 Nov (printed); rerun 27 Nov | cross-season r |
| Mover pull, retrospective | script header, committed 27 Nov 01:40 | 27 Nov 01:39 | (0.15, 0.15) − DUNCAN-2 |
| Mover pull, prospective | HOLDOUT.md, 27 Nov 01:40 | pending (2027 deadline) | same arm, no retuning |
| Rating-input arms (C, D, B_off, H) | script header, committed 27 Nov 02:24 | 27 Nov 02:13 | candidate rule |
| Chronological correction | AUDIT.md plan, 27 Nov 02:57 | 27 Nov 12:49 | same arm, pre-cutoff models |
| Trade composition | none (descriptive) | 30 Nov 00:11 | move vs placebo drift |
| IGGY minutes, archetype arms | IGGY_V2.md, 30 Nov 00:44 | 30 Nov 01:06 | A1 − A0 and A1 − A1s |

## 6. Discussion

BORIS does what a role description should. Shares are stable within and across seasons, the orderings are
recognisable, and the soft mix says something a label cannot. A "lead handler" spends two thirds of his half-court
possessions doing something else, and most players spend a fifth of theirs as a one-touch swing. Defensive
archetypes separate players less than offensive ones. [JADEN: does the broadness match your SportVU-era intuition,
or is it a symptom of the possession-level features being coarse?]

BORIS is not yet a sequence model. Given a player's mix, his possession-level archetype is close to an independent
draw. Either possession-level roles really are assigned afresh each trip, or our features, which average over a whole
possession, are too coarse to see persistence that exists at the level of actions within possessions. Finer units
(actions, screens, or a hidden-state model over possessions) could test the second reading, and we have not tested
it.

Context is the weak link. The appeal of soft roles was that a player's mix would move with his teammates, and that
this would let a model say how a player fits a new roster. The average response to a second ball-handler is real and
intuitive, but teammate-specific shifts mostly do not reproduce from one season to the next, and on defense not at
all. The same pattern recurs across the project at every grain. Per-pair effects on scoring margin, role-pair synergy
and teammate shifts in role all fail to replicate with two seasons of data, while low-dimensional, pooled structure
(one ball-handler response; a few dozen box-score skill interactions) survives.

As a feature for ratings and minutes, BORIS added nothing, which matches the broader finding in this project that
tracking data gave no rating-input edge at about 900 games. The movers result is a modest exception. It shows a
monotone dose–response across two events and a significant gain only together with the defensive signal, and its
prospective test is still to come.

## 7. Limitations

The data cover two partial seasons from two feeds. Tracking for 2025-26 begins in mid-January, 2026-27 covers its
first month, and the feeds differ in completeness, so cross-season comparisons mix true change with feed
differences. The archetype definitions used for the reliability and descriptive results saw both seasons; only the
corrected movers run refits on pre-cutoff data. We chose K by hand and saved no model-selection criterion, so results
could depend on K and on the diagonal covariance. Features are means over the half-court part of a possession, which
blurs actions within it and is the likely limit on the sequence analysis.

The context intervals are optimistic because they ignore within-game dependence, contexts sharing a player, and the
number of archetypes tested. No analysis in Sections 5.1–5.4 had a protocol. The movers result rests on two events.
Its game-resampled intervals ignore event-level variance, the BORIS component is not significant on its own, and the
rule was recorded after the retrospective result. Finally, the downstream tests were development tests. The
rating-input harness tried about twenty arms on six blocks, and the IGGY archetype test lacked season openers in
training.

## 8. Future work

We plan to move the tracking and archetype work to the public 2015-16 SportVU release (25 Hz) [CHECK: number of
games in the release], whose conversion to our tracking format (`TRACKING_FORMAT.md`) Jaden owns. More games and a
full set of teammate contexts would give enough contexts and movers to replace the two-event and two-season tests
here with real ones. [JADEN: timeline for the SportVU conversion; whether this paper waits for it.] We also plan to
refit the mixture point in time throughout, compare K by held-out likelihood, test sequence structure at the action
level (screens, cuts, handoffs) or with a hidden Markov model, score the pre-registered mover rule at the 2027 trade
deadline, and, if IGGY's rotation model is built, test BORIS roles against box-score roles there.

## 9. Conclusion

We presented BORIS, which measures roles possession by possession and describes a player as a mix. The mixes give a
reliable and readable picture of how NBA players are used. Persistence across possessions, teammate-specific
adaptation and value as a predictive input did not hold up in two seasons of tracking data. BORIS is best used as a
description. Its one predictive role, flagging movers whose roles are crowded or freed on a new team, is small and
awaits a prospective test.

## Reproducibility

Code and results are in the `court-model` repository. The code is in `archetypes.py`, `archetype_mix.py`,
`boris_validate.py`, `pair_validate.py`, `trade_skill.py`, `ms_movers_trk.py`, `chrono_reps.py`,
`corrected_movers_trk.py`, `trk_bench.py` and `iggy_v2.py`; the results are in `results/archetypes/{mix,validate}.json`,
`results/corrected/movers_trk.json`, `results/iggy_v2/eval.json` and `results/trade_skill/trade_skill.json`, with
PC-only `results/latent/ms_movers_trk.json` and `results/trk/bench*.json` (copies in `paper/boris/sources/`); and the
evidence audit is `AUDIT.md`. Figure data are produced by `scripts/make_data.py`. [JADEN: data availability
statement; the tracking feeds cannot be redistributed as-is. CHECK: confirm.]
