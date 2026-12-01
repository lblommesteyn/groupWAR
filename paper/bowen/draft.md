# BOWEN: Benchmark Of Where Each defender Needs-to-be. Separating league, scheme and player in NBA defensive positioning, and what the player part is not

*First draft, 2026-11-30. For rewriting. [JADEN: author order; co-author on this one or acknowledged? affiliations,
target venue.] Authors: Luke Blommesteyn, Jaden Majumdar.*

## Abstract

Where an NBA defender stands depends on the league, on his team's scheme, and on the player himself. We propose BOWEN
(Benchmark Of Where Each defender Needs-to-be), a transformer world model that separates the three. Trained on tracking
from 900 games of the 2025-26 and 2026-27 seasons, BOWEN predicts each defender's position from everything except his
own position, once as a league baseline and once conditioned on a possession-level scheme code and a team-season
embedding. Across 17.2 million out-of-fold defender-frames, the scheme lowers mean error from 5.81 to 5.59 ft. The
player residual (the positioning deviation) is stable. Its signed depth correlates 0.75 across seasons and keeps
r = 0.67 for 72 players who changed teams, while scheme depth follows the team. A three-component mixture improves the
density by 0.31 nats per frame, and a learned defender level adds about five times as much as a team hierarchy (0.052
vs 0.011 nats), so much of the deviation is a modelled player habit. In 43,541 shot possessions its coefficients on
points are near zero and change sign between folds, and it does not improve a plus-minus rating (stint R² gain
+0.00005, CI −0.00007 to +0.00017). BOWEN is therefore a scouting description of positioning, not a measure of
defensive quality. Its scheme code partly sees the future, and a pre-specified human review and prospective test are
not yet scored.

## 1. Introduction

Where should the weak-side corner defender be on a given possession? The answer depends on the league (everyone sinks
toward the paint when the ball is driven), on the team (some schemes stay attached to shooters, some send help early),
and on the player (some always lean a step deeper). Defensive metrics built from box scores or plus-minus mix the three
together. Tracking-based metrics usually grade outcomes near a defender, such as how open his shots were, rather than
where he stood (FiveThirtyEight's DRAYMOND, Silver 2019; Franks et al. 2015).

We propose BOWEN, a model of defensive position itself. A transformer predicts where defender k stands at each frame
from the five attackers, the ball, the shot clock and the other four defenders, but never from k's own position or
(in v1) his identity. A conditioning token carries his team's scheme. With probability 0.3 in training it is replaced
by a "no scheme" token, so the same network also gives a league baseline. The identity

    y = μ_league + (μ_scheme − μ_league) + (y − μ_scheme)                                   (1)
        league      scheme shift (team)     positioning deviation (player)

then attributes each defender's spot to three sources. The model is named for Bruce Bowen, who was where the Spurs'
scheme needed him. It was briefly called DRAYMOND, a name FiveThirtyEight had already given to an unrelated 2019
defensive metric.

The obvious hope is that the third term measures execution, so that a defender far from where his scheme wants him is
making a mistake. We test this hope from several directions and mostly do not find support for it. The deviation is a
stable property of the player that travels with him to a new team, as a skill would, and as a habit or a role would
too. It has no detectable link to points and does not help a rating. Our contribution is the decomposition, evidence
that its team and player parts behave as they should, and an account of what the player part can and cannot be
called. In detail, we make five contributions.

- We propose a one-network decomposition of defensive position into league, scheme and player parts, with
  conditioning dropout and two-fold cross-fitting by game, so every residual is out of sample (Section 4).
- We show that the parts behave as labelled. Knowing the scheme lowers error, the player part is reliable within and
  across seasons and follows movers, and the scheme part follows the team (5.1, 5.2).
- We introduce v2 and v3 refinements, a mixture head and a hierarchical team/defender model. After the mixture, the
  defender level is the largest gain and the team levels add little (5.3).
- We report negative results and diagnose the misses. The deviation has no link to points and gives no rating gain,
  the expected spot contains hindsight, and we trace where large misses come from (5.4, 5.5, 6).
- We pre-specify two tests that remain to be run, a blinded human review and a prospective test on games captured
  after training, both with decision rules committed before any result (7).

## 2. Related work

Plus-minus ratings estimate a player's defensive value from the scoring margin of the lineups he plays in (Rosenbaum
2004; Sill 2010). Modern public models such as RAPTOR (Silver 2019) and DARKO add box-score and tracking information,
but defense remains the noisier half. Tracking-based metrics look at what happens near a defender. The closest by name
is FiveThirtyEight's DRAYMOND (Defensive Rating Accounting for Yielding Minimal Openness by Nearest Defender; Silver,
July 2019), a rating in points per 100 possessions that credits each shot to its nearest defender and rewards
defenders whose shots are contested. Our model was briefly called DRAYMOND too, and was renamed to avoid the clash.
The two answer different questions. FiveThirtyEight's DRAYMOND grades the openness of shots after the fact, while
BOWEN asks where a defender stands relative to where his team's scheme would put him, on every frame, whether or not a
shot follows. Franks et al. (2015, AoAS) infer who is guarding whom from tracking data and build spatial measures of
defensive skill on top of the inferred matchups, and Keshri et al. (2019, JQAS) also infer defensive assignments, as
an input to event detection. BOWEN deliberately does not use a matchup model, so assignments are part of what it
cannot see (Section 6).

Comparing a defender with a learned "ghost" comes from Le et al. (Sloan 2017; ICML 2017), who train imitation-learning
policies on tracking data to predict where defenders would have been, and from interactive tools that synthesise
defensive responses to a sketched play (Seidl et al., Sloan 2018). Generative trajectory models for basketball use
conditional VAEs (Felsen et al., ECCV 2018), programmatic weak supervision (Zhan et al., ICLR 2019) and graph-based
variational recurrent models (Yeh et al., CVPR 2019), and relational inference recovers interaction structure from
trajectories (Kipf et al., ICML 2018). BOWEN differs in two ways. It predicts a static density per frame rather than
rolling out a policy, and it is built around an explicit identity that splits position into a league part, a team
part (a learned possession-level scheme code plus a team-season embedding) and a player residual, all from one network
with conditioning dropout. We borrow the term "world model" loosely from Ha & Schmidhuber (2018); ours models the
defense given the offense, not an environment for planning.

Expected possession value (Cervone et al. 2016, JASA) and its deep-learning successors (DeepHoops, Sicilia et al.,
KDD 2019) put a point value on each moment of a possession, and space models in soccer value where players stand
(Fernández & Bornn, Sloan 2018). These are the natural route from a positioning deviation to points. Our own attempt
(Section 5.5) uses a much simpler shot-level model and finds nothing, and an EPV link is future work.

Team defensive scheme is usually studied through labelled actions. Ball-screen coverages such as switching, going over
or under, and trapping can be recognised from tracking data and summarised by team (McIntyre et al., Sloan 2016).
BOWEN's scheme code is unsupervised, and whether it lines up with such coverage labels is untested (Section 10).

The network uses transformer encoders (Vaswani et al. 2017) and a variational posterior for the scheme code (Kingma &
Welling 2014). Out-of-fold predictions by two-fold cross-fitting follow the logic of Chernozhukov et al. (2018), so
every residual we analyse comes from a network that did not train on that game. We score densities with the log score
(Gneiting & Raftery 2007). The prospective test and the human-review comparison follow the argument for fixing
analyses before results (Nosek et al. 2018; Gelman & Loken 2014), and the review will measure agreement with
Krippendorff's alpha (Krippendorff 2019).

Relative to this work, we contribute a defensive positioning model that separates league, team and player on every
tracked frame, evidence that the team and player parts are stable and travel the way they should, and a set of
negative and cautionary results that bound what the player part can be called. These are no link to points, no rating
gain, and a residual that is mostly a habit and partly hindsight.

All references were checked against a publisher, proceedings, Crossref or arXiv record (see tex/refs.bib comments).

## 3. Data

### 3.1 Tracking

We use player and ball positions for the 2025-26 season from 19 January 2026 (654 games to 13 June 2026: 563
regular-season, 6 play-in and 85 playoff games) and for 2026-27 from opening night to 22 November 2026 (246 games).
They come from two public web feeds, converted to one format (centre-court origin, feet). Both feeds are sampled at
5 Hz, and we thin frames to 2.5 Hz. [CHECK: the explainer site says "25 Hz positions"; the repository's format notes
say 5 Hz.] [JADEN: data availability statement: the 2026-27 feed's robots.txt disallows automated access; the games
were a one-off download.]

### 3.2 Possessions

The ball holder is the nearest player within 4 ft of a ball below 8 ft. A possession is a run of frames in which every
holder belongs to one team, cropped to its half-court part and kept if that part lasts at least 4 s, up to 24 s. We
rotate coordinates so the offense attacks the rim at r = (41.75, 0). This gives 167,649 half-court possessions
(117,040 and 50,609), 60 team-seasons, and 17,241,100 defender-frames in which all ten players are located.

A frame is *dead ball* if the shot clock has not moved over the last two frames (free throws, timeouts, inbounds).
13,439,165 defender-frames are live and 3,801,935 dead. "Early season" below means a team's first 10 tracked games in
a season (4,143,255 live frames); for 2025-26 these are in January.

### 3.3 Attacker descriptors

Each attacker carries 11 standardised numbers per player-season: three-point attempts per 36 minutes, shrunk
three-point percentage (K = 150 attempts), free-throw attempts, assists and rim attempts per 36, and his six BORIS
offensive role shares (our possession-level archetype mixture). They are computed from each full season, so they
include games after the frame being predicted (Section 9).

### 3.4 Defensive situations

For breakdowns, we label each defender-possession from his tracking features. It is *on ball* if he guards the handler
at least 40% of the time, else *interior* if he is in the paint at least half the time, else *perimeter stay-home* if
his mean distance to the rim is at least 22 ft, else *help / rotation*. Their shares of frames are 16%, 24%, 18% and
42%.

### 3.5 Cross-fitting

We split games at random into two folds (seed 0). Each fold is predicted by a network trained on the other, so every
prediction in this paper is out of fold by game. Team-season and (in v3) defender embeddings are learned from the
other fold's games of the same season.

## 4. Model

The network has a decoder that predicts a density for defender k at one frame, a scheme encoder that reads the whole
possession, and a conditioning vector that joins them.

### 4.1 Decoder

For defender k at frame t, each of the five attackers is a token (x, y, vx, vy, holder, 11-dim descriptor) and each of
the other four defenders a token (x, y, vx, vy). A ball token (x, y, z), a clock token (shot clock, time into the
possession) and a query token that carries the conditioning vector c complete the input; we write x₋ₖ,ₜ for all tokens
except k. A three-layer transformer encoder (width 128, 4 heads) reads them, and the query output parameterises a
mixture of isotropic Gaussians for k's position,

    p(y | x₋ₖ,ₜ, c) = Σₘ₌₁..M πₘ N(y; μₘ, σₘ² I)                                                (2)

with M = 1 in v1 and A and M = 3 in B and v3. The *expected spot* is the mean of the most likely component,

    μₖ,ₜ = μ_m*,   m* = argmaxₘ πₘ.                                                             (3)

### 4.2 Scheme code

A second encoder reads the same tokens at every frame of the possession (again without k), pools each frame, and runs a
bidirectional GRU over time. Its final state gives a Gaussian posterior for an 8-dimensional code,

    q(z | x₋ₖ,₁:T) = N(z; m, diag(s²)),                                                         (4)

penalised by its KL divergence from N(0, I) with weight 0.01. Because k is excluded, one player cannot define his own
scheme. Because the GRU is bidirectional, z sees the whole possession, including how k's teammates reacted later; we
return to this in Section 6.

### 4.3 Conditioning

In v1 and v2 the conditioning vector is a linear map of the scheme code and a team-season embedding,

    c = W [z, e_team-season].                                                                   (5)

With probability 0.3 per training possession, c is replaced by a learned "no scheme" vector. At prediction time we run
the network with both, which gives μ_scheme and μ_league in (1) from the same weights.

### 4.4 v3 hierarchy

v3 writes the team part as e_team + e_team-season and adds a defender embedding,

    c = W [z, e_team + e_team-season, b · e_def],   b ~ Bernoulli(0.5) in training.            (6)

Each level ℓ ∈ {team, team-season, def} has a Gaussian prior e_ℓ ~ N(0, σ_ℓ² I) whose spread is learned, through a
MAP penalty scaled once over all training defender-frames. Dropping the defender term with probability 0.5 gives v3
three readouts: league, scheme, and scheme + player. The learned spreads were 0.111 (team), 0.114 (team-season) and
0.089 (defender).

### 4.5 Training

The loss is the negative log-likelihood (NLL) of (2) on valid frames, plus the KL term and, in v3, the prior penalty,

    L = −(1/|V|) Σ_(k,t)∈V log p(y | x₋ₖ,ₜ, c) + 0.01 KL(q ‖ N(0, I))
        + λ Σ_ℓ (‖e_ℓ‖² / (2σ_ℓ²) + n_ℓ log σ_ℓ),                                               (7)

where V is the set of valid sampled frames, n_ℓ the number of entries in level ℓ, and λ one over the number of training
defender-frames. We use AdamW with a one-cycle learning rate to 1e-3, 12,000 steps of 192 possessions, 6 sampled frames
per possession and a random target defender per possession. v1 was trained on a local GPU, and v2 and v3 on cloud A10G
GPUs with the same seed and folds.

### 4.6 Variants

The table lists the four networks compared below.

| Model | Training frames | Head and conditioning |
|---|---|---|
| v1 | all | one Gaussian; z + team-season |
| A (v2) | live only | one Gaussian; z + team-season |
| B (v2) | live only | three-component mixture; z + team-season |
| v3 | live only | mixture; z + team + team-season, + defender (dropped w.p. 0.5) |

### 4.7 Outputs and labels

The *scheme shift* is μ_scheme − μ_league and the *positioning deviation* is y − μ_scheme. We report both as a
distance and as a signed *depth*, the defender's distance to the rim minus the expected spot's distance to the rim,

    δₖ,ₜ = ‖yₖ,ₜ − r‖ − ‖μ_scheme,k,t − r‖,                                                       (8)

so that positive values are higher, further from the rim. The v1 evaluation scripts called the deviation "execution".
After an internal audit we use "positioning deviation" throughout, because nothing in the model identifies an error
(Section 6).

## 5. Results

### 5.1 Knowing the scheme helps modestly

**Table 1.** v1 out-of-fold error, all 17,241,100 defender-frames (live and dead ball), ft. Fall in mean error when the
scheme is known: 0.29 ft where the expected spot is within 12 ft of the rim, 0.20 ft elsewhere. Mean scheme shift
1.01 ft.

| | Mean | p10 | p25 | Median | p75 | p90 | p99 |
|---|---|---|---|---|---|---|---|
| League baseline | 5.81 | 1.05 | 1.86 | 3.40 | 7.10 | 14.27 | 30.35 |
| Scheme-conditioned | **5.59** | 1.03 | 1.81 | 3.27 | 6.67 | 13.67 | 30.08 |

Table 1 and the error figure report v1 error on all frames. Conditioning on the scheme lowers mean error from 5.81 to
5.59 ft, about 4%. The two folds agree (training logs of the live-only refit: 5.82 → 5.61 and 5.83 → 5.62 ft). The
gain is spread across the distribution, a little larger in the upper half, and slightly larger near the rim than on
the perimeter. The average scheme shift is about a foot. The scheme matters, but most of where a defender stands is
explained by the situation any defender would face. The median miss is about 3.3 ft, and one frame in ten misses by
more than 13.7 ft.

**Table 2.** v1 miss by defensive situation (all frames; situation of the defender-possession).

| Situation | Share of frames | Median | Median (league) | p90 | Over 10 ft | Mean signed depth |
|---|---|---|---|---|---|---|
| On ball | 15.6% | 3.09 | 3.21 | 14.00 | 16.6% | −0.97 |
| Interior | 23.9% | 3.31 | 3.40 | 10.97 | 12.0% | −1.29 |
| Help / rotation | 42.0% | 2.73 | 2.86 | 9.19 | 8.8% | +0.28 |
| Perimeter stay-home | 18.5% | 6.46 | 6.66 | 22.10 | 36.7% | +4.87 |

Table 2 breaks the error down by situation. Help and rotation positions are predicted best and perimeter stay-home
positions worst. For perimeter stay-home the median miss is twice as large, more than a third of frames miss by over
10 ft, and on average the defender is 4.9 ft further from the rim than expected. The model expects perimeter defenders
to sink toward the paint more than they do. About two thirds of the squared miss is along the court (depth) rather
than across it (67% in live play), except in help and rotation, where it is about half.

### 5.2 The player part is stable and travels, and the scheme part follows the team

The stability and correlation figures report the reliability of the deviation. For each player-season with at least
4,000 defender-frames we average the positioning deviation. Signed depth deviation is highly reliable, with split-half
r = 0.83 (448 players, 2025-26) and 0.72 (342, 2026-27, a partial season), and 0.75 across seasons (294 players). The
unsigned distance is less reliable (0.66, 0.45, 0.47). How *far* a defender is from his spot is noisier than which
*side* of it he is on.

Players who change teams separate player from team. Of the 294 players in both seasons, 72 changed teams. Their depth
deviation keeps r = 0.67 across seasons, against 0.78 for those who stayed, although the expected spot was recomputed
under a different scheme. Their scheme depth does the opposite. It is negatively correlated with their own previous
value (r = −0.31; stayers +0.62) and matches the new team's mean (r = 0.89 with the player left out of the team mean,
95% bootstrap CI 0.83 to 0.93; −0.36 with the old team's, −0.55 to −0.14). A team's mean scheme depth correlates 0.65
across seasons (30 teams). The scheme result is partly by construction, since the scheme spot is conditioned on a
team-season embedding and a team-level pattern is built in. The player result is not, because nothing in v1 knows who
the defender is.

The deviation is only partly the same trait across situations (same season). A player's mean deviation when on ball
correlates 0.38 (0.32–0.44) with his mean in help and rotation, 0.20 between perimeter and help, and about zero for
on-ball vs perimeter (0.01) and help vs interior (−0.02). At the level of single possessions it is mostly situation
and noise. On held-out games, situation features explain 17.1% of the variance of possession-level deviation, and
adding player identity raises that only to 17.7% (823,115 defender-possessions).

The players figure names the players at both extremes. The most negative (deeper than expected) depth deviations in
2025-26 belong to centres, namely Donovan Clingan (−1.89), Neemias Queta (−1.84) and Ryan Kalkbrenner (−1.70), and the
most positive to guards such as Darius Garland (+2.31), Trae Young (+2.20), Stephen Curry (+2.06) and Tyrese Maxey
(+2.00). These are plausibly roles and assignments as much as anything a coach would call an error. Several extreme
2025-26 values move toward zero in 2026-27 (Clingan −1.89 → −0.48), as extremes selected on one season should.
[Figure: players.tex]

### 5.3 v2 and v3 give a better density, and the player is the largest missing piece

**Table 3.** v1, v2 and v3 on the same 13,439,165 live defender-frames (out-of-fold, same folds). Error columns in feet
for the expected spot; NLL of the actual spot in nats per frame (lower is better).

| Model | Median | p90 | p99 | Over 15 ft | Depth x p90 | Across y p90 | NLL |
|---|---|---|---|---|---|---|---|
| v1 all frames, one spot | 2.95 | 10.77 | 26.8 | 5.6% | 7.95 | 5.99 | 3.434 |
| A live only, one spot | 2.95 | 10.65 | 27.2 | 5.5% | 7.83 | 6.00 | 3.447 |
| B live only, 3-mixture | 2.94 | 11.30 | 33.1 | 6.6% | 8.20 | 6.26 | 3.120 |
| v3 scheme | 2.97 | 11.21 | 33.1 | 6.5% | 8.14 | 6.23 | 3.109 |
| v3 scheme + player | **2.90** | 10.86 | 32.8 | 6.3% | 7.85 | 6.07 | **3.057** |

Table 3 and the v2 figure compare the variants on common live frames. NLL differences have 95% intervals from a game
bootstrap (900 games).

Live-only training does nothing (A − v1: +0.013, CI +0.011 to +0.015; point errors unchanged), so dead-ball frames
were not contaminating predictions in live play.

The mixture is a much better density (B − v1: −0.314, CI −0.325 to −0.303), but its point readout is worse in the tail
(p99 33.1 vs 26.8 ft; more misses over 15 ft). When it picks the wrong option, for example sinking instead of staying
home, the miss is large. For scoring deviations, the right object is the mixture's likelihood, not its single spot.

The hierarchy's team levels add little (v3 scheme − B: −0.011, CI −0.012 to −0.010), while the defender level is the
largest refinement after the mixture (v3 scheme + player − B: −0.064, CI −0.065 to −0.062; −0.052 over v3 scheme). The
defender gain is largest for interior frames (3.122 → 3.009 over v3 scheme). The learned spread of the defender level
(0.089) is of the same order as the team levels'. Knowing who the defender is explains a part of the positioning
deviation that the scheme does not, as a habit would. The same pattern holds in each team's first 10 tracked games
(3.173 → 3.164 → 3.113). Perimeter stay-home remains the main failure, with a depth p90 of 18.9–20.1 ft for the
mixtures (16.3 for v1).

### 5.4 Where the misses come from

The causes figure attributes the large v1 misses. For v1, 1.45 million defender-frames (8.4%) miss by more than 15 ft.
A first-matching-rule attribution assigns 47% (47.2%) to dead-ball frames, 16% (16.0%) to the first two seconds before
the defense is set, about 3% each to the ball being in the air (2.9%) and to assignment swaps or switches (2.8%), and
1% (1.0%) to tracking glitches (implied speeds over 35 ft/s). The remaining 30% (30.2%) have no mechanical
explanation. In a sample of big misses, 1.4% of defenders were on the floor (height under 1.5 ft), against none in
ordinary frames. Big misses (> 6 ft) are split between toward the rim (33%), away from it (29%) and sideways (38%). By
distance to the ball, the median miss is lowest 4–8 ft from it (2.69 ft) and highest beyond 36 ft (5.17 ft),
consistent with the perimeter result. Errors fall over the first eight to ten seconds of a possession and rise late in
the shot clock.

### 5.5 No link to points and no rating gain

**Table 4.** Points per shot possession on deviations, ridge coefficients by fold (points per foot), with location-only
expected points as a covariate. 43,541 shot possessions.

| Fold | on: distance | on: too far | on: too close | help: distance | help: too far | help: too close |
|---|---|---|---|---|---|---|
| 0 | −0.0004 | −0.0016 | −0.0031 | +0.0008 | −0.0008 | −0.0004 |
| 1 | +0.0046 | −0.0038 | −0.0077 | −0.0002 | +0.0012 | −0.0025 |

Table 4 reports the value model. For 43,541 half-court possessions ending in a tracked shot, we averaged each
defender's deviation over the window from 3.0 to 0.8 s before release and regressed points scored on location-only
expected points plus the deviations of the shooter's nearest defender and the four help defenders (distance, too far,
too close; ridge, cross-fitted by game halves). The coefficients are near zero and unstable. The on-ball gap term is
−0.0004 in one fold and +0.0046 in the other. Per-player "value" built from them is reliable (split-half 0.63 and
0.43, across seasons 0.73, 275 players), most likely because it inherits the reliability of the deviations
themselves. With coefficients this close to zero and of unstable sign, it carries no information about points.

We also tested BOWEN as a rating prior. Our plus-minus rating (DUNCAN) shrinks toward a box-score prior. At five
cutoffs inside the tracked seasons, we regressed what the box prior misses on defense on each player's pre-cutoff BOWEN
features (depth and distance deviation, near and far from the rim, scheme depth), added the fit to the defensive prior,
refit, and scored stints in the following 30 days. Stint R² moved from 0.006363 to 0.006410 (+0.00005; game-clustered
95% CI −0.00007 to +0.00017). The cross-validated R² of the feature regression was 0.001 to 0.057 across cutoffs.
BOWEN is not part of the rating. [CHECK: the saved result on the PC was written before the rename (arm key
duncan2_draymond); confirm it is the same code as ms_bowen_prior.py.]

The team scheme part has one downstream use. Players who change teams are pulled toward their box prior. A candidate
rule sets each mover's defensive pull from the distance between his old and new teams' BOWEN scheme depth, together
with an offensive term from BORIS roles. With BOWEN networks retrained only on games before each cutoff (out-of-fold
error 5.42–5.54 ft with scheme vs 5.65–5.76 ft baseline), the rule beat a flat pull on mover stints at the 2026 trade
deadline and 2026 offseason (gain CI +0.000062 to +0.000188; a reversed placebo was worse). This result rests on two
events, combines BOWEN with BORIS, and is pre-registered for the 2027 deadline. It is not evidence about the player
part.

## 6. What the positioning deviation can be called

Three facts limit the interpretation of the deviation.

### 6.1 Hindsight in the expected spot

The scheme encoder is bidirectional over the whole possession. The code z at frame t therefore knows how the other four
defenders moved later, including how they reacted to k's own mistake. If k is beaten and a teammate rotates, the code
can absorb the rotation, and the expected spot can move toward where k ended up. Part of the scheme gain may be
hindsight, and the deviation may understate real errors. The fix, a causal encoder over frames up to t, has not been
run.

### 6.2 No identity, so habits are in the residual

In v1 the model does not know who k is. A centre who always drops deeper than his teammates would at the same spot,
because that is his assignment, shows up as a stable negative depth deviation. In v3, a learned defender term is the
largest refinement after the mixture head. A stable deviation is a tendency, and it is not shown to be quality.

### 6.3 No assignment, coaching call or game state

The model does not see whom k is guarding, the play call, the score or the time remaining. A deviation can be an
error, an acceptable alternative (sinking vs staying attached), a deliberate assignment the model cannot see, or a
habit.

We therefore label the outputs *expected positioning* and *positioning deviation* and do not call the deviation
"execution quality", "mistake" or "out of position". Whether it can be called that is a question for the human review
(Section 7).

## 7. Pre-specified tests not yet scored

| Analysis | Rule committed | Results | Decisive comparison |
|---|---|---|---|
| v1 decomposition checks | (with results) | 26 Nov 21:27 | descriptive |
| Rating prior, value model | (with results) | 26 Nov 21:45 | stint R² CI; coefficients |
| Chronological retrains | audit plan, 27 Nov | 27 Nov 17:49 UTC | mover pull, pre-cutoff nets |
| Human review | 27 Nov 03:13 | pending (no labels) | Spearman, AUC CIs; ≥ 3 of 4 situations |
| v2 (A, B), v3 | metrics 27 Nov 14:24 | 27 Nov 18:37 | none fixed |
| Prospective test | 28 Nov 02:13 | pending (150 games) | v3 scheme+player − B scheme NLL CI < 0 |

The table lists the order of work. Two tests have decision rules committed before any result, and neither has been
scored.

### 7.1 Blinded human review

The review set has 100 half-court possessions, all out of fold: 8 for each of 4 situations × 3 within-situation
deviation tertiles, plus 4 random, with one highlighted defender each. They are shown as tracking replays with no BOWEN
values, strata, game identifiers or dates. Reviewers label the situation, the assignment, acceptable alternatives,
execution quality (1–5) and their uncertainty. The rule was committed before any label existed. The deviation may be
called execution quality only if Spearman's correlation between mean human quality and negative deviation is positive
with a 95% bootstrap interval above 0 *and* the AUC of deviation for breakdowns (quality ≤ 2) has an interval above
0.5, overall and in at least three of the four situations. Agreement between at least two reviewers is measured with
Krippendorff's alpha. No labels have been collected. [JADEN: would you review the 100 possessions (about 2–3 hours)? we
need at least two reviewers, ideally one coach or scout.]

### 7.2 Prospective test

The A, B and v3 networks were frozen (weights hashed, SHA-256) after training on data through 22 November 2026 and are
scored on games captured live from 27 November. A reproduction gate re-predicted 150 held-out possessions per fold and
model and matched the saved predictions on all 30,335 rows per model (largest differences 0.031 ft and 0.008 nats,
float16 rounding). The primary comparison is v3 scheme + player minus B scheme in mean live-frame NLL, with a paired
game bootstrap. It "holds" only if the 95% interval is entirely below zero, and it is analysed once 150 eligible games
exist. On the first 11 captured games, an input check (no model output) found possession counts and lengths close to
the training season (198.4 vs 205.7 possessions per game; 85% vs 87% of frames with a known holder), and every
defender and team had a trained embedding. [CHECK: eligible-game count at submission.]

## 8. Discussion

### 8.1 The decomposition behaves as labelled

The parts of (1) do what their names say in the tests we can run without labels. The scheme part is a property of the
team. It is stable for a team across seasons and changes when a player moves. The player part is a property of the
player, stable within and across seasons and carried to a new team. A model that is told who the defender is gains
more from that than from a richer team hierarchy. As a description of *how* a defender positions relative to his team
(deeper, higher, more attached), BOWEN is consistent and recognisable.

### 8.2 A residual is not a grade

Everything that makes the deviation look like a skill also fits a habit or a role. The two tests that could tell them
apart from data alone came back empty, with no relation to points on the shots that followed and no improvement to a
plus-minus rating. Some of this may be power (two seasons, a coarse shot-level value model), but several coefficients
change sign between folds. We read BOWEN as a scouting tool. It can say that a player sits two feet higher than his
scheme's average defender in that spot, and a coach can say whether that is what he wants.

### 8.3 The mixture changes what a deviation is

With one Gaussian, a deviation is a distance to a single spot. With a mixture, a defender can be close to an
acceptable option that is not the most likely one. Deviation scoring should therefore use likelihood under the mixture
("how unusual was this position for this team in this situation?"), not the distance to the top component, whose tail
errors are worse than v1's.

### 8.4 Perimeter stay-home is the open problem

The largest misses are perimeter defenders who stay attached to shooters when the model expects them to sink. This is
where assignment (who is the shooter, and is he dangerous?) matters most, and the attacker descriptors only partly
capture it.

## 9. Limitations

The bidirectional scheme encoder sees the whole possession (Section 6), and the causal ablation has not been run.

Inputs and folds leak information across time. Attacker descriptors are computed from full seasons. Folds are random by
game across both seasons, so a prediction for a January game can come from a network trained on later games
(positions only, never outcomes). The chronological retrains used for the mover rule are the exception.

The data are short and uneven. We have one partial season (from mid-January, including 91 play-in and playoff games)
and the first five weeks of another, from two different feeds, with 2026-27 converted to the 2025-26 format.
Reliability in 2026-27 is lower partly because the season is short.

v1 to v3 were not pre-registered. The decomposition checks, value model, rating prior and v2/v3 were written up with
their results, and all used the same two seasons. Only the human review and the prospective test have rules fixed in
advance (Section 7), and neither has been scored.

Intervals for the split-half, cross-season and mover correlations use the Fisher approximation on player-season means
and ignore uncertainty in the model itself. Split-half correlations are not Spearman–Brown corrected.

The value model is a weak test. It is a shot-level ridge with a 2.2-s window and location-only expected points, and
possessions without a shot, and deviations that prevent shots, are not valued.

Situation labels come from simple thresholds on tracking features, not from coverage labels.

## 10. Future work

We will score the human review and the prospective test. Beyond these, we plan to train a causal scheme encoder and
compare error and reliability, to score deviations by mixture likelihood rather than distance, and to link deviations
to possession value with EPV instead of shot outcomes. We will also check whether the unsupervised scheme code
separates labelled pick-and-roll coverages (drop, switch, blitz, show), which our repository already detects
(`pnr.py`), and add matchup assignment as an input for perimeter defenders. [JADEN: the 2015-16 SportVU release would
give a third season and a fully independent test; is that conversion still planned?]

## 11. Conclusion

We presented BOWEN, which separates where an NBA defender stands into a league baseline, a team scheme and a player
residual, from one network with conditioning dropout and out-of-fold predictions. The scheme helps modestly, follows
the team, and has one downstream use in handling players who change teams. The player residual is stable and follows
the player. It also has no detectable link to points or to a better rating, sees part of the future through its
scheme code, and is partly captured by a learned defender term, i.e. a habit. BOWEN describes how a defender positions
and does not yet say who defends well.

## Reproducibility

Code in the `court-model` repository: `traj_export.py`, `world_desc.py`, `world_model.py` (v1; WM_LIVE, WM_MIX,
WM_HIER for v2/v3), `bowen_modal.py`, `bowen_eval.py`, `bowen_v2_eval.py`, `bowen_v2_boot.py`, `bowen_diagnostics.py`,
`bowen_miss_report.py`, `bowen_value.py`, `ms_bowen_prior.py`, `bowen_review.py`, `bowen_review_compare.py`,
`bowen_prospective.py`. Documents: `BOWEN_V2.md`, `BOWEN_REVIEW.md`, `BOWEN_PROSPECTIVE.md`, `AUDIT.md`. Results:
`results/world/bowen_*`, `results/bowen_review/`, `results/latent/ms_bowen_prior.json` (PC). Figure data:
`paper/bowen/make_data.py`. [JADEN: data availability statement.]
