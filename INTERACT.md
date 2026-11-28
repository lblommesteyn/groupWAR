# Possession interactions: a bounded forecasting pilot

Question: does modelling the ten players and the ball as interacting nodes over time forecast how a half-court
possession develops (who gets the ball next, penetration, open catches, where everyone goes) better than modelling
each agent's own motion with the same information and budget? Development data only: 2025-26 regular season and
2026-27 games before the reserved holdout (≤ 2026-11-26), both already used in earlier work, so every result here
is exploratory, not fresh confirmation. No reserved holdout, live forecast or production path is touched. No
player rankings or DUNCAN priors are produced.

## 1. Audit of reusable models

| Existing | What it does | Reuse | What must change for forecasting from the past |
|---|---|---|---|
| BOWEN (`world_model.py`) | defender spot given everyone else at the same frame + a scheme code encoded from the WHOLE possession | team/role conditioning ideas only | scheme encoder sees the future; decoder is a same-frame reconstruction, not a forecast; inputs use centred velocities and smoothed holder |
| `jepa.py` (MAE / JEPA / "world" arms) | transformer over agent-frame tokens (11 agents × 20 frames), team-type and frame embeddings; "world" = causal next-step Gaussian | **architecture pattern** (agent-frame tokens, type/time embeddings, attention masks) | windows (`jepa_data.py`) use centred velocities; saved weights (`mae_long.pt`) were trained on games that overlap our test periods; only one-step prediction, no multi-modal futures or event heads |
| `epv3_*` | 2 s window → possession value, fine-tuned MAE | nothing directly | value target, centred velocities |
| `masked_paths.py`, `trajectory_priors.py`, `defender_replay.py`, `interpolation_experiment.py` | fill masked spans (interpolation benchmarks) | evaluation conventions (masked spans, regular 200 ms frames) | they condition on both sides of a gap |
| `help2_frames.py` frames | uniform 5 Hz half-court frames for both feeds, pe (observation) per player | **data source** | positions with pe > 0.5 were interpolated with a later sample → masked and carried forward; velocities recomputed causally inside the model |
| `holder_fix.py` | cleaned holder (looks ≤ 1 s ahead), causal velocity, filtered assignment | cleaned holder **for targets only** | no holder or assignment enters the inputs |

**Choice:** a small causal attention model over agent-frame tokens (the jepa.py pattern), with two attention
patterns on the same network: *interact* (each token attends to all 11 agents and a clock token at the same and
earlier frames, with a learned attention bias from pairwise distance, team relation and time gap: a dynamic,
fully connected graph-attention model) and *temporal* (each agent attends only to its own past and the clock tokens;
no cross-agent information anywhere). Same parameters (160,486), inputs, heads and budget; the only difference is
whether information can flow between agents. A GCN with fixed edges was not chosen: the relevant edges (who is
guarding, screening or cutting at whom) change within a second and are exactly what is uncertain.

## 2. Data (`interact_data.py`)

Window at time t: 2 s history (10 frames at 5 Hz) and 2 s future, inside one contiguous possession run, stride 1 s.
**Inputs (available at t only):** per agent-frame x, y, observed flag (players: a real sample at that frame;
interpolated coordinates are masked and the last observed value carried forward; the ball is observed in every
frame), frames since last observation; per frame shot clock (unknown flagged), seconds into the possession, feed
(0 = 2025-26 archive, 1 = 2026-27 CourtSketch). No velocities from centred differences, no holder, no assignment.
Known limitation: the frame set itself requires all ten players to be locatable, which used interpolation across
gaps ≤ 1 s, so window *selection* depends slightly on the next second.
**Splits (whole games, by date; overlapping windows always share a game):** train = all 2025-26 games before
03-01 (226 games) + 60 random 2026-27 games before 11-08: 89,351 windows (41% 2025-26). Validation (monitoring
only) = 25 + 15 games from 03-01 – 03-22 / 11-08 – 11-12. Test = 60 random 2025-26 games from 03-23 – 04-12
(46,649 windows) and 60 random 2026-27 games from 11-13 – 11-26 (51,458). Coverage differs between feeds (all ten
observed 52% vs 97%) and within 2025-26 (longer clean runs in April), so results are reported pooled and per feed;
feed is an input. Shot-clock / time scaling is fit on the training split.

## 3. Target audit (training + validation windows only; `results/interact/target_audit.json`)

Targets use a holder cleaned with future information (allowed for targets). Agreement (Cohen's κ) of each target
with alternative definitions:

| Target (base rate) | raw holder | min hold 1 / 3 frames | open threshold 5 / 7 ft | 2.5 Hz | per feed (raw, 2.5 Hz) |
|---|---|---|---|---|---|
| next receiver within 2 s: attacker slot or none (52% none, ~9.5% each attacker) | 0.99 | 0.95 / 0.95 | — | 0.92 | 0.99 / 0.92 both |
| penetration: a ball holder within 6 ft of the rim within 2 s (10.7%) | 0.99 | 1.00 / 1.00 | — | 0.94 | 0.99, 0.94–0.95 |
| open catch: the next receiver has no defender within 6 ft at the catch (31%) | 1.00 | 0.97 / 0.96 | 0.91 / 0.90 | 0.89 | 1.00, 0.87–0.91 |

All three are kept. These agreements show the labels are stable to definition choices, not that "holder" (nearest
player to a ball below 8 ft) always matches basketball possession; 28% of windows have no holder at t (ball in the
air or loose).

## 4. Automated and synthetic checks (`python interact_tests.py`, all pass)

1. Perturbing every frame after t (positions, ball, observation flags) leaves all inputs of the window at t
   identical while its targets change.
2. Every unobserved agent-frame equals the previous carried value.
3. Temporal model: moving one defender's history leaves all other agents' outputs exactly unchanged; the
   interaction model's outputs change.
4. Permuting attacker slots permutes trajectory and per-attacker outputs (both models).
5. Constant-velocity extrapolation is exact on linear motion.
6. Toy world where each defender copies his attacker's position 1.2 s later (6 of 10 future frames fixed by the
   attacker's history): with 800 steps each, defender minADE6 1.69 ft (interact) vs 2.54 ft (temporal); attackers
   2.58 vs 2.56 (their futures are random). The interaction pathway can learn following. (The first version used a
   0.4 s lag, where only 2 future frames are determined; both models tied and the check was redesigned before any
   real-data training.)

## 5. Frozen protocol (committed before any model is trained on real data)

**Models and budget:** extrapolation baseline (constant velocity from the last two carried positions; events from
small logistic rules on extrapolated geometry fit on train); temporal; interact. Neural models: D = 64, 3 layers, 4
heads, K = 6 trajectory modes; AdamW, lr 3e-4 one-cycle, weight decay 0.01, batch 128, **4,000 steps**, 2 seeds
each, final checkpoint (no early stopping; validation only monitored). Loss = winner-takes-all minADE over modes / 10
+ mode cross-entropy + receiver cross-entropy + penetration and open-catch noisy-OR log loss, equal weights.
Predictions for each model = mean of its two seeds.

**Primary metric:** next-receiver log loss (6-way) on the pooled test windows; comparison interact − temporal,
95% CI by bootstrap over test games (2,000, seed 0). Also reported per feed.
**Secondary, reported separately:** penetration and open-catch log loss; next-receiver accuracy; trajectories
(minADE6, minFDE6 and most-likely-mode ADE, in ft, separately for attackers, defenders, ball) with game-bootstrap CIs
for interact − temporal; extrapolation and constant baselines; per-seed primary values.
**Sensitivity (seed 0, pooled):** primary and defender minADE6 under 0.5 ft position noise, 20% of player
observations dropped, and 2.5 Hz history (every other history frame dropped), all with causal carry-forward.
**Scale rule:** scale up (more data, steps) only if interact improves the primary by ≥ 1% with upper CI < 0 and
lower log loss in both feeds. Otherwise stop at the pilot.
**Illustrations:** automatically selected test windows (largest interact gains and losses in receiver log loss,
confident interact errors, random), plotting history, actual future and each model's most likely mode and
receiver probabilities. Not a review requirement.
**Interpretation limits:** better forecasting is not optimal positioning, causal credit or basketball IQ; attention
weights are not responsibility.
