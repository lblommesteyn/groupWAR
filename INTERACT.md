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

## 6. Results (`interact_run.py eval` → results/interact/eval.json; run once after training)

Training notes: the four models were trained to the frozen budget (4,000 steps each, 2 seeds per arm). A
background run was stopped by the OS for low memory after the first model; the rest were trained in resumable
chunks with the identical schedule and batch sequence (checkpointed optimizer, scheduler and sampler state), all on
the Mac (MPS). Test: 98,107 windows in 120 games (46,649 from 2025-26, 51,458 from 2026-27).

**Primary (frozen): next-receiver log loss, pooled test**

| Model | Log loss | Accuracy |
|---|---|---|
| constant (training base rates) | 1.361 | — |
| extrapolation + geometry rules | 1.208 | 60.0% |
| temporal (no interactions) | 1.214 (seeds 1.215, 1.211) | 60.1% |
| **interaction** | **0.966** (seeds 0.955, 0.987) | **66.1%** |

Interaction − temporal: **−0.249 (−20.5%), 95% game-bootstrap CI −0.254 to −0.243**; 2025-26 feed −22.6%,
2026-27 feed −18.7%. The pre-set scale criterion (≥ 1% gain, CI below 0, both feeds) is met.

**Other basketball events (secondary)**

| Target | extrapolation | temporal | interaction | interaction − temporal (CI) |
|---|---|---|---|---|
| penetration within 2 s | 0.222 | 0.228 | 0.176 | −22.7% (−23.8%, −21.5%) |
| open catch within 2 s | 0.571 | 0.566 | 0.504 | −11.0% (−11.5%, −10.5%) |

**Trajectories (secondary; ft, 2 s horizon)**

| Agents | extrapolation ADE | temporal minADE6 / top-mode ADE | interaction minADE6 / top-mode ADE | interaction − temporal minADE6 (CI) |
|---|---|---|---|---|
| attackers | 4.98 | 1.98 / 3.35 | 2.08 / 3.44 | +0.10 (+0.10, +0.11), worse |
| defenders | 4.41 | 1.79 / 2.97 | 1.80 / 2.91 | +0.01 (+0.006, +0.015); top mode −0.06 |
| ball | 9.72 | 3.94 / 7.13 | 3.91 / 7.16 | −0.03 (−0.04, −0.02); minFDE6 −0.10 |

Both learned models beat constant-velocity extrapolation by 2–3 ft. Interactions do not improve movement forecasts
at this budget (attackers slightly worse, defenders and ball about level); the whole gain is in what happens next.

**Sensitivity (seed 0, pooled; receiver log loss / defender minADE6)**

| Test-time perturbation | temporal | interaction |
|---|---|---|
| none | 1.218 / 1.81 | 0.959 / 1.78 |
| 0.5 ft position noise | 1.378 / 2.95 | 1.027 / 2.59 |
| 20% of player observations dropped | 1.264 / 1.93 | 0.979 / 1.87 |
| 2.5 Hz history | 1.520 / 2.30 | 1.103 / 2.12 |

The interaction model degrades less under every perturbation; neither was trained with perturbations, and 2.5 Hz
inputs hurt both most.

**Post-hoc diagnostics (not pre-specified; seed 0)**
- Where the gain comes from: half from the 29% of windows where the ball is in the air or loose at t (mostly
  reading a pass already thrown; mean Δ −0.44), half from windows with a holder at t (Δ −0.18), mostly those that
  end in a pass (Δ −0.37). So the model anticipates passes, not only reads them in flight.
- Feed quality: 22% of 2026-27 test windows contain an implausible jump (> 35 ft/s for some player within the 4 s),
  against 1% of 2025-26 windows. On windows without jumps the gain is −23.8% (2025-26) and −22.3% (2026-27); the
  automatically selected worst interaction losses are all jump-affected 2026-27 windows.

**Illustrations** (results/interact/examples/*.png, index.json; automatically selected: largest interaction gains,
largest interaction losses, confident interaction errors, random). Thin lines = 2 s history, thick = actual 2 s,
dashed = interaction model's most likely mode, dotted = temporal. The loss panel shows players teleporting across
the court in the 2026-27 feed, where every model's "actual future" is not basketball movement.

## 7. Verdict

**Modelling interactions improves prediction of possession progression; it does not improve movement forecasts.**
With identical inputs, parameters and budget, letting players and the ball attend to each other cuts next-receiver
log loss by about a fifth, penetration by a fifth and open-catch by a tenth, in both feeds, on clean windows, and
more robustly to noise and missing data. A model of each agent's own motion is no better than extrapolation rules
at anticipating events. The cut → follow → help → pass sequence is exactly the kind of cross-agent dependency the
interaction model can use and the temporal one cannot (the synthetic follower check confirms the mechanism).

**What this does not show.** These are exploratory results on development data (2025-26 used throughout earlier
work; the 2026-27 pre-holdout window already served as a test), not confirmation. Better forecasts are not optimal
positioning, causal credit or basketball IQ, and attention weights were not inspected or interpreted. No player
rankings or DUNCAN priors were produced. The targets are proximity-based holder events, stable to definition but
not human-validated.

**What remains missing.**
1. A stronger non-interaction baseline: the temporal model sees no cross-agent geometry at all, and the geometry rules
   are crude. A temporal model plus hand-built relational features (ball distance, nearest defender, passing lanes)
   would show how much the *learned* interaction adds beyond engineered geometry.
2. Joint (scene-level) futures: modes are per agent, so the model cannot yet produce one consistent multi-player
   possession sequence (cut, rotation, pass) to compare against what happened.
3. Feed quality: the 2026-27 feed's position jumps affect 22% of its windows and 59% of training windows come from it;
   a jump filter or smoother (causal) is needed before scaling.
4. Multi-step event sequences: targets cover the next 2 s only (next receiver, not the extra pass after it).
5. Scale and fresh data: the scale criterion is met, so a larger run (all games, longer training, the four items
   above) is justified, but its confirmation needs data not yet used, which is reserved today.

## 8. Follow-up: engineered-geometry baseline (pre-registered 2026-11-29, before any geo model was trained)

**Question.** Does *learned* cross-agent attention add anything beyond hand-built relational geometry? Section 6
compared it with a model that saw no cross-agent information at all.

**New arm `geo`.** Same network, data, splits, budget (4,000 steps, batch 128, LR 3e-4, seeds 0 and 1) and the
**temporal** attention pattern (own agent + clock tokens only: no cross-agent attention). Each agent token additionally
receives 9 relational features computed per history frame from the carried-forward positions of all agents at that
frame (so causal, same information as the interaction model's inputs):
1. distance to the ball; 2. distance to the rim; 3–4. nearest and second-nearest opponent distance (ball: nearest
attacker / nearest defender); 5. nearest teammate distance; 6. passing lane: attackers = smallest distance of any
defender to the ball→attacker segment, defenders = smallest distance to any ball→attacker segment, ball = 0;
7. closest-to-ball flag within own team; 8. opponents within 6 ft (/3); 9. goal-side flag (attackers: nearest
defender closer to the rim than the attacker; defenders: closer to the rim than their nearest attacker; ball = 0).
The section 6 temporal and interaction networks are reused unchanged.

**Primary:** next-receiver log loss, pooled test, **interaction − geo**, 95% game-bootstrap CI (2,000, seed 0).
**Decision rule:** the learned interaction *adds beyond engineered geometry* only if interaction − geo ≤ −1% with the
CI upper bound < 0 **and** negative in both feeds. Otherwise the section 6 gain is attributed to relational geometry
that simple features capture, and the next step (player representations for `lineup_res`) uses geo-style features
instead of the attention model.
**Secondary:** geo − temporal and the share of the temporal→interaction gap closed by geo; penetration and
open-catch log loss; trajectories (minADE6 by group); the same comparisons on windows with no player moving faster
than 35 ft/s between consecutive frames (history or future), per feed.
**Caveat:** the test windows were already used once (section 6), so this remains exploratory development work. The
reserved holdout (games from 2026-11-27) and production are untouched.

### 8.1 Results (`interact_run.py eval_geo` → results/interact/eval_geo.json; run once after training)

Training: geo seeds 0 and 1 to the frozen budget on the Mac (MPS), resumable 1,000-step chunks. Test: the same
98,107 windows in 120 games as section 6.

**Primary (frozen): next-receiver log loss, pooled test**

| Model | Log loss | Accuracy | Seeds |
|---|---|---|---|
| temporal (no cross-agent information) | 1.214 | 60.1% | 1.215, 1.211 |
| **geo** (temporal + 9 engineered relational features) | **0.927** | **67.2%** | 0.930, 0.926 |
| interaction (learned cross-agent attention) | 0.966 | 66.1% | 0.955, 0.987 |

Interaction − geo: **+0.039 (+4.2%), 95% game-bootstrap CI +0.036 to +0.041**, positive (interaction worse) in both
feeds (2025-26 +4.7%, 2026-27 +3.8%) and on clean windows (+4.7%, +4.4%). **Decision rule: the learned interaction
does not add beyond engineered geometry.** Geo closes 116% of the temporal → interaction gap.

**Secondary (pooled; interaction − geo with CI; share of the gap closed by geo)**

| Target | temporal | geo | interaction | interaction − geo | gap closed |
|---|---|---|---|---|---|
| penetration within 2 s | 0.228 | 0.176 | 0.176 | +0.2% (−0.001, +0.001) | 101% |
| open catch within 2 s | 0.566 | 0.486 | 0.504 | +3.8% (+0.017, +0.020) | 129% |
| attackers minADE6 (ft) | 1.98 | 2.06 | 2.08 | +0.02 (+0.019, +0.025) | — |
| defenders minADE6 (ft) | 1.79 | 1.80 | 1.80 | +0.00 (−0.002, +0.006) | — |
| ball minADE6 (ft) | 3.94 | 3.94 | 3.91 | −0.03 (−0.043, −0.023) | — |

Per feed: penetration is the one event target where interaction edges geo, in 2026-27 only (−1.2%), against +1.7%
in 2025-26. Trajectories: neither cross-agent route helps attackers (both slightly worse than temporal); interaction
is marginally better for the ball (−0.03 ft) and, in 2025-26 only, defenders (−0.01 ft).

**Reading.** The section 6 gain was real but it is *relational geometry*, not something only learned attention
finds: nine hand-built features (ball and rim distances, nearest opponents and teammate, passing-lane clearance,
closest-to-ball, crowding, goal-side) recover all of it for next receiver, penetration and open catch, with
slightly better calibration and accuracy than the attention model at this data size and budget. Learned attention
may still pay off with more data or longer training (not tested), but nothing here justifies it now.
**Consequence (as pre-registered):** the next step (player representations for `lineup_res`) uses geo-style
features, not the attention model. Exploratory development data; holdout and production untouched.
