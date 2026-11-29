# LLMs in the rating stack: plan and pre-registration (2026-11-28)

Nothing here changes DUNCAN-2, its live forecasts or any reserved holdout. Every LLM output is a **shadow series**
scored separately. The central risk is **contamination**: a pretrained LLM already knows historical results up to its
training cutoff, so any backtest before that date is invalid, and post-training must use only games after it.

## Queue

| # | Step | Status | Compute |
|---|---|---|---|
| 1 | Contamination audit of cached models (`llm_audit.py`) | **running** (PC CPU) | CPU |
| 2 | Timestamped text feed: ESPN news + injury notes every 2 h, with first-seen times (`court-live/collect_news.py`, `news.yml`); plus RSS every 15 min on the PC (Rotowire NBA player news, ESPN, CBS, Google News "NBA injury"; `D:\nba-text\rss_collect.py`, task `NBATextRSS`, output `D:\nba-text\rss\*.jsonl`) | **running** since 2026-11-29 01:57Z / 02:04Z | GitHub Actions + PC |
| 3 | Text features into IGGY (idea #1): an LLM extracts per-player minutes / role / restriction flags from text first seen before the forecast time; shadow minutes model scored against IGGY B2 | queued: needs ~2 weeks of text and step 1 | GPU (small) |
| 4 | Possession reader (idea #2, BioReason-style): the interaction model's embeddings as soft tokens into a small LLM, supervised on play-by-play descriptions aligned with 2025-26 tracking | queued | GPU |
| 5 | Post-trained forecaster (RL with verifiable rewards), three arms below | queued: after steps 1–2 | GPU |
| 6 | Weight editing / steering: stale-roster edits vs facts in context; ablate the "reputation" direction from the GOAT work and re-score the forecaster | queued: after step 5 | GPU |

GPU steps go through `pcslurm` behind the GOAT jobs.

## Step 1: contamination audit (running)

Games 2023-10 .. 2026-11-25 (1,374, ≤ 60 per month). For each cached model: P(home win) from completion log-probs
(neutral-prompt corrected). Indicators by month: accuracy on **upsets** (baseline favourite lost: memorised results
score well above 50%, team-strength priors below), and the incremental logistic coefficient over the pregame baseline
by quarter. A model's usable window starts after the last quarter whose incremental coefficient's CI is above 0 and
whose upset accuracy is above 55%, with a one-quarter safety margin.

## Step 5: post-trained forecaster (pre-registered design)

- **Base model:** the strongest cached model whose audit window starts on or before 2025-10-01 (so the 2025-26
  season and the 2026-27 pre-holdout games are after its knowledge); if none qualifies, step 5 waits for one that does.
- **Input per game** (all known before the forecast time): the numeric anchor for its arm, home team, rest days,
  injury report statuses, and step-2 text first seen before the forecast. Output: P(home win).
- **Training:** GRPO with LoRA; reward = log score of the stated probability on the actual result. Training games:
  after the audit window starts and before 2026-11-27. Early-stopping / selection on the last 15% of those games by date.
- **Three arms, each compared only with its own anchor:**
  - **llm+duncan** vs **DUNCAN-2** alone (anchor: DUNCAN-2's probability)
  - **llm+darko** vs **DARKO** alone (anchor: DARKO's calibrated probability)
  - **llm+blend** vs the **DUNCAN + DARKO blend** (anchor: the blend)
  Each arm sees its anchor and the same context; nothing else differs.
- **Evaluation:** prospective shadow forecasts committed before tip (same receipt mechanism as court-live), from a
  start date fixed when training ends, never earlier than 2026-12-15. Primary: log loss of each arm minus its anchor,
  game-bootstrap CI, at 300 games. Secondary: the same restricted to games with any injury-status change in the 24 h
  before tip (where text should matter).
- **Negative control:** each arm re-run with the text fields shuffled across games of the same date; a real text gain
  must disappear.

## Step 6: editing and steering

- Stale-knowledge test: for players whose team or role changed after the base model's cutoff, compare forecasts with
  (a) no facts, (b) facts in the prompt, (c) facts written into the weights (MEMIT-style). Prediction: (b) ≥ (c).
- Reputation test: remove the "player greatness" direction found in the GOAT work and re-score step 5's arms. If log
  loss improves, the base model's priors were reputation rather than information.
