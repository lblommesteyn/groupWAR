# Tracking prior from player-owned traits only: protocol (recorded 2026-12-11, before any result)

## Why

Every earlier tracking prior (ms_trk, ms_trk2, trk_bench, GroupWAR-T descriptions) fed in all tracking traits.
SCHEME_SEASON Part A and SCHEME_FP F3 have since shown which traits belong to the player:
- belong to the team: passing grades, shot-vs-pass grade, gravity;
- belong to the player: action style, cut decisions, physical traits.

Team-owned traits put team noise into player ratings. This re-runs the two-season tracking prior (ms_trk2's harness,
unchanged) with only the player-owned set.

## Features (fixed now)

Per player, pooled over 2025-26 and the 2026-27 games before each cut, weighted by count:
- **action style** (actions.py runs and passes):
  - drive share, post-up share, iso share and ball-screen-handler share of holding runs;
  - DHO share of passes;
- **decisions:** cut DQ (2025-26 cross-fit; 2026-27 frozen transfer, TRACK2627);
- **physical:** mean p95 speed and mean p95 acceleration (phys.py).

That is 8 features, z-scored over players. Weight = min(minutes, 1500), as in ms_trk2.

## Arms (ms_trk2 harness: weekly 2026-27 blocks with cuts 10-28, 11-04, 11-11, 11-18, last test games before 11-26)

| arm | description |
|---|---|
| spm_lpit_h | the live model (reference) |
| po_prev | prior from 2025-26 player-owned features only |
| po_both | prior from 2025-26 plus 2026-27 games before the cut |
| all_both | ms_trk2's original full feature set, both seasons, rerun for a paired comparison |

## Primary

po_both vs spm_lpit_h, Δ held-out stint R² with a game-cluster bootstrap CI above 0.

**Secondary:**
- game log loss (as ms_trk2);
- po_both vs all_both (whether the player-owned set beats the full set);
- po_prev.

## Not claimed

- Four weekly blocks of about 200 games is a small test, and the CI will be wide. A pass makes a candidate for a
  live shadow; DUNCAN-2 is not changed.
- The 2026-27 traits use frozen 2025-26 models (TRACK2627). Cut values did not transfer in calibration (P2), so cut
  DQ enters only as a player ranking, z-scored within the pooled table.

## Results

To be added below this line after the run, without changing anything above.

## Results (2026-12-11, after the protocol above; `results/latent/ms_trk_po.json`)

| arm | game log loss | stint R² | Δ ll vs live (CI) | Δ stint R² vs live (CI) |
|---|---|---|---|---|
| spm_lpit_h (live) | 0.6180 | 0.00428 | | |
| po_prev | 0.6229 | 0.00428 | −0.0022 to +0.0128 | −0.0004 to +0.0004 |
| **po_both (primary)** | 0.6233 | 0.00427 | −0.0020 to +0.0133 | **−0.0004 to +0.0004** |
| all_both (full set) | 0.6210 | 0.00431 | −0.0012 to +0.0069 | −0.0001 to +0.0002 |
| DARKO (calibrated) | 0.6079 | 0.00424 | | |

**The primary fails.** The player-owned prior does not change held-out stint prediction, and it is slightly worse on
game log loss, with the CI including 0.

**Why it is flat.** The player-owned features explain only 1–3% of what plus-minus says beyond the box prior
(ridge R² 0.01–0.03 across cuts). The full feature set explains 18–25%, but SCHEME_SEASON indicates that much of
that is team context. Neither set improves held-out prediction. Removing team noise did not uncover a hidden player
signal: what tracking adds about the player, beyond box score and plus-minus, is close to nothing in this harness.
