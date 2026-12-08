# Is tracking's shot-model gain about the shooter or about the moment? — protocol (recorded 2026-12-08, before any result)

## Question

`shot_model.py` found that tracking at release cuts held-out make/miss log loss by 0.0096 (CI −0.0116 to −0.0078) over
location, shot type and shooter history. Is that gain about *who* shoots (players who habitually get open or contested
looks), which a season of box scores would partly absorb? Or is it about *this shot* (how open it was this time)?

## Design (same shots, split, model class and 3 seeds as shot_model.py)

- **A:** shot_model.py's A (location, type, action words, shooter make history).
- **A+P (player):** A plus the shooter's average of every tracking feature over his training shots. For training
  shots the average leaves out the shot's own game. It is shrunk toward the league mean with k = 30 shots. Test
  shots use the full training average.
- **A+P+M (moment):** A+P plus the shot's own tracking features.
- **B:** A plus the shot's own tracking features (as before, for reference).

## Measures

- Held-out log loss on games from 2026-04-01, with a game bootstrap.
- **Player share** = (A − A+P) / (A − B).
- **Moment gain** = (A+P) − (A+P+M), with a CI.
- **Pre-stated reading:**
  - If the moment gain's CI is below 0 and it retains ≥ 75% of B's gain, the information is mostly about the moment.
  - If A+P captures ≥ 50% of B's gain, it is mostly about the shooter.
  - Otherwise it is mixed.

## Results (2026-12-08; `results/shots/shot_decomp.json`)

22,764 held-out shots.

| model | log loss | change (95% CI) |
|---|---|---|
| A | 0.6417 | |
| A+P (the shooter's habitual tracking profile) | 0.6411 | −0.0007 vs A (−0.0013, −0.00003) |
| A+P+M (+ this shot's tracking) | 0.6316 | −0.0095 vs A+P (−0.0111, −0.0079) |
| B (this shot's tracking only) | 0.6321 | −0.0096 vs A |

- **Mostly about the moment.**
  - Player share = 7%.
  - The moment gain keeps 99% of tracking's gain after the shooter's habitual profile is included.
- A shooter's average openness, contest and motion add almost nothing over his location, shot types and make history.
- How open *this* shot was carries nearly all of tracking's value.
- This explains the season-level nulls. Tracking's information about shooting is overwhelmingly about individual
  plays, and the persistent part is small and largely already in box-score history.
