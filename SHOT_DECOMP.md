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
