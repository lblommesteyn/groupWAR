# Tracking input format (for converting new sources, e.g. the 2015-16 SportVU release)

Every tracking pipeline here (`archetypes.py` / BORIS, `help2_frames.py`, `holes.py`, `epv_data.py`) reads one format.
Convert a new source into it and those scripts run unchanged.

## Layout

One zip per season. Inside, one folder per game:

```
NBA-2015-16-SportVU-Tracking.zip
  <anything>/<game_id>/tracking.jsonl.gz     one JSON object per frame, time order
  <anything>/<game_id>/events.jsonl.gz       play-by-play (optional; needed for possession points / EPV)
```

`game_id` = the 10-digit NBA id as a string (`0021500001` = first 2015-16 regular-season game).

## Frame object (`tracking.jsonl.gz`)

```json
{
  "timestamp_ms": 1446076800040,
  "period": 1,
  "game_clock_ms": 719960,
  "shot_clock_ms": 23960,
  "on_court": {"home": [201939, 202691, 203110, 101106, 2738], "away": [...5 ids]},
  "home_players": [{"player_id": 201939, "xyz": [-30.2, 4.1, 0.0]}, ...],
  "away_players": [{"player_id": 2544, "xyz": [...]}, ...],
  "ball": {"xyz": [-28.9, 3.7, 6.2]}
}
```

| Field | Meaning | Notes |
|---|---|---|
| `timestamp_ms` | wall-clock time, ms since epoch (UTC) | strictly increasing within a game |
| `period` | 1–4, 5+ for overtime | frames without a period are skipped |
| `game_clock_ms` | time left in the period, ms | |
| `shot_clock_ms` | shot clock, ms; `null` if off | |
| `on_court` | the 5 home and 5 away player ids on the floor | frames without 5 + 5 are skipped |
| `home_players` / `away_players` | positions of on-court players | a player may be missing from a frame; the code carries his last position for up to 1 s |
| `xyz` | feet, **origin at centre court**, x along the length (−47…47), y across (−25…25), z height | players' z = 0 |
| `ball.xyz` | ball position, same axes, z = height in ft | `null` when unknown |

Player ids: NBA person ids (the same ids as `stats.nba.com` / our game logs), so players join to box scores.

## Converting SportVU 2015-16

- Coordinates: SportVU x is 0–94 and y 0–50 (feet, origin at a corner) → x − 47, y − 25. Check the sign of y against
  one known corner three (left / right) and flip if needed; the attack direction is inferred per period by our code,
  so x does not need flipping.
- Rate: SportVU is 25 Hz; keep every frame or thin to 5 Hz (every 5th) to save space; our code thins further itself.
- The release's `moments` repeat across overlapping events; deduplicate by (period, game_clock) before writing.
- `on_court`: the 10 players present in each moment (the first 5 listed home, last 5 away; check against team ids).
- `events.jsonl.gz` (optional): one object per play-by-play row with `timestamp` and `metadata` (as in our current
  feed); if the release's play-by-play has no wall-clock times, write `period` + `game_clock_ms` and say so in a
  README next to the zip, and we will match on those instead.

## Check before handing over

For 3 games: 10 players on court in > 95% of frames; median frame gap 40 ms (25 Hz) or 200 ms (5 Hz); ball z mostly
0–12 ft; a made shot's ball position ends within 1.5 ft of a hoop at (±41.75, 0, 10).
