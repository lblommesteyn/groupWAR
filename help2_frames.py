"""Uniform half-court frames for the cost-aware help experiment (HELP2.md), both seasons, one code path.

Per game: the holes.py frame rules (inside a possession, offense attacking +x, all ten located: observed or
interpolated across gaps <= 1 s, ball in the frontcourt, both teams' mean x > 12 ft), without the holes field.
Attack direction per (period, team) = majority sign of ball x while that team holds the ball beyond 10 ft of
midcourt (no shot alignment needed; checked against the shot-based directions on 2025-26). Possession points:
epv_data.game's rule (each scoring change goes to the scoring team's latest possession that started before it and
ended at most 8 s earlier). Stored: pos, pe (0.5 = observed), ball, meta [k, t, holder, period, shot_clock_ms,
10 ids], pts per possession k, home/away team ids, date.
  python help2_frames.py 2026      (2025-26 regular season, TRK_ARCHIVE default)
  TRK_ARCHIVE=~/Downloads/NBA-2026-27-CourtSketch-Tracking.zip python help2_frames.py 2027   (games <= 2026-11-26)
Output results/help2/frames/{gid}.npz
"""
import bisect, gzip, json, sys, zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from masked_paths import ROOT, ARCHIVE
from epv_data import load, possessions, score_track
from holes import Tracks

OUT = ROOT / 'results/help2/frames'
LAST_2027 = '2026-11-26'


def dirs_from_holding(T, P, B, hold, on):
    v = Counter()
    for i in range(len(T)):
        p = hold[i]
        if p is None or not np.isfinite(B[i, 0]) or abs(B[i, 0]) < 10:
            continue
        side = 'home' if p in on[i][0] else 'away' if p in on[i][1] else None
        if side:
            v[(P[i], side, int(np.sign(B[i, 0])))] += 1
    out = {}
    for (p, side, s), n in v.items():
        if n > v.get((p, side, -s), 0):
            out[(p, side)] = s
    return out


def teams_and_date(z, base):
    home = away = None
    with gzip.open(z.open(base + 'tracking.jsonl.gz'), 'rt') as f:
        for line in f:
            r = json.loads(line)
            if r.get('home_players') and r.get('away_players'):
                home = r['home_players'][0].get('team_id'); away = r['away_players'][0].get('team_id'); break
    return home, away


def game(base):
    gid = base.rstrip('/').rsplit('/', 1)[1]
    with zipfile.ZipFile(ARCHIVE) as z:
        T, P, B, players, on, SC, GC = load(z, base)
        sts, ssc = score_track(z, base)
        home, away = teams_and_date(z, base)
    if len(T) < 3 or not sts:
        return gid, None
    hold, poss = possessions(T, P, B, players, on)
    dirs = dirs_from_holding(T, P, B, hold, on)
    starts = {tm: [(T[ps['start']], k) for k, ps in enumerate(poss) if ps['team'] == tm] for tm in ('home', 'away')}
    pts_of = [0] * len(poss); prev = (0, 0)
    for t, s_ in zip(sts, ssc):
        d = (s_[0] - prev[0], s_[1] - prev[1]); prev = s_
        for side_, tm in ((0, 'home'), (1, 'away')):
            if d[side_] > 0:
                lst = starts[tm]; j = bisect.bisect_right(lst, (t, 10 ** 9)) - 1
                if j >= 0 and t - T[poss[lst[j][1]]['end']] <= 8000:
                    pts_of[lst[j][1]] += d[side_]
    tr = Tracks(T, players)
    pos, ball, pes, meta = [], [], [], []
    for k, ps in enumerate(poss):
        sg = dirs.get((ps['period'], ps['team']))
        if sg is None:
            continue
        side = 0 if ps['team'] == 'home' else 1
        for i in range(ps['start'], ps['end'] + 1):
            if not np.isfinite(B[i, 0]):
                continue
            bx = B[i, :2] * sg
            if bx[0] <= 0:
                continue
            h, a = on[i]; off, de = (h, a) if side == 0 else (a, h)
            if len(off) != 5 or len(de) != 5:
                continue
            ids = off + de; now = [tr.at(p, T[i]) for p in ids]
            if any(r is None for r in now):
                continue
            x = np.array([r[0] for r in now]) * sg
            if x[:5, 0].mean() < 12 or x[5:, 0].mean() < 12:
                continue
            pos.append(x); ball.append(bx); pes.append([r[1] for r in now])
            meta.append([k, T[i], hold[i] or 0, P[i], SC[i] if np.isfinite(SC[i]) else -1] + list(ids))
    if not pos:
        return gid, None
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f'{gid}.npz', pos=np.array(pos, np.float32), ball=np.array(ball, np.float32), pe=np.array(pes, np.float32),
                        meta=np.array(meta, np.int64), pts=np.array(pts_of, np.int16), teams=np.array([home or 0, away or 0], np.int64),
                        dirs=np.array([[p, 0 if s_ == 'home' else 1, v] for (p, s_), v in dirs.items()], np.int64))
    return gid, len(pos)


def bases(season):
    with zipfile.ZipFile(ARCHIVE) as z:
        names = [n for n in z.namelist() if n.endswith('tracking.jsonl.gz')]
    out = []
    for n in names:
        b = n.rsplit('tracking.jsonl.gz', 1)[0]; parts = b.rstrip('/').split('/')
        gid = parts[-1]
        if season == '2026' and gid.startswith('00225'):
            out.append(b)
        if season == '2027' and gid.startswith('00226') and len(parts) >= 2 and parts[-2] <= LAST_2027:
            out.append(b)
    return sorted(out)


if __name__ == '__main__':
    bs = bases(sys.argv[1]); n = 0
    with ProcessPoolExecutor(8) as ex:
        for gid, c in ex.map(game, bs, chunksize=2):
            n += c is not None
    print(sys.argv[1], 'games', len(bs), 'written', n)
