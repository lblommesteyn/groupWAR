"""Convert the 2015-16 SportVU release (D:\\sportvu-2015\\data\\*.7z, sealneaward/nba-movement-data mirror) into the
archive layout the tracking code reads (TRACKING_FORMAT.md; same fields traj_export.py / archetypes.py use):

  NBA-2015-16-SportVU-Tracking/games/<YYYY-MM-DD>/<game_id>/tracking.jsonl.gz   frames at 5 Hz
  NBA-2015-16-SportVU-Tracking/games/<YYYY-MM-DD>/<game_id>/metadata.json       game.homeTeam.teamId / awayTeam.teamId

Moments repeat across the release's overlapping events: deduplicated by timestamp, sorted, then thinned to the first
frame in each 200 ms bucket. Coordinates: x - 47, y - 25 (feet, centre court). The y sign is left as released (the
code rotates by attack direction; nothing used here depends on left vs right). Frames need exactly 5 + 5 players.
  python convert_sportvu.py convert [N_WORKERS]   (PC) -> D:\\sportvu-2015\\conv\\...  then  python convert_sportvu.py zip
  python convert_sportvu.py check                  TRACKING_FORMAT.md checks on 3 games
"""
import glob, gzip, json, os, shutil, subprocess, sys, tempfile, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

SRC = Path(r'D:\sportvu-2015\data')
CONV = Path(r'D:\sportvu-2015\conv')
ZIP = Path(r'D:\sportvu-2015\NBA-2015-16-SportVU-Tracking.zip')
BASE = 'NBA-2015-16-SportVU-Tracking/games'


def one(path):
    tmp = Path(tempfile.mkdtemp(dir=r'D:\sportvu-2015'))
    try:
        subprocess.run(['tar', '-xf', str(path), '-C', str(tmp)], check=True, capture_output=True)
        js = list(tmp.glob('*.json'))[0]
        d = json.load(open(js))
        gid, day = d['gameid'], d['gamedate']
        e0 = next(e for e in d['events'] if e.get('home'))
        ht, at = int(e0['home']['teamid']), int(e0['visitor']['teamid'])
        seen = {}
        for e in d['events']:
            for m in e['moments']:
                seen.setdefault(int(m[1]), m)
        del d
        out_dir = CONV / day / gid; out_dir.mkdir(parents=True, exist_ok=True)
        kept, last_bucket, bad = 0, None, 0
        with gzip.open(out_dir / 'tracking.jsonl.gz', 'wt') as w:
            for t in sorted(seen):
                b = t // 200
                if b == last_bucket:
                    continue
                last_bucket = b
                m = seen[t]; per, gc, sc, P = m[0], m[2], m[3], m[5]
                ball = next(([p[2] - 47, p[3] - 25, p[4]] for p in P if p[0] == -1), None)
                hp = [dict(player_id=int(p[1]), team_id=ht, xyz=[p[2] - 47, p[3] - 25, 0.0], on_court=True) for p in P if p[0] == ht]
                ap = [dict(player_id=int(p[1]), team_id=at, xyz=[p[2] - 47, p[3] - 25, 0.0], on_court=True) for p in P if p[0] == at]
                if len(hp) != 5 or len(ap) != 5:
                    bad += 1; continue
                f = dict(schema_version='nba-gamepulse-tracking/1.0', game_id=gid, timestamp_ms=t, units='feet', period=int(per),
                         phase='period', game_clock_ms=int(round(gc * 1000)) if gc is not None else None,
                         shot_clock_ms=int(round(sc * 1000)) if sc is not None else None,
                         home_players=hp, away_players=ap, other_players=[], ball={'xyz': ball} if ball else None,
                         on_court={'home': [p['player_id'] for p in hp], 'away': [p['player_id'] for p in ap]},
                         last_touch=None, quality={'source_interpolated': None, 'lineup_known': True},
                         source={'release': 'SportVU 2015-16'})
                w.write(json.dumps(f) + '\n'); kept += 1
        meta = dict(schema_version='nba-gamepulse-tracking/1.0', game_id=gid, game_date=day, source='SportVU 2015-16 public release',
                    game={'gameId': gid, 'homeTeam': {'teamId': ht}, 'awayTeam': {'teamId': at}})
        json.dump(meta, open(out_dir / 'metadata.json', 'w'))
        return gid, day, kept, bad, None
    except Exception as ex:
        return path.name, None, 0, 0, repr(ex)[:200]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def convert(workers):
    files = sorted(SRC.glob('*.7z')); CONV.mkdir(parents=True, exist_ok=True)
    log = open(CONV.parent / 'convert.log', 'a')
    with ProcessPoolExecutor(workers) as ex:
        for k, r in enumerate(ex.map(one, files)):
            log.write(json.dumps(r) + '\n'); log.flush()
            if k % 20 == 0:
                print(k, len(files), r, flush=True)


def make_zip():
    with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_STORED) as z:
        for p in sorted(CONV.glob('*/*/*')):
            z.write(p, f'{BASE}/{p.parent.parent.name}/{p.parent.name}/{p.name}')
    print('zip', ZIP, ZIP.stat().st_size // 2**20, 'MB')


def check():
    with zipfile.ZipFile(ZIP) as z:
        bases = sorted({n.rsplit('/', 1)[0] for n in z.namelist() if n.endswith('tracking.jsonl.gz')})
        for b in bases[::max(1, len(bases) // 3)][:3]:
            T, ten, bz = [], 0, []
            for line in gzip.open(z.open(b + '/tracking.jsonl.gz'), 'rt'):
                f = json.loads(line); T.append(f['timestamp_ms'])
                ten += len(f['on_court']['home']) == 5 and len(f['on_court']['away']) == 5
                if f['ball']:
                    bz.append(f['ball']['xyz'][2])
            bz = np.array(bz)
            print(b.rsplit('/', 1)[1], 'frames', len(T), 'ten on court', round(ten / len(T), 3), 'median gap ms', float(np.median(np.diff(T))),
                  'ball z in 0-12', round(float(np.mean((bz >= 0) & (bz <= 12))), 3))
    print('games', len(bases))


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'one':
        print(one(SRC / a[1]))
    else:
        {'convert': lambda: convert(int(a[1]) if len(a) > 1 else 3), 'zip': make_zip, 'check': check}[a[0]]()
