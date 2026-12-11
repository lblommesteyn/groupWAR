"""TRACK_CLIMB A/C (and E inputs): per player-game physical metrics and defender cover from the half-court frames.
Run in a season's repo copy:  python phys.py  -> results/scheme/phys.parquet, cover.parquet
phys: gid, player, frames, p95 speed, p95 accel.  cover: per defender-frame sample (every 2nd frame) with context.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from masked_paths import ROOT

H = ROOT / 'results/holes'; MT = ROOT / 'results/matchups'; OUT = ROOT / 'results/scheme'
RIM = np.array([41.75, 0.0])


def game(gid):
    h = np.load(H / f'{gid}.npz'); meta = h['meta']; pos = h['pos'].astype(np.float32); vel = h['vel'].astype(np.float32)
    t, k, ids, hold = meta[:, 1], meta[:, 0], meta[:, 5:15], meta[:, 2]; spd = np.linalg.norm(vel, axis=-1)
    cont = np.r_[False, (np.diff(t) <= 250) & (k[1:] == k[:-1])]
    acc = np.zeros_like(spd); acc[1:] = np.linalg.norm(vel[1:] - vel[:-1], axis=-1) / np.maximum(np.diff(t)[:, None] / 1000, 0.2); acc[~cont] = np.nan
    P = pd.DataFrame({'player': ids.ravel(), 'spd': spd.ravel(), 'acc': acc.ravel()})
    g = P.groupby('player').agg(frames=('spd', 'size'), p95_speed=('spd', lambda x: np.nanpercentile(x, 95)), p95_acc=('acc', lambda x: np.nanpercentile(x[np.isfinite(x)], 95) if np.isfinite(x).any() else np.nan)).reset_index()
    g['gid'] = gid
    cv = None
    mt = MT / f'{gid}.npz'
    if mt.exists() and 'def_cover_j' in h.files:
        asg = np.load(mt)['assign']; cov = h['def_cover_j'].astype(np.float32); ball = h['ball'].astype(np.float32)
        sel = np.arange(0, len(t), 2); rows = []
        for j in range(5):
            a = asg[sel, j].astype(int); a = np.clip(a, 0, 4); att = pos[sel, a]
            rows.append(pd.DataFrame({'gid': gid, 'k': k[sel], 'player': ids[sel, 5 + j], 'cover': cov[sel, j],
                                      'd_rim': np.linalg.norm(pos[sel, 5 + j] - RIM, axis=1), 'd_ball': np.linalg.norm(pos[sel, 5 + j] - ball[sel], axis=1),
                                      'a_rim': np.linalg.norm(att - RIM, axis=1), 'a_ball': np.linalg.norm(att - ball[sel], axis=1),
                                      'on_holder': (ids[sel, a] == hold[sel]).astype(np.int8), 'sc': meta[sel, 4] / 1000.0}))
        cv = pd.concat(rows)
    return g, cv


def main():
    gids = sorted(f.stem for f in H.glob('00*.npz')); G, C = [], []
    with ProcessPoolExecutor(8) as ex:
        for i, (g, c) in enumerate(ex.map(game, gids, chunksize=2)):
            G.append(g)
            if c is not None:
                C.append(c)
            if i % 100 == 0:
                print(i, len(gids), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(G).to_parquet(OUT / 'phys.parquet')
    C = pd.concat(C); C['cover'] = C.cover.astype(np.float32)
    for c in ('d_rim', 'd_ball', 'a_rim', 'a_ball', 'sc'):
        C[c] = C[c].astype(np.float32)
    C.to_parquet(OUT / 'cover.parquet'); print('phys', sum(len(g) for g in G), 'cover rows', len(C))


if __name__ == '__main__':
    main()
