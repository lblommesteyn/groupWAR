"""SPATIAL amendment 1 extraction (run in a season's repo copy): python spatial_x2.py -> results/scheme/off1b.parquet, off3.parquet
OFF1b: off-ball samples with his defender's distance and that defender's ball distance.
OFF3: 1.0 s off-ball windows where he moves >= 6 ft: change in off_reach and start-of-window context.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from masked_paths import ROOT
from spatial_x import bridged_holder

H = ROOT / 'results/holes'; MT = ROOT / 'results/matchups'; OUT = ROOT / 'results/scheme'; RIM = np.array([41.75, 0.0])


def game(gid):
    h = np.load(H / f'{gid}.npz'); meta = h['meta']; pos = h['pos'].astype(np.float32); ball = h['ball'].astype(np.float32)
    reach = h['off_reach_i'].astype(np.float32); k, t, ids = meta[:, 0], meta[:, 1], meta[:, 5:15]; hold = bridged_holder(meta); sc = meta[:, 4] / 1000.0
    mt = MT / f'{gid}.npz'
    if not mt.exists():
        return None, None
    asg = np.load(mt)['assign']; n = len(t)
    # each attacker's defender: assigned defender (first if several), else nearest
    dd = np.zeros((n, 5), np.float32); dball = np.zeros((n, 5), np.float32)
    for i in range(5):
        m = asg == i; has = m.any(1); first = np.argmax(m, 1)
        near = np.argmin(np.linalg.norm(pos[:, 5:] - pos[:, i:i + 1], axis=-1), 1); j = np.where(has, first, near)
        dpos = pos[np.arange(n), 5 + j]; dd[:, i] = np.linalg.norm(dpos - pos[:, i], axis=1); dball[:, i] = np.linalg.norm(dpos - ball, axis=1)
    sel = np.arange(0, n, 2); brim = np.linalg.norm(ball - RIM, axis=1); A, B = [], []
    for i in range(5):
        p = pos[:, i]; offb = ids[:, i] != hold
        mates = np.delete(pos[:, :5], i, axis=1); near = (np.linalg.norm(mates - p[:, None], axis=-1) < 10).sum(1)
        s = sel[offb[sel]]
        A.append(pd.DataFrame({'gid': gid, 'player': ids[s, i], 'reach': reach[s, i], 'rim': np.linalg.norm(p[s] - RIM, axis=1),
                               'dball': np.linalg.norm(p[s] - ball[s], axis=1), 'brim': brim[s], 'sc': sc[s], 'near': near[s], 'ddef': dd[s, i], 'dball_def': dball[s, i]}))
        a = sel[sel >= 5]; b0 = a - 5
        ok = (k[a] == k[b0]) & ((t[a] - t[b0]) <= 1100) & offb[a] & offb[b0] & (ids[a, i] == ids[b0, i]) & (np.linalg.norm(p[a] - p[b0], axis=1) >= 6)
        a, b0 = a[ok], b0[ok]
        B.append(pd.DataFrame({'gid': gid, 'player': ids[a, i], 'dreach': reach[a, i] - reach[b0, i], 'rim0': np.linalg.norm(p[b0] - RIM, axis=1),
                               'dball0': np.linalg.norm(p[b0] - ball[b0], axis=1), 'brim0': brim[b0], 'ddef0': dd[b0, i], 'sc0': sc[b0]}))
    return pd.concat(A), pd.concat(B)


def main():
    gids = sorted(f.stem for f in H.glob('00*.npz')); A, B = [], []
    with ProcessPoolExecutor(8) as ex:
        for i, (a, b) in enumerate(ex.map(game, gids, chunksize=2)):
            if a is not None:
                A.append(a); B.append(b)
            if i % 100 == 0:
                print(i, len(gids), flush=True)
    A = pd.concat(A); B = pd.concat(B)
    for D in (A, B):
        for c in D.columns:
            if D[c].dtype == np.float64:
                D[c] = D[c].astype(np.float32)
    A.to_parquet(OUT / 'off1b.parquet'); B.to_parquet(OUT / 'off3.parquet'); print('off1b', len(A), 'off3 windows', len(B))


if __name__ == '__main__':
    main()
