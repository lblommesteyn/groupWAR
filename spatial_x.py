"""SPATIAL.md extraction (run in a season's repo copy):  python spatial_x.py -> results/scheme/off1.parquet, off2.parquet
OFF1: off-ball attacker samples (every 2nd frame): off_reach and baseline features.  OFF2: catches after a pass: open_i.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from masked_paths import ROOT

H = ROOT / 'results/holes'; OUT = ROOT / 'results/scheme'; RIM = np.array([41.75, 0.0])


def bridged_holder(meta):
    k, t, hold = meta[:, 0], meta[:, 1], meta[:, 2].copy(); ids = meta[:, 5:15]
    off = np.array([hold[i] in ids[i, :5] for i in range(len(hold))]); hold[~off] = 0; i = 0
    while i < len(hold):
        if hold[i] == 0 and i > 0 and hold[i - 1]:
            j = i
            while j < len(hold) and hold[j] == 0:
                j += 1
            if j < len(hold) and hold[j] == hold[i - 1] and k[j] == k[i - 1] and t[j] - t[i - 1] <= 1200:
                hold[i:j] = hold[i - 1]
            i = j
        else:
            i += 1
    return hold


def game(gid):
    h = np.load(H / f'{gid}.npz'); meta = h['meta']; pos = h['pos'].astype(np.float32); ball = h['ball'].astype(np.float32)
    reach = h['off_reach_i'].astype(np.float32); openi = h['open_i'].astype(np.float32)
    k, t, ids = meta[:, 0], meta[:, 1], meta[:, 5:15]; hold = bridged_holder(meta); sc = meta[:, 4] / 1000.0
    sel = np.arange(0, len(t), 2); rows = []
    brim = np.linalg.norm(ball[sel] - RIM, axis=1)
    for i in range(5):
        p = pos[sel, i]; mates = np.delete(pos[sel, :5], i, axis=1)
        near = (np.linalg.norm(mates - p[:, None], axis=-1) < 10).sum(1)
        offb = ids[sel, i] != hold[sel]
        rows.append(pd.DataFrame({'gid': gid, 'player': ids[sel, i], 'reach': reach[sel, i], 'rim': np.linalg.norm(p - RIM, axis=1),
                                  'dball': np.linalg.norm(p - ball[sel], axis=1), 'brim': brim, 'sc': sc[sel], 'near': near})[offb])
    off1 = pd.concat(rows)
    # catches: holder changes to a teammate within the same possession within 2 s
    cat = []; last_h, last_i = 0, -1
    for f in range(len(t)):
        hp = hold[f]
        if hp:
            if last_h and hp != last_h and k[f] == k[last_i] and t[f] - t[last_i] <= 2000 and hp in ids[f, :5] and last_h in ids[last_i, :5]:
                si = list(ids[f, :5]).index(hp); pi = list(ids[last_i, :5]).index(last_h)
                cat.append(dict(gid=gid, player=int(hp), open=float(openi[f, si]), rim=float(np.linalg.norm(pos[f, si] - RIM)), ay=float(abs(pos[f, si, 1])),
                                prim=float(np.linalg.norm(pos[last_i, pi] - RIM)), plen=float(np.linalg.norm(pos[f, si] - pos[last_i, pi])), sc=float(sc[f])))
            last_h, last_i = hp, f
    return off1, pd.DataFrame(cat)


def main():
    gids = sorted(f.stem for f in H.glob('00*.npz')); A, B = [], []
    with ProcessPoolExecutor(8) as ex:
        for i, (a, b) in enumerate(ex.map(game, gids, chunksize=2)):
            A.append(a); B.append(b)
            if i % 100 == 0:
                print(i, len(gids), flush=True)
    A = pd.concat(A); B = pd.concat(B)
    for c in ('reach', 'rim', 'dball', 'brim', 'sc'):
        A[c] = A[c].astype(np.float32)
    A.to_parquet(OUT / 'off1.parquet'); B.to_parquet(OUT / 'off2.parquet'); print('off1', len(A), 'catches', len(B))


if __name__ == '__main__':
    main()
