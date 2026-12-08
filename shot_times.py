"""Release time and half-court possession key (holes k) for every aligned tracked shot (DECISIONS shot-vs-pass fix).
  python shot_times.py   -> results/decisions/shot_times.parquet
"""
import json, zipfile, gzip
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from masked_paths import ROOT, ARCHIVE
from shot_align import OUT as SHOTS

H = ROOT / 'results/holes'


def game(task):
    name, gid, shots = task
    T = []
    with zipfile.ZipFile(ARCHIVE) as z:
        for line in gzip.open(z.open(name), 'rt'):
            f = json.loads(line)
            if f.get('period'):
                T.append(f['timestamp_ms'])
    T = np.array(T, np.int64)
    try:
        meta = np.load(H / f'{gid}.npz')['meta']
    except FileNotFoundError:
        return []
    ht = meta[:, 1]; out = []
    for ev, r, shooter in shots:
        if r is None or r >= len(T):
            continue
        tr = int(T[r]); j = np.searchsorted(ht, tr); cand = [q for q in (j - 2, j - 1, j, j + 1) if 0 <= q < len(ht) and abs(int(ht[q]) - tr) <= 400]
        cand = [q for q in cand if shooter in meta[q, 5:10]]
        if cand:
            q = min(cand, key=lambda q: abs(int(ht[q]) - tr)); out.append(dict(gid=gid, event_id=ev, k=int(meta[q, 0]), t=tr))
    return out


if __name__ == '__main__':
    rows = [json.loads(l) for l in open(SHOTS / 'features.jsonl')]
    by = defaultdict(list)
    for r in rows:
        if r.get('trk_ok'):
            by[r['game_id']].append((r['event_id'], r['release_idx'], r['shooter']))
    with zipfile.ZipFile(ARCHIVE) as z:
        names = {n.split('/')[-2]: n for n in z.namelist() if n.endswith('tracking.jsonl.gz')}
    out = []
    with ProcessPoolExecutor(8) as ex:
        for o in ex.map(game, [(names[g], g, v) for g, v in by.items()], chunksize=2):
            out += o
    pd.DataFrame(out).to_parquet(ROOT / 'results/decisions/shot_times.parquet'); print('matched', len(out), 'of', sum(len(v) for v in by.values()))
