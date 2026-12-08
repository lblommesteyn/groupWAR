"""PNR_COVERAGE v2 inputs: continuous defensive geometry of each pnr.py ball screen, read early (before the handler
can react), plus pre-screen context. No outcomes are read here.

Per screen (t0 = pnr.py screen frame; H handler, S screener, DH on-ball defender, DS screener's defender):
  at t0 + 0.4 s (frame i0 + 2, same possession run):
    ds_depth   rim(H) - rim(DS), ft: how far the screener's defender sits below the handler (drop > 0)
    ds_gap     |DS - H|, ft: how close he is to the handler (show / blitz small)
    dh_gap     |DH - H|, ft
    dh_trail   rim(DH) - rim(H), ft: on-ball defender behind the handler (> 0) or goal-side (< 0)
    dh_under   rim(S) - rim(DH), ft: on-ball defender beneath the screener (goes under, > 0)
    second     distance from H to the second-nearest defender, ft (two on the ball when small)
    tag        nearest defender other than DS to S, ft (help on the roller / popper)
  pre-screen (t0 - 0.4 s): H rim distance, H speed, S rim distance, shot clock (s), period
  quality: position-error estimate of H, S, DH, DS at t0 + 0.4 s; early frame present
Output: results/pnr_cov/geom.parquet (one row per events.pkl screen, keyed gid, k, t)
  python pnr_geom.py build | check
"""
import pickle, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from masked_paths import ROOT

H = ROOT / 'results/holes'
OUT = ROOT / 'results/pnr_cov'
HOOP = np.array([41.75, 0.0])


def game(args):
    gid, evs = args
    try:
        d = np.load(H / f'{gid}.npz')
    except FileNotFoundError:
        return []
    meta = d['meta']; pos = d['pos'].astype(np.float32); vel = d['vel'].astype(np.float32); pe = d['pe'].astype(np.float32)
    idx = {(int(a), int(b)): i for i, (a, b) in enumerate(meta[:, :2])}
    T = len(meta); rows = []
    for e in evs:
        r = dict(gid=gid, k=e['k'], t=e['t'], early=False)
        i0 = idx.get((e['k'], e['t']))
        if i0 is None:
            rows.append(r); continue
        ids = list(meta[i0, 5:15])
        try:
            h, s = ids.index(e['handler']), ids.index(e['screener']); dh, ds = ids.index(e['dh']), ids.index(e['ds'])
        except ValueError:
            rows.append(r); continue
        ok = lambda j: 0 <= j < T and meta[j, 0] == e['k'] and abs(int(meta[j, 1]) - e['t'] - 200 * (j - i0)) < 120 \
            and list(meta[j, 5:15]) == ids
        i1, ip = i0 + 2, i0 - 2
        if ok(ip):
            r.update(h_rim0=float(np.linalg.norm(pos[ip, h] - HOOP)), h_speed0=float(np.linalg.norm(vel[ip, h])),
                     s_rim0=float(np.linalg.norm(pos[ip, s] - HOOP)))
        r.update(shot_clock=meta[i0, 4] / 1000 if meta[i0, 4] >= 0 else np.nan, period=int(meta[i0, 3]))
        if ok(i1):
            P = pos[i1]; rim = np.linalg.norm(P - HOOP, axis=1); dist = lambda a, b: float(np.linalg.norm(P[a] - P[b]))
            dd = sorted(np.linalg.norm(P[5:] - P[h], axis=1))
            r.update(early=True, ds_depth=float(rim[h] - rim[ds]), ds_gap=dist(ds, h), dh_gap=dist(dh, h),
                     dh_trail=float(rim[dh] - rim[h]), dh_under=float(rim[s] - rim[dh]), second=float(dd[1]),
                     tag=float(min(dist(5 + q, s) for q in range(5) if 5 + q != ds)),
                     pe_h=float(pe[i1, h]), pe_s=float(pe[i1, s]), pe_dh=float(pe[i1, dh]), pe_ds=float(pe[i1, ds]))
        rows.append(r)
    return rows


def build():
    E = pickle.load(open(ROOT / 'results/pnr/events.pkl', 'rb'))
    by = defaultdict(list)
    for e in E:
        by[e['gid']].append(e)
    rows = []
    with ProcessPoolExecutor(8) as ex:
        for r in ex.map(game, by.items(), chunksize=4):
            rows += r
    df = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); df.to_parquet(OUT / 'geom.parquet')
    print(len(df), 'screens; early frame present', round(float(df.early.mean()), 4))


def check():
    """Input checks only: coverage, position quality, and whether the geometry separates pnr.py's labels as their
    definitions say it should. No outcomes."""
    g = pd.read_parquet(OUT / 'geom.parquet')
    E = pd.DataFrame(pickle.load(open(ROOT / 'results/pnr/events.pkl', 'rb')))[['gid', 'k', 't', 'cov']]
    g = g.merge(E, on=['gid', 'k', 't'])
    e = g[g.early]
    print('screens', len(g), 'early present', round(float(g.early.mean()), 4))
    print('observed (pe <= 0.5) share at t0+0.4:', {c: round(float((e[c] <= 0.51).mean()), 3) for c in ('pe_h', 'pe_s', 'pe_dh', 'pe_ds')})
    F = ['ds_depth', 'ds_gap', 'dh_gap', 'dh_trail', 'dh_under', 'second', 'tag', 'h_rim0', 'h_speed0', 'shot_clock']
    print(e[F].describe(percentiles=[.05, .5, .95]).round(2).T)
    print('median by pnr.py label (no outcomes):')
    print(e.groupby('cov')[F[:7]].median().round(2))
    print('correlations among geometry:')
    print(e[F[:7]].corr().round(2))


if __name__ == '__main__':
    {'build': build, 'check': check}[sys.argv[1]]()
