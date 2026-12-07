"""DSTATE_SHADOW.md amendment (2026-12-07, before any shadow forecast): stint-level secondary metric.

For each date d >= 2026-12-07 with a duncan-state pm ratings file (PC: results/latent/live_ratings_dstate_{d}.npz, as
written by dstate_shadow.py) and a duncan-2 ratings file (court-live data/ratings/{d}.npz), and for each live stint of a
game that is in that date's shadow forecast file (forecasts/shadow/{d}-pm-dstate.json) and counted by the primary
metric's receipt rule:
    prediction_k = b0_k + b1_k * home + sum of offense ratings + sum of defense ratings   (each model's own theta, b)
Metric: possession-weighted mean squared error of stint points per 100 (Y) and of the luck-adjusted target (YL),
duncan-state minus duncan-2, paired game bootstrap (4,000 draws, seed 0), 95% CI. Secondary; never decides the version.
Stint rows come from live_signal.py extract (results/live_signal/live_rows.npz), refreshed before each look.
    python dstate_stint.py score --games games.json    (games.json: list of counted game ids)
"""
import argparse, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LIVE = Path.home() / 'code' / 'court-live'
FIRST = '2026-12-07'


def pred(z, O, D, H):
    pix = {int(p): i for i, p in enumerate(z['pids'])}; th = z['theta']; n = len(pix); b = z['b']
    o = np.array([sum(th[pix[int(p)]] for p in r if int(p) in pix) for r in O])
    d = np.array([sum(th[n + pix[int(p)]] for p in r if int(p) in pix) for r in D])
    return b[0] + b[1] * H + o + d


def score(games, dstate_dir, d2_dir, rows_file, draws=4000, seed=0):
    L = dict(np.load(rows_file, allow_pickle=True))
    import live_signal as ls
    day = np.array([ls.dstr(int(x)) for x in L['day']])
    keep = np.isin(L['gid'].astype(str), list(games)) & (day >= FIRST)
    P = {'dstate': np.full(len(day), np.nan), 'duncan2': np.full(len(day), np.nan)}
    for d in sorted(set(day[keep])):
        fs, f2 = Path(dstate_dir) / f'live_ratings_dstate_{d}.npz', Path(d2_dir) / f'{d}.npz'
        m = keep & (day == d)
        if not (fs.exists() and f2.exists()):
            keep[m] = False; continue
        P['dstate'][m] = pred(np.load(fs, allow_pickle=True), L['O'][m], L['D'][m], L['H'][m])
        P['duncan2'][m] = pred(np.load(f2, allow_pickle=True), L['O'][m], L['D'][m], L['H'][m])
    idx = np.flatnonzero(keep); w = L['W'][idx]
    g = L['gid'][idx].astype(str); ug = np.unique(g); gi = np.searchsorted(ug, g); G = len(ug)
    rng = np.random.default_rng(seed); bs = rng.integers(0, G, (draws, G))
    out = dict(rows=int(len(idx)), games=int(G))
    for t in ('Y', 'YL'):
        y = L[t][idx]
        se = {k: np.bincount(gi, w * (y - P[k][idx]) ** 2, G) for k in P}; wg = np.bincount(gi, w, G)
        dd = np.array([(se['dstate'][b].sum() - se['duncan2'][b].sum()) / wg[b].sum() for b in bs])
        out[t] = dict(mse_dstate=float(se['dstate'].sum() / w.sum()), mse_duncan2=float(se['duncan2'].sum() / w.sum()),
                      d_mse=float((se['dstate'].sum() - se['duncan2'].sum()) / w.sum()),
                      ci=[float(x) for x in np.percentile(dd, [2.5, 97.5])])
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd'); ap.add_argument('--games', required=True)
    ap.add_argument('--dstate-dir', default=str(HERE / 'results' / 'latent'))
    ap.add_argument('--d2-dir', default=str(LIVE / 'data' / 'ratings'))
    ap.add_argument('--rows', default=str(HERE / 'results' / 'live_signal' / 'live_rows.npz'))
    a = ap.parse_args()
    print(json.dumps(score(json.load(open(a.games)), a.dstate_dir, a.d2_dir, a.rows), indent=1))
