"""CAUSAL.md C8 (protocol 25f95e0): switches and matchup value.  .venv/bin/python causal_c8.py  (Mac)
c3 block ratings are read from court-edge/data/ext/duncan_blocks/c3_ratings (copies of the PC results/next/c3_ratings)."""
import json, pickle
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
BL = Path.home() / 'code/court-edge/data/ext/duncan_blocks/c3_ratings'


def main():
    E = pickle.load(open(ROOT / 'results/pnr/events.pkl', 'rb'))
    blocks = []
    for f in sorted(BL.glob('*.npz')):
        z = np.load(f); n = len(z['pids'])
        blocks.append((f.stem, {int(p): float(z['th'][n + i]) for i, p in enumerate(z['pids'])}))
    H = json.load(open(ROOT / 'results/benchmarks/darko_history.json'))
    DK = {int(p): (np.array(h['date'], dtype='datetime64[D]'), np.array([np.nan if x is None else x for x in h['d_dpm']], float))
          for p, h in H.items() if h.get('date') and 'd_dpm' in h}

    def darko_d(p, d):
        h = DK.get(p)
        if h is None:
            return -1.0
        k = np.searchsorted(h[0], np.datetime64(d)) - 1
        while k >= 0 and np.isnan(h[1][k]):
            k -= 1
        return float(h[1][k]) if k >= 0 else -1.0

    rows = []
    for e in E:
        d = (datetime.fromtimestamp(e['t'] / 1000, timezone.utc) - timedelta(hours=9)).date().isoformat()  # US evening games
        cur = [r for b0, r in blocks if b0 <= d]
        if not cur:
            continue
        r = cur[-1]
        Dc = r.get(int(e['ds']), 0.0) - r.get(int(e['dh']), 0.0)
        Dd = -(darko_d(int(e['ds']), d) - darko_d(int(e['dh']), d))
        rows.append((e['gid'], int(e['cov'] == 'switch'), Dc, Dd, float(e['pts']), float(e['epv2'])))
    g = np.array([r[0] for r in rows]); sw = np.array([r[1] for r in rows]); X = np.array([r[2:4] for r in rows])
    Y = np.array([r[4:6] for r in rows])
    games = sorted(set(g)); gi = np.searchsorted(games, g)

    def slope(x, y, m):
        ok = (m > 0) & np.isfinite(y)
        if ok.sum() < 10:
            return np.nan
        return np.polyfit(x[ok], y[ok], 1, w=np.sqrt(m[ok]))[0]

    def stat(mult):
        m = mult[gi]; out = {}
        for j, mdl in enumerate(('c3', 'darko')):
            for k, yn in enumerate(('pts', 'epv2')):
                a = slope(X[:, j], Y[:, k], m * sw); b = slope(X[:, j], Y[:, k], m * (1 - sw))
                out[f'{mdl}_{yn}_switch'] = a; out[f'{mdl}_{yn}_non'] = b; out[f'{mdl}_{yn}_diff'] = a - b
        return out
    point = stat(np.ones(len(games)))
    rng = np.random.default_rng(0)
    draws = [stat(np.bincount(rng.integers(0, len(games), len(games)), minlength=len(games)).astype(float)) for _ in range(2000)]
    ci = {k: [round(float(np.nanpercentile([d[k] for d in draws], q)), 4) for q in (2.5, 97.5)] for k in point}
    out = dict(screens=len(rows), switches=int(sw.sum()), games=len(games),
               sd_D={'c3': round(float(X[:, 0].std()), 3), 'darko': round(float(X[:, 1].std()), 3)},
               mean_D_switch={'c3': round(float(X[sw == 1, 0].mean()), 3), 'darko': round(float(X[sw == 1, 1].mean()), 3)},
               mean_D_non={'c3': round(float(X[sw == 0, 0].mean()), 3), 'darko': round(float(X[sw == 0, 1].mean()), 3)},
               point={k: round(float(v), 4) for k, v in point.items()}, ci95=ci)
    print(json.dumps(out, indent=1))
    json.dump(out, open(ROOT / 'results/causal/c8.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
