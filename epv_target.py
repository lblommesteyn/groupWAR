"""EPV_TARGET.md: EPV v3 target on tracked stint sides vs duncan-2's luck target, game-fold CV in the tracked window.
  python epv_target.py   (PC; needs results/epv/v3.npz and out3/epv3_cf.npz) -> results/epv_target/summary.json
"""
import json, os
from pathlib import Path
from collections import defaultdict
import numpy as np

import ms_spm as sp
import ms_stint_eval as se
import next_common as nc
import next4 as n4

OUT = nc.ROOT / 'results/epv_target'; OUT.mkdir(parents=True, exist_ok=True)
E_DIR = Path(os.environ.get('EPV_DIR', nc.ROOT / 'results/epv'))   # PC: court-epv holds v3.npz and out3/


def possession_values():
    v3 = np.load(E_DIR / 'v3.npz', allow_pickle=True); c = np.load(E_DIR / 'out3/epv3_cf.npz', allow_pickle=True)
    games = [str(g) for g in v3['games']]; meta, gi, kind, epv, y = c['meta'], c['gi'], c['kind'], c['epv'].astype(float), c['y'].astype(float)
    ok = kind != 2; a, b = np.polyfit(epv[ok], y[ok], 1); cal = a * epv + b
    last = {}
    for i in np.flatnonzero(ok):
        off = meta[i, 3:8]
        if int(meta[i, 2]) in off:
            last[(games[gi[i]], int(meta[i, 0]))] = (tuple(sorted(int(x) for x in off)), tuple(sorted(int(x) for x in meta[i, 8:13])), cal[i])
    agg = defaultdict(lambda: [0.0, 0])
    for (g, k), (o, d, v) in last.items():
        a_ = agg[(g, o, d)]; a_[0] += v; a_[1] += 1
    return agg, set(games)


def main():
    Dt = nc.NData(); n = Dt.n
    agg, tracked_games = possession_values()
    gid_row = np.array(Dt.gids)[Dt.GI]
    cut = sp.dnum('2026-07-01'); pcut = sp.dnum('2026-01-01')
    y_l = Dt.luck_target(cut, 0.5); y_e = y_l.copy(); covered = np.zeros(len(y_l), bool)
    tr_rows = np.flatnonzero(np.isin(gid_row, list(tracked_games)) & (Dt.DAY < cut))
    for r in tr_rows:
        o = tuple(sorted(Dt.pids[p] for p in Dt.O[r])); d = tuple(sorted(Dt.pids[p] for p in Dt.D[r]))
        s = agg.get((gid_row[r], o, d))
        if s and s[1] >= 0.6 * Dt.W[r]:
            y_e[r] = 100 * s[0] / s[1]; covered[r] = True
    print('tracked rows', len(tr_rows), 'covered', int(covered[tr_rows].sum()), flush=True)
    m = Dt.spm_prior(pcut, Dt.luck_target(pcut, 0.5))
    games = sorted({gid_row[r] for r in tr_rows}); fold_of = dict(zip(games, np.random.default_rng(0).integers(0, 5, len(games))))
    fold = np.array([fold_of.get(g, -1) for g in gid_row])
    pred = {'L': np.full(len(y_l), np.nan), 'E': np.full(len(y_l), np.nan)}; sd = {}
    for q in range(5):
        wm = np.where(fold == q, 0.0, 1.0)
        for arm, y in (('L', y_l), ('E', y_e)):
            th, b, _ = n4.gridge(Dt, cut, y, m, wmult=wm)
            th = n4.pull(Dt, cut, np.flatnonzero(fold == q), th, m)
            p = Dt.pred_rows(th, b, tr_rows)
            trn = tr_rows[fold[tr_rows] != q]; tst = tr_rows[fold[tr_rows] == q]
            lc = se.lin_fit([Dt.pred_rows(th, b, trn), Dt.H[trn]], Dt.Y[trn], Dt.W[trn])
            pred[arm][tst] = se.lin_pred(lc, [Dt.pred_rows(th, b, tst), Dt.H[tst]])
            sd.setdefault(arm, []).append(float(np.std((th[:n] - th[n:])[np.isin(np.arange(n), np.unique(Dt.O[tr_rows]))])))
        print('fold', q, 'done', flush=True)
    rows = tr_rows; w = Dt.W[rows]; g = gid_row[rows]; res = {'covered_share': float(covered[rows].mean()), 'rows': int(len(rows)), 'games': len(games)}
    gidx = {x: i for i, x in enumerate(sorted(set(g)))}; gi_ = np.array([gidx[x] for x in g]); G = len(gidx); rng = np.random.default_rng(1)
    for name, outc in (('actual', Dt.Y[rows]), ('luck_target', y_l[rows])):
        ybar = np.average(outc, weights=w); sst = np.bincount(gi_, w * (outc - ybar) ** 2, G)
        sse = {a: np.bincount(gi_, w * (outc - pred[a][rows]) ** 2, G) for a in pred}
        d = (sse['L'].sum() - sse['E'].sum()) / sst.sum(); bs = []
        for _ in range(2000):
            k = rng.integers(0, G, G); bs.append((sse['L'][k].sum() - sse['E'][k].sum()) / sst[k].sum())
        res[name] = dict(d_r2_e3=d * 1e3, ci_e3=(np.percentile(bs, [2.5, 97.5]) * 1e3).round(4).tolist(),
                         r2_L=float(1 - sse['L'].sum() / sst.sum()), r2_E=float(1 - sse['E'].sum() / sst.sum()))
    res['pass'] = bool(res['actual']['ci_e3'][0] > 0); res['net_sd'] = {a: float(np.mean(v)) for a, v in sd.items()}
    nc.jdump(res, OUT / 'summary.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
