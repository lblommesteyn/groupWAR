"""CAUSAL.md C2 (protocol 621e999): player-level causal benchmark on foul benchings.  python causal_c2.py  (PC)
Also caches events and per-event model quantities to results/causal/c2_events.pkl for later tests."""
import json, os, pickle
from collections import defaultdict

import numpy as np

import causal_common as cc
import causal_feas as cf
import ms_stint_eval as se
import next_common as nc

MODELS = ('duncan', 'darko', 'blend')


def wls(x, y, w, intercept=True):
    A = np.column_stack([np.ones_like(x), x]) if intercept else x[:, None]
    sw = np.sqrt(w)
    c = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
    return c[-1]


def main():
    Dt = nc.NData(); Dk = se.load_darko_od()
    R = cc.row_index(); assert len(R) == len(Dt.Y)
    ev = cc.bench_events(qmax=3)
    by_g = defaultdict(list)
    for e in ev:
        if e['r'] is not None:
            by_g[e['gid']].append(e)
    rows_by_g = defaultdict(list)
    for i, r in enumerate(R):
        if r[0] in by_g:
            rows_by_g[r[0]].append(i)
    out_ev = []
    for f, season, b0 in nc.blocks('test'):
        B = nc.Block(Dt, f, season, b0); M = cc.Models(Dt, Dk, B)
        pos = {r: j for j, r in enumerate(B.tr)}
        for g in B.test:
            for e in by_g.get(g, ()):
                xi, ri = Dt.pix[e['x']], Dt.pix[e['r']]
                rec = dict(gid=g, season=season, trouble=e['trouble'], q=e['q'], y=0.0, poss=0.0, x=e['x'], r=e['r'])
                for mdl in MODELS:
                    rec['P_' + mdl] = 0.0; rec['D_' + mdl] = 0.0
                for i in rows_by_g[g]:
                    _, a, b, k = R[i]
                    if a < e['ex'] - 1e-9 or b > e['end'] + 1e-9:
                        continue
                    off = k == e['side']
                    team = Dt.O[i] if off else Dt.D[i]
                    if ri not in team or xi in team:
                        continue
                    j = pos[i]; w = Dt.W[i] / 100; sgn = 1 if off else -1
                    rec['y'] += sgn * w * Dt.Y[i]; rec['poss'] += Dt.W[i]
                    for mdl in MODELS:
                        rec['P_' + mdl] += sgn * w * getattr(M, 'pred_' + mdl)[j]
                        tab = getattr(M, mdl + ('_off' if off else '_def'))
                        rec['D_' + mdl] += sgn * w * (tab[xi] - tab[ri])
                if rec['poss'] > 0:
                    out_ev.append(rec)
        print(season, b0, len(out_ev), flush=True)
    pickle.dump(out_ev, open(cf.OUTD / os.environ.get('C2_OUT', 'c2').replace('.json', '') .__add__('_events.pkl'), 'wb'))

    gids = sorted({e['gid'] for e in out_ev}); gix = {g: i for i, g in enumerate(gids)}
    res = {}
    for lab, tv in (('trouble', 1), ('placebo', 0)):
        E = [e for e in out_ev if e['trouble'] == tv]
        gi = np.array([gix[e['gid']] for e in E]); w = 1 / np.array([e['poss'] for e in E])
        y = np.array([e['y'] for e in E])
        X = {m: -np.array([e['D_' + m] for e in E]) for m in MODELS}
        Yc = {m: y - (np.array([e['P_' + m] for e in E]) + np.array([e['D_' + m] for e in E])) for m in MODELS}

        def stat(idx):
            s = {}
            for m in MODELS:
                s['beta_' + m] = wls(X[m][idx], Yc[m][idx], w[idx])
                s['beta0_' + m] = wls(X[m][idx], Yc[m][idx], w[idx], intercept=False)
            s['diff_beta'] = s['beta_duncan'] - s['beta_darko']
            s['diff_abs'] = abs(s['beta_duncan'] - 1) - abs(s['beta_darko'] - 1)
            return s
        G = len(gids); members = defaultdict(list)
        for k, g in enumerate(gi):
            members[g].append(k)
        point = stat(np.arange(len(E)))
        rng = np.random.default_rng(0); draws = []
        for _ in range(2000):
            gs = rng.integers(0, G, G)
            idx = np.concatenate([members[g] for g in gs if g in members]).astype(int)
            draws.append(stat(idx))
        ci = {k: [round(float(np.percentile([d[k] for d in draws], 2.5)), 3), round(float(np.percentile([d[k] for d in draws], 97.5)), 3)] for k in point}
        res[lab] = dict(events=len(E), poss=round(float(sum(e['poss'] for e in E))),
                        point={k: round(float(v), 3) for k, v in point.items()}, ci95=ci,
                        mean_minus_D={m: round(float(X[m].mean()), 3) for m in MODELS},
                        mean_y_minus_Pcf={m: round(float(Yc[m].mean()), 3) for m in MODELS},
                        sd_D={m: round(float(X[m].std()), 3) for m in MODELS})
    print(json.dumps(res, indent=1))
    json.dump(res, open(cf.OUTD / (os.environ.get('C2_OUT', 'c2') + '.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
