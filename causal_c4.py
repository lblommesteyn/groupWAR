"""CAUSAL.md C4 (protocol aaf6b88): causal usage-efficiency from foul-trouble benchings.  python causal_c4.py (PC)"""
import json
from collections import defaultdict

import numpy as np

import causal_common as cc
import causal_feas as cf


def main():
    ev = cc.bench_events(qmax=3)
    S, G, _ = cf.load()
    tw, aw = defaultdict(list), defaultdict(list)  # (gid, X) -> windows
    for e in ev:
        aw[(e['gid'], e['x'])].append((e['ex'], e['end']))
        if e['trouble']:
            tw[(e['gid'], e['x'])].append((e['ex'], e['end']))
    cells = defaultdict(lambda: np.zeros((3, 3)))  # (T, X, gid) -> cond (with, shock, rest) x (u, pts, poss)
    for (g, X), wins in tw.items():
        st = S[g]
        side = 0 if any(X in s['lineup'][0] for s in st) else 1
        for s in st:
            if s['t0'] >= 2160 or s['poss_team'][side] <= 0:
                continue
            lu = s['lineup'][side]
            if X in lu:
                c = 0
            elif any(s['t0'] >= a - 1e-9 and s['t1'] <= b + 1e-9 for a, b in wins):
                c = 1
            elif not any(s['t0'] < b and s['t1'] > a for a, b in aw[(g, X)]):
                c = 2
            else:
                continue
            pts = defaultdict(float)
            for (p, _, is3, made, _) in s['shots'][side]:
                pts[p] += made * (3 if is3 else 2)
            for T in lu:
                if T == X:
                    continue
                u = s['use'].get(T, [0, 0, 0]); ftm = s['shoot'].get(T, [0, 0, 0, 0])[3]
                cells[(T, X, g)][c] += [u[0] + 0.44 * u[1] + u[2], pts[T] + ftm, s['poss_team'][side]]
    keys = list(cells); arr = np.array([cells[k] for k in keys])  # n x 3 x 3
    gids = sorted({k[2] for k in keys}); gix = {g: i for i, g in enumerate(gids)}
    cg = np.array([gix[k[2]] for k in keys])
    print('cells', len(keys), 'games', len(gids), flush=True)

    def contrast(c):
        """per cell: weight, d_usage_rate, d_eff, eff-valid flag for condition c vs with."""
        a, b = arr[:, c], arr[:, 0]
        ok = (a[:, 2] > 0) & (b[:, 2] > 0)
        w = np.where(ok, np.minimum(a[:, 2], b[:, 2]), 0)
        du = np.where(ok, a[:, 0] / np.maximum(a[:, 2], 1e-9) - b[:, 0] / np.maximum(b[:, 2], 1e-9), 0)
        okE = ok & (a[:, 0] >= 1) & (b[:, 0] >= 1)
        de = np.where(okE, a[:, 1] / np.maximum(a[:, 0], 1e-9) - b[:, 1] / np.maximum(b[:, 0], 1e-9), 0)
        return w, du, de, okE
    C = {nm: contrast(c) for nm, c in (('shock', 1), ('rest', 2))}

    def stat(gw):  # gw: per-game multiplicity weights
        out = {}
        for nm, (w, du, de, okE) in C.items():
            ww = w * gw[cg]; we = ww * okE
            dU = (ww * du).sum() / ww.sum(); dE = (we * de).sum() / we.sum()
            out[nm + '_dusage'] = dU; out[nm + '_deff'] = dE; out[nm + '_wald10'] = 0.1 * dE / dU
        out['wald_diff'] = out['shock_wald10'] - out['rest_wald10']
        return out
    point = stat(np.ones(len(gids)))
    rng = np.random.default_rng(0)
    draws = [stat(np.bincount(rng.integers(0, len(gids), len(gids)), minlength=len(gids)).astype(float)) for _ in range(2000)]
    ci = {k: [round(float(np.percentile([d[k] for d in draws], q)), 4) for q in (2.5, 97.5)] for k in point}

    # per-player split-half (shock vs with)
    w, du, de, okE = C['shock']
    Tk = np.array([k[0] for k in keys]); half = cg % 2
    per = defaultdict(lambda: [[0, 0, 0, 0], [0, 0, 0, 0]])
    for i in np.flatnonzero(w > 0):
        h = per[Tk[i]][half[i]]
        h[0] += w[i] * du[i]; h[1] += w[i]
        if okE[i]:
            h[2] += w[i] * de[i]; h[3] += w[i]
    ncell = defaultdict(int)
    for i in np.flatnonzero(okE):
        ncell[Tk[i]] += 1
    P = [p for p in per if ncell[p] >= 25 and all(per[p][h][3] > 0 and per[p][h][1] > 0 for h in (0, 1))]
    U = np.array([[per[p][h][0] / per[p][h][1] for h in (0, 1)] for p in P])
    E = np.array([[per[p][h][2] / per[p][h][3] for h in (0, 1)] for p in P])
    rb = [np.corrcoef(*E[idx].T)[0, 1] for idx in (rng.integers(0, len(P), len(P)) for _ in range(2000))]
    ru = [np.corrcoef(*U[idx].T)[0, 1] for idx in (rng.integers(0, len(P), len(P)) for _ in range(2000))]
    res = dict(cells=len(keys), games=len(gids), point={k: round(float(v), 4) for k, v in point.items()}, ci95=ci,
               per_player=dict(players=len(P), split_r_deff=round(float(np.corrcoef(*E.T)[0, 1]), 3),
                               split_r_deff_ci=[round(float(np.percentile(rb, q)), 3) for q in (2.5, 97.5)],
                               split_r_dusage=round(float(np.corrcoef(*U.T)[0, 1]), 3),
                               split_r_dusage_ci=[round(float(np.percentile(ru, q)), 3) for q in (2.5, 97.5)]),
               poss={nm: round(float(C[nm][0].sum())) for nm in C})
    print(json.dumps(res, indent=1))
    json.dump(res, open(cf.OUTD / 'c4.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
