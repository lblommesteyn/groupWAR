"""CAUSAL.md C3 (protocol 1e7a350): game-state-adjusted DUNCAN (`c3_state`).  python causal_c3.py  (PC)
Saves blocks to results/next/c3_state/, ratings to results/next/c3_ratings/, summary results/causal/c3.json."""
import json, pickle
from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsqr

import causal_feas as cf
import ms_spm as sp
import next_common as nc


def state_matrix():
    """Offense-perspective pre-stint state per Data row (sp.Data order), centred."""
    Z = []
    for f in ('ms2_stints.pkl', 'ms2_stints_2325.pkl', 'ms2_stints_2526.pkl'):
        d = pickle.load(open(sp.OUT / f, 'rb'))
        byg = defaultdict(list)
        for s in d['stints']:
            byg[s['game_id']].append(s)
        run = {}
        for g, st in byg.items():
            st = sorted(st, key=lambda s: s['t0'])
            for s in st:
                per = next(k for k in range(1, 15) if s['t0'] < cf.pend(k) - 1e-9)
                lo = max(s['t0'] - 120, cf.pbase(per)); r = [0.0, 0.0]
                for u in st:
                    if u['t1'] <= lo or u['t0'] >= s['t0']:
                        continue
                    fr = (min(u['t1'], s['t0']) - max(u['t0'], lo)) / max(u['t1'] - u['t0'], 1e-9)
                    r[0] += fr * (u['pts'][0] - u['pts'][1]); r[1] += fr * (u['pts'][1] - u['pts'][0])
                run[id(s)] = (r, per)
        for s in d['stints']:
            r, per = run[id(s)]
            hm = s['score0'][1] - s['score0'][0]
            for k in (0, 1):
                if s['poss_team'][k] <= 0:
                    continue
                mg = hm if k == 0 else -hm
                m = np.clip(mg, -25, 25) / 10; q4 = float(per >= 4)
                Z.append([m, m * m, q4, m * q4, (s['t0'] - cf.pbase(per)) / 720, np.clip(r[k], -12, 12) / 5,
                          float(q4 and abs(mg) >= 20)])
    Z = np.array(Z)
    return Z - Z.mean(0)


def ridge_state(Dt, rows, y, m, lam, cut, Z):
    w = Dt.W[rows] * 0.5 ** ((cut - Dt.DAY[rows]) / sp.HL); sw = np.sqrt(w)
    X = Dt.X[rows]; r = y[rows] - X @ m
    A = csr_matrix(X.multiply(sw[:, None]))
    C = np.column_stack([np.ones(len(rows)), Dt.H[rows], Z[rows]]) * sp.SC * sw[:, None]
    sol = lsqr(hstack([A, csr_matrix(C)]).tocsr(), sw * r, damp=np.sqrt(lam), atol=1e-7, btol=1e-7, iter_lim=2000)[0]
    return m + sol[:2 * Dt.n], sol[2 * Dt.n:] * sp.SC


def fit(Dt, cut, win_rows, Z):
    y = Dt.luck_target(cut, 0.5); m = Dt.spm_prior(cut, y)
    th, coef = ridge_state(Dt, np.flatnonzero(Dt.DAY < cut), y, m, nc.LAM, cut, Z)
    mv = nc.movers(Dt, cut, win_rows); k = np.where(np.r_[mv, mv], nc.K_MV, 1.0)
    return m + k * (th - m), coef


def main():
    Dt = nc.NData(); Z = state_matrix(); assert len(Z) == len(Dt.Y)
    (nc.NEXT / 'c3_ratings').mkdir(parents=True, exist_ok=True)
    coefs = []
    for f, season, b0 in nc.blocks('test'):
        B = nc.Block(Dt, f, season, b0)
        thv, cv = fit(Dt, B.vcut, B.vr, Z); th, ct = fit(Dt, B.cut, B.tr, Z)
        r = B.score(Dt, Dt.pred_rows(thv, cv[:2], B.vr), Dt.pred_rows(th, ct[:2], B.tr))
        nc.save_block('c3_state', B, r)
        np.savez(nc.NEXT / 'c3_ratings' / f'{b0}.npz', pids=np.array(Dt.pids), thv=thv, bv=cv[:2], th=th, b=ct[:2])
        coefs.append(ct[2:].tolist())
        print(season, b0, 'state coefs', np.round(ct[2:], 2), f'll {nc.ll(r["p"], B.yt).mean():.4f}', flush=True)
    out = nc.compare('c3_state')
    out['state_coef_mean'] = np.mean(coefs, 0).round(3).tolist()
    out['state_cols'] = ['m', 'm2', 'q4', 'm_q4', 't_in_period', 'run120', 'garbage']
    print(json.dumps(out, indent=1, default=float))
    json.dump(out, open(cf.OUTD / 'c3.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
