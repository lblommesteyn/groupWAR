"""DUNCAN_NEXT2.md N4: garbage-time downweighting (protocol commit 0c803d0).

Stint rows flagged g20 (as pop_familiar.garbage_flags('g20'): stint starts in the 4th quarter or OT, t0 >= 2160 s,
with |score margin at the stint start| >= 20) get weight w_g x (possessions x recency decay) in both ridge fits of
duncan2: the plain-RAPM target of the SPM prior and the final fit toward that prior. Everything else as duncan2
(lambda 3000, half-strength point-in-time luck target, 0.5 mover pull, block calibration). The luck target, the box
features, the mover flags and all scoring (calibration games, test games, stint SSE) are unchanged: garbage-time stints
are still predicted and scored.
w_g in {0, 0.25, 0.5}, chosen by pooled calibrated game log loss on the tuning blocks (harness criterion).
Flags are computed from the three fixed 2020-26 stint files only (the same rows, in the same order, as
ms_spm.Data(live=False)); pop_familiar.garbage_flags also reads the 2026-27 file, so its logic is copied here.
Outputs: results/next2/n4_{w}/ (harness arm name '../next2/n4_{w}').
  python next2_n4.py check | tune | freeze | test | summary      (PC)
"""
import json, pickle, sys, time
import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsqr
from sklearn.linear_model import Ridge

import ms_spm as sp
import next_common as nc

N2 = nc.ROOT / 'results/next2'
FROZEN = N2 / 'n4_frozen.json'
WG = [0.0, 0.25, 0.5]
FILES3 = ('ms2_stints.pkl', 'ms2_stints_2325.pkl', 'ms2_stints_2526.pkl')
arm = lambda w: f'../next2/n4_{w}'


def garbage_g20(Dt):
    out = []
    for f in FILES3:
        for st in pickle.load(open(nc.LAT / f, 'rb'))['stints']:
            g = st['t0'] >= 2160 and abs(st['score0'][0] - st['score0'][1]) >= 20
            out += [g for k in (0, 1) if st['poss_team'][k] > 0]
    out = np.array(out, bool)
    assert len(out) == len(Dt.Y), (len(out), len(Dt.Y))
    return out


def ridge_w(Dt, rows, y, m, lam, cut, mult):
    """Dt.ridge with each row's weight multiplied by mult[row] (mult = 1 reproduces Dt.ridge)."""
    w = Dt.W[rows] * mult[rows] * 0.5 ** ((cut - Dt.DAY[rows]) / sp.HL); sw = np.sqrt(w)
    X = Dt.X[rows]
    r = y[rows] - X @ m
    A = csr_matrix(X.multiply(sw[:, None]))
    C = np.column_stack([np.ones(len(rows)), Dt.H[rows]]) * sp.SC * sw[:, None]
    sol = lsqr(hstack([A, csr_matrix(C)]).tocsr(), sw * r, damp=np.sqrt(lam), atol=1e-7, btol=1e-7, iter_lim=2000)[0]
    return m + sol[:2 * Dt.n], sol[2 * Dt.n:] * sp.SC


def spm_prior_w(Dt, cut, y, mult):
    """ms_spm.Data._spm_prior (bio=False) with the weighted RAPM target."""
    rows = np.flatnonzero(Dt.DAY < cut)
    th, _ = ridge_w(Dt, rows, y, np.zeros(2 * Dt.n), sp.LAM_TARGET, cut, mult)
    F, mins = Dt.box_features(cut)
    ok = mins > 50
    mu, sd = F[ok].mean(0), F[ok].std(0) + 1e-9
    Z = (F - mu) / sd; sw = np.minimum(mins[ok], 3000)
    n = Dt.n; m = np.zeros(2 * n)
    for blk, sign in ((0, 1), (1, -1)):
        t = sign * th[blk * n:(blk + 1) * n]
        pred = Ridge(alpha=10.0).fit(Z[ok], t[ok], sample_weight=sw).predict(Z)
        low = ok & (mins < 300)
        pred[~ok] = np.average(pred[low], weights=np.maximum(mins[low], 1)) if low.any() else 0.0
        m[blk * n:(blk + 1) * n] = sign * pred
    return m


def duncan2_w(Dt, cut, win_rows, mult):
    y = Dt.luck_target(cut, 0.5); m = spm_prior_w(Dt, cut, y, mult)
    th, b = ridge_w(Dt, np.flatnonzero(Dt.DAY < cut), y, m, nc.LAM, cut, mult)
    mv = nc.movers(Dt, cut, win_rows)
    k = np.where(np.r_[mv, mv], nc.K_MV, 1.0)
    return m + k * (th - m), b


def run(which, wgs, check=False):
    Dt = nc.NData(); gf = garbage_g20(Dt)
    print('g20 share of possessions', round(float(Dt.W[gf].sum() / Dt.W.sum()), 4), 'rows', int(gf.sum()), flush=True)
    for f, season, b0 in nc.blocks(which):
        t0 = time.time(); B = nc.Block(Dt, f, season, b0)
        ref = np.load(nc.NEXT / 'duncan2' / f'{b0}.npz')['p']
        line = [f'ref {nc.ll(ref, B.yt).mean():.4f}']
        for wg in wgs:
            mult = np.where(gf, wg, 1.0)
            thv, bv = duncan2_w(Dt, B.vcut, B.vr, mult); th, b = duncan2_w(Dt, B.cut, B.tr, mult)
            r = B.score(Dt, Dt.pred_rows(thv, bv, B.vr), Dt.pred_rows(th, b, B.tr))
            if check:
                line.append(f'w=1 max|p - duncan2| {np.abs(r["p"] - ref).max():.2e}'); continue
            share = np.bincount(B.tgi, Dt.W[B.tr] * gf[B.tr], len(B.test))
            nc.save_block(arm(wg), B, r, garbage_poss=share)
            line.append(f'w{wg} {nc.ll(r["p"], B.yt).mean():.4f}')
        print(season, b0, ' '.join(line), f'{time.time() - t0:.0f}s', flush=True)
        if check:
            break


def freeze():
    assert not FROZEN.exists(), 'already frozen'
    T = {}
    for wg in WG:
        c = nc.compare(arm(wg), which='tune', darko=False)
        T[str(wg)] = dict(log_loss=c['log_loss']['arm'], ref_log_loss=c['log_loss']['ref'], d_log_loss=c['arm_minus_ref']['d_log_loss'],
                          d_log_loss_ci=c['arm_minus_ref']['d_log_loss_ci'], stint_r2=c['stint_r2']['arm'], ref_stint_r2=c['stint_r2']['ref'])
    w = min(WG, key=lambda x: T[str(x)]['log_loss'])
    nc.jdump(dict(protocol='DUNCAN_NEXT2.md N4 (0c803d0)', criterion='pooled calibrated game log loss, tuning blocks 2020-21 + 2021-22',
                  grid=WG, chosen_w_g=w, tuning=T, flag='g20: stint t0 >= 2160 s and |score0 margin| >= 20', lam=nc.LAM, k_mv=nc.K_MV), FROZEN)
    print(json.dumps(json.load(open(FROZEN)), indent=1))


def summary():
    Fz = json.load(open(FROZEN)); w = Fz['chosen_w_g']
    res = dict(frozen_w_g=w, N4=nc.compare(arm(w), which='test'))
    # descriptive: games split by garbage-time share of possessions (test blocks)
    A, R = nc.load_arm(arm(w), 'test'), nc.load_arm('duncan2', 'test')
    sh = np.concatenate([a['garbage_poss'] for a in A])
    y = np.concatenate([a['win'] for a in A]); d = nc.ll(np.concatenate([a['p'] for a in A]), y) - nc.ll(np.concatenate([r['p'] for r in R]), y)
    has = sh > 0
    res['by_game_has_garbage'] = {k: dict(games=int(m.sum()), d_log_loss=float(d[m].mean())) for k, m in (('yes', has), ('no', ~has))}
    nc.jdump(res, N2 / 'n4_test.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'check':
        run('tune', [1.0], check=True)
    elif cmd == 'tune':
        run('tune', WG)
    elif cmd == 'freeze':
        freeze()
    elif cmd == 'test':
        run('test', [json.load(open(FROZEN))['chosen_w_g']])
    else:
        summary()
