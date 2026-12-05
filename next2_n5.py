"""DUNCAN_NEXT2.md N5: mechanism-decomposed ratings. Protocol: DUNCAN_NEXT2.md (commit 0c803d0), harness as
DUNCAN_NEXT.md.

Six mechanisms per stint-side row (the rows of ms_spm.Data, so every prediction lines up with the duncan2 harness):
  tov    turnovers / possessions                                   weight possessions
  ft     free-throw points / possessions, half luck as duncan2:     FTM - 0.5 (FTM - expected FTM)
  rim    rim makes (2-point FG <= 4 ft) / possessions
  three  three-point makes / possessions, half luck as duncan2:     3PM - 0.5 (3PM - expected 3PM)
  oth2   other two-point makes / possessions
  oreb   offensive rebounds / missed field goals                   weight missed field goals (rows with none: out)
Expected makes exactly as ms_spm.Data.luck_target (shooter rates from events before the cutoff), so the six
mechanisms add up to duncan2's target (2 rim + 2 oth2 + 3 three + ft = half-luck points).
Per mechanism and cutoff: SPM prior by the ms_spm recipe (plain ridge, lambda sp.LAM_TARGET, on all rows before the
cutoff -> minutes-weighted Ridge(alpha 10) on the standardised box features, offense o and defense -d, same fill),
then the ridge toward that prior with the mechanism's own lambda (grid 300, 1000, 3000, 10000; recency half-life
365 days; intercept + home), then the duncan2 mover pull (movers halfway to the mechanism prior).
Composition: points per 100 (duncan2's half-luck target) ~ intercept + the six mechanism predictions, weighted least
squares (possessions x recency decay) on all rows before the cutoff, with the unpulled in-sample predictions.
  N5   composed prediction replaces duncan2 (validation and test rows -> block calibration as every arm).
  N5h  duncan2 + 0.5 (N5 - duncan2) on the stint predictions, the lambdas frozen for N5 (no free parameter).
Tuning: the 4^6 lambda combinations are scored jointly by pooled calibrated game log loss on the tuning blocks (the
harness criterion); the composition map is refit for every combination (from cached weighted Gram matrices).
Outputs: results/next2/{n5, n5h}/{b0}.npz, results/next2/n5_tune/{b0}.npz, n5_frozen.json, n5_test.json.
  python next2_n5.py tune | freeze | test | summary      (PC for tune / test)
"""
import itertools, json, pickle, sys, time
import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsqr
from sklearn.linear_model import LogisticRegression, Ridge

import ms_spm as sp
import next_common as nc
from next2_n3 import NEXT2, save, cmp, load2

MECH = ['tov', 'ft', 'rim', 'three', 'oth2', 'oreb']
LAMS = [300.0, 1000.0, 3000.0, 10000.0]
FROZEN = NEXT2 / 'n5_frozen.json'
FILES = ('ms2_stints.pkl', 'ms2_stints_2325.pkl', 'ms2_stints_2526.pkl')   # = sp.Data(live=False)


class N5Data(nc.NData):
    def __init__(self):
        super().__init__()
        S = []
        for f in FILES:
            S += pickle.load(open(sp.OUT / f, 'rb'))['stints']
        cols = {k: [] for k in ('tov', 'rim', 'oth2', 'oreb', 'miss', 'pts', 'poss')}
        for s in S:                                   # same loop / skip rule as sp.Data.__init__
            for k in (0, 1):
                poss = s['poss_team'][k]
                if poss <= 0:
                    continue
                shots = s.get('shots', ([], []))[k]
                fgm = sum(sh[3] for sh in shots)
                rim = sum(sh[3] for sh in shots if sh[1] <= 4 and not sh[2])
                oth2 = sum(sh[3] for sh in shots if sh[1] > 4 and not sh[2])
                for c, v in (('tov', s['tov'][k]), ('rim', rim), ('oth2', oth2), ('oreb', s['oreb'][k]),
                             ('miss', max(s['fga'][k] - fgm, 0)), ('pts', s['pts'][k]), ('poss', poss)):
                    cols[c].append(v)
        self.MC = {k: np.array(v, float) for k, v in cols.items()}
        assert len(self.MC['poss']) == len(self.Y) and np.allclose(self.MC['poss'], self.W)
        assert np.allclose(100 * self.MC['pts'] / self.MC['poss'], self.Y)
        del S

    def mech_y(self, cut):
        """mechanism -> (y, weight) on every row, point-in-time at cut."""
        e = self.EV[self.EV[:, 1] < cut]; p = e[:, 0].astype(int); n = self.n
        c = [np.bincount(p, e[:, j], n) for j in (2, 3, 4, 5)]
        r3 = (c[1] + sp.K3 * self.L3) / (c[0] + sp.K3); rf = (c[3] + sp.KFT * self.LFT) / (c[2] + sp.KFT)
        e3 = self.A3 @ r3 + self.UNA3 * self.L3; ef = self.AF @ rf + self.UNAF * self.LFT
        W, M = self.W, self.MC; miss = M['miss']
        return dict(tov=(M['tov'] / W, W), ft=((self.MFT - 0.5 * (self.MFT - ef)) / W, W), rim=(M['rim'] / W, W),
                    three=((self.M3 - 0.5 * (self.M3 - e3)) / W, W), oth2=(M['oth2'] / W, W),
                    oreb=(np.where(miss > 0, M['oreb'] / np.maximum(miss, 1), 0.0), miss))

    def wridge(self, rows, y, wt, m, lam, cut):
        """ms_spm.Data.ridge with row weights wt (x recency decay) instead of possessions."""
        w = wt[rows] * 0.5 ** ((cut - self.DAY[rows]) / sp.HL); sw = np.sqrt(w)
        X = self.X[rows]; r = y[rows] - X @ m
        C = np.column_stack([np.ones(len(rows)), self.H[rows]]) * sp.SC * sw[:, None]
        sol = lsqr(hstack([csr_matrix(X.multiply(sw[:, None])), csr_matrix(C)]).tocsr(), sw * r, damp=np.sqrt(lam),
                   atol=1e-7, btol=1e-7, iter_lim=2000)[0]
        return m + sol[:2 * self.n], sol[2 * self.n:] * sp.SC

    def box_prior(self, cut, th):
        """ms_spm._spm_prior's box map (bio=False) applied to a given RAPM target th."""
        F, mins = self.box_features(cut)
        ok = mins > 50
        mu, sd = F[ok].mean(0), F[ok].std(0) + 1e-9
        Z = (F - mu) / sd; sw = np.minimum(mins[ok], 3000)
        n = self.n; m = np.zeros(2 * n)
        for blk, sign in ((0, 1), (1, -1)):
            t = sign * th[blk * n:(blk + 1) * n]
            pred = Ridge(alpha=10.0).fit(Z[ok], t[ok], sample_weight=sw).predict(Z)
            low = ok & (mins < 300)
            pred[~ok] = np.average(pred[low], weights=np.maximum(mins[low], 1)) if low.any() else 0.0
            m[blk * n:(blk + 1) * n] = sign * pred
        return m


def mech_fits(Dt, cut, win_rows, lams_by_mech):
    """Per mechanism and lambda: (pulled theta, b, unpulled theta). lams_by_mech: mech -> list of lambdas."""
    Y = Dt.mech_y(cut); tr = np.flatnonzero(Dt.DAY < cut)
    mv = nc.movers(Dt, cut, win_rows); k = np.where(np.r_[mv, mv], nc.K_MV, 1.0)
    out = {}
    for mech in MECH:
        y, wt = Y[mech]; rows = tr[wt[tr] > 0]
        th0, _ = Dt.wridge(rows, y, wt, np.zeros(2 * Dt.n), sp.LAM_TARGET, cut)
        m = Dt.box_prior(cut, th0)
        for lam in lams_by_mech[mech]:
            th, b = Dt.wridge(rows, y, wt, m, lam, cut)
            out[(mech, lam)] = (m + k * (th - m), b, th)
    return out


def design(Dt, fits, keys, rows, pulled):
    return np.column_stack([np.ones(len(rows))] + [Dt.pred_rows(fits[key][0] if pulled else fits[key][2], fits[key][1], rows)
                                                   for key in keys])


def gram(Dt, fits, keys, cut):
    tr = np.flatnonzero(Dt.DAY < cut); w = Dt.W[tr] * 0.5 ** ((cut - Dt.DAY[tr]) / sp.HL)
    X = design(Dt, fits, keys, tr, False); y = Dt.luck_target(cut, 0.5)[tr]
    return (X * w[:, None]).T @ X, (X * w[:, None]).T @ y


def compose(G, g, idx):
    idx = np.r_[0, np.asarray(idx) + 1]
    return idx, np.linalg.solve(G[np.ix_(idx, idx)], g[idx])


def ref_preds(Dt, B):
    R = np.load(nc.NEXT / 'duncan2_ratings' / f'{B.b0}.npz'); assert (R['pids'] == np.array(Dt.pids)).all()
    return Dt.pred_rows(R['thv'], R['bv'], B.vr), Dt.pred_rows(R['th'], R['b'], B.tr)


def ll_of(B, xv, xt):
    cal = LogisticRegression(C=1e4).fit(xv[:, None], B.yv)
    return nc.ll(cal.predict_proba(xt[:, None])[:, 1], B.yt).sum()


def tune():
    Dt = N5Data(); keys = [(m, l) for m in MECH for l in LAMS]
    combos = list(itertools.product(range(len(LAMS)), repeat=len(MECH)))
    d = NEXT2 / 'n5_tune'; d.mkdir(parents=True, exist_ok=True)
    for f, season, b0 in nc.blocks('tune'):
        t0 = time.time(); B = nc.Block(Dt, f, season, b0)
        Fv = mech_fits(Dt, B.vcut, B.vr, {m: LAMS for m in MECH}); Ft = mech_fits(Dt, B.cut, B.tr, {m: LAMS for m in MECH})
        Gv, gv = gram(Dt, Fv, keys, B.vcut); Gt, gt = gram(Dt, Ft, keys, B.cut)
        Pv, Pt = design(Dt, Fv, keys, B.vr, True), design(Dt, Ft, keys, B.tr, True)
        rv, rt = ref_preds(Dt, B)
        L, Lh = np.zeros(len(combos)), np.zeros(len(combos))
        for c, combo in enumerate(combos):
            sel = [j * len(LAMS) + combo[j] for j in range(len(MECH))]
            iv, bv = compose(Gv, gv, sel); it, bt = compose(Gt, gt, sel)
            pv, pt = Pv[:, iv] @ bv, Pt[:, it] @ bt
            L[c] = ll_of(B, Dt.game_margins(pv, B.vr, B.val), Dt.game_margins(pt, B.tr, B.test))
            L_h_v, L_h_t = rv + 0.5 * (pv - rv), rt + 0.5 * (pt - rt)
            Lh[c] = ll_of(B, Dt.game_margins(L_h_v, B.vr, B.val), Dt.game_margins(L_h_t, B.tr, B.test))
        np.savez(d / f'{b0}.npz', ll=L, ll_h=Lh, n=len(B.test), season=season, combos=np.array(combos))
        ref = nc.ll(np.load(nc.NEXT / 'duncan2' / f'{b0}.npz')['p'], B.yt).mean()
        print(season, b0, f'ref ll {ref:.4f} best combo ll {L.min() / len(B.test):.4f} all-3000 ll '
              f'{L[combos.index((2,) * 6)] / len(B.test):.4f} n5h(all-3000) {Lh[combos.index((2,) * 6)] / len(B.test):.4f}',
              f'{time.time() - t0:.0f}s', flush=True)


def freeze():
    assert not FROZEN.exists(), 'already frozen'
    Z = [np.load(NEXT2 / 'n5_tune' / f'{b0}.npz') for _, _, b0 in nc.blocks('tune')]
    N = sum(int(z['n']) for z in Z); L = sum(z['ll'] for z in Z) / N; Lh = sum(z['ll_h'] for z in Z) / N
    combos = [tuple(c) for c in Z[0]['combos']]; best = int(np.argmin(L))
    ref = np.mean(np.concatenate([nc.ll(np.load(nc.NEXT / 'duncan2' / f'{b0}.npz')['p'],
                                        np.load(nc.NEXT / 'duncan2' / f'{b0}.npz')['win']) for _, _, b0 in nc.blocks('tune')]))
    lam = {m: LAMS[combos[best][j]] for j, m in enumerate(MECH)}
    marg = {m: {f'{l:g}': float(min(L[c] for c, cb in enumerate(combos) if cb[j] == i)) for i, l in enumerate(LAMS)}
            for j, m in enumerate(MECH)}
    nc.jdump(dict(protocol='DUNCAN_NEXT2.md N5 (0c803d0)', criterion='pooled calibrated game log loss of N5, tuning blocks 2020-21 + 2021-22, '
                  'all 4^6 lambda combinations', grid=LAMS, chosen=dict(lam=lam), tuning=dict(
                      games=N, duncan2_log_loss=float(ref), n5_log_loss=float(L[best]), n5h_log_loss_same_lams=float(Lh[best]),
                      n5_all_3000=float(L[combos.index((2,) * 6)]), n5h_all_3000=float(Lh[combos.index((2,) * 6)]),
                      n5_worst=float(L.max()), best_by_mech_lambda=marg, n5h_best_any=float(Lh.min())),
                  lam_target=sp.LAM_TARGET, k_mv=nc.K_MV, n5h_weight=0.5), FROZEN)
    print(json.dumps(lam), L[best], ref)


def test():
    lam = json.load(open(FROZEN))['chosen']['lam']; Dt = N5Data(); keys = [(m, lam[m]) for m in MECH]
    for f, season, b0 in nc.blocks('test'):
        t0 = time.time(); B = nc.Block(Dt, f, season, b0)
        Fv = mech_fits(Dt, B.vcut, B.vr, {m: [lam[m]] for m in MECH}); Ft = mech_fits(Dt, B.cut, B.tr, {m: [lam[m]] for m in MECH})
        Gv, gv = gram(Dt, Fv, keys, B.vcut); Gt, gt = gram(Dt, Ft, keys, B.cut)
        iv, bv = compose(Gv, gv, range(6)); it, bt = compose(Gt, gt, range(6))
        pv, pt = design(Dt, Fv, keys, B.vr, True) @ bv, design(Dt, Ft, keys, B.tr, True) @ bt
        rv, rt = ref_preds(Dt, B)
        r = B.score(Dt, pv, pt); save('n5', B, r, beta=bt)
        rh = B.score(Dt, rv + 0.5 * (pv - rv), rt + 0.5 * (pt - rt)); save('n5h', B, rh)
        ref = nc.ll(np.load(nc.NEXT / 'duncan2' / f'{b0}.npz')['p'], B.yt).mean()
        print(season, b0, f'ref ll {ref:.4f} n5 {nc.ll(r["p"], B.yt).mean():.4f} n5h {nc.ll(rh["p"], B.yt).mean():.4f}',
              'beta', np.round(bt, 1), f'{time.time() - t0:.0f}s', flush=True)


def summary():
    Fz = json.load(open(FROZEN)); res = dict(frozen=Fz['chosen'])
    res['N5'] = cmp('n5', 'test'); res['N5h'] = cmp('n5h', 'test')
    res['N5_minus_N5h'] = nc.compare('n5', ref='n5h', which='test', arm_dir='../next2/n5', ref_dir='../next2/n5h', darko=False)['arm_minus_ref']
    B = np.array([x['beta'] for x in load2('n5', 'test')])
    res['composition_beta_mean_test'] = dict(zip(['intercept'] + MECH, B.mean(0).round(3).tolist()))
    nc.jdump(res, NEXT2 / 'n5_test.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    dict(tune=tune, freeze=freeze, test=test, summary=summary)[sys.argv[1]]()
