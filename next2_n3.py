"""DUNCAN_NEXT2.md N3: nonlinear box prior. Protocol: DUNCAN_NEXT2.md (commit 0c803d0), harness as DUNCAN_NEXT.md.

duncan2 (half-strength point-in-time luck target, lambda 3000, 0.5 mover pull) with the SPM prior's box -> RAPM map
replaced. The RAPM target (plain ridge, lambda sp.LAM_TARGET, on all rows before the cutoff), the box features
(ms_spm.box_features), the player set (> 50 decayed minutes), the weights (min(decayed minutes, 3000)) and the fill
for players outside the set (minutes-weighted mean prediction of in-set players under 300 minutes) are all as in
ms_spm._spm_prior. Offense target o, defense target -d, one model each.
  N3a  standardised box features + all 6 pairwise products of usage (per 36: FGA + 0.44 FTA + TOV), true shooting,
       assist rate (AST per 36) and minutes per game (products of the standardised features, then standardised),
       linear ridge, alpha in {1, 10, 100} chosen on the tuning blocks.
  N3b  sklearn HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, early_stopping=False,
       random_state=0) on the standardised box features, sample_weight = the same minutes weights. No free parameter.
Diagnostic: star bias = mean(ours net - DARKO net) over the 50 players with most decayed minutes at b0 (as next_m2).
Outputs: results/next2/{arm}/{b0}.npz, results/next2/n3_frozen.json, results/next2/n3_test.json.
  python next2_n3.py tune | freeze | test | summary      (PC for tune / test)
"""
import json, sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

import ms_spm as sp
import ms_stint_eval as se
import next_common as nc

NEXT2 = nc.ROOT / 'results/next2'
ALPHAS = [1.0, 10.0, 100.0]
FROZEN = NEXT2 / 'n3_frozen.json'


def save(arm, B, res, **extra):
    d = NEXT2 / arm; d.mkdir(parents=True, exist_ok=True)
    keep = {k: v for k, v in res.items() if k in ('p', 'mhat', 'sse', 'xv', 'xt', 'cal')}
    np.savez(d / f'{B.b0}.npz', gid=np.array(B.test), win=B.yt, margin=B.mt_final, sst=B.sst, season=B.season, **keep, **extra)


def cmp(arm, which, darko=True):
    return nc.compare(arm, which=which, arm_dir=f'../next2/{arm}', darko=darko)


def load2(arm, which):
    return nc.load_arm(f'../next2/{arm}', which)


class N3Data(nc.NData):
    """NData whose SPM prior map is set by self.mode: 'lin' (= ms_spm), ('a', alpha) or 'b'."""
    mode = 'lin'

    def set_mode(self, mode):
        self.mode = mode; self._pc = {}

    def _target(self, cut, y):
        if not hasattr(self, '_tg'):
            self._tg = {}
        key = (cut, id(y))
        if key not in self._tg:
            self._tg = {k: v for k, v in self._tg.items() if k[0] >= cut - 40}
            self._tg[key] = (y, self.ridge(np.flatnonzero(self.DAY < cut), y, np.zeros(2 * self.n), sp.LAM_TARGET, cut)[0])
        return self._tg[key][1]

    def _spm_prior(self, cut, y, bio=False):
        assert not bio
        th = self._target(cut, y)
        F, mins = self.box_features(cut)
        ok = mins > 50
        st = lambda A: (A - A[ok].mean(0)) / (A[ok].std(0) + 1e-9)
        Z = st(F); sw = np.minimum(mins[ok], 3000)
        if self.mode != 'lin' and self.mode[0] == 'a':
            use = F[:, sp.BOX.index('fga')] + 0.44 * F[:, sp.BOX.index('fta')] + F[:, sp.BOX.index('tov')]
            K = st(np.column_stack([use, F[:, 11], F[:, sp.BOX.index('ast')], F[:, 13]]))   # usage, TS, AST/36, MPG
            P = np.column_stack([K[:, i] * K[:, j] for i in range(4) for j in range(i + 1, 4)])
            Z = np.column_stack([Z, st(P)])
        alpha = self.mode[1] if self.mode != 'lin' and self.mode[0] == 'a' else 10.0
        n = self.n; m = np.zeros(2 * n)
        for blk, sign in ((0, 1), (1, -1)):
            t = sign * th[blk * n:(blk + 1) * n]
            if self.mode == 'b':
                reg = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, early_stopping=False,
                                                    random_state=0).fit(Z[ok], t[ok], sample_weight=sw)
            else:
                reg = Ridge(alpha=alpha).fit(Z[ok], t[ok], sample_weight=sw)
            pred = reg.predict(Z)
            low = ok & (mins < 300)
            pred[~ok] = np.average(pred[low], weights=np.maximum(mins[low], 1)) if low.any() else 0.0
            m[blk * n:(blk + 1) * n] = sign * pred
        return m


def star_bias(Dt, Dk, th, mins, asof):
    top = np.argsort(-mins)[:50]; o, d = se.darko_vec(Dk, Dt.pids, asof)
    return float(np.mean((th[:Dt.n] - th[Dt.n:])[top] - (o + d)[top]))


def arm_name(mode):
    return 'n3b' if mode == 'b' else f'n3a_{mode[1]:g}'


def run(which, modes, check_ref=False):
    Dt = N3Data(); Dk = se.load_darko_od()
    for i, (f, season, b0) in enumerate(nc.blocks(which)):
        t0 = time.time(); B = nc.Block(Dt, f, season, b0)
        R = np.load(nc.NEXT / 'duncan2_ratings' / f'{b0}.npz'); assert (R['pids'] == np.array(Dt.pids)).all()
        ref_p = np.load(nc.NEXT / 'duncan2' / f'{b0}.npz')['p']
        mins_t = Dt.box_features(B.cut)[1]
        line = [f'ref ll {nc.ll(ref_p, B.yt).mean():.4f}']
        todo = (['lin'] if check_ref and i == 0 else []) + list(modes)
        for mode in todo:
            Dt.set_mode(mode)
            thv, bv, mpv, _, _ = nc.duncan2(Dt, B.vcut, B.vr)
            th, b, mp, _, _ = nc.duncan2(Dt, B.cut, B.tr)
            r = B.score(Dt, Dt.pred_rows(thv, bv, B.vr), Dt.pred_rows(th, b, B.tr))
            if mode == 'lin':
                line.append(f'[lin check max|dp| {np.abs(r["p"] - ref_p).max():.2e}]'); continue
            save(arm_name(mode), B, r, star_bias=star_bias(Dt, Dk, th, mins_t, b0),
                 star_bias_ref=star_bias(Dt, Dk, R['th'], mins_t, b0),
                 star_bias_prior=star_bias(Dt, Dk, mp, mins_t, b0), star_bias_prior_ref=star_bias(Dt, Dk, R['m_t'], mins_t, b0),
                 prior_corr_ref=np.corrcoef(mp, R['m_t'])[0, 1])
            line.append(f'{arm_name(mode)} {nc.ll(r["p"], B.yt).mean():.4f}')
        print(season, b0, ' '.join(line), f'{time.time() - t0:.0f}s', flush=True)


def tune_table():
    T = {}
    for arm in [f'n3a_{a:g}' for a in ALPHAS] + ['n3b']:
        c = cmp(arm, 'tune', darko=False)
        T[arm] = dict(log_loss=c['log_loss']['arm'], ref_log_loss=c['log_loss']['ref'], d_log_loss=c['arm_minus_ref']['d_log_loss'],
                      d_log_loss_ci=c['arm_minus_ref']['d_log_loss_ci'], stint_r2=c['stint_r2']['arm'])
    return T


def freeze():
    assert not FROZEN.exists(), 'already frozen'
    T = tune_table()
    a = min(ALPHAS, key=lambda a: T[f'n3a_{a:g}']['log_loss'])
    nc.jdump(dict(protocol='DUNCAN_NEXT2.md N3 (0c803d0)', criterion='pooled calibrated game log loss, tuning blocks 2020-21 + 2021-22',
                  grid=ALPHAS, chosen=dict(N3a_alpha=a, N3b='fixed: HGB max_depth 3, max_iter 200, lr 0.05, early_stopping False, random_state 0'),
                  tuning=T, lam=nc.LAM, k_mv=nc.K_MV), FROZEN)
    print(json.dumps(dict(N3a_alpha=a)), json.dumps(T, indent=1))


def summary():
    Fz = json.load(open(FROZEN)); a = Fz['chosen']['N3a_alpha']; res = dict(frozen=Fz['chosen'])
    for key, arm in (('N3a', f'n3a_{a:g}'), ('N3b', 'n3b')):
        c = cmp(arm, 'test')
        for which in ('test', 'tune'):
            A = load2(arm, which)
            c[f'star_bias_{which}_blocks'] = {k: float(np.mean([x[k] for x in A])) for k in
                                              ('star_bias_ref', 'star_bias', 'star_bias_prior_ref', 'star_bias_prior', 'prior_corr_ref')}
        res[key] = c
    nc.jdump(res, NEXT2 / 'n3_test.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'tune':
        run('tune', [('a', a) for a in ALPHAS] + ['b'], check_ref=True)
    elif cmd == 'freeze':
        freeze()
    elif cmd == 'test':
        Fz = json.load(open(FROZEN))
        run('test', [('a', Fz['chosen']['N3a_alpha']), 'b'])
    else:
        summary()
