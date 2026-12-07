"""DUNCAN_NEXT5.md H1: duncan-2 unchanged, fit on stints from 2013-14 onward (box prior from 2013-14 game logs).

Same 44 blocks, test games, validation games, pregame shares (ms_fit.Pregame on gamelogs.parquet) and strata as
next5.py; compared with next5's d2 on the same games.
  python next5_h1.py prep      (PC) gamelogs_1326.parquet = 2013-16 + 2016-19 + gamelogs.parquet
  python next5_h1.py run       (PC) -> results/next5_h1/{b0}.npz
  python next5_h1.py summary   -> results/next5_h1/summary.json (Holm over all five arms with next5's p-values)
"""
import json, sys, time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import ms_spm as sp
import ms_stint_eval as se
import next_common as nc
import next4 as n4
import next5 as n5
from ms_fit import Pregame

OUT = nc.ROOT / 'results/next5_h1'
LAT = nc.ROOT / 'results/latent'
FILES = ('ms2_stints_1316.pkl', 'ms2_stints_1619.pkl', 'ms2_stints.pkl', 'ms2_stints_2325.pkl', 'ms2_stints_2526.pkl')
START_2019 = sp.dnum('2019-10-01')


def prep():
    g = pd.concat([pd.read_parquet(LAT / f) for f in ('gamelogs_1316.parquet', 'gamelogs_1619.parquet', 'gamelogs.parquet')],
                  ignore_index=True).drop_duplicates(['game_id', 'player_id'])
    g.to_parquet(LAT / 'gamelogs_1326.parquet'); print('rows', len(g), g.game_date.min(), g.game_date.max())


class HData(nc.NData):
    def __init__(self):
        sp.Data.__init__(self, files=FILES, gamelogs='gamelogs_1326.parquet')
        assert max(g['date'] for g in self.G.values()) < nc.HOLDOUT
        TM = nc.games_table()
        for f in ('games_1316.parquet', 'games_1619.parquet'):
            for r in pd.read_parquet(LAT / f).drop_duplicates('game_id').itertuples():
                TM[str(r.game_id)] = (int(r.team_id_home), int(r.team_id_away), str(r.game_date)[:10])
        gid = np.array(self.gids)[self.GI]
        h = np.array([TM.get(g, (0, 0, ''))[0] for g in gid]); a = np.array([TM.get(g, (0, 0, ''))[1] for g in gid])
        self.off_team = np.where(self.H == 1, h, a); self.def_team = np.where(self.H == 1, a, h)
        self.gix = {g: i for i, g in enumerate(self.gids)}

    def career_minutes(self, cut):
        """As next5: undecayed box minutes from 2019-20 on, so the short-history stratum is identical."""
        k = (self.gl_day < cut) & (self.gl_day >= START_2019)
        return np.bincount(self.gl_p[k], self.gl_min[k], self.n)


def run():
    Dt = HData(); PG = Pregame(Dt); OUT.mkdir(parents=True, exist_ok=True)
    for which in ('tune', 'test'):
        for f, season, b0 in nc.blocks(which):
            t0 = time.time(); B = nc.Block(Dt, f, season, b0)
            R = dict(np.load(n5.OUT / f'{b0}.npz', allow_pickle=True))
            assert list(R['gid']) == B.test and np.isclose(R['sst'].sum(), B.sst.sum())
            out = {}
            for tag, cut, rows in (('v', B.vcut, B.vr), ('t', B.cut, B.tr)):
                y = Dt.luck_target(cut, 0.5); m = Dt.spm_prior(cut, y)
                th, b, _ = n4.gridge(Dt, cut, y, m); out[tag] = (n4.pull(Dt, cut, rows, th, m), b, None)
            pv, pt = n4.stint_pred(Dt, out['v'], B.vr), n4.stint_pred(Dt, out['t'], B.tr)
            lc = se.lin_fit([pv, Dt.H[B.vr]], Dt.Y[B.vr], Dt.W[B.vr]); ps_ = se.lin_pred(lc, [pt, Dt.H[B.tr]])
            r2 = Dt.W[B.tr] * (Dt.Y[B.tr] - ps_) ** 2
            mv = nc.movers(Dt, B.cut, B.tr); sh = Dt.career_minutes(B.cut) < n5.SHORT_MIN
            onc = lambda flag: flag[Dt.O[B.tr]].any(1) | flag[Dt.D[B.tr]].any(1)
            save = {'H1_1_sse': np.bincount(B.tgi, r2, len(B.test)), 'H1_1_sse_mover': float(r2[onc(mv)].sum()),
                    'H1_1_sse_short': float(r2[onc(sh)].sum())}
            ybar = B.ybar; tot = Dt.W[B.tr] * (Dt.Y[B.tr] - ybar) ** 2
            save['sst_mover_check'] = float(tot[onc(mv)].sum()); save['sst_short_check'] = float(tot[onc(sh)].sum())
            a, b = n5.suff(Dt.Y[B.tr], Dt.W[B.tr], np.column_stack([Dt.H[B.tr], pt - out['t'][1][0] - out['t'][1][1] * Dt.H[B.tr]]))
            save['H1_1_slope_xx'], save['H1_1_slope_xy'] = a, b
            iv = np.array([PG.teams(g) is not None for g in B.val]); it = np.array([PG.teams(g) is not None for g in B.test])
            xv, xt = n4.pre_margins(Dt, PG, out['v'], B.val), n4.pre_margins(Dt, PG, out['t'], B.test)
            p = np.full(len(B.test), np.nan)
            p[it] = LogisticRegression(C=1e4).fit(xv[iv][:, None], B.yv[iv]).predict_proba(xt[it][:, None])[:, 1]
            save['H1_1_pre'] = p
            np.savez(OUT / f'{b0}.npz', **save)
            print(which, b0, f"H1 {(R['d2_sse'].sum() - save['H1_1_sse'].sum()) / B.sst.sum() * 1e3:+.3f}",
                  f"sst strata check {save['sst_mover_check'] / float(R['sst_mover']):.4f} {save['sst_short_check'] / float(R['sst_short']):.4f}",
                  f'{time.time() - t0:.0f}s', flush=True)


def load(which):
    Z = []
    for f, s, b0 in nc.blocks(which):
        z = dict(np.load(n5.OUT / f'{b0}.npz', allow_pickle=True)); z.update(dict(np.load(OUT / f'{b0}.npz', allow_pickle=True)))
        Z.append(z)
    return Z


def summary():
    S5 = json.load(open(n5.OUT / 'summary.json')); res = {}
    for which in ('tune', 'test'):
        Z = load(which); r = n5.stats(Z, 'H1_1')
        for s_ in ('mover', 'short'):
            r[f'stratum_{s_}'] = n5.stats(Z, 'H1_1', stratum=s_)
        est, _ = n5.wls_boot(Z, 'H1_1_slope'); r['slope'] = round(float(est[2]), 3)
        ps = {a: v['p_block'] for a, v in S5[which]['arms'].items() if isinstance(v, dict)}; ps['H1'] = r['p_block']
        ks = sorted(ps, key=ps.get); run_ = 0.0; holm = {}
        for i, a in enumerate(ks):
            run_ = max(run_, min(1.0, (len(ks) - i) * ps[a])); holm[a] = run_
        r['p_holm_5'] = holm['H1']; r['holm_all'] = holm
        if which == 'tune':
            r['pass'] = bool(r['p_holm_5'] < 0.05 and r['d_stint_r2_e3'] > 0 and r['d_pre_ll'] <= 0)
        res[which] = r
    nc.jdump(res, OUT / 'summary.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    {'prep': prep, 'run': run, 'summary': summary}[sys.argv[1]]()
