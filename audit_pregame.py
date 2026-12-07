"""AUDIT.md (2026-12-07) A1-A3: rescore duncan2, duncan2 without mover hindsight, and C1 three ways.

Per ms_bench block (tuning + test), for each arm:
  real      the usual harness: game margin = sum of realised stint predictions x the side's own possessions
            (DUNCAN's stint prediction includes the intercept b0, so the margin carries b0 x (home poss - away poss))
  real_nob0 the same with b0 removed from every stint prediction (DARKO's realised margin never had it)
  pre       pregame: ms_fit.Pregame (players who played the game, minutes = mean of their previous 10 games),
            margin = b1 + share-weighted ratings, as M1b
Each margin gets the block's usual logistic map on the 30 validation days (same mode on validation games).
Arms:
  d2        duncan2 ratings saved by next_ref.py (movers flagged from the TEST block's own rows: hindsight)
  d2_nohs   duncan2 refit, movers flagged from the 10 days before each cutoff (point in time)
  c1        NEXT3-C1 refit (next3_c1.C1Data, state columns, predictions at state 0), movers as d2 (as tested)
  darko     DARKO: real from the msb file (darko_cal), pre from Pregame.darko (as M1b)
Also per block: corr(home poss - away poss, home win) on test games.
Outputs results/audit/pre/{b0}.npz.   python audit_pregame.py run | summary
"""
import json, sys, time
import numpy as np

import ms_spm as sp
import ms_stint_eval as se
import next_common as nc
from next3_c1 import C1Data
from next_m1 import score_pre
from ms_fit import Pregame

OUT = nc.ROOT / 'results/audit/pre'


def margins_pre(PG, th, b, gs):
    x = [PG.ours(th, b, g) for g in gs]
    return np.array([np.nan if v is None else v for v in x], float)


def run():
    Dt = C1Data(); Dk = se.load_darko_od(); PG = Pregame(Dt); OUT.mkdir(parents=True, exist_ok=True)
    for which in ('tune', 'test'):
        for f, season, b0 in nc.blocks(which):
            t0 = time.time(); B = nc.Block(Dt, f, season, b0)
            Rt = np.load(nc.NEXT / 'duncan2_ratings' / f'{b0}.npz'); assert (Rt['pids'] == np.array(Dt.pids)).all()
            fits = {'d2': (Rt['thv'], Rt['bv'], Rt['th'], Rt['b'])}
            Dt.set_z(False)
            rv = np.flatnonzero((Dt.DAY < B.vcut) & (Dt.DAY >= B.vcut - 10)); rt = np.flatnonzero((Dt.DAY < B.cut) & (Dt.DAY >= B.cut - 10))
            thv, bv, *_ = nc.duncan2(Dt, B.vcut, rv); th, b, *_ = nc.duncan2(Dt, B.cut, rt)
            fits['d2_nohs'] = (thv, bv, th, b)
            Dt.set_z(True)
            thv, bv, *_ = nc.duncan2(Dt, B.vcut, B.vr); th, b, *_ = nc.duncan2(Dt, B.cut, B.tr)
            fits['c1'] = (thv, bv, th, b)
            Dt.set_z(False)
            # pregame coverage: games where Pregame has both teams, in val and test
            iv = np.array([PG.teams(g) is not None for g in B.val]); it = np.array([PG.teams(g) is not None for g in B.test])
            save = dict(gid=np.array(B.test), win=B.yt, margin=B.mt_final, season=season, pre_ok=it)
            for k, (thv, bv, th, b) in fits.items():
                pv, pt = Dt.pred_rows(thv, bv, B.vr), Dt.pred_rows(th, b, B.tr)
                save[f'{k}_real'] = B.score(Dt, None, None, Dt.game_margins(pv, B.vr, B.val), Dt.game_margins(pt, B.tr, B.test))['p']
                save[f'{k}_real_nob0'] = B.score(Dt, None, None, Dt.game_margins(pv - bv[0], B.vr, B.val),
                                                 Dt.game_margins(pt - b[0], B.tr, B.test))['p']
                xv, xt = margins_pre(PG, thv, bv, B.val), margins_pre(PG, th, b, B.test)
                p = np.full(len(B.test), np.nan)
                p[it] = score_pre(xv[iv], B.yv[iv], B.mv_final[iv], xt[it])[0]
                save[f'{k}_pre'] = p
                save[f'{k}_b0'] = b[0]
            save['darko_real'] = B.P['darko_cal']
            dv = np.array([PG.darko(Dk, B.vcut_s, g) if ok else np.nan for g, ok in zip(B.val, iv)], float)
            dt = np.array([PG.darko(Dk, b0, g) if ok else np.nan for g, ok in zip(B.test, it)], float)
            p = np.full(len(B.test), np.nan); p[it] = score_pre(dv[iv], B.yv[iv], B.mv_final[iv], dt[it])[0]
            save['darko_pre'] = p
            # possession imbalance
            hp = np.bincount(B.tgi, np.where(Dt.H[B.tr] == 1, Dt.W[B.tr], 0), len(B.test))
            ap = np.bincount(B.tgi, np.where(Dt.H[B.tr] == 0, Dt.W[B.tr], 0), len(B.test))
            save['dposs'] = hp - ap
            np.savez(OUT / f'{b0}.npz', **save)
            print(which, b0, {k: round(float(nc.ll(save[k][it], B.yt[it]).mean()), 4) for k in save
                              if k.endswith(('_real', '_nob0', '_pre'))}, f'{time.time() - t0:.0f}s', flush=True)


def summary():
    res = {}
    for which in ('tune', 'test'):
        Z = [dict(np.load(OUT / f'{b0}.npz', allow_pickle=True)) for f, s, b0 in nc.blocks(which)]
        ok = np.concatenate([z['pre_ok'] for z in Z]); y = np.concatenate([z['win'] for z in Z])[ok]
        blk = np.concatenate([np.full(len(z['win']), i) for i, z in enumerate(Z)])[ok]
        keys = [k for k in Z[0] if k.endswith(('_real', '_nob0', '_pre'))]
        L = {k: nc.ll(np.concatenate([z[k] for z in Z])[ok], y) for k in keys}
        dposs = np.concatenate([z['dposs'] for z in Z])[ok]
        rng = np.random.default_rng(0); nb = len(Z)
        bsb = rng.integers(0, nb, (2000, nb))   # block cluster bootstrap
        idx = [np.flatnonzero(blk == i) for i in range(nb)]

        def diff(a, b):
            d = L[a] - L[b]
            sums = np.array([d[i].sum() for i in idx]); ns = np.array([len(i) for i in idx])
            bd = sums[bsb].sum(1) / ns[bsb].sum(1)
            return dict(d=float(d.mean()), ci_block=[float(x) for x in np.percentile(bd, [2.5, 97.5])])
        r = dict(games=int(ok.sum()), log_loss={k: float(v.mean()) for k, v in L.items()},
                 corr_dposs_win=float(np.corrcoef(dposs, y)[0, 1]),
                 b0_mean=float(np.mean([z['d2_b0'] for z in Z])))
        for mode in ('real', 'real_nob0', 'pre'):
            r[mode] = {'d2-darko': diff(f'd2_{mode}', f'darko_{"real" if mode != "pre" else "pre"}'),
                       'c1-d2': diff(f'c1_{mode}', f'd2_{mode}'),
                       'c1-darko': diff(f'c1_{mode}', f'darko_{"real" if mode != "pre" else "pre"}'),
                       'd2_nohs-d2': diff(f'd2_nohs_{mode}', f'd2_{mode}')}
        res[which] = r
    nc.jdump(res, nc.ROOT / 'results/audit/pre_summary.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    run() if sys.argv[1] == 'run' else summary()
