"""DUNCAN_MOVERK.md: mover pull strength k in {0.25, 0.75, 1.0} vs d2 (0.5), NEXT5 harness unchanged.
  python next_moverk.py run       (PC) -> results/moverk/{b0}.npz
  python next_moverk.py summary   -> results/moverk/summary.json
"""
import json, sys, time
import numpy as np
from sklearn.linear_model import LogisticRegression

import ms_stint_eval as se
import next_common as nc
import next4 as n4
import next5 as n5
from ms_fit import Pregame

OUT = nc.ROOT / 'results/moverk'
ARMS = {'d2': 0.5, 'K25': 0.25, 'K75': 0.75, 'K100': 1.0}


def fits(Dt, cut, win_rows):
    y = Dt.luck_target(cut, 0.5); m = Dt.spm_prior(cut, y)
    th0, b0, _ = n4.gridge(Dt, cut, y, m)
    mv = nc.movers(Dt, cut, win_rows)
    return {a: (m + np.where(np.r_[mv, mv], k, 1.0) * (th0 - m), b0, None) for a, k in ARMS.items()}


def run():
    Dt = n5.D5(); PG = Pregame(Dt); OUT.mkdir(parents=True, exist_ok=True)
    for which in ('tune', 'test'):
        for f, season, b0 in nc.blocks(which):
            t0 = time.time(); B = nc.Block(Dt, f, season, b0)
            save = dict(gid=np.array(B.test), win=B.yt, season=season, sst=B.sst)
            Fv, Ft = fits(Dt, B.vcut, B.vr), fits(Dt, B.cut, B.tr)
            iv = np.array([PG.teams(g) is not None for g in B.val]); it = np.array([PG.teams(g) is not None for g in B.test])
            save['pre_ok'] = it
            mv = nc.movers(Dt, B.cut, B.tr); cm = Dt.career_minutes(B.cut); sh = cm < n5.SHORT_MIN
            onc = lambda flag: flag[Dt.O[B.tr]].any(1) | flag[Dt.D[B.tr]].any(1)
            strata = {'mover': onc(mv), 'short': onc(sh)}; save['n_movers'] = int(mv.sum())
            for s_, mask in strata.items():
                save[f'sst_{s_}'] = float(np.sum((Dt.W[B.tr] * (Dt.Y[B.tr] - B.ybar) ** 2)[mask]))
            for k in Fv:
                pv, pt = n4.stint_pred(Dt, Fv[k], B.vr), n4.stint_pred(Dt, Ft[k], B.tr)
                lc = se.lin_fit([pv, Dt.H[B.vr]], Dt.Y[B.vr], Dt.W[B.vr]); ps_ = se.lin_pred(lc, [pt, Dt.H[B.tr]])
                r2 = Dt.W[B.tr] * (Dt.Y[B.tr] - ps_) ** 2
                save[f'{k}_sse'] = np.bincount(B.tgi, r2, len(B.test))
                for s_, mask in strata.items():
                    save[f'{k}_sse_{s_}'] = float(r2[mask].sum())
                # movers-only calibration slope (A1 measure): rating sum of movers on court vs outcome, others as offset
                rows_m = strata['mover']; a, b = n5.suff(Dt.Y[B.tr][rows_m], Dt.W[B.tr][rows_m],
                                                         np.column_stack([Dt.H[B.tr][rows_m], (pt - Ft[k][1][0] - Ft[k][1][1] * Dt.H[B.tr])[rows_m]]))
                save[f'{k}_mslope_xx'], save[f'{k}_mslope_xy'] = a, b
                xv, xt = n4.pre_margins(Dt, PG, Fv[k], B.val), n4.pre_margins(Dt, PG, Ft[k], B.test)
                p = np.full(len(B.test), np.nan)
                p[it] = LogisticRegression(C=1e4).fit(xv[iv][:, None], B.yv[iv]).predict_proba(xt[it][:, None])[:, 1]
                save[f'{k}_pre'] = p
            np.savez(OUT / f'{b0}.npz', **save)
            ref = save['d2_sse'].sum()
            print(which, b0, 'movers', save['n_movers'], ' '.join(f'{k} {(ref - save[k + "_sse"].sum()) / B.sst.sum() * 1e3:+.3f}' for k in Fv if k != 'd2'),
                  f'{time.time() - t0:.0f}s', flush=True)


def load(which):
    return [dict(np.load(OUT / f'{b0}.npz', allow_pickle=True)) for f, s, b0 in nc.blocks(which)]


def summary():
    res = {}
    for which in ('tune', 'test'):
        Z = load(which); rows = {a: n5.stats(Z, a) for a in ARMS if a != 'd2'}
        ks = sorted(rows, key=lambda a: rows[a]['p_block']); run_ = 0.0
        for i, a in enumerate(ks):
            run_ = max(run_, min(1.0, (len(ks) - i) * rows[a]['p_block'])); rows[a]['p_holm'] = run_
        for a in rows:
            rows[a]['stratum_mover'] = n5.stats(Z, a, stratum='mover')
            if which == 'tune':
                rows[a]['pass'] = bool(rows[a]['p_holm'] < 0.05 and rows[a]['d_stint_r2_e3'] > 0 and rows[a]['d_pre_ll'] <= 0)
        ms = {}
        for a in ARMS:
            est, B = n5.wls_boot(Z, f'{a}_mslope'); ms[a] = dict(est=round(float(est[2]), 3), ci=np.percentile(B[:, 2], [2.5, 97.5]).round(3).tolist())
        res[which] = dict(arms=rows, mover_slope=ms, movers_per_block_mean=float(np.mean([int(z['n_movers']) for z in Z])))
    nc.jdump(res, OUT / 'summary.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    {'run': run, 'summary': summary}[sys.argv[1]]()
