"""CAUSAL.md C3b (protocol c699e3a): follow-up arms on c3_state.  (PC)
  python causal_c3b.py main      -> c3_darko_blend, c3_plus, c3_plus_b2b, c3_prior, c3_gw (tuned on tune blocks)
  python causal_c3b.py ablation  -> c3_drop_<col> for each of the 7 C3 columns (diagnostic)
Summaries: results/causal/c3b.json, results/causal/c3b_ablation.json."""
import json, pickle, sys
from collections import defaultdict
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsqr

import causal_c3 as c3
import causal_feas as cf
import ms_spm as sp
import next_common as nc

COLS7 = ['m', 'm2', 'q4', 'm_q4', 't_in_period', 'run120', 'garbage']
EXTRA = ['bonus', 'endgame', 'b2b_off', 'b2b_def']
OFFENSIVE = {4, 26}
GRID = (1.0, 0.5, 0.25, 0.1)


def team_fouls(TM):
    """gid -> side (0 home) -> sorted foul times (non-offensive, non-technical personal fouls)."""
    out = defaultdict(lambda: ([], []))
    for f in cf.PBP:
        p = pd.read_parquet(f, columns=cf.COLS)
        p = p[p.eventmsgtype == 6]
        p['game_id'] = p.game_id.astype(str).str.zfill(10)
        p = p[p.game_id.isin(TM.keys()) & ~p.eventmsgactiontype.isin(cf.TECH | OFFENSIVE)]
        desc = (p.homedescription.fillna('') + ' ' + p.visitordescription.fillna('')).str.upper()
        p = p[~desc.str.contains('T.FOUL|TECHNICAL|DELAY|TAUNT|DEF. 3 SEC|DEFENSE 3 SECOND|OFF.FOUL|OFFENSIVE', regex=True)]
        p = p[p.player1_team_id > 0]
        for r in p.itertuples():
            side = 0 if int(r.player1_team_id) == TM[r.game_id][0] else 1
            out[r.game_id][side].append(cf.pbase(r.period) + cf.clock_to_elapsed(r.pctimestring, r.period))
        print('pbp', f.name, len(p), flush=True)
    for g in out:
        for s in (0, 1):
            out[g][s].sort()
    return out


def extra_matrix():
    """Per Data row (sp.Data order), offense perspective, uncentred: bonus, endgame, b2b_off, b2b_def."""
    TM = nc.games_table()
    played = defaultdict(set)
    for g, (h, a, d) in TM.items():
        played[h].add(d); played[a].add(d)
    TF = team_fouls(TM)
    E = []
    for f in cf.STINTS:
        d = pickle.load(open(sp.OUT / f, 'rb'))
        for s in d['stints']:
            g = s['game_id']; t0 = s['t0']
            per = next(k for k in range(1, 15) if t0 < cf.pend(k) - 1e-9)
            lo, hi = cf.pbase(per), cf.pend(per)
            hm = s['score0'][1] - s['score0'][0]
            h, a, dt = TM.get(g, (0, 0, d['games'][g]['date']))
            prev = str(date.fromisoformat(dt) - timedelta(days=1))
            b2b = [int(prev in played[h]), int(prev in played[a])]
            for k in (0, 1):
                if s['poss_team'][k] <= 0:
                    continue
                ft = np.array(TF[g][1 - k]) if g in TF else np.zeros(0)
                n_per = ((ft >= lo) & (ft <= t0)).sum(); n_l2 = ((ft >= hi - 120) & (ft <= t0)).sum()
                bonus = float(n_per >= (4 if per <= 4 else 3) or n_l2 >= 1)
                mg = hm if k == 0 else -hm
                endg = float(per >= 4 and t0 >= hi - 120 and abs(mg) <= 6)
                E.append([bonus, endg, b2b[k], b2b[1 - k]])
    return np.array(E, float)


def ridge_state(Dt, rows, y, m, lam, cut, Z, wm=None):
    w = Dt.W[rows] * 0.5 ** ((cut - Dt.DAY[rows]) / sp.HL)
    if wm is not None:
        w = w * wm[rows]
    sw = np.sqrt(w)
    X = Dt.X[rows]; r = y[rows] - X @ m
    A = csr_matrix(X.multiply(sw[:, None]))
    C = np.column_stack([np.ones(len(rows)), Dt.H[rows], Z[rows]]) * sp.SC * sw[:, None]
    sol = lsqr(hstack([A, csr_matrix(C)]).tocsr(), sw * r, damp=np.sqrt(lam), atol=1e-7, btol=1e-7, iter_lim=2000)[0]
    return m + sol[:2 * Dt.n], sol[2 * Dt.n:] * sp.SC


_PC = {}


def prior(Dt, cut, y, Zp):
    """SPM prior; with Zp, its internal plain-RAPM target fit includes the state columns."""
    if Zp is None:
        return Dt.spm_prior(cut, y)
    key = (cut, id(Zp))
    if key not in _PC:
        for k in [k for k in _PC if k[0] < cut - 40]:
            del _PC[k]
        Dt.ridge = lambda rows, y_, m, lam, c: ridge_state(Dt, rows, y_, m, lam, c, Zp)
        try:
            _PC[key] = Dt._spm_prior(cut, y)
        finally:
            del Dt.ridge
    return _PC[key]


def fit(Dt, cut, win_rows, Z, Zp=None, wm=None):
    y = Dt.luck_target(cut, 0.5); m = prior(Dt, cut, y, Zp)
    th, coef = ridge_state(Dt, np.flatnonzero(Dt.DAY < cut), y, m, nc.LAM, cut, Z, wm)
    mv = nc.movers(Dt, cut, win_rows); k = np.where(np.r_[mv, mv], nc.K_MV, 1.0)
    return m + k * (th - m), coef


def run(Dt, arm, Z, which='test', Zp=None, wm=None, pred_cols=(), arm_pred=None, save=True):
    """Fit per block and score. pred_cols: indices into Z's columns used in predictions too (saved as arm_pred)."""
    lls = []
    for f, season, b0 in nc.blocks(which):
        B = nc.Block(Dt, f, season, b0)
        thv, cv = fit(Dt, B.vcut, B.vr, Z, Zp, wm); th, ct = fit(Dt, B.cut, B.tr, Z, Zp, wm)
        pv, pt = Dt.pred_rows(thv, cv[:2], B.vr), Dt.pred_rows(th, ct[:2], B.tr)
        r = B.score(Dt, pv, pt)
        if save:
            nc.save_block(arm, B, r)
        lls.append(nc.ll(r['p'], B.yt))
        msg = f'{arm} {season} {b0} ll {lls[-1].mean():.4f}'
        if pred_cols:
            pc = list(pred_cols)
            r2 = B.score(Dt, pv + Z[B.vr][:, pc] @ cv[2:][pc], pt + Z[B.tr][:, pc] @ ct[2:][pc])
            nc.save_block(arm_pred, B, r2)
            msg += f' | {arm_pred} {nc.ll(r2["p"], B.yt).mean():.4f} coefs {np.round(ct[2:][pc], 2)}'
        print(msg, flush=True)
    return float(np.concatenate(lls).mean())


def blend():
    d = nc.NEXT / 'c3_darko_blend'; d.mkdir(parents=True, exist_ok=True)
    for f, season, b0 in nc.blocks('test'):
        a = dict(np.load(nc.NEXT / 'c3_state' / f'{b0}.npz')); k = dict(np.load(nc.NEXT / 'darko' / f'{b0}.npz'))
        assert (a['gid'] == k['gid']).all()
        np.savez(d / f'{b0}.npz', gid=a['gid'], win=a['win'], margin=a['margin'], sst=a['sst'], season=a['season'],
                 p=0.5 * a['p'] + 0.5 * k['p'])


def main(mode):
    Dt = nc.NData(); Z7 = c3.state_matrix(); assert len(Z7) == len(Dt.Y)
    out = {}
    if mode == 'ablation':
        for j, c in enumerate(COLS7):
            arm = f'c3_drop_{c}'
            run(Dt, arm, np.delete(Z7, j, 1))
            r = nc.compare(arm, ref='c3_state', darko=False)['arm_minus_ref']
            out[c] = dict(d_log_loss=r['d_log_loss'], ci=r['d_log_loss_ci'], d_stint_r2=r.get('d_stint_r2'))
            print(c, json.dumps(out[c]), flush=True)
            nc.jdump(out, cf.OUTD / 'c3b_ablation.json')
        return
    # 5. blend (no fit)
    blend()
    out['c3_darko_blend'] = dict(vs_c3=nc.compare('c3_darko_blend', ref='c3_state', darko=True))
    print('blend', json.dumps(out['c3_darko_blend']['vs_c3']['arm_minus_ref']), flush=True)
    nc.jdump(out, cf.OUTD / 'c3b.json')
    # 2/3. extra controls (+ b2b in predictions)
    E = extra_matrix(); assert len(E) == len(Dt.Y)
    out['extra_means'] = dict(zip(EXTRA, E.mean(0).round(4).tolist()))
    Zx = np.column_stack([Z7, E - E.mean(0)])
    run(Dt, 'c3_plus', Zx, pred_cols=(9, 10), arm_pred='c3_plus_b2b')
    for arm in ('c3_plus', 'c3_plus_b2b'):
        out[arm] = nc.compare(arm, ref='c3_state')
    nc.jdump(out, cf.OUTD / 'c3b.json')
    # 1. prior on the state-adjusted target
    run(Dt, 'c3_prior', Z7, Zp=Z7)
    out['c3_prior'] = nc.compare('c3_prior', ref='c3_state')
    nc.jdump(out, cf.OUTD / 'c3b.json')
    # 4. garbage weighting, g tuned on the tuning blocks
    garb = Z7[:, 6] > 0
    tune = {}
    for g in GRID:
        wm = np.where(garb, g, 1.0)
        tune[g] = run(Dt, f'c3_gw_tune{g}', Z7, which='tune', wm=wm, save=False)
        print('tune g', g, tune[g], flush=True)
    gstar = min(GRID, key=lambda g: (tune[g], -g))
    out['c3_gw'] = dict(tune_ll={str(g): v for g, v in tune.items()}, g=gstar)
    if gstar != 1.0:
        run(Dt, 'c3_gw', Z7, wm=np.where(garb, gstar, 1.0))
        out['c3_gw'].update(nc.compare('c3_gw', ref='c3_state'))
    else:
        out['c3_gw']['verdict'] = 'null by construction (g = 1)'
    nc.jdump(out, cf.OUTD / 'c3b.json')
    print(json.dumps({k: v.get('verdict') if isinstance(v, dict) else v for k, v in out.items()}, indent=1), flush=True)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'main')
