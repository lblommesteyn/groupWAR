"""DUNCAN_NEXT3.md C1: game-state adjustment. Protocol: DUNCAN_NEXT3.md (commit dfd5254), harness as DUNCAN_NEXT.md.

duncan2 (half-strength point-in-time luck target, SPM prior, lambda 3000, 0.5 mover pull) where both ridges (the SPM
prior's plain-RAPM target, lambda sp.LAM_TARGET, and the final fit toward the prior, lambda 3000) get three stint
covariates for game state, fit jointly with the ratings and the two intercept columns:
  z1 = clip(offense lead at the stint start, -20, 20) / 10
  z2 = z1 x [stint starts in the 4th quarter or OT]                 (t0 >= 2160 s)
  z3 = [|offense lead at the stint start| >= 15 and 4th quarter or OT]   (lead before clipping)
Offense lead = offense score - defense score at the stint start. Stint 'score0' is (away, home) (checked: consecutive
stints satisfy score0' = score0 + (pts[1], pts[0]) in 98% of pairs) and row k = 0 is home offense (H = 1), so the
home-offense row's lead is score0[1] - score0[0] and the away-offense row's is score0[0] - score0[1].
Rows are rebuilt by iterating the three fixed 2020-26 stint files in ms_spm.Data's order (same skip rule, poss > 0);
alignment is asserted against Dt.H, Dt.W and Dt.GI.
Penalty (reading of "small ridge penalty (1, on the same scale as the intercepts)"): the objective is
    sum_r w_r (y_r - b0 - b1 H_r - z_r c - x_r theta)^2 + lam |theta - m|^2 + lam/SC^2 |b|^2 + 1 * |c|^2,
i.e. the covariate coefficients c are in the same raw units as the intercepts (points per 100 per unit covariate) and
carry raw penalty 1 (the intercepts carry lam/SC^2 = 0.003). In lsqr (damping sqrt(lam) on every column) this is a
column scale s = sqrt(lam / 1), exactly as the intercepts use SC. Both ridges use it (lam 3000 in each).
Predictions for validation and test rows set z = 0 (ratings and intercepts only: Dt.pred_rows unchanged), so the
validation calibration, test p, margins and stint SSE are all at a neutral game state. Training targets, weights,
box features, movers, scoring: unchanged. No free parameter (tune and test blocks both computed with the one arm).
Check: the same code path with z = 0 must reproduce results/next/duncan2 p up to lsqr tolerance (~1e-3).
Diagnostic (per block, at b0): net rating change C1 - duncan2 (both pulled, net = o - d, points per 100) for each team's
top-5 players by decayed box minutes vs the rest of its players (team = the team a player had the most offensive
possessions for in the 120 days before b0, as nc.movers); unweighted means over players. Fitted state coefficients of
the RAPM target ridge and the final ridge at b0, averaged over blocks.
Outputs: results/next3/c1/{b0}.npz, results/next3/c1_test.json.
  python next3_c1.py check | run | summary      (PC; run = tuning + test blocks, no free parameter)
"""
import json, pickle, sys, time
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsqr

import ms_spm as sp
import next_common as nc

NEXT3 = nc.ROOT / 'results/next3'
FILES3 = ('ms2_stints.pkl', 'ms2_stints_2325.pkl', 'ms2_stints_2526.pkl')
ZNAMES = ['lead', 'lead_x_q4ot', 'big_lead_q4ot']
PEN_Z = 1.0


def save(arm, B, res, **extra):
    d = NEXT3 / arm; d.mkdir(parents=True, exist_ok=True)
    keep = {k: v for k, v in res.items() if k in ('p', 'mhat', 'sse', 'xv', 'xt', 'cal')}
    np.savez(d / f'{B.b0}.npz', gid=np.array(B.test), win=B.yt, margin=B.mt_final, sst=B.sst, season=B.season, **keep, **extra)


def cmp(arm, which, darko=True):
    return nc.compare(arm, which=which, arm_dir=f'../next3/{arm}', darko=darko)


def load3(arm, which):
    return nc.load_arm(f'../next3/{arm}', which)


def state_covariates(Dt):
    Z, H, W, GI = [], [], [], []
    gix = {g: i for i, g in enumerate(Dt.gids)}
    for f in FILES3:
        for s in pickle.load(open(nc.LAT / f, 'rb'))['stints']:
            away, home = s['score0']; late = s['t0'] >= 2160
            for k in (0, 1):
                if s['poss_team'][k] <= 0:
                    continue
                lead = (home - away) if k == 0 else (away - home)
                z1 = np.clip(lead, -20, 20) / 10
                Z.append((z1, z1 * late, float(late and abs(lead) >= 15)))
                H.append(1 - k); W.append(s['poss_team'][k]); GI.append(gix[s['game_id']])
    Z = np.array(Z, float)
    assert len(Z) == len(Dt.Y), (len(Z), len(Dt.Y))
    assert (np.array(H) == Dt.H).all() and np.allclose(W, Dt.W) and (np.array(GI) == Dt.GI).all()
    return Z


class C1Data(nc.NData):
    use_z = False

    def __init__(self):
        super().__init__()
        self.Z = state_covariates(self); self.zcoef = {}

    def set_z(self, mode):
        """mode: False (duncan2 code path), 'zero' (covariate columns present but all 0: check), True (C1)."""
        self.use_z = mode; self._pc = {}

    def ridge(self, rows, y, m, lam, cut):
        if not self.use_z:
            return super().ridge(rows, y, m, lam, cut)
        w = self.W[rows] * 0.5 ** ((cut - self.DAY[rows]) / sp.HL); sw = np.sqrt(w)
        X = self.X[rows]
        r = y[rows] - X @ m
        A = csr_matrix(X.multiply(sw[:, None]))
        C = np.column_stack([np.ones(len(rows)), self.H[rows]]) * sp.SC * sw[:, None]
        s = np.sqrt(lam / PEN_Z)
        Zr = (np.zeros((len(rows), 3)) if self.use_z == 'zero' else self.Z[rows]) * s * sw[:, None]
        sol = lsqr(hstack([A, csr_matrix(C), csr_matrix(Zr)]).tocsr(), sw * r, damp=np.sqrt(lam), atol=1e-7, btol=1e-7,
                   iter_lim=2000)[0]
        n2 = 2 * self.n
        self.zcoef[(cut, 'target' if not np.any(m) else 'final')] = sol[n2 + 2:] * s
        return m + sol[:n2], sol[n2:n2 + 2] * sp.SC


def teams_at(Dt, cut):
    rec = np.flatnonzero((Dt.DAY < cut) & (Dt.DAY >= cut - 120))
    df = pd.DataFrame(dict(p=Dt.O[rec].ravel(), t=np.repeat(Dt.off_team[rec], 5), w=np.repeat(Dt.W[rec], 5)))
    df = df.groupby(['p', 't'], as_index=False).w.sum().sort_values(['p', 'w'], ascending=[True, False]).drop_duplicates('p')
    return dict(zip(df.p, df.t))


def top5_diag(Dt, cut, th_c1, th_ref):
    team = teams_at(Dt, cut); mins = Dt.box_features(cut)[1]; n = Dt.n
    dnet = (th_c1[:n] - th_c1[n:]) - (th_ref[:n] - th_ref[n:])
    do, dd = th_c1[:n] - th_ref[:n], th_c1[n:] - th_ref[n:]
    top = np.zeros(n, bool); rest = np.zeros(n, bool)
    by = {}
    for p, t in team.items():
        by.setdefault(t, []).append(p)
    for t, ps in by.items():
        ps = sorted(ps, key=lambda p: -mins[p])
        top[ps[:5]] = True; rest[ps[5:]] = True
    return dict(top5_dnet=dnet[top].mean(), rest_dnet=dnet[rest].mean(), top5_do=do[top].mean(), rest_do=do[rest].mean(),
                top5_dd=dd[top].mean(), rest_dd=dd[rest].mean(), top5_n=int(top.sum()), rest_n=int(rest.sum()))


def run(which, check=False):
    Dt = C1Data()
    print('z means', Dt.Z.mean(0).round(3), 'z3 share of poss', round(float(Dt.W[Dt.Z[:, 2] > 0].sum() / Dt.W.sum()), 4), flush=True)
    for f, season, b0 in nc.blocks(which):
        t0 = time.time(); B = nc.Block(Dt, f, season, b0)
        ref_p = np.load(nc.NEXT / 'duncan2' / f'{b0}.npz')['p']
        if check:
            Dt.set_z('zero')
            thv, bv, _, _, _ = nc.duncan2(Dt, B.vcut, B.vr); th, b, _, _, _ = nc.duncan2(Dt, B.cut, B.tr)
            r = B.score(Dt, Dt.pred_rows(thv, bv, B.vr), Dt.pred_rows(th, b, B.tr))
            print(season, b0, f'z=0 check max|p - duncan2| {np.abs(r["p"] - ref_p).max():.2e}', flush=True)
            continue
        Dt.set_z(False)
        th_ref, _, _, _, _ = nc.duncan2(Dt, B.cut, B.tr)
        Dt.set_z(True)
        thv, bv, _, _, _ = nc.duncan2(Dt, B.vcut, B.vr)
        th, b, _, _, _ = nc.duncan2(Dt, B.cut, B.tr)
        r = B.score(Dt, Dt.pred_rows(thv, bv, B.vr), Dt.pred_rows(th, b, B.tr))
        dg = top5_diag(Dt, B.cut, th, th_ref)
        save('c1', B, r, coef_target=Dt.zcoef[(B.cut, 'target')], coef_final=Dt.zcoef[(B.cut, 'final')], b=b, **dg)
        print(season, b0, f'ref {nc.ll(ref_p, B.yt).mean():.4f} c1 {nc.ll(r["p"], B.yt).mean():.4f}',
              'coef_final', np.round(Dt.zcoef[(B.cut, 'final')], 2), f'top5 dnet {dg["top5_dnet"]:+.2f} rest {dg["rest_dnet"]:+.2f}',
              f'{time.time() - t0:.0f}s', flush=True)
        Dt.zcoef = {}


DIAG = ('top5_dnet', 'rest_dnet', 'top5_do', 'rest_do', 'top5_dd', 'rest_dd', 'top5_n', 'rest_n')


def summary():
    res = dict(protocol='DUNCAN_NEXT3.md C1 (dfd5254)', covariates=ZNAMES, penalty_raw=PEN_Z, lam=nc.LAM, k_mv=nc.K_MV,
               C1_test=cmp('c1', 'test'), C1_tune=cmp('c1', 'tune'))
    for which in ('test', 'tune'):
        A = load3('c1', which)
        d = {k: float(np.mean([x[k] for x in A])) for k in DIAG}
        d['coef_target_mean'] = dict(zip(ZNAMES, np.mean([x['coef_target'] for x in A], 0).round(3).tolist()))
        d['coef_final_mean'] = dict(zip(ZNAMES, np.mean([x['coef_final'] for x in A], 0).round(3).tolist()))
        d['coef_final_sd_over_blocks'] = dict(zip(ZNAMES, np.std([x['coef_final'] for x in A], 0).round(3).tolist()))
        d['blocks'] = len(A)
        res[f'diagnostic_{which}_blocks'] = d
    nc.jdump(res, NEXT3 / 'c1_test.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'check':
        run('tune', check=True)
    elif cmd == 'run':
        run('tune'); run('test')
    else:
        summary()
