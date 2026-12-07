"""Shared harness for the DUNCAN_NEXT.md model ideas (M1, M2, M3, M5). Protocol: DUNCAN_NEXT.md (commit 2e5eb53).

Backtest: the 44 ms_bench blocks (results/latent/msb_*.npz). Tuning blocks = seasons 2021, 2022 (2020-21, 2021-22);
test blocks = 2023..2026. Per block, as ms_spm / ms_duncan2: ratings fit with cutoff = start of the 30-day validation
window -> logistic calibration (C=1e4) on the validation games' realised-stint margins; ratings refit at b0 ->
calibrated probabilities for the block's games from their realised stints.

Reference arm `duncan2`: spm_lpit_h (half-strength point-in-time luck target, SPM box prior), lambda 3000, players who
moved pulled halfway to the prior (theta <- m + 0.5 (theta - m)). Mover at cutoff c (as trk_bench.py, the bench
version of the live rule): the team a player had the most offensive possessions for in the 120 days before c differs
from a team he plays for in the window being predicted (validation window for the validation fit, test block for b0).

Per block and arm we save: test game ids, outcomes, calibrated p, a margin prediction (linear map of the raw margin on
the validation games' final margins), and per test game the stint SSE / SST (stint linear map fit on the validation
stints, as ms_duncan2.py / ms_stint_eval.py; y = points per 100, SST around the validation mean).
Summary: pooled over test blocks, arm minus reference, paired game bootstrap (2000 draws, seed 0) for log loss, stint
R2 and margin RMSE; the same against darko_cal.
Data rule: only the fixed 2020-26 stint files are loaded (sp.Data(live=False)); every fit uses rows before its cutoff.
"""
import json
from datetime import date, timedelta
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsqr
from sklearn.linear_model import LogisticRegression

import ms_spm as sp
import ms_stint_eval as se
from masked_paths import ROOT

LAT = ROOT / 'results/latent'
NEXT = ROOT / 'results/next'
HOLDOUT = '2026-11-27'
TUNE_SEASONS = (2021, 2022)
LAM = 3000.0
K_MV = 0.5
GAMES_FILES = [r'C:\Users\LukeB\dev\groupWAR\v3\data\nba\games.parquet'] + \
              [str(LAT / f'games_{t}.parquet') for t in ('2325', '2526', '2627')]   # = additivity_more.GAMES_FILES


def blocks(which='all'):
    out = []
    for f in sorted(LAT.glob('msb_*.npz'), key=lambda f: f.stem.split('_')[2]):
        season, b0 = int(f.stem.split('_')[1]), f.stem.split('_')[2]
        if which == 'tune' and season not in TUNE_SEASONS or which == 'test' and season in TUNE_SEASONS:
            continue
        out.append((f, season, b0))
    return out


def games_table():
    """All games before the holdout: game_id (10 chars) -> (home team, away team, date)."""
    T = {}
    for f in GAMES_FILES:
        g = pd.read_parquet(f).drop_duplicates('game_id')
        for r in g.itertuples():
            d = str(r.game_date)[:10]
            if d < HOLDOUT:
                T[str(r.game_id).zfill(10)] = (int(r.team_id_home), int(r.team_id_away), d)
    return T


class NData(sp.Data):
    """sp.Data on the fixed 2020-26 files plus each row's offense / defense team."""

    def __init__(self):
        super().__init__(live=False)
        assert max(g['date'] for g in self.G.values()) < HOLDOUT
        TM = games_table()
        gid = np.array(self.gids)[self.GI]
        h = np.array([TM.get(g, (0, 0, ''))[0] for g in gid]); a = np.array([TM.get(g, (0, 0, ''))[1] for g in gid])
        self.off_team = np.where(self.H == 1, h, a); self.def_team = np.where(self.H == 1, a, h)
        self.gix = {g: i for i, g in enumerate(self.gids)}

    def win(self, gs):
        return np.array([int(self.G[g]['final'][0] > self.G[g]['final'][1]) for g in gs])

    def final_margin(self, gs):
        return np.array([float(self.G[g]['final'][0] - self.G[g]['final'][1]) for g in gs])

    def rows_for(self, gs):
        r = [self.rows_of[self.gix[g]] for g in gs if self.gix[g] in self.rows_of]
        return np.concatenate(r).astype(int) if r else np.zeros(0, int)

    def pred_rows(self, th, b, rows):
        return b[0] + b[1] * self.H[rows] + th[self.O[rows]].sum(1) + th[self.n + self.D[rows]].sum(1)

    def game_margins(self, yhat, rows, gs):
        """sum over each game's stint sides of +-possessions x predicted points per 100 / 100 (as sp.Data.margins).
        WARNING (AUDIT.md, 2026-12-07): yhat includes the intercept b0 (~112), so this margin carries
        b0 x (home - away possessions), noise that DARKO's realised margin lacks. Rounds 1-3 and CAUSAL were scored this
        way. New work: score with score_pregame() below (as live forecasts), or pass yhat - b[0]."""
        s = np.bincount(self.GI[rows], np.where(self.H[rows] == 1, 1, -1) * self.W[rows] * yhat / 100, len(self.gids))
        return s[[self.gix[g] for g in gs]]


def ridge_scaled(Dt, rows, y, m, lam, cut, scale=None):
    """sp.Data.ridge with per-column scaling: column j multiplied by scale_j, so its effective penalty is
    lam / scale_j^2 (theta_j - m_j = scale_j u_j, penalty lam |u|^2). scale=None reproduces Dt.ridge."""
    if scale is None:
        return Dt.ridge(rows, y, m, lam, cut)
    w = Dt.W[rows] * 0.5 ** ((cut - Dt.DAY[rows]) / sp.HL); sw = np.sqrt(w)
    X = Dt.X[rows]
    r = y[rows] - X @ m
    A = csr_matrix(X.multiply(sw[:, None]).multiply(scale[None, :]))
    C = np.column_stack([np.ones(len(rows)), Dt.H[rows]]) * sp.SC * sw[:, None]
    sol = lsqr(hstack([A, csr_matrix(C)]).tocsr(), sw * r, damp=np.sqrt(lam), atol=1e-7, btol=1e-7, iter_lim=2000)[0]
    return m + scale * sol[:2 * Dt.n], sol[2 * Dt.n:] * sp.SC


def movers(Dt, cut, win_rows):
    """bool per player: most-possession offensive team in the 120 days before cut != a team he plays for in win_rows."""
    rec = np.flatnonzero((Dt.DAY < cut) & (Dt.DAY >= cut - 120))
    P = Dt.O[rec].ravel(); T = np.repeat(Dt.off_team[rec], 5); W = np.repeat(Dt.W[rec], 5)
    df = pd.DataFrame(dict(p=P, t=T, w=W)).groupby(['p', 't'], as_index=False).w.sum()
    df = df.sort_values(['p', 'w'], ascending=[True, False]).drop_duplicates('p')   # (ties: first in sort order)
    last = dict(zip(df.p, df.t))
    mv = np.zeros(Dt.n, bool)
    for p, t in zip(Dt.O[win_rows].ravel(), np.repeat(Dt.off_team[win_rows], 5)):
        if p in last and last[p] != t:
            mv[p] = True
    return mv


def duncan2(Dt, cut, win_rows, scale=None):
    """theta (pulled), b, prior m, raw theta, mover flags."""
    y = Dt.luck_target(cut, 0.5); m = Dt.spm_prior(cut, y)
    th, b = ridge_scaled(Dt, np.flatnonzero(Dt.DAY < cut), y, m, LAM, cut, scale)
    mv = movers(Dt, cut, win_rows)
    k = np.where(np.r_[mv, mv], K_MV, 1.0)
    return m + k * (th - m), b, m, th, mv


class Block:
    """Everything about one ms_bench block that does not depend on the arm."""

    def __init__(self, Dt, f, season, b0):
        P = dict(np.load(f)); self.P = P; self.season, self.b0 = season, b0
        self.test = [str(g) for g in P['gid']]
        self.vcut_s = str(date.fromisoformat(b0) - timedelta(days=sp.VAL_DAYS))
        self.val = [g for g in Dt.gids if self.vcut_s <= Dt.G[g]['date'] < b0]
        self.cut, self.vcut = sp.dnum(b0), sp.dnum(self.vcut_s)
        self.vr, self.tr = Dt.rows_for(self.val), Dt.rows_for(self.test)
        self.yv, self.yt = Dt.win(self.val), P['win'].astype(int)
        self.mv_final, self.mt_final = Dt.final_margin(self.val), Dt.final_margin(self.test)
        assert (Dt.win(self.test) == self.yt).all() and np.allclose(self.mt_final, P['margin'])
        assert max(Dt.G[g]['date'] for g in self.test) < HOLDOUT
        self.ybar = np.average(Dt.Y[self.vr], weights=Dt.W[self.vr])
        tpos = {Dt.gix[g]: i for i, g in enumerate(self.test)}
        self.tgi = np.array([tpos[gi] for gi in Dt.GI[self.tr]], int)   # test row -> test game position
        self.sst = np.bincount(self.tgi, Dt.W[self.tr] * (Dt.Y[self.tr] - self.ybar) ** 2, len(self.test))

    def score(self, Dt, pv, pt, xv=None, xt=None):
        """pv / pt: raw stint predictions (points per 100) on validation / test rows. xv / xt: game margins (default:
        aggregated from pv / pt). Returns calibrated p, margin prediction, per test game stint SSE."""
        if xv is None:
            xv, xt = Dt.game_margins(pv, self.vr, self.val), Dt.game_margins(pt, self.tr, self.test)
        cal = LogisticRegression(C=1e4).fit(np.asarray(xv)[:, None], self.yv)
        p = cal.predict_proba(np.asarray(xt)[:, None])[:, 1]
        c = np.polyfit(xv, self.mv_final, 1); mhat = np.polyval(c, xt)
        out = dict(p=p, mhat=mhat, xv=np.asarray(xv), xt=np.asarray(xt), cal=np.r_[cal.intercept_, cal.coef_.ravel()])
        if pv is not None:
            lc = se.lin_fit([pv, Dt.H[self.vr]], Dt.Y[self.vr], Dt.W[self.vr])
            ps_ = se.lin_pred(lc, [pt, Dt.H[self.tr]])
            out['sse'] = np.bincount(self.tgi, Dt.W[self.tr] * (Dt.Y[self.tr] - ps_) ** 2, len(self.test))
        return out

    def darko(self, Dt, Dk):
        """darko_cal p (from the msb file), DARKO stint SSE (ms_stint_eval map) and margin prediction."""
        o, d = se.darko_vec(Dk, Dt.pids, self.vcut_s); fv = [o[Dt.O[self.vr]].sum(1), d[Dt.D[self.vr]].sum(1), Dt.H[self.vr]]
        xv = Dt.game_margins(o[Dt.O[self.vr]].sum(1) - d[Dt.D[self.vr]].sum(1), self.vr, self.val)  # offense o - defense d
        o2, d2 = se.darko_vec(Dk, Dt.pids, self.b0); ft = [o2[Dt.O[self.tr]].sum(1), d2[Dt.D[self.tr]].sum(1), Dt.H[self.tr]]
        xt = Dt.game_margins(o2[Dt.O[self.tr]].sum(1) - d2[Dt.D[self.tr]].sum(1), self.tr, self.test)
        ps_ = se.lin_pred(se.lin_fit(fv, Dt.Y[self.vr], Dt.W[self.vr]), ft)
        c = np.polyfit(xv, self.mv_final, 1)
        return dict(p=self.P['darko_cal'], mhat=np.polyval(c, xt),
                    sse=np.bincount(self.tgi, Dt.W[self.tr] * (Dt.Y[self.tr] - ps_) ** 2, len(self.test)))


def save_block(arm, B, res, **extra):
    d = NEXT / arm; d.mkdir(parents=True, exist_ok=True)
    keep = {k: v for k, v in res.items() if k in ('p', 'mhat', 'sse', 'xv', 'xt', 'cal')}
    np.savez(d / f'{B.b0}.npz', gid=np.array(B.test), win=B.yt, margin=B.mt_final, sst=B.sst, season=B.season,
             **keep, **extra)


def load_arm(arm, which='test'):
    out = []
    for f, season, b0 in blocks(which):
        z = NEXT / arm / f'{b0}.npz'
        out.append(dict(np.load(z, allow_pickle=True)) if z.exists() else None)
    return out


def ll(p, y):
    return -np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-9, 1))


def compare(arm, ref='duncan2', which='test', arm_key='p', ref_key='p', arm_dir=None, ref_dir=None, darko=True,
            darko_dir='darko'):
    """Pooled comparison over blocks: log loss, stint R2, margin RMSE; arm - ref and arm - darko_cal, paired game
    bootstrap (2000 draws, seed 0; the same draws for every metric)."""
    A = load_arm(arm_dir or arm, which); R = load_arm(ref_dir or ref, which); D = load_arm(darko_dir, which) if darko else None
    ok = [i for i in range(len(A)) if A[i] is not None and R[i] is not None]
    assert len(ok) == len(A), f'missing blocks for {arm}/{ref}: {[i for i in range(len(A)) if i not in ok]}'
    cat = lambda L, k: np.concatenate([L[i][k] for i in ok])
    for i in ok:
        assert (A[i]['gid'] == R[i]['gid']).all()
    y = cat(R, 'win'); mg = cat(R, 'margin'); season = np.concatenate([np.full(len(R[i]['win']), int(R[i]['season'])) for i in ok])
    arms = {'arm': (A, arm_key), 'ref': (R, ref_key)}
    if darko:
        arms['darko_cal'] = (D, 'p')
    p = {k: cat(L, key) for k, (L, key) in arms.items()}
    L = {k: ll(v, y) for k, v in p.items()}
    mh = {k: cat(L_, 'mhat') for k, (L_, _) in arms.items() if all('mhat' in L_[i] for i in ok)}
    sse = {k: cat(L_, 'sse') for k, (L_, _) in arms.items() if all('sse' in L_[i] for i in ok)}
    sst = cat(R, 'sst') if sse else None
    N = len(y); rng = np.random.default_rng(0); bs = rng.integers(0, N, (2000, N))
    ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    out = dict(games=int(N), blocks=len(ok), log_loss={k: float(v.mean()) for k, v in L.items()},
               margin_rmse={k: float(np.sqrt(np.mean((mg - v) ** 2))) for k, v in mh.items()},
               stint_r2={k: float(1 - v.sum() / sst.sum()) for k, v in sse.items()})
    for other in [k for k in p if k != 'arm']:
        d = L['arm'] - L[other]; bd = d[bs].mean(1)
        e = dict(d_log_loss=float(d.mean()), d_log_loss_ci=ci(bd))
        if 'arm' in sse and other in sse:
            g = (sse[other][bs].sum(1) - sse['arm'][bs].sum(1)) / sst[bs].sum(1)
            e['d_stint_r2'] = float((sse[other].sum() - sse['arm'].sum()) / sst.sum()); e['d_stint_r2_ci'] = ci(g)
        if 'arm' in mh and other in mh:
            ea, eo = (mg - mh['arm']) ** 2, (mg - mh[other]) ** 2
            e['d_margin_rmse'] = float(np.sqrt(ea.mean()) - np.sqrt(eo.mean()))
            e['d_margin_rmse_ci'] = ci(np.sqrt(ea[bs].mean(1)) - np.sqrt(eo[bs].mean(1)))
        e['d_log_loss_by_season'] = {str(s): float(d[season == s].mean()) for s in sorted(set(season))}
        out[f'arm_minus_{other}'] = e
    dr = out['arm_minus_ref']
    stint_ok = 'd_stint_r2_ci' not in dr or dr['d_stint_r2_ci'][1] >= 0   # gain not significantly negative
    out['verdict'] = 'improves' if dr['d_log_loss_ci'][1] < 0 and stint_ok else 'does not improve'
    return out


def jdump(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(path, 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))


def score_pregame(B, PG, fv, ft):
    """Pregame scoring (AUDIT.md; the standard from 2026-12-07). fv / ft: (theta, b) at the validation and test
    cutoffs. Margin = b1 + share-weighted ratings with shares from ms_fit.Pregame (players who played, minutes = mean of
    previous 10 games); the block's logistic map is fit on the validation games. Returns (p over B.test, NaN where
    Pregame has no teams; mask)."""
    from sklearn.linear_model import LogisticRegression
    iv = np.array([PG.teams(g) is not None for g in B.val]); it = np.array([PG.teams(g) is not None for g in B.test])
    xv = np.array([PG.ours(*fv, g) for g, ok in zip(B.val, iv) if ok]); xt = np.array([PG.ours(*ft, g) for g, ok in zip(B.test, it) if ok])
    p = np.full(len(B.test), np.nan)
    p[it] = LogisticRegression(C=1e4).fit(xv[:, None], B.yv[iv]).predict_proba(xt[:, None])[:, 1]
    return p, it

