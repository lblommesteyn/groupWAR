"""duncan-state (frozen by CAUSAL.md C3b, b8ec5f6): duncan-2 + game-state adjustment + state-adjusted box prior.

  target   points per 100 with half point-in-time 3P/FT luck removed (as duncan-2)
  prior    SPM box prior, its internal plain-RAPM target fit WITH the seven state columns (C3b arm `c3_prior`)
  ratings  ridge lambda 3000 around the prior, intercept, home flag and seven unpenalised state columns
           (offense margin m = clip(+-25)/10, m^2, Q4/OT, m x Q4, seconds into period / 720, offense net points in the
           previous 120 s of the period clip +-12 / 5, garbage = Q4/OT and |margin| >= 20), each centred
  movers   pulled halfway to the prior (as duncan-2)
  predict  player part + intercept + home flag; state columns at their means (0)
This module is the frozen code for the live shadow series duncan-state-shadow-1 (DSTATE_SHADOW.md). Do not edit it;
any change is a new version.
"""
import pickle
from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsqr

import ms_spm as sp

LAM = 3000.0
K_MV = 0.5
FIXED = ('ms2_stints.pkl', 'ms2_stints_2325.pkl', 'ms2_stints_2526.pkl')
LIVE = FIXED + ('ms2_stints_2627.pkl',)


def pbase(period):
    return (period - 1) * 720 if period <= 4 else 2880 + (period - 5) * 300


def pend(period):
    return pbase(period) + (720 if period <= 4 else 300)


def state_matrix(files):
    """Offense-perspective pre-stint state per Data row (sp.Data row order for these files), centred."""
    Z = []
    for f in files:
        d = pickle.load(open(sp.OUT / f, 'rb'))
        byg = defaultdict(list)
        for s in d['stints']:
            byg[s['game_id']].append(s)
        run = {}
        for g, st in byg.items():
            st = sorted(st, key=lambda s: s['t0'])
            for s in st:
                per = next(k for k in range(1, 15) if s['t0'] < pend(k) - 1e-9)
                lo = max(s['t0'] - 120, pbase(per)); r = [0.0, 0.0]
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
                Z.append([m, m * m, q4, m * q4, (s['t0'] - pbase(per)) / 720, np.clip(r[k], -12, 12) / 5,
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


def prior(Dt, cut, y, Z):
    """Dt._spm_prior with its plain-RAPM target ridge replaced by the state-adjusted one."""
    Dt.ridge = lambda rows, y_, m, lam, c: ridge_state(Dt, rows, y_, m, lam, c, Z)
    try:
        return Dt._spm_prior(cut, y)
    finally:
        del Dt.ridge


def fit(Dt, cut, Z):
    """Unpulled fit at cutoff day `cut`: prior m, ratings theta, coefficients (intercept, home, 7 state)."""
    y = Dt.luck_target(cut, 0.5); m = prior(Dt, cut, y, Z)
    th, coef = ridge_state(Dt, np.flatnonzero(Dt.DAY < cut), y, m, LAM, cut, Z)
    return m, th, coef
