"""DUNCAN_NEXT3.md W0-W4: from margin to probability, ratings unchanged. Protocol: DUNCAN_NEXT3.md (commit dfd5254).

Inputs per block (step `prep`, no outcome of any block's test games is used):
  duncan2 raw game margins xv (validation games, ratings at the validation cutoff) and xt (test games, ratings at b0),
  saved by next_ref.py in results/next/duncan2/{b0}.npz; DARKO raw margins computed exactly as next_common.Block.darko
  (o - d sums, ms_stint_eval.darko_vec at the same dates); N1 / N4 (w_g 0.25) / N5h raw margins from results/next2.
  W2 variance v: posterior variance of the game margin under duncan2's ridge at each cutoff,
      var_j = diag((X'WX + P)^-1)_j  (rows before the cutoff, W = possessions x 365-day recency decay, P = lam 3000 on
      player columns and lam / SC^2 on the two intercept columns, as the fit), times k_j^2 (mover pull factor);
      v_g = sum_j e_gj^2 var_j, e_gj = d x_g / d theta_j (signed possessions / 100 summed over the game's rows).
      sigma^2 cancels because v is divided by its mean over the block's validation games.
  W3 z: per team, from regular-season game logs (results/latent/gamelogs.parquet) of games in the 60 days before the
      cutoff: possessions per game (fga + 0.44 fta - oreb + tov, mean of the team's and its opponents') and three-point
      attempt share (team + opponent 3PA / team + opponent FGA); a game's two raw features are the means of its two
      teams' values; z = standardised possessions + standardised 3PA share (standardised over the fitting games).
Implementation choices recorded before any result:
  W1: the validation games use this block's own xv; added to them are the test games of the previous K blocks (all
      seasons, chronological) dated before this block's validation window (so each game once, nothing on/after b0),
      each with the xt its own block saved. Logistic map as the harness (sklearn, C = 1e4).
  W2: probit; a, beta by maximum likelihood on the validation games with c fixed; v for validation games from ratings
      at the validation cutoff, for test games at b0, each divided by the mean v of the validation games.
  W3: delta fit with a, beta by maximum likelihood on the test games (saved xt, z at their own block's cutoff b0,
      i.e. point-in-time) of earlier blocks dated in the 365 days before this block's validation window; then a, beta
      refit on this block's validation games with delta fixed. Fewer than 300 such games (the first tuning blocks):
      delta = 0 (plain probit). z standardised with the fitting games' mean and sd.
  DARKO under W1 is compared with DARKO recalibrated by the same code with K = 0 (darko_k0), not with the stored
      darko_cal probabilities, which come from ms_bench's own calibration (they differ by up to 0.05 in p).
  W4: x = mean of the N1, N4 (w_g 0.25, frozen) and N5h raw margins (validation and test), then the harness logistic.
  python next3_w.py prep | tune | freeze | test | summary | diag      (PC)
"""
import json, sys, time
from datetime import date, timedelta
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import ms_spm as sp
import ms_stint_eval as se
import next_common as nc

NEXT2 = nc.ROOT / 'results/next2'
NEXT3 = nc.ROOT / 'results/next3'
PREP = NEXT3 / 'w_prep'
FROZEN = NEXT3 / 'w_frozen.json'
KS = [0, 1, 3, 6]
CS = [0.0, 0.5, 1.0, 2.0]
N2ARMS = {'n1': 'n1', 'n4': 'n4_0.25', 'n5h': 'n5h'}


def gexp(Dt, rows, gs):
    """games x 2n sparse matrix of d margin / d theta."""
    gi = {Dt.gix[g]: i for i, g in enumerate(gs)}
    rr = rows[np.isin(Dt.GI[rows], list(gi))]
    s = np.where(Dt.H[rr] == 1, 1.0, -1.0) * Dt.W[rr] / 100
    G = csr_matrix((s, (np.array([gi[x] for x in Dt.GI[rr]]), np.arange(len(rr)))), shape=(len(gs), len(rr)))
    return (G @ Dt.X[rr]).tocsr()


def post_var(Dt, cut):
    rows = np.flatnonzero(Dt.DAY < cut)
    w = Dt.W[rows] * 0.5 ** ((cut - Dt.DAY[rows]) / sp.HL)
    X = Dt.X[rows]
    A = (X.T @ csr_matrix(X.multiply(w[:, None]))).toarray()
    C = np.column_stack([np.ones(len(rows)), Dt.H[rows]])
    XC = (X.T @ (C * w[:, None]))
    CC = C.T @ (C * w[:, None])
    n2 = A.shape[0]
    M = np.zeros((n2 + 2, n2 + 2)); M[:n2, :n2] = A; M[:n2, n2:] = XC; M[n2:, :n2] = XC.T; M[n2:, n2:] = CC
    M[np.arange(n2), np.arange(n2)] += nc.LAM
    M[n2, n2] += nc.LAM / sp.SC ** 2; M[n2 + 1, n2 + 1] += nc.LAM / sp.SC ** 2
    return np.diag(np.linalg.inv(M))[:n2]


def team_feats(GL, cut_s):
    lo = str(date.fromisoformat(cut_s) - timedelta(days=60))
    g = GL[(GL.game_date >= lo) & (GL.game_date < cut_s)]
    if not len(g):
        return {}
    t = g.groupby(['game_id', 'team_id'])[['fga', 'fta', 'oreb', 'tov', 'fg3a']].sum().reset_index()
    t['poss'] = t.fga + 0.44 * t.fta - t.oreb + t.tov
    o = t.merge(t, on='game_id', suffixes=('', '_o')); o = o[o.team_id != o.team_id_o]
    o['pace'] = (o.poss + o.poss_o) / 2; o['p3'] = (o.fg3a + o.fg3a_o) / (o.fga + o.fga_o)
    a = o.groupby('team_id')[['pace', 'p3']].mean()
    return {int(k): (r.pace, r.p3) for k, r in a.iterrows()}


def game_feats(Dt, gs, tf):
    TM = nc.games_table()
    out = []
    for g in gs:
        h, a, _ = TM.get(g, (0, 0, ''))
        fh, fa = tf.get(h), tf.get(a)
        out.append([(fh[0] + fa[0]) / 2, (fh[1] + fa[1]) / 2] if fh and fa else [np.nan, np.nan])
    return np.array(out)


def prep():
    Dt = nc.NData(); Dk = se.load_darko_od()
    GL = pd.read_parquet(sp.OUT / 'gamelogs.parquet'); GL = GL[GL.playoff == 0] if 'playoff' in GL else GL
    GL = GL.assign(game_date=GL.game_date.astype(str).str[:10], game_id=GL.game_id.astype(str).str.zfill(10))
    PREP.mkdir(parents=True, exist_ok=True)
    for f, season, b0 in nc.blocks('all'):
        t0 = time.time(); B = nc.Block(Dt, f, season, b0)
        R = np.load(nc.NEXT / 'duncan2' / f'{b0}.npz'); K = np.load(nc.NEXT / 'duncan2_ratings' / f'{b0}.npz')
        assert (R['gid'].astype(str) == np.array(B.test)).all()
        o, d = se.darko_vec(Dk, Dt.pids, B.vcut_s); dxv = Dt.game_margins(o[Dt.O[B.vr]].sum(1) - d[Dt.D[B.vr]].sum(1), B.vr, B.val)
        o2, d2 = se.darko_vec(Dk, Dt.pids, B.b0); dxt = Dt.game_margins(o2[Dt.O[B.tr]].sum(1) - d2[Dt.D[B.tr]].sum(1), B.tr, B.test)
        out = dict(val=np.array(B.val), yv=B.yv, test=np.array(B.test), yt=B.yt, season=season,
                   xv=R['xv'], xt=R['xt'], mhat=R['mhat'], dxv=dxv, dxt=dxt, p_d2=R['p'], p_dk=B.P['darko_cal'])
        for k, arm in N2ARMS.items():   # N5h exists for test blocks only (W4 has no free parameter: test blocks only)
            fz = NEXT2 / arm / f'{b0}.npz'
            if fz.exists():
                z = np.load(fz); out[k + '_xv'], out[k + '_xt'] = z['xv'], z['xt']
        for tag, cut, rows, gs, mv in (('v', B.vcut, B.vr, B.val, K['mv_v']), ('t', B.cut, B.tr, B.test, K['mv_t'])):
            var = post_var(Dt, cut) * np.r_[np.where(mv, nc.K_MV, 1.0), np.where(mv, nc.K_MV, 1.0)] ** 2
            E = gexp(Dt, rows, gs); out['var_' + tag] = np.asarray(E.multiply(E) @ var).ravel()
        _, mins = Dt.box_features(B.cut)
        lowp = np.bincount(np.r_[Dt.O[B.tr].ravel(), Dt.D[B.tr].ravel()], np.tile(np.repeat(Dt.W[B.tr], 5), 2), Dt.n)
        Et = gexp(Dt, B.tr, B.test); low = (mins < 1000).astype(float)
        out['low_share'] = np.asarray(abs(Et) @ np.r_[low, low]).ravel() / np.asarray(abs(Et) @ np.ones(2 * Dt.n)).ravel()
        out['zv'] = game_feats(Dt, B.val, team_feats(GL, B.vcut_s)); out['zt'] = game_feats(Dt, B.test, team_feats(GL, B.b0))
        np.savez(PREP / f'{b0}.npz', **out)
        chk = LogisticRegression(C=1e4).fit(dxv[:, None], B.yv).predict_proba(dxt[:, None])[:, 1]
        print(season, b0, len(B.val), len(B.test), f'darko recal vs msb max|dp| {np.abs(chk - B.P["darko_cal"]).max():.2e}',
              f'v/mean range {out["var_t"].min() / out["var_v"].mean():.2f}-{out["var_t"].max() / out["var_v"].mean():.2f}',
              f'{time.time() - t0:.0f}s', flush=True)


def load_all():
    P = []
    for f, season, b0 in nc.blocks('all'):
        z = dict(np.load(PREP / f'{b0}.npz', allow_pickle=True)); z['b0'] = b0; z['vcut'] = str(date.fromisoformat(b0) - timedelta(days=sp.VAL_DAYS))
        P.append(z)
    return P


def gdates():
    T = nc.games_table()
    return lambda gs: np.array([T[str(g)][2] for g in gs])


def logit_fit(x, y):
    return LogisticRegression(C=1e4).fit(np.asarray(x)[:, None], y)


def probit_fit(x, y, s=None, z=None):
    """MLE of P = Phi((a + b x) / scale), scale = s (fixed per game) or exp(delta z) (delta fit)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    def nll(q):
        a, b = q[:2]; sc = s if z is None else np.exp(q[2] * z)
        p = np.clip(norm.cdf((a + b * x) / sc), 1e-9, 1 - 1e-9)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p)).sum()
    q0 = [0.0, 0.08] + ([] if z is None else [0.0])
    return minimize(nll, q0, method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-9, maxiter=20000)).x


def arm_preds(P, i, which_items, K=None, c=None):
    """Calibrated test-game probabilities for block i."""
    z, dts = P[i], gdates()
    out = {}
    if 'w1' in which_items:
        for src, xv, xt in (('w1', 'xv', 'xt'), ('darko_w1', 'dxv', 'dxt')):
            X, Y = [z[xv]], [z['yv']]
            for j in range(max(0, i - K), i):
                d = dts(P[j]['test']); keep = d < z['vcut']
                X.append(P[j][xt][keep]); Y.append(P[j]['yt'][keep])
            out[src] = logit_fit(np.concatenate(X), np.concatenate(Y)).predict_proba(z[xt][:, None])[:, 1]
    if 'w2' in which_items:
        mv = z['var_v'].mean()
        sv, st = np.sqrt(1 + c * z['var_v'] / mv), np.sqrt(1 + c * z['var_t'] / mv)
        a, b = probit_fit(z['xv'], z['yv'], s=sv)
        out['w2'] = norm.cdf((a + b * z['xt']) / st)
    if 'w3' in which_items:
        dts_v = z['vcut']; lo = str(date.fromisoformat(dts_v) - timedelta(days=365))
        X, Y, Z = [], [], []
        for j in range(i):
            d = dts(P[j]['test']); keep = (d < dts_v) & (d >= lo) & ~np.isnan(P[j]['zt']).any(1)
            X.append(P[j]['xt'][keep]); Y.append(P[j]['yt'][keep]); Z.append(P[j]['zt'][keep])
        n = sum(len(x) for x in X)
        if n >= 300:
            X, Y, Zr = np.concatenate(X), np.concatenate(Y), np.concatenate(Z)
            mu, sd = Zr.mean(0), Zr.std(0)
            zz = lambda A: np.nan_to_num(((A - mu) / sd).sum(1))
            delta = probit_fit(X, Y, z=zz(Zr))[2]
        else:
            delta, zz = 0.0, (lambda A: np.zeros(len(A)))
        sv, st = np.exp(delta * zz(z['zv'])), np.exp(delta * zz(z['zt']))
        a, b = probit_fit(z['xv'], z['yv'], s=sv)
        out['w3'] = norm.cdf((a + b * z['xt']) / st); out['w3_delta'] = delta; out['w3_n'] = n
    if 'w4' in which_items:
        xv = np.mean([z[k + '_xv'] for k in N2ARMS], 0); xt = np.mean([z[k + '_xt'] for k in N2ARMS], 0)
        out['w4'] = logit_fit(xv, z['yv']).predict_proba(xt[:, None])[:, 1]
    return out


def idx(P, which):
    tune = [i for i, z in enumerate(P) if int(z['season']) in nc.TUNE_SEASONS]
    return tune if which == 'tune' else [i for i in range(len(P)) if i not in tune]


def pooled_ll(P, ids, key, **kw):
    L = [nc.ll(arm_preds(P, i, [key], **kw)[key], P[i]['yt']) for i in ids]
    return float(np.concatenate(L).mean())


def tune():
    P = load_all(); ids = idx(P, 'tune')
    ref = float(np.concatenate([nc.ll(P[i]['p_d2'], P[i]['yt']) for i in ids]).mean())
    T = dict(duncan2=ref, w1={K: pooled_ll(P, ids, 'w1', K=K) for K in KS}, w2={c: pooled_ll(P, ids, 'w2', c=c) for c in CS})
    nc.jdump(T, NEXT3 / 'w_tune.json'); print(json.dumps(T, indent=1))


def freeze():
    assert not FROZEN.exists(), 'already frozen'
    T = json.load(open(NEXT3 / 'w_tune.json'))
    K = int(min(T['w1'], key=lambda k: T['w1'][k])); c = float(min(T['w2'], key=lambda k: T['w2'][k]))
    nc.jdump(dict(protocol='DUNCAN_NEXT3.md W1, W2 (dfd5254)', criterion='pooled calibrated game log loss, tuning blocks 2020-21 + 2021-22',
                  chosen=dict(K=K, c=c), tuning=T, note='W3 and W4 have no free parameter'), FROZEN)
    print(dict(K=K, c=c))


def test():
    Fz = json.load(open(FROZEN))['chosen']; P = load_all()
    for i in range(len(P)):
        z = P[i]; has4 = all(k + '_xt' in z for k in N2ARMS)
        o = arm_preds(P, i, ['w1', 'w2', 'w3'] + (['w4'] if has4 else []), K=Fz['K'], c=Fz['c'])
        if not has4:
            o['w4'] = np.full(len(z['yt']), np.nan)
        o['darko_k0'] = arm_preds(P, i, ['w1'], K=0)['darko_w1']
        for arm in ('w1', 'darko_w1', 'darko_k0', 'w2', 'w3') + (('w4',) if has4 else ()):
            d = NEXT3 / arm; d.mkdir(parents=True, exist_ok=True)
            np.savez(d / f'{z["b0"]}.npz', gid=z['test'], win=z['yt'], p=o[arm], season=z['season'],
                     margin=np.load(nc.NEXT / 'duncan2' / f'{z["b0"]}.npz')['margin'], **({'delta': o['w3_delta'], 'n_fit': o['w3_n']} if arm == 'w3' else {}))
        print(z['season'], z['b0'], ' '.join(f'{a} {nc.ll(o[a], z["yt"]).mean():.4f}' for a in ('w1', 'darko_w1', 'w2', 'w3', 'w4')),
              f'd2 {nc.ll(z["p_d2"], z["yt"]).mean():.4f} dk {nc.ll(z["p_dk"], z["yt"]).mean():.4f} delta {o["w3_delta"]:+.3f}', flush=True)


def summary():
    res = dict(frozen=json.load(open(FROZEN))['chosen'])
    for which in ('test', 'tune'):
        for arm in ('w1', 'w2', 'w3') + (('w4',) if which == 'test' else ()):
            res[f'{arm}_{which}'] = nc.compare(arm, which=which, arm_dir=f'../next3/{arm}')
        res[f'darko_w1_vs_darko_k0_{which}'] = nc.compare('darko_w1', ref='darko_k0', which=which, arm_dir='../next3/darko_w1', ref_dir='../next3/darko_k0', darko=False)
        res[f'w1_vs_darko_w1_{which}'] = nc.compare('w1', ref='darko_w1', which=which, arm_dir='../next3/w1', ref_dir='../next3/darko_w1', darko=False)
    nc.jdump(res, NEXT3 / 'w_test.json')
    for k, v in res.items():
        if isinstance(v, dict) and 'log_loss' in v:
            d = v.get('arm_minus_ref', {})
            print(k, {a: round(b, 5) for a, b in v['log_loss'].items()}, 'd', round(d.get('d_log_loss', np.nan), 5), [round(x, 5) for x in d.get('d_log_loss_ci', [])], v.get('verdict'))


def diag():
    """W0 (descriptive) on test blocks: duncan2, darko_cal, 50/50 blend."""
    P = load_all(); ids = idx(P, 'test')
    y = np.concatenate([P[i]['yt'] for i in ids])
    p = dict(duncan2=np.concatenate([P[i]['p_d2'] for i in ids]), darko_cal=np.concatenate([P[i]['p_dk'] for i in ids]))
    p['blend'] = (p['duncan2'] + p['darko_cal']) / 2
    x = dict(duncan2=np.concatenate([P[i]['xt'] for i in ids]), darko_cal=np.concatenate([P[i]['dxt'] for i in ids]))
    pos = {}
    for i in ids:
        pos.setdefault(int(P[i]['season']), []).append(i)
    mon = np.concatenate([np.full(len(P[i]['yt']), pos[int(P[i]['season'])].index(i) + 1) for i in ids])
    low = np.concatenate([P[i]['low_share'] for i in ids])
    L = {k: nc.ll(v, y) for k, v in p.items()}
    out = dict(games=int(len(y)), log_loss={k: float(v.mean()) for k, v in L.items()},
               auc={k: float(roc_auc_score(y, v)) for k, v in p.items()})
    ins = {}
    for k in ('duncan2', 'darko_cal'):
        q = logit_fit(x[k], y).predict_proba(x[k][:, None])[:, 1]; ins[k] = float(nc.ll(q, y).mean())
    out['in_sample_recalibrated_log_loss'] = ins
    out['calibration_error_part'] = {k: out['log_loss'][k] - ins[k] for k in ins}
    cm = np.abs(np.concatenate([P[i]['mhat'] for i in ids]))   # duncan2's calibrated margin prediction, points
    bins = [(0, 3), (3, 6), (6, 10), (10, 99)]
    def split(mask):
        return dict(n=int(mask.sum()), duncan2_minus_darko=float((L['duncan2'] - L['darko_cal'])[mask].mean()),
                    blend_minus_duncan2=float((L['blend'] - L['duncan2'])[mask].mean()))
    out['by_abs_margin_points'] = {f'{a}-{b}': split((cm >= a) & (cm < b)) for a, b in bins}
    out['by_block_month'] = {int(m): split(mon == m) for m in sorted(set(mon))}
    qs = np.quantile(low, [0, 1 / 3, 2 / 3, 1])
    out['by_low_minute_share_tercile'] = {f'{qs[k]:.3f}-{qs[k + 1]:.3f}': split((low >= qs[k]) & (low <= qs[k + 1]) if k == 2 else (low >= qs[k]) & (low < qs[k + 1])) for k in range(3)}
    rel = {}
    for k, v in p.items():
        e = np.quantile(v, np.linspace(0, 1, 11)); b_ = np.clip(np.digitize(v, e[1:-1]), 0, 9)
        rel[k] = [(float(v[b_ == j].mean()), float(y[b_ == j].mean()), int((b_ == j).sum())) for j in range(10)]
    out['reliability'] = rel
    sl = {}
    for k, xv in (('duncan2', 'xv'), ('darko_cal', 'dxv')):
        s = [float(logit_fit(P[i][xv], P[i]['yv']).coef_[0, 0]) for i in ids]
        sl[k] = dict(mean=float(np.mean(s)), sd=float(np.std(s)), min=float(np.min(s)), max=float(np.max(s)),
                     pooled_test_slope=float(logit_fit(x[k], y).coef_[0, 0]))
    out['validation_calibration_slopes'] = sl
    nc.jdump(out, NEXT3 / 'w0_diag.json'); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    dict(prep=prep, tune=tune, freeze=freeze, test=test, summary=summary, diag=diag)[sys.argv[1]]()
