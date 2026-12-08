"""PNR_COVERAGE.md v3 Part A (interactions with defender and team-game fixed effects, short-horizon outcome) and
Part B (Product 1: the league's coverage policy and off-model handlers).

  python pnr_cov3.py checks   input checks (no outcome models)
  python pnr_cov3.py A        -> results/pnr_cov/v3_A.json
  python pnr_cov3.py B        -> results/pnr_cov/v3_B.json
"""
import json, pickle, sys
import numpy as np
import pandas as pd
from scipy import stats

from masked_paths import ROOT
from pnr_cov2 import skills

OUT = ROOT / 'results/pnr_cov'
O = ['h_three', 'h_fta', 'h_ast', 's_pop', 's_ast']
HYP = {'H1': 'h_three', 'H2': 'h_fta', 'H3': 'h_ast', 'H4': 's_pop'}
SIGN = {'H1': 1, 'H2': -1, 'H3': -1, 'H4': 1}


def load():
    df = pd.read_parquet(OUT / 'v3_screens.parquet')
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet'); gl = gl[gl.game_date < '2026-11-27']
    gl['game_id'] = gl.game_id.astype(str).str.zfill(10)
    key = list(zip(gl.game_id, gl.player_id.astype(int)))
    team = dict(zip(key, gl.team_id.astype(int))); home = dict(zip(key, gl.matchup.str.contains('vs.')))
    date = dict(zip(gl.game_id, gl.game_date.astype(str).str[:10]))
    df['date'] = df.gid.map(date)
    df['oteam'] = [team.get((g, p)) for g, p in zip(df.gid, df.handler)]
    df['dteam'] = [team.get((g, p)) for g, p in zip(df.gid, df.ds)]
    ohome = np.array([home.get((g, p)) for g, p in zip(df.gid, df.handler)], dtype=object)
    df = df[pd.notna(df.oteam) & pd.notna(df.dteam) & pd.notna(df.date) & (ohome != None)].copy()
    oh = np.array([home[(g, p)] for g, p in zip(df.gid, df.handler)])
    df['margin'] = np.clip(np.where(oh, df.score_h - df.score_a, df.score_a - df.score_h), -20, 20)
    df['clutch'] = ((df.period >= 4) & (df.clock <= 120)).astype(float)
    S = skills(gl, '2026-01-19'); lg = S.mean()
    for col, who, f in (('h_three', 'handler', 'three'), ('h_fta', 'handler', 'fta'), ('h_ast', 'handler', 'ast'),
                        ('s_pop', 'screener', 'fg3a'), ('s_ast', 'screener', 'ast')):
        df[col] = df[who].map(S[f].to_dict()).fillna(lg[f])
    th = S.three.to_dict()
    df['sp_three'] = [np.mean([th.get(p, lg.three) for p in o]) for o in df.others]
    df['h_speed0'] = df.h_speed0.clip(upper=30)
    for c in ('h_rim0', 'h_speed0', 'shot_clock', 'clock'):
        df[c] = df[c].fillna(df[c].median())
    df['dtg'] = df.dteam.astype(int).astype(str) + '_' + df.gid
    return df.reset_index(drop=True)


def demean(M, groups, tol=1e-9, it=500):
    """Alternating projections: remove all fixed effects in `groups` (list of integer codes) from each column of M."""
    M = M.astype(float).copy()
    for _ in range(it):
        old = M.copy()
        for g in groups:
            n = np.bincount(g)
            for j in range(M.shape[1]):
                M[:, j] -= (np.bincount(g, M[:, j]) / n)[g]
        if np.max(np.abs(M - old)) < tol:
            break
    return M


def cluster_ols(X, y, cl, dof_fe=0):
    XtX = np.linalg.pinv(X.T @ X); b = XtX @ X.T @ y; e = y - X @ b
    ug, gi = np.unique(cl, return_inverse=True); S = np.zeros((len(ug), X.shape[1])); np.add.at(S, gi, X * e[:, None])
    G, n = len(ug), len(y)
    V = XtX @ (S.T @ S) @ XtX * G / (G - 1) * (n - 1) / (n - X.shape[1] - dof_fe)
    return b, np.sqrt(np.diag(V)), e


def z(df, c):
    return (df[c] - df[c].mean()) / df[c].std()


CTRL = ['h_rim0', 'h_speed0', 'shot_clock', 'clutch', 'margin', 'spacers', 'sp_three']


def checks():
    df = load(); old = pickle.load(open(ROOT / 'results/pnr/events.pkl', 'rb'))
    print('screens', len(df), 'games', df.gid.nunique(), 'per game', round(len(df) / df.gid.nunique(), 1), '(pnr.py: 27,860 in 644)')
    print('short kinds', df.short_kind.value_counts(normalize=True).round(3).to_dict(), 'short missing', round(float(df.short.isna().mean()), 4),
          'pts missing', round(float(df.pts.isna().mean()), 4), 'pre frame', round(float(df.has_pre.mean()), 3))
    o = pd.DataFrame(old)[['gid', 'k', 't', 'cov']]
    m = df.merge(o, on=['gid', 'k', 't'])
    print('matched to pnr.py screens', len(m))
    print(m.groupby('cov')[['depth_c', 'gap_c', 'attach_c', 'tag_c']].median().round(2))
    print(df[['depth_p', 'depth_c', 'attach_p', 'attach_c', 'tag_c', 'margin', 'spacers', 'clock', 'short', 'pts']].describe().round(2).T)


def fe_codes(df, cols):
    return [pd.factorize(df[c].astype(str))[0] for c in cols]


def partA(df, geo='c', yname='short'):
    d = df[df[yname].notna() & df[f'depth_{geo}'].notna()].reset_index(drop=True)
    Dn = [f'depth_{geo}', f'attach_{geo}', f'tag_{geo}']
    Z = {c: z(d, c).values for c in Dn + O}
    cols, names = [], []
    for a in Dn:
        cols.append(Z[a]); names.append(a)
    for a in Dn:
        for o in O:
            cols.append(Z[a] * Z[o]); names.append(f'{a}x{o}')
    for c in CTRL:
        cols.append(z(d, c).values); names.append(c)
    for p in (2, 3, 4, 5):
        cols.append(((d.period == p) if p < 5 else (d.period >= 5)).astype(float).values); names.append(f'period{p}')
    X = np.column_stack(cols); y = d[yname].values.astype(float)
    G = fe_codes(d, ['handler', 'screener', 'dh', 'ds', 'dtg', 'oteam'])
    R = demean(np.column_stack([X, y]), G); Xr, yr = R[:, :-1], R[:, -1]
    dof = sum(len(np.unique(g)) for g in G)
    b, se, _ = cluster_ols(Xr, yr, d.gid.values, dof)
    coef = {n: dict(per100=round(100 * b[i], 3), se100=round(100 * se[i], 3), p=float(2 * stats.norm.sf(abs(b[i] / se[i])))) for i, n in enumerate(names)}
    hyp = {h: dict(term=f'{Dn[0]}x{o}', predicted=SIGN[h], **coef[f'{Dn[0]}x{o}']) for h, o in HYP.items()}
    run = 0
    for r, h in enumerate(sorted(hyp, key=lambda q: hyp[q]['p'])):
        run = max(run, min(1.0, hyp[h]['p'] * (4 - r))); hyp[h]['p_holm'] = round(run, 5)
        hyp[h]['pass'] = bool(run < 0.05 and np.sign(hyp[h]['per100']) == SIGN[h])
    # game-fold CV of the interaction block on residualised data
    inter = [i for i, n in enumerate(names) if 'x' in n]; keep = [i for i in range(len(names)) if i not in inter]
    rng = np.random.default_rng(0); ug = d.gid.unique(); fo = dict(zip(ug, rng.integers(0, 5, len(ug)))); f = d.gid.map(fo).values
    dg = []
    for q in range(5):
        tr, te = f != q, f == q
        r1 = (yr[te] - Xr[te] @ np.linalg.lstsq(Xr[tr], yr[tr], rcond=None)[0]) ** 2
        r0 = (yr[te] - Xr[te][:, keep] @ np.linalg.lstsq(Xr[tr][:, keep], yr[tr], rcond=None)[0]) ** 2
        dg.append(pd.Series(r1 - r0).groupby(d.gid.values[te]).sum())
    pg = pd.concat(dg).values; bs = [pg[rng.integers(0, len(pg), len(pg))].sum() / len(yr) for _ in range(2000)]
    cv = dict(diff_mse=round(float(pg.sum() / len(yr)), 6), ci=np.percentile(bs, [2.5, 97.5]).round(6).tolist(),
              note='negative = interactions predict held-out games better')
    return dict(n=int(len(d)), games=int(d.gid.nunique()), outcome=yname, geometry=geo, outcome_sd=round(float(y.std()), 3),
                hypotheses=hyp, main={n: coef[n] for n in Dn}, interactions={n: coef[n] for n in names if 'x' in n},
                controls={n: coef[n] for n in CTRL}, cv=cv)


def A():
    df = load(); res = {}
    for geo, yn in (('c', 'short'), ('p', 'short'), ('c', 'pts')):
        r = partA(df, geo, yn); res[f'{yn}_{geo}'] = r
        print(f'== {yn}, geometry {geo}: n {r["n"]}, outcome sd {r["outcome_sd"]}')
        for h, v in r['hypotheses'].items():
            print(f'  {h} {v["term"]:22s} pred {v["predicted"]:+d}  {v["per100"]:+6.2f} ({v["se100"]:.2f})  holm p {v["p_holm"]:.3f}  pass {v["pass"]}')
        print('  main', {k: (v['per100'], v['se100']) for k, v in r['main'].items()})
        print('  other interactions p<0.05:', {k: v['per100'] for k, v in r['interactions'].items() if v['p'] < 0.05})
        print('  cv', r['cv'])
    json.dump(res, open(OUT / 'v3_A.json', 'w'), indent=1)


def B():
    df = load(); res = {}
    d = df[df.depth_c.notna()].reset_index(drop=True)
    names = O + CTRL
    X = np.column_stack([z(d, c).values for c in names] + [((d.period == p) if p < 5 else (d.period >= 5)).astype(float).values for p in (2, 3, 4, 5)])
    G = fe_codes(d, ['ds', 'dteam'])
    for tgt in ('depth_c', 'attach_c', 'tag_c'):
        R = demean(np.column_stack([X, d[tgt].values]), G); Xr, yr = R[:, :-1], R[:, -1]
        b, se, e = cluster_ols(Xr, yr, d.gid.values, sum(len(np.unique(g)) for g in G))
        res[tgt] = dict(policy={n: dict(ft_per_sd=round(float(b[i]), 3), se=round(float(se[i]), 3)) for i, n in enumerate(names)}, sd=round(float(d[tgt].std()), 2))
        if tgt == 'depth_c':
            d['res'] = e
    # off-model handlers: residual depth (same big, same team, skills and context removed)
    hg = d.groupby('handler'); n = hg.size()
    sh = (hg.res.sum() / (n + 50)).rename('shrunk_ft')
    gnum = d.gid.str[-5:].astype(int); d['half'] = gnum % 2
    big = n[n >= 100].index
    hh = d[d.handler.isin(big)].groupby(['handler', 'half']).res.mean().unstack()
    rel = float(hh[0].corr(hh[1]))
    names_ = {}
    for v in pickle.load(open(ROOT / 'results/embed/player_games.pkl', 'rb')).values():
        names_.update(v['players'])
    tab = pd.DataFrame({'n': n, 'shrunk_ft': sh}).loc[big].sort_values('shrunk_ft')
    tab['name'] = [names_.get(int(p), str(p)) for p in tab.index]
    res['off_model'] = dict(handlers_100=int(len(big)), split_half_r=round(rel, 3), stable=rel >= 0.5,
                            guarded_higher=tab.head(12)[['name', 'n', 'shrunk_ft']].round(2).to_dict('records'),
                            dropped_deeper=tab.tail(12)[['name', 'n', 'shrunk_ft']].round(2).iloc[::-1].to_dict('records'))
    json.dump(res, open(OUT / 'v3_B.json', 'w'), indent=1)
    for tgt in ('depth_c', 'attach_c', 'tag_c'):
        print(tgt, 'sd', res[tgt]['sd'], {k: (v['ft_per_sd'], v['se']) for k, v in res[tgt]['policy'].items() if k in O + ['spacers', 'sp_three', 'clutch']})
    print(json.dumps(res['off_model'], indent=1))


def _fe_resid(d, X, y, fe):
    G = fe_codes(d, fe); R = demean(np.column_stack([X, y]), G)
    b = np.linalg.lstsq(R[:, :-1], R[:, -1], rcond=None)[0]
    return R[:, -1] - R[:, :-1] @ b


def _per(d):
    return [((d.period == p) if p < 5 else (d.period >= 5)).astype(float).values for p in (2, 3, 4, 5)]


def D_():
    df = load(); df = df[df.depth_c.notna()].reset_index(drop=True)
    own = (df.shooter == df.handler) & df.shot_pts.notna() & (df.short_kind == 'shot')
    df['real'] = np.where(own, df.shot_pts, df.short)
    df['make'] = np.where(own, df.shot_pts - df.shot_xpts, np.nan)
    df['half'] = df.gid.str[-5:].astype(int) % 2
    n = df.groupby('handler').size(); H_ = n[n >= 100].index
    zc = lambda d, cols: [z(d, c).values for c in cols]

    def measures(d):
        Xd = np.column_stack(zc(d, O + CTRL) + _per(d))
        resp = pd.Series(_fe_resid(d, Xd, d.depth_c.values, ['ds', 'dteam']), index=d.index).groupby(d.handler).mean()
        out = {'respect': resp}
        for yn in ('real', 'short'):
            dd = d[d[yn].notna()]
            Xv = np.column_stack(zc(dd, ['depth_c', 'attach_c', 'tag_c'] + O + CTRL) + _per(dd))
            out['prod' if yn == 'real' else 'create'] = pd.Series(_fe_resid(dd, Xv, dd[yn].values, ['dh', 'ds', 'screener', 'dtg']),
                                                                    index=dd.index).groupby(dd.handler).mean()
        out['make'] = d.groupby('handler').make.mean()
        return out
    M = [measures(df[df.half == h].reset_index(drop=True)) for h in (0, 1)]
    rng = np.random.default_rng(0)

    def cross(a, b):
        idx = [p for p in H_ if all(p in M[h][k].index and np.isfinite(M[h][k][p]) for h in (0, 1) for k in (a, b))]
        x0, y1 = M[0][a][idx].values, M[1][b][idx].values; x1, y0 = M[1][a][idx].values, M[0][b][idx].values
        f = lambda s: (stats.spearmanr(x0[s], y1[s])[0] + stats.spearmanr(x1[s], y0[s])[0]) / 2
        bs = [f(rng.integers(0, len(idx), len(idx))) for _ in range(2000)]
        return dict(handlers=len(idx), rho=round(float(f(np.arange(len(idx)))), 3), ci=np.percentile(bs, [2.5, 97.5]).round(3).tolist())
    res = dict(primary_respect_vs_production=cross('respect', 'prod'), respect_vs_creation=cross('respect', 'create'),
               respect_vs_shotmaking=cross('respect', 'make'))
    for k in ('respect', 'prod', 'create', 'make'):
        idx = [p for p in H_ if all(p in M[h][k].index and np.isfinite(M[h][k][p]) for h in (0, 1))]
        res[f'split_half_{k}'] = round(float(np.corrcoef(M[0][k][idx], M[1][k][idx])[0, 1]), 3)
    # full-data list
    full = df.copy()
    Xd = np.column_stack(zc(full, O + CTRL) + _per(full))
    full['rd'] = _fe_resid(full, Xd, full.depth_c.values, ['ds', 'dteam'])
    dd = full[full.real.notna()].copy()
    Xv = np.column_stack(zc(dd, ['depth_c', 'attach_c', 'tag_c'] + O + CTRL) + _per(dd))
    dd['rp'] = _fe_resid(dd, Xv, dd.real.values, ['dh', 'ds', 'screener', 'dtg'])
    g1, g2 = full.groupby('handler').rd, dd.groupby('handler').rp
    T_ = pd.DataFrame({'n': n, 'respect_ft': g1.sum() / (g1.size() + 50), 'prod_per100': 100 * g2.sum() / (g2.size() + 100)}).loc[H_]
    names_ = {}
    for v in pickle.load(open(ROOT / 'results/embed/player_games.pkl', 'rb')).values():
        names_.update(v['players'])
    T_['name'] = [names_.get(int(p), str(p)) for p in T_.index]
    q = T_.respect_ft.quantile([0.25, 0.75]).values
    res['list_shown'] = res['split_half_prod'] >= 0.2
    res['dared_and_overproducing'] = T_[T_.respect_ft >= q[1]].sort_values('prod_per100', ascending=False).head(8).round(2).to_dict('records')
    res['respected_and_underproducing'] = T_[T_.respect_ft <= q[0]].sort_values('prod_per100').head(8).round(2).to_dict('records')
    res['dared_and_underproducing'] = T_[T_.respect_ft >= q[1]].sort_values('prod_per100').head(8).round(2).to_dict('records')
    res['respected_and_overproducing'] = T_[T_.respect_ft <= q[0]].sort_values('prod_per100', ascending=False).head(8).round(2).to_dict('records')
    json.dump(res, open(OUT / 'v3_D.json', 'w'), indent=1); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    {'checks': checks, 'A': A, 'B': B, 'D': D_}[sys.argv[1]]()
