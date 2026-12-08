"""PNR_COVERAGE.md v2: continuous early coverage geometry x continuous offensive skills (incl. passing).

  python pnr_cov2.py run    2025-26 screens -> results/pnr_cov/v2_2526.json (+ frozen standardisation v2_scale.json)
"""
import json, pickle, sys
import numpy as np
import pandas as pd
from scipy import stats

from masked_paths import ROOT
import pnr_cov as v1

OUT = ROOT / 'results/pnr_cov'
D = ['depth', 'attach', 'tag']
O = ['h_three', 'h_fta', 'h_ast', 's_pop', 's_ast']
HYP = {'H1': ('depth', 'h_three', +1), 'H2': ('depth', 'h_fta', -1), 'H3': ('depth', 'h_ast', -1), 'H4': ('depth', 's_pop', +1)}


def skills(gl, start):
    g = gl[(gl.game_date < start) & (gl.game_date >= str(pd.Timestamp(start) - pd.Timedelta(days=365))[:10]) & (gl.playoff == 0)]
    t = g.groupby('player_id')[['min', 'fg3a', 'fg3m', 'fta', 'ast']].sum()
    lg = t.fg3m.sum() / t.fg3a.sum(); t = t[t['min'] >= 500]; m = t['min']
    return pd.DataFrame({'three': 36 * t.fg3a / m * (t.fg3m + 150 * lg) / (t.fg3a + 150), 'fta': 36 * t.fta / m,
                         'ast': 36 * t.ast / m, 'fg3a': 36 * t.fg3a / m})


def frame(start):
    df, gl = v1.load()
    geo = pd.read_parquet(OUT / 'geom.parquet').drop_duplicates(['gid', 'k', 't'])
    df = df.drop_duplicates(['gid', 'k', 't']).merge(geo, on=['gid', 'k', 't'], how='inner')
    S = skills(gl, start); lgm = S.mean()
    for col, who, f in (('h_three', 'handler', 'three'), ('h_fta', 'handler', 'fta'), ('h_ast', 'handler', 'ast'),
                        ('s_pop', 'screener', 'fg3a'), ('s_ast', 'screener', 'ast')):
        df[col] = df[who].map(S[f].to_dict()).fillna(lgm[f])
    df['h_known'] = df.handler.isin(S.index); df['s_known'] = df.screener.isin(S.index)
    df['depth'], df['attach'] = df.ds_depth, df.dh_gap
    df['h_speed0'] = df.h_speed0.clip(upper=30)
    for c in ('h_rim0', 'h_speed0', 'shot_clock'):
        df[c] = df[c].fillna(df[c].median())
    return df


def design(df, scale, levels=None):
    Z = {c: (df[c].values - scale[c][0]) / scale[c][1] for c in D + O}
    cols, names = [], []
    for d in D:
        cols.append(Z[d]); names.append(d)
    for d in D:
        for o in O:
            cols.append(Z[d] * Z[o]); names.append(f'{d}x{o}')
    for c in ('h_rim0', 'h_speed0', 'shot_clock'):
        cols.append((df[c].values - scale[c][0]) / scale[c][1]); names.append(c)
    for p in (2, 3, 4, 5):
        cols.append((df.period.values >= p if p == 5 else df.period.values == p).astype(float)); names.append(f'period{p}')
    X = np.column_stack(cols)
    levels = levels or {c: sorted(df[c].unique())[1:] for c in ('handler', 'screener', 'oteam', 'dteam')}
    blocks = [X]
    for c, lv in levels.items():
        idx = {v: k for k, v in enumerate(lv)}; j = np.array([idx.get(v, -1) for v in df[c]])
        B = np.zeros((len(df), len(lv)), np.float32); ok = j >= 0; B[np.flatnonzero(ok), j[ok]] = 1; blocks.append(B)
    return np.hstack([np.ones((len(df), 1)), *blocks]).astype(np.float64), ['const'] + names, levels


def ols_cluster(X, y, g):
    XtX_inv = np.linalg.pinv(X.T @ X); b = XtX_inv @ (X.T @ y); e = y - X @ b
    ug, gi = np.unique(g, return_inverse=True)
    Sg = np.zeros((len(ug), X.shape[1]))
    np.add.at(Sg, gi, X * e[:, None])
    G, n, k = len(ug), len(y), np.linalg.matrix_rank(X)
    V = XtX_inv @ (Sg.T @ Sg) @ XtX_inv * G / (G - 1) * (n - 1) / (n - k)
    return b, np.sqrt(np.diag(V)), G


def run():
    df = frame('2026-01-19')
    scale = {c: [float(df[c].mean()), float(df[c].std())] for c in D + O + ['h_rim0', 'h_speed0', 'shot_clock']}
    OUT.mkdir(parents=True, exist_ok=True); json.dump(scale, open(OUT / 'v2_scale.json', 'w'), indent=1)
    X, names, levels = design(df, scale); y = df.pts.values.astype(float)
    b, se, G = ols_cluster(X, y, df.gid.values)
    k = len(names); coef = {n: dict(per100=round(100 * b[i], 3), se100=round(100 * se[i], 3), p=float(2 * stats.norm.sf(abs(b[i] / se[i]))))
                            for i, n in enumerate(names) if n != 'const' and i < k}
    hyp = {}
    for h, (d, o, sgn) in HYP.items():
        c = coef[f'{d}x{o}']; hyp[h] = dict(term=f'{d}x{o}', predicted=sgn, **c)
    order = sorted(hyp, key=lambda h: hyp[h]['p']); run_max = 0
    for r, h in enumerate(order):
        run_max = max(run_max, min(1.0, hyp[h]['p'] * (4 - r))); hyp[h]['p_holm'] = round(run_max, 5)
        hyp[h]['pass'] = run_max < 0.05 and np.sign(hyp[h]['per100']) == hyp[h]['predicted']
    # game-fold CV: held-out squared error with vs without the 15 interactions
    rng = np.random.default_rng(0); ug = np.unique(df.gid.values); fold_of = dict(zip(ug, rng.integers(0, 5, len(ug))))
    f = df.gid.map(fold_of).values; inter = [i for i, n in enumerate(names) if 'x' in n and n.split('x')[0] in D]
    keep = [i for i in range(X.shape[1]) if i not in inter]
    sse = np.zeros((5, 2)); per_game = []
    for q in range(5):
        tr, te = f != q, f == q
        for j, cols in enumerate((list(range(X.shape[1])), keep)):
            bb = np.linalg.lstsq(X[tr][:, cols], y[tr], rcond=None)[0]; r = (y[te] - X[te][:, cols] @ bb) ** 2
            sse[q, j] = r.sum()
            if j == 0:
                r_full = r
            else:
                per_game.append(pd.DataFrame({'g': df.gid.values[te], 'd': r_full - r}).groupby('g').d.sum())
    pg = pd.concat(per_game).values; bs = [pg[rng.integers(0, len(pg), len(pg))].sum() / len(y) for _ in range(2000)]
    cv = dict(mse_with=round(float(sse[:, 0].sum() / len(y)), 5), mse_without=round(float(sse[:, 1].sum() / len(y)), 5),
              diff=round(float(pg.sum() / len(y)), 6), diff_ci=np.percentile(bs, [2.5, 97.5]).round(6).tolist())
    res = dict(n=int(len(df)), games=int(G), handlers_known=round(float(df.h_known.mean()), 3), screeners_known=round(float(df.s_known.mean()), 3),
               hypotheses=hyp, interactions={n: coef[n] for n in names if 'x' in n and n.split('x')[0] in D},
               main={n: coef[n] for n in D}, cv=cv, scale=scale)
    json.dump(res, open(OUT / 'v2_2526.json', 'w'), indent=1)
    print(json.dumps({k: res[k] for k in ('n', 'games', 'handlers_known', 'screeners_known', 'hypotheses', 'main', 'cv')}, indent=1))
    print('all interactions (points per 100 screens per SD x SD):')
    for n, c in res['interactions'].items():
        print(f'  {n:16s} {c["per100"]:+7.2f}  se {c["se100"]:.2f}  p {c["p"]:.3f}')


if __name__ == '__main__':
    {'run': run}[sys.argv[1]]()
