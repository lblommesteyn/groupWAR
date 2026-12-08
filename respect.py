"""RESPECT.md: does how a player is guarded (residual coverage depth / attachment) predict his later shooting beyond
his box-score shooting?      python respect.py   -> results/pnr_cov/respect.json
"""
import json
import numpy as np
import pandas as pd

from masked_paths import ROOT
import pnr_cov3 as c3

OUT = ROOT / 'results/pnr_cov'
INFO0, INFO1, OUT0 = '2026-01-19', '2026-03-31', '2026-04-01'


def respect(df, target):
    X = np.column_stack([c3.z(df, c).values for c in c3.O + c3.CTRL] + c3._per(df))
    r = pd.Series(c3._fe_resid(df, X, df[target].values, ['ds', 'dteam']), index=df.index)
    g = r.groupby(df.handler)
    return g.sum() / (g.size() + 50), g.size()


def box(gl, lo, hi, playoffs):
    g = gl[(gl.game_date >= lo) & (gl.game_date <= hi)]
    if not playoffs:
        g = g[g.playoff == 0]
    return g.groupby('player_id')[['min', 'fg3a', 'fg3m', 'fta', 'ftm']].sum()


def fit(df, cols, w, y):
    X = np.column_stack([np.ones(len(df))] + [df[c].values for c in cols]); W = np.sqrt(w)
    return np.linalg.lstsq(X * W[:, None], y * W, rcond=None)[0], X


def test(d, resp_col, ycol, wcol, base):
    rng = np.random.default_rng(0)
    cols = base + [resp_col]
    b, _ = fit(d, cols, d[wcol].values, d[ycol].values)
    bs = []
    for _ in range(2000):
        s = d.iloc[rng.integers(0, len(d), len(d))]
        bs.append(fit(s, cols, s[wcol].values, s[ycol].values)[0][-1])

    def loo(cs):
        e = []
        for i in range(len(d)):
            m = np.ones(len(d), bool); m[i] = False
            bb, X = fit(d[m], cs, d[wcol].values[m], d[ycol].values[m])
            Xi = np.r_[1.0, d[cs].values[i]]
            e.append(d[wcol].values[i] * (d[ycol].values[i] - Xi @ bb) ** 2)
        return np.array(e)
    e0, e1 = loo(base), loo(cols); dd = e1 - e0
    gb = [dd[rng.integers(0, len(dd), len(dd))].sum() / d[wcol].sum() for _ in range(2000)]
    sd = float(d[resp_col].std())
    return dict(players=int(len(d)), coef=float(b[-1]), coef_ci=np.percentile(bs, [2.5, 97.5]).tolist(),
                per_sd_respect_pct_points=round(100 * b[-1] * sd, 3), respect_sd=round(sd, 3),
                loo_gain=float(dd.sum() / d[wcol].sum()), loo_gain_ci=np.percentile(gb, [2.5, 97.5]).tolist(),
                note='loo_gain < 0 = respect improves held-out prediction')


def main():
    df = c3.load()
    info = df[(df.date >= INFO0) & (df.date <= INFO1) & df.gid.str.startswith('002') & df.depth_c.notna()].reset_index(drop=True)
    rd, n = respect(info, 'depth_c'); ra, _ = respect(info, 'attach_c')
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet'); gl = gl[gl.game_date < '2026-11-27']
    pre = box(gl, '2025-03-31', INFO1, False)
    lg3 = pre.fg3m.sum() / pre.fg3a.sum(); lgft = pre.ftm.sum() / pre.fta.sum()
    P = pd.DataFrame({'n_screens': n, 'resp_depth': rd, 'resp_attach': ra})
    P = P[P.n_screens >= 50]
    P['b3'] = P.index.map(((pre.fg3m + 150 * lg3) / (pre.fg3a + 150)).to_dict())
    P['b3a36'] = P.index.map((36 * pre.fg3a / pre['min'].clip(lower=1)).to_dict())
    P['bft'] = P.index.map(((pre.ftm + 50 * lgft) / (pre.fta + 50)).to_dict())
    P = P.dropna()
    res = {}
    for tag, po in (('all_games', True), ('regular_playin', False)):
        post = box(gl, OUT0, '2026-06-30', po)
        Q = P.copy(); Q['y3'] = Q.index.map((post.fg3m / post.fg3a.replace(0, np.nan)).to_dict()); Q['w3'] = Q.index.map(post.fg3a.to_dict())
        Q = Q[Q.w3 >= 50].dropna()
        base = ['b3', 'b3a36', 'bft']
        res[tag] = {'depth': test(Q, 'resp_depth', 'y3', 'w3', base)}
        if tag == 'all_games':
            res[tag]['attach'] = test(Q, 'resp_attach', 'y3', 'w3', base)
    # tracked pull-up threes after the cutoff: made - xFG
    sh = pd.read_json(ROOT / 'results/embed/shots_xfg.jsonl', lines=True)
    sh = sh[(sh.date >= OUT0) & sh.three & (sh.touch_s >= 1.2)]
    sh['x'] = sh.xb.fillna(sh.xa); sh['m'] = sh.made.astype(float) - sh.x
    g = sh.groupby('shooter')
    Q = P.copy(); Q['ypu'] = Q.index.map(g.m.mean().to_dict()); Q['wpu'] = Q.index.map(g.size().to_dict())
    Q = Q[Q.wpu >= 30].dropna()
    res['pullup_made_minus_xfg'] = {'depth': test(Q, 'resp_depth', 'ypu', 'wpu', ['b3', 'b3a36', 'bft'])}
    res['primary_pass'] = res['all_games']['depth']['coef_ci'][1] < 0
    json.dump(res, open(OUT / 'respect.json', 'w'), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))



def test2():
    df = c3.load()
    info = df[(df.date >= INFO0) & (df.date <= '2026-04-12') & df.gid.str.startswith('002') & df.depth_c.notna()].reset_index(drop=True)
    rd, n = respect(info, 'depth_c'); ra, _ = respect(info, 'attach_c')
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet'); gl = gl[gl.game_date < '2026-11-27']
    pre = box(gl, '2025-10-01', '2026-04-12', False)
    lg3 = pre.fg3m.sum() / pre.fg3a.sum(); lgft = pre.ftm.sum() / pre.fta.sum()
    P = pd.DataFrame({'n_screens': n, 'resp_depth': rd, 'resp_attach': ra}); P = P[P.n_screens >= 50]
    P['b3'] = P.index.map(((pre.fg3m + 150 * lg3) / (pre.fg3a + 150)).to_dict())
    P['b3a36'] = P.index.map((36 * pre.fg3a / pre['min'].clip(lower=1)).to_dict())
    P['bft'] = P.index.map(((pre.ftm + 50 * lgft) / (pre.fta + 50)).to_dict())
    post = box(gl, '2026-10-20', '2026-11-26', True)
    P['y3'] = P.index.map((post.fg3m / post.fg3a.replace(0, np.nan)).to_dict()); P['w3'] = P.index.map(post.fg3a.to_dict())
    Q = P[P.w3 >= 40].dropna()
    base = ['b3', 'b3a36', 'bft']
    res = {'depth': test(Q, 'resp_depth', 'y3', 'w3', base), 'attach': test(Q, 'resp_attach', 'y3', 'w3', base)}
    res['primary_pass'] = res['depth']['coef_ci'][1] < 0
    json.dump(res, open(OUT / 'respect_test2.json', 'w'), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    import sys
    (test2 if sys.argv[1:] == ['test2'] else main)()
