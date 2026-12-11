"""SCHEME_SEASON.md Part A: how much of each tracking trait is the team's scheme.
  python scheme_share.py   -> results/scheme/partA.json
"""
import json
import numpy as np
import pandas as pd
from masked_paths import ROOT

TRK = ['cut_dq', 'gravity', 'shot_dq', 'pass_dq', 'respect']
OUT = ROOT / 'results/scheme'; OUT.mkdir(parents=True, exist_ok=True)
WIN = {2026: ('2026-01-01', '2026-06-30'), 2027: ('2026-10-20', '2026-11-26')}


def teams(gl, lo, hi):
    g = gl[(gl.game_date >= lo) & (gl.game_date <= hi)]
    m = g.groupby(['player_id', 'team_id'])['min'].sum().reset_index().sort_values('min', ascending=False).drop_duplicates('player_id')
    return dict(zip(m.player_id.astype(int), m.team_id.astype(int)))


def icc1(v, t):
    d = pd.DataFrame({'v': v, 't': t}).dropna(); g = d.groupby('t').v; k = g.size()
    n0 = (len(d) - (k ** 2).sum() / len(d)) / (len(k) - 1)
    msb = (k * (g.mean() - d.v.mean()) ** 2).sum() / (len(k) - 1); msw = ((d.v - g.transform('mean')) ** 2).sum() / (len(d) - len(k))
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def main():
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet'); gl['game_date'] = gl.game_date.astype(str).str[:10]
    T = {s: teams(gl, *w) for s, w in WIN.items()}
    A = pd.read_parquet(ROOT / 'results/floor_ceiling/tracking_traits.parquet'); B = pd.read_parquet(ROOT / 'results/floor_ceiling/tracking_traits_2627.parquet')
    A.index = A.index.astype(int); B.index = B.index.astype(int); rng = np.random.default_rng(0); res = {'A1': {}, 'A2': {}, 'A3': {}}
    for t in TRK:
        j = pd.concat([A[t], B[t]], axis=1, keys=['a', 'b']).dropna()
        j['t26'] = [T[2026].get(p) for p in j.index]; j['t27'] = [T[2027].get(p) for p in j.index]; j = j.dropna()
        mv = (j.t26 != j.t27).values; x, y = j.a.values, j.b.values
        r = lambda m: np.corrcoef(x[m], y[m])[0, 1]
        st, mo = np.flatnonzero(~mv), np.flatnonzero(mv)
        bs = np.array([r(rng.choice(st, len(st))) - r(rng.choice(mo, len(mo))) for _ in range(2000)])
        res['A1'][t] = dict(stayers=int(len(st)), movers=int(len(mo)), r_stay=round(float(r(~mv)), 3), r_move=round(float(r(mv)), 3),
                            diff=round(float(r(~mv) - r(mv)), 3), ci=np.percentile(bs, [2.5, 97.5]).round(3).tolist(), p_le0=float((bs <= 0).mean()))
        # A2: ICC by team, each season, team bootstrap
        a2 = {}
        for s, D, col in ((2026, A, t), (2027, B, t)):
            v = D[col].dropna(); tm = np.array([T[s].get(p) for p in v.index], dtype=object); ok = tm != None
            v, tm = v.values[ok], tm[ok].astype(int); ut = np.unique(tm); est = icc1(v, tm); draws = []
            for _ in range(1000):
                pick = rng.choice(ut, len(ut)); idx = np.concatenate([np.flatnonzero(tm == u) for u in pick])
                lab = np.concatenate([np.full((tm == u).sum(), i) for i, u in enumerate(pick)]); draws.append(icc1(v[idx], lab))
            a2[s] = dict(icc=round(est, 3), ci=np.percentile(draws, [2.5, 97.5]).round(3).tolist(), players=int(len(v)), teams=int(len(ut)))
        res['A2'][t] = a2
        # A3: movers pulled toward new team's 2026-27 mean (others only)
        b_all = B[t].dropna(); bt = pd.Series([T[2027].get(p) for p in b_all.index], index=b_all.index)
        mj = j[mv].copy()
        mj['newm'] = [b_all[(bt == tm) & (b_all.index != p)].mean() for p, tm in zip(mj.index, mj.t27)]; mj = mj.dropna()
        X = np.column_stack([np.ones(len(mj)), mj[['a', 'newm']].values]); ols = lambda X_, y_: np.linalg.lstsq(X_, y_, rcond=None)[0]
        par = ols(X, mj.b.values); bb = []
        for _ in range(2000):
            i = rng.integers(0, len(mj), len(mj)); bb.append(ols(X[i], mj.b.values[i])[2])
        res['A3'][t] = dict(movers=int(len(mj)), own_coef=round(float(par[1]), 3), new_team_coef=round(float(par[2]), 3),
                            ci=np.percentile(bb, [2.5, 97.5]).round(3).tolist())
    ps = sorted(TRK, key=lambda t: res['A1'][t]['p_le0']); run = 0.0
    for i, t in enumerate(ps):
        run = max(run, min(1.0, (len(ps) - i) * res['A1'][t]['p_le0'])); res['A1'][t]['holm_p'] = round(run, 4)
        res['A1'][t]['scheme_dependent'] = bool(res['A1'][t]['ci'][0] > 0 and run < 0.05)
    json.dump(res, open(OUT / 'partA.json', 'w'), indent=1); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
