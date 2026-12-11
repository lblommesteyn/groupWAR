"""SPATIAL.md gates G1 (player-owned) and G2 (worth points) for OFF1, OFF2, DEF1.
  python spatial.py   -> results/spatial/gates.json, traits_{2026,2027}.parquet
"""
import json, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from masked_paths import ROOT
from track_climb import gamelogs, main_team, boot_r

R27 = Path.home() / 'code/court-model-2627'
OUT = ROOT / 'results/spatial'; OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
SPEC = {'OFF1': ('off1.parquet', 'reach', ['rim', 'dball', 'brim', 'sc', 'near'], 2000),
        'OFF2': ('off2.parquet', 'open', ['rim', 'ay', 'prim', 'plen', 'sc'], 150),
        'DEF1': ('cover.parquet', 'cover', ['d_rim', 'd_ball', 'a_rim', 'a_ball', 'on_holder', 'sc'], 2000),
        'OFF1b': ('off1b.parquet', 'reach', ['rim', 'dball', 'brim', 'sc', 'near', 'ddef', 'dball_def'], 2000),   # amendment 1
        'OFF3': ('off3.parquet', 'dreach', ['rim0', 'dball0', 'brim0', 'ddef0', 'sc0'], 300)}
if os.environ.get('SKILLS'):
    SPEC = {k: SPEC[k] for k in os.environ['SKILLS'].split(',')}
TAG = os.environ.get('TAG', '')


def adjust(df, val, feats):
    ug = df.gid.unique(); fo = dict(zip(ug, rng.integers(0, 5, len(ug)))); f = df.gid.map(fo).values; base = np.zeros(len(df))
    for q in range(5):
        tr = np.flatnonzero(f != q); tr = rng.choice(tr, min(len(tr), 1_500_000), replace=False)
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=300).fit(df[feats].values[tr], df[val].values[tr])
        base[f == q] = m.predict(df[feats].values[f == q])
    return df[val].values - base, float(1 - np.var(df[val].values - base) / np.var(df[val].values))


def possessions():
    c = np.load(ROOT / 'results/epv/out3/epv3_cf.npz', allow_pickle=True); v3 = np.load(ROOT / 'results/epv/v3.npz', allow_pickle=True)
    games = [str(x) for x in v3['games']]; ok = c['kind'] != 2; epv = c['epv'].astype(float); yv = c['y'].astype(float)
    a_, b_ = np.polyfit(epv[ok], yv[ok], 1); meta = c['meta']; last = {}
    for i in np.flatnonzero(ok):
        if int(meta[i, 2]) in meta[i, 3:8]:
            last[(games[c['gi'][i]], int(meta[i, 0]))] = (a_ * epv[i] + b_, tuple(int(x) for x in meta[i, 3:8]), tuple(int(x) for x in meta[i, 8:13]), float(yv[i]))
    return last


def main():
    gl = gamelogs(); T1, T2 = main_team(gl, '2026-01-01', '2026-06-30'), main_team(gl, '2026-10-20', '2026-11-26')
    res = {}; games26 = {}
    for name, (f, val, feats, mn) in SPEC.items():
        tr = {}
        for s, root in ((2026, ROOT), (2027, R27)):
            d = pd.read_parquet(root / 'results/scheme' / f); d['player'] = d.player.astype(int); d = d.dropna(subset=feats + [val])
            d['adj'], r2 = adjust(d, val, feats); res[f'{name}_baseline_r2_{s}'] = r2
            g = d.groupby(['player', 'gid']).adj.agg(['sum', 'size']).reset_index()
            tot = g.groupby('player')[['sum', 'size']].sum(); tot = tot[tot['size'] >= mn]
            g['half'] = g.gid.str[-5:].astype(int) % 2; h = g.groupby(['player', 'half'])[['sum', 'size']].sum(); h['m'] = h['sum'] / h['size']
            hh = h.m.unstack().reindex(tot.index).dropna(); res[f'{name}_splithalf_{s}'] = float(hh[0].corr(hh[1]))
            tr[s] = tot['sum'] / tot['size']
            if s == 2026:
                games26[name] = (g.set_index(['player', 'gid'])[['sum', 'size']], tot)
            g[['player', 'gid', 'sum', 'size']].to_parquet(OUT / f'games_{name}_{s}.parquet')   # G3 input (per player-game sums)
        j = pd.concat([tr[2026], tr[2027]], axis=1, keys=['a', 'b']).dropna(); mv = np.array([T1.get(p) != T2.get(p) for p in j.index])
        rs, cis, _ = boot_r(j.a.values[~mv], j.b.values[~mv]); rm, cim, _ = boot_r(j.a.values[mv], j.b.values[mv])
        res[f'{name}_G1'] = dict(split_half_2026=res[f'{name}_splithalf_2026'], r_stayers=rs, r_movers=rm, ci_movers=cim, stayers=int((~mv).sum()), movers=int(mv.sum()),
                                 pass_=bool(res[f'{name}_splithalf_2026'] >= 0.5 and cim[0] > 0 and rm >= rs - 0.3))
        pd.DataFrame({'2026': tr[2026]}).to_parquet(OUT / f'trait_{name}_2026.parquet')
        g26 = gl[(gl.game_date >= '2025-10-01') & (gl.game_date <= '2026-04-15')].groupby('player_id')[['min', 'fga', 'fta', 'tov']].sum()
        g26 = g26[g26['min'] >= 500]; use = 36 * (g26.fga + 0.44 * g26.fta + g26.tov) / g26['min']
        jj = pd.concat([tr[2026], use], axis=1, keys=['t', 'u']).dropna(); res[f'{name}_corr_usage'] = float(jj.t.corr(jj.u))
    # G2: possession outcome
    last = possessions()
    a2 = np.load(ROOT / 'results/next/duncan2_ratings/2026-04-19.npz'); n_ = len(a2['pids']); pid = a2['pids'].astype(int)
    offr, defr = dict(zip(pid, a2['th'][:n_])), dict(zip(pid, a2['th'][n_:]))
    bx = gl[(gl.game_date >= '2025-10-01') & (gl.game_date <= '2026-04-30')].groupby('player_id')[['min', 'fg3a', 'ast', 'fta', 'dreb', 'blk', 'stl']].sum()
    bx = bx[bx['min'] >= 300]; b36 = bx.drop(columns='min').div(bx['min'], axis=0) * 36; bm = b36.mean()
    LK = {}   # speed: plain dicts instead of pandas .loc lookups (same values)
    for name, (G, tot) in games26.items():
        LK[name] = ({p: (a, b) for p, a, b in zip(tot.index, tot['sum'], tot['size'])},
                    {k: (a, b) for k, a, b in zip(G.index, G['sum'], G['size'])})
    b36d = {c: b36[c].to_dict() for c in b36.columns}
    def loo(name, p, gg):
        T_, G_ = LK[name]
        if p not in T_:
            return 0.0
        s_, n_ = T_[p]
        if (p, gg) in G_:
            a, b = G_[(p, gg)]; s_, n_ = s_ - a, n_ - b
        return s_ / n_ if n_ >= 0.5 * SPEC[name][3] else 0.0
    rows = []
    for (gg, k), (v, off, de, pts) in last.items():
        r = dict(gid=gg, y=v, pts=pts, off=sum(offr.get(p, 0.0) for p in off), deff=sum(defr.get(p, 0.0) for p in de))
        for c in ('fg3a', 'ast', 'fta'):
            r[c] = sum(b36d[c].get(p, bm[c]) for p in off)
        for c in ('dreb', 'blk', 'stl'):
            r[c] = sum(b36d[c].get(p, bm[c]) for p in de)
        for name in SPEC:
            r[name] = sum(loo(name, p, gg) for p in (de if name.startswith('DEF') else off))
        rows.append(r)
    P = pd.DataFrame(rows); P.to_parquet(OUT / f'possessions_2026{TAG}.parquet'); cl = P.groupby('gid').indices; ks = list(cl)
    for name in SPEC:
        ctrl = ['off', 'deff'] + (['dreb', 'blk', 'stl'] if name.startswith('DEF') else ['fg3a', 'ast', 'fta']); cols = [name] + ctrl
        Z = (P[cols] - P[cols].mean()) / P[cols].std(); M = np.column_stack([np.ones(len(P)), Z.values]); est = np.linalg.lstsq(M, P.y.values, rcond=None)[0]
        bs = [np.linalg.lstsq(M[i], P.y.values[i], rcond=None)[0][1] for i in (np.concatenate([cl[ks[j]] for j in rng.integers(0, len(ks), len(ks))]) for _ in range(500))]
        ci = np.percentile(bs, [2.5, 97.5]).round(5).tolist()
        res[f'{name}_G2'] = dict(coef_pts_per_poss_per_sd=float(est[1]), ci=ci, possessions=int(len(P)),
                                 pass_=bool(ci[1] < 0) if name.startswith('DEF') else bool(ci[0] > 0))
        # G2b (secondary, added before computing): actual possession points instead of EPV
        est2 = np.linalg.lstsq(M, P.pts.values, rcond=None)[0]
        bs2 = [np.linalg.lstsq(M[i], P.pts.values[i], rcond=None)[0][1] for i in (np.concatenate([cl[ks[j]] for j in rng.integers(0, len(ks), len(ks))]) for _ in range(500))]
        res[f'{name}_G2b_points'] = dict(coef_pts_per_poss_per_sd=float(est2[1]), ci=np.percentile(bs2, [2.5, 97.5]).round(5).tolist())
    json.dump(res, open(OUT / f'gates{TAG}.json', 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k.endswith(('G1', 'G2', 'points'))}, indent=1, default=float))


if __name__ == '__main__':
    main()
