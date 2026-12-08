"""STABILIZE.md: early-window tracked shot quality vs box results for rest-of-season efficiency (players, teams).
  python stabilize.py      -> results/stabilize/summary.json
"""
import json
import numpy as np
import pandas as pd

from masked_paths import ROOT

OUT = ROOT / 'results/stabilize'
END = '2026-04-12'


def load():
    sh = pd.read_json(ROOT / 'results/embed/shots_xfg.jsonl', lines=True, dtype={'game_id': str})
    sh['v'] = np.where(sh.three, 3, 2); sh['x_trk'] = sh.xb.fillna(sh.xa)
    sh['e_trk'] = sh.x_trk * sh.v; sh['e_loc'] = sh.xa * sh.v; sh['p'] = sh.made * sh.v
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet')
    gl['game_id'] = gl.game_id.astype(str).str.zfill(10); gl['game_date'] = gl.game_date.astype(str).str[:10]
    gl = gl[(gl.game_date >= '2025-10-01') & (gl.game_date <= END) & (gl.playoff == 0)]
    team = dict(zip(zip(gl.game_id, gl.player_id.astype(int)), gl.team_id.astype(int)))
    sh['team'] = [team.get((g, int(p))) for g, p in zip(sh.game_id, sh.shooter)]
    sh = sh[sh.game_id.str.startswith('002') & sh.team.notna()]
    return sh, gl


def wls_loo(X, y, w):
    X = np.column_stack([np.ones(len(y)), X]); e = np.zeros(len(y))
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False; W = np.sqrt(w[m])
        b = np.linalg.lstsq(X[m] * W[:, None], y[m] * W, rcond=None)[0]; e[i] = w[i] * (y[i] - X[i] @ b) ** 2
    return e


def compare(e_new, e_old, w, seed=0):
    rng = np.random.default_rng(seed); d = e_new - e_old
    bs = [d[k].sum() / w[k].sum() for k in (rng.integers(0, len(d), len(d)) for _ in range(2000))]
    return dict(mse_old=float(e_old.sum() / w.sum()), mse_new=float(e_new.sum() / w.sum()), diff=float(d.sum() / w.sum()),
                ci=np.percentile(bs, [2.5, 97.5]).tolist(), rel=float(d.sum() / e_old.sum()))


def players(sh, gl, N, prior=False):
    pg = sh.groupby(['shooter', 'game_id']).agg(date=('date', 'first'), e_trk=('e_trk', 'sum'), e_loc=('e_loc', 'sum'), n=('v', 'size')).reset_index()
    rows = []
    for p, g in pg.sort_values('date').groupby('shooter'):
        if len(g) < N:
            continue
        early = g.iloc[:N]; cut = str(early.date.iloc[-1])[:10]
        b = gl[gl.player_id == p]
        be = b[b.game_id.isin(early.game_id)]; br = b[b.game_date > cut]
        if be.fga.sum() < 100 or br.fga.sum() < 100:
            continue
        efg = lambda d: (d.fgm.sum() + 0.5 * d.fg3m.sum()) / d.fga.sum()
        fga = be.fga.sum(); xt = early.e_trk.sum() / 2 / early.n.sum(); xl = early.e_loc.sum() / 2 / early.n.sum()
        r = dict(p=p, y=efg(br), w=br.fga.sum(), efg=efg(be), s3=be.fg3a.sum() / fga, ftr=be.fta.sum() / fga,
                 xt=xt, mt=efg(be) - xt, xl=xl, ml=efg(be) - xl)
        if prior:
            bp = b[(b.game_date <= cut)]; r.update(p_efg=efg(bp), p_s3=bp.fg3a.sum() / bp.fga.sum(), p_ftr=bp.fta.sum() / bp.fga.sum())
        rows.append(r)
    d = pd.DataFrame(rows); y, w = d.y.values, d.w.values.astype(float)
    base = ['efg', 's3', 'ftr'] + (['p_efg', 'p_s3', 'p_ftr'] if prior else [])
    E = {k: wls_loo(d[base + extra].values, y, w) for k, extra in (('B0', []), ('B1', ['xl', 'ml']), ('B2', ['xt', 'mt']))}
    return dict(players=int(len(d)), B2_vs_B0=compare(E['B2'], E['B0'], w), B1_vs_B0=compare(E['B1'], E['B0'], w),
                B2_vs_B1=compare(E['B2'], E['B1'], w))


def teams(sh, gl, N):
    tg = gl.groupby(['game_id', 'team_id']).agg(date=('game_date', 'first'), pts=('pts', 'sum'), fga=('fga', 'sum'), fta=('fta', 'sum'),
                                                ftm=('ftm', 'sum'), oreb=('oreb', 'sum'), tov=('tov', 'sum')).reset_index()
    tg['poss'] = tg.fga + 0.44 * tg.fta - tg.oreb + tg.tov
    ex = sh.groupby(['game_id', 'team']).agg(e_trk=('e_trk', 'sum'), e_loc=('e_loc', 'sum')).reset_index().rename(columns={'team': 'team_id'})
    tg = tg.merge(ex, on=['game_id', 'team_id'], how='left')
    opp = tg[['game_id', 'team_id', 'pts', 'poss', 'ftm', 'e_trk', 'e_loc']].rename(columns=lambda c: c if c == 'game_id' else 'o_' + c)
    tg = tg.merge(opp, on='game_id'); tg = tg[tg.team_id != tg.o_team_id]
    tg['P'] = (tg.poss + tg.o_poss) / 2
    rows = []
    for t, g in tg.sort_values('date').groupby('team_id'):
        tr = g[g.e_trk.notna() & g.o_e_trk.notna()]
        if len(tr) < N:
            continue
        early = tr.iloc[:N]; rest = g[g.date > early.date.iloc[-1]]
        P = early.P.sum()
        rows.append(dict(t=t, y=100 * (rest.pts.sum() - rest.o_pts.sum()) / rest.P.sum(), w=1.0,
                         act=100 * (early.pts.sum() - early.o_pts.sum()) / P,
                         xt=100 * ((early.e_trk + early.ftm).sum() - (early.o_e_trk + early.o_ftm).sum()) / P,
                         xl=100 * ((early.e_loc + early.ftm).sum() - (early.o_e_loc + early.o_ftm).sum()) / P, rest_games=len(rest)))
    d = pd.DataFrame(rows); y, w = d.y.values, d.w.values
    E = {k: wls_loo(d[c].values, y, w) for k, c in (('T0', ['act']), ('T1', ['xl']), ('T2', ['xt']), ('T02', ['act', 'xt']))}
    return dict(teams=int(len(d)), median_rest_games=float(d.rest_games.median()), T2_vs_T0=compare(E['T2'], E['T0'], w),
                T2_vs_T1=compare(E['T2'], E['T1'], w), T02_vs_T0=compare(E['T02'], E['T0'], w),
                corr_rest={k: round(float(np.corrcoef(d[k], d.y)[0, 1]), 3) for k in ('act', 'xl', 'xt')})


def main():
    sh, gl = load(); res = {'players': {}, 'teams': {}}
    for N in (15, 5, 10, 25):
        res['players'][f'N{N}'] = players(sh, gl, N)
    res['players']['N15_with_prior'] = players(sh, gl, 15, prior=True)
    for N in (10, 15, 20):
        res['teams'][f'N{N}'] = teams(sh, gl, N)
    res['primary_player_pass'] = res['players']['N15']['B2_vs_B0']['ci'][1] < 0
    res['primary_team_pass'] = res['teams']['N10']['T2_vs_T0']['ci'][1] < 0
    OUT.mkdir(parents=True, exist_ok=True); json.dump(res, open(OUT / 'summary.json', 'w'), indent=1)
    for k, v in res['players'].items():
        print('players', k, v['players'], {m: (round(1e4 * v[m]['diff'], 2), [round(1e4 * c, 2) for c in v[m]['ci']], f"{100 * v[m]['rel']:.1f}%") for m in ('B2_vs_B0', 'B1_vs_B0', 'B2_vs_B1')})
    for k, v in res['teams'].items():
        print('teams', k, v['teams'], v['median_rest_games'], v['corr_rest'], {m: (round(v[m]['diff'], 2), [round(c, 2) for c in v[m]['ci']], f"{100 * v[m]['rel']:.1f}%") for m in ('T2_vs_T0', 'T2_vs_T1', 'T02_vs_T0')})
    print('primary player pass', res['primary_player_pass'], 'team pass', res['primary_team_pass'])


if __name__ == '__main__':
    main()
