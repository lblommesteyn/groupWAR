"""IGGY playing-time upgrades. Protocol (fixed before results): IGGY_PT.md. Harness, data and scoring as
avail_bench.py (AVAIL_BENCH.md); new arms L3 (= L2 + F1-F4) and L2 + each group.
  python avail_pt.py     (PC: start rates need the stint files)  -> results/avail_pt/avail_pt.json
"""
import json
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression

import avail_bench as ab
import iggy_minutes as ig
import injuries as inj
from masked_paths import ROOT

OUT = ROOT / 'results/avail_pt'


def darko_rating(D):
    H = json.loads((ROOT / 'results/benchmarks/darko_history.json').read_text())
    DK = {int(p): (np.array(h['date'], dtype='datetime64[D]'), np.array([np.nan if x is None else x for x in h['dpm']], float))
          for p, h in H.items() if h and h.get('date')}
    r = np.full(len(D), -1.0)
    for i, (p, d) in enumerate(zip(D.pid.values, D.d.values.astype('datetime64[D]'))):
        h = DK.get(int(p))
        if h is None:
            continue
        k = np.searchsorted(h[0], d) - 1
        while k >= 0 and np.isnan(h[1][k]):
            k -= 1
        if k >= 0:
            r[i] = h[1][k]
    return r


def pt_features(D, gl, rating):
    """F1-F4 (IGGY_PT.md), all from information before the game (F4 from pregame shares and ratings)."""
    D = D.copy(); n = len(D)
    since, ablen, rest_sh, rest_n = np.zeros(n), np.zeros(n), np.full(n, np.nan), np.zeros(n)
    # team back-to-back flag
    tg = D[['team', 'gid', 'd']].drop_duplicates().sort_values(['team', 'd'])
    tg['b2b'] = (tg.groupby('team').d.diff().dt.days == 1).astype(float)
    D = D.merge(tg[['team', 'gid', 'b2b']], on=['team', 'gid'], how='left')
    for (t, p), g in D.sort_values('d').groupby(['team', 'pid'], sort=False):
        ix = g.index.values; pl = g.played.values; b2 = g.b2b.values; rot = g.rot.values; dd = g.d.values
        s_, ab_, cur_ab = 0, 0, 0
        hist = []
        for k in range(len(ix)):
            since[ix[k]] = min(s_, 5); ablen[ix[k]] = min(ab_, 20)
            past = [x for (d0, x) in hist if (dd[k] - d0) / np.timedelta64(1, 'D') <= 365]
            if past:
                rest_sh[ix[k]] = float(np.mean(past)); rest_n[ix[k]] = len(past)
            if pl[k]:
                if cur_ab:
                    ab_, s_, cur_ab = cur_ab, 0, 0
                s_ += 1
            else:
                cur_ab += 1
            if b2[k] == 1 and rot[k]:
                hist.append((dd[k], float(not pl[k])))
    D['ret_since'] = since; D['ret_len'] = ablen
    D['rest_share'] = np.nan_to_num(rest_sh, nan=0.0); D['rest_n'] = rest_n
    # F2: fouls per 36 over previous 40 games
    g2 = gl.sort_values('d'); pf36 = {}
    for p, h in g2.groupby('player_id'):
        c = np.vstack([np.zeros((1, 2)), np.cumsum(h[['min', 'pf']].values.astype(float), 0)]); pf36[p] = (h.d.values, c)
    tot = g2[['min', 'pf']].sum(); lg = 36 * tot.pf / tot['min']
    v = np.full(n, lg)
    for i, (p, d) in enumerate(zip(D.pid.values, D.d.values)):
        if p in pf36:
            ds, c = pf36[p]; k = np.searchsorted(ds, d); s_ = c[k] - c[max(0, k - 40)]
            if s_[0] >= 100:
                v[i] = 36 * s_[1] / s_[0]
    D['pf36'] = v
    # F3: age
    b = pd.read_parquet(ROOT / 'results/latent/bio.parquet'); b = b[b.age.notna()]
    bio = {int(p): g.sort_values('season')[['season', 'age']].values for p, g in b.groupby('player_id')}
    age = np.full(n, np.nan)
    for i, (p, se) in enumerate(zip(D.pid.values, D.season.values)):
        r = bio.get(int(p))
        if r is not None:
            j = np.searchsorted(r[:, 0], se, side='right') - 1; j = max(j, 0)
            age[i] = r[j, 1] + (se - r[j, 0])
    D['age'] = np.nan_to_num(age, nan=np.nanmean(age))
    # F4: blowout risk from pregame P_none shares x ratings
    s = pd.Series(ab.shares(D, D.base.values) * rating).groupby([D.gid.values, D.team.values]).sum()
    gm = s.groupby(level=0).agg(lambda x: abs(x.iloc[0] - x.iloc[-1]) if len(x) == 2 else 0.0)
    D['abs_margin'] = D.gid.map(gm).values.astype(float); D['blow_x_start'] = D.abs_margin * D.startr
    return D


GROUPS = {'F1': ['ret_since', 'ret_len'], 'F2': ['pf36'], 'F3': ['b2b', 'age', 'rest_share', 'rest_n'],
          'F4': ['abs_margin', 'blow_x_start']}


def main():
    D0, gl, pg = ig.build()
    D0 = ig.add_features(D0, pg)
    V = json.loads((ROOT / 'results/injury_hist/verified.json').read_text())
    state, rows = ab.report_state(V)
    D = D0[D0.season >= 2023][['gid', 'd', 'team', 'pid', 'base', 'mins10', 'avail', 'startr', 'y', 'played', 'season', 'rot']]
    D = D.sort_values(['d', 'gid', 'team']).reset_index(drop=True)
    names = {int(p): inj.key(n) for p, n in zip(gl.player_id, gl.player_name)}
    parts = {int(p): (inj.key(n.split(' ', 1)[0]), ab.SUF.sub('', inj.key(n.split(' ', 1)[1])) if ' ' in n else '')
             for p, n in zip(gl.player_id, gl.player_name)}
    ds = D.d.dt.strftime('%Y-%m-%d').values
    D['rstate'] = [('no_report' if d not in rows else state.get((d, int(t)), 'absent_from_report')) for d, t in zip(ds, D.team)]
    stt = []
    for d, t, p, s_ in zip(ds, D.team, D.pid, D.rstate):
        stt.append('none' if s_ != 'valid' else ab.match(rows[d], int(t), names.get(int(p), ''), *parts.get(int(p), (None, None)))[1])
    D['status'] = stt
    for s in ab.ST[1:]:
        D['st_' + s] = (D.status == s).astype(float)
    Db = ab.b2_pregame(D)
    lst = D.rot & D.status.isin(['out', 'doubtful']); q = D.rot & (D.status == 'questionable')
    D['out_min'] = (D.base * lst).groupby([D.gid, D.team]).transform('sum') - D.base * lst
    D['q_min'] = (D.base * q).groupby([D.gid, D.team]).transform('sum') - D.base * q
    D['n_out'] = lst.groupby([D.gid, D.team]).transform('sum') - lst
    D['rank'] = Db['rank']; D['resp0'] = Db.resp0; D['has_resp'] = Db.has_resp.astype(float)
    rating = darko_rating(D)
    gl2 = gl.copy(); gl2['d'] = pd.to_datetime(gl2.game_date)
    D = pt_features(D, gl2, rating)
    D = D.sort_values(['d', 'gid', 'team']).reset_index(drop=True)
    rating = darko_rating(D)
    P = {'P_none': D.base.values.copy(), 'P0': D.base.values * D.status.map(ab.FIXED).values}
    F1 = ['base', 'mins10', 'avail', 'rank'] + ['st_' + s for s in ab.ST[1:]]
    F2 = F1 + ['out_min', 'q_min', 'n_out', 'resp0', 'has_resp']
    arms = {'L2': F2, 'L3': F2 + sum(GROUPS.values(), [])}
    arms.update({f'L2+{k}': F2 + v for k, v in GROUPS.items()})
    trn = ((D.season <= 2024) & (D.rstate == 'valid')).values
    for k, f in arms.items():
        m = HistGradientBoostingRegressor(**ab.HGB).fit(D.loc[trn, f].values, D.y.values[trn])
        P[k] = ab.project_team(D, np.clip(m.predict(D[f].values), 0, None), np.zeros(len(D), bool))
    # eligible games and scoring, exactly as avail_bench
    home = {g: mu.split(' vs. ')[0] for g, mu in zip(gl.game_id, gl.matchup) if ' vs. ' in mu}
    abbr = dict(zip(gl.team_id, gl.team_abbreviation))
    pts = gl.groupby(['game_id', 'team_id']).pts.sum()
    tg = D.groupby(['gid', 'team']).agg(rstate=('rstate', 'first'), season=('season', 'first')).reset_index()
    games = []
    for gid, g in tg.groupby('gid'):
        if len(g) != 2 or gid not in home:
            continue
        h = g[g.team.map(abbr) == home[gid]]
        if len(h) != 1:
            continue
        ht, at = int(h.team.iloc[0]), int(g[g.team != h.team.iloc[0]].team.iloc[0])
        games.append(dict(gid=gid, h=ht, a=at, season=int(h.season.iloc[0]), eligible=bool((g.rstate == 'valid').all()),
                          margin=float(pts[(gid, ht)] - pts[(gid, at)])))
    G = pd.DataFrame(games)
    E = G[G.eligible & (G.season >= 2025)].reset_index(drop=True)
    yw = (E.margin > 0).values.astype(int); va = (E.season == 2025).values; te = (E.season >= 2026).values
    mk = D.gid.isin(set(E.gid[te])).values
    res = dict(protocol='IGGY_PT.md', games=dict(validation=int(va.sum()), test=int(te.sum())),
               minutes_mae_test={k: round(float(np.mean(np.abs(ab.shares(D, v)[mk] * 48 - D.y.values[mk]))), 3) for k, v in P.items()})
    LL, TF = {}, {}
    for k, v in P.items():
        s = pd.Series(ab.shares(D, v) * rating).groupby([D.gid.values, D.team.values]).sum()
        x = np.array([s[(g, h)] - s[(g, a)] for g, h, a in zip(E.gid, E.h, E.a)])
        lr = LogisticRegression(C=1e6).fit(x[va, None], yw[va]); p = np.clip(lr.predict_proba(x[:, None])[:, 1], 1e-6, 1 - 1e-6)
        LL[k] = -(yw * np.log(p) + (1 - yw) * np.log(1 - p))
        li = LinearRegression().fit(x[va, None], E.margin.values[va])
        TF[k] = dict(log_loss=round(float(LL[k][te].mean()), 5),
                     margin_rmse=round(float(np.sqrt(np.mean((li.predict(x[te, None]) - E.margin.values[te]) ** 2))), 3))
    rng = np.random.default_rng(0); n = int(te.sum()); idx = [rng.integers(0, n, n) for _ in range(2000)]
    pairs = [('L3', 'P0', 'primary'), ('L3', 'L2', 'secondary'), ('L2', 'P0', 'secondary (reproduces AVAIL_BENCH)')] + \
            [(f'L2+{k}', 'L2', 'ablation') for k in GROUPS]
    for a_, b_, role in pairs:
        d_ = (LL[a_] - LL[b_])[te]; ci = np.percentile([d_[i].mean() for i in idx], [2.5, 97.5])
        TF[f'{a_}_minus_{b_}'] = dict(role=role, mean=round(float(d_.mean()), 5), ci=ci.round(5).tolist(), passes=bool(ci[1] < 0))
    res['team_forecast_test'] = TF
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / 'avail_pt.json', 'w'), indent=1); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
