"""SCHEME_SEASON.md Part B (B1-B4): team offensive style from play-by-play, 2013-14 to 2025-26 (+ 2026-27 start).
  python style_season.py build   (PC) -> results/scheme/team_games.parquet  (style stats per team-game)
  python style_season.py analyse      -> results/scheme/partB.json
"""
import json, re, sys
import numpy as np
import pandas as pd
from masked_paths import ROOT

LAT = ROOT / 'results/latent'; OUT = ROOT / 'results/scheme'; OUT.mkdir(parents=True, exist_ok=True)
PBP = [LAT / 'pbp_1316c.parquet', LAT / 'pbp_1619c.parquet', r'C:\Users\LukeB\dev\groupWAR\v3\data\nba\pbp.parquet',
       LAT / 'pbp_2325.parquet', LAT / 'pbp_2526.parquet', LAT / 'pbp_2627.parquet']
STATS = ['pace', 'three_share', 'rim_share', 'mid_share', 'fta_rate', 'ast_share', 'trans_share', 'tov_rate', 'oreb_rate']
DIST = re.compile(r"(\d+)'")


def tsec(period, clock):
    mm, ss = clock.split(':'); left = int(mm) * 60 + float(ss)
    return (period - 1) * 720 + 720 - left if period <= 4 else 2880 + (period - 5) * 300 + 300 - left


def team_of(r):
    t = r.player1_team_id
    if pd.notna(t) and t:
        return int(t)
    p = r.player1_id
    return int(p) if pd.notna(p) and 1610612700 <= p <= 1610612799 else None


def game(d):
    d = d.sort_values('eventnum'); teams = [t for t in d.player1_team_id.dropna().unique() if t]
    if len(teams) != 2:
        return []
    S = {int(t): dict(fga=0, fgm=0, three=0, rim=0, mid=0, zone_n=0, fta=0, ast=0, trans=0, tov=0, oreb=0, dreb_opp=0) for t in teams}
    other = lambda t: [x for x in S if x != t][0]
    start = {t: 0.0 for t in S}; last_miss = None; end = 0.0
    for r in d.itertuples():
        typ = r.eventmsgtype
        if typ not in (1, 2, 3, 4, 5):
            if typ == 13:
                end = max(end, tsec(r.period, '0:00'))
            continue
        t = team_of(r)
        if t is None or (t not in S):
            continue
        now = tsec(r.period, r.pctimestring); end = max(end, now)
        desc = (r.homedescription if isinstance(r.homedescription, str) else '') + ' ' + (r.visitordescription if isinstance(r.visitordescription, str) else '')
        if typ in (1, 2):
            s = S[t]; s['fga'] += 1; thr = '3PT' in desc; s['three'] += thr
            m = DIST.search(desc)
            if m:
                dd = int(m.group(1)); s['zone_n'] += 1; s['rim'] += (not thr) and dd <= 4; s['mid'] += (not thr) and dd >= 5
            if now - start[t] <= 8:
                s['trans'] += 1
            if typ == 1:
                s['fgm'] += 1; s['ast'] += bool((pd.notna(r.player2_id) and r.player2_id and pd.notna(r.player2_team_id) and int(r.player2_team_id) == t) or '(' in desc and 'AST)' in desc)  # correction: assister id or 'AST' text (files differ)
                start[other(t)] = now; last_miss = None
            else:
                last_miss = t
        elif typ == 3:
            S[t]['fta'] += 1
            if 'MISS' in desc:
                last_miss = t
            elif re.search(r'(\d) of \1', desc):
                start[other(t)] = now
        elif typ == 4 and last_miss is not None:
            if t == last_miss:
                S[t]['oreb'] += 1
            else:
                S[last_miss]['dreb_opp'] += 1; start[t] = now
            last_miss = None
        elif typ == 5:
            S[t]['tov'] += 1; start[other(t)] = now
    minutes = max(48.0, end / 60)
    rows = []
    for t, s in S.items():
        poss = s['fga'] + 0.44 * s['fta'] + s['tov'] - s['oreb']
        if poss <= 40 or s['fga'] == 0:
            continue
        rows.append(dict(team=t, poss=poss, pace=poss * 48 / minutes, three_share=s['three'] / s['fga'],
                         rim_share=s['rim'] / max(s['zone_n'], 1), mid_share=s['mid'] / max(s['zone_n'], 1), fta_rate=s['fta'] / s['fga'],
                         ast_share=s['ast'] / max(s['fgm'], 1), trans_share=s['trans'] / s['fga'], tov_rate=s['tov'] / poss,
                         oreb_rate=s['oreb'] / max(s['oreb'] + s['dreb_opp'], 1)))
    return rows


def build():
    gl = pd.concat([pd.read_parquet(LAT / f) for f in ('gamelogs_1316.parquet', 'gamelogs_1619.parquet', 'gamelogs.parquet')])
    gl['gid'] = gl.game_id.astype(str).str.zfill(10); date = dict(zip(gl.gid, gl.game_date.astype(str).str[:10]))
    out = []
    for f in PBP:
        P = pd.read_parquet(f); P['gid'] = P.game_id.astype(str).str.zfill(10); P = P[P.gid.str[:3].isin(['002', '004'])]
        for i, (g, d) in enumerate(P.groupby('gid', sort=False)):
            for r in game(d):
                r.update(gid=g, date=date.get(g), season=2000 + int(g[3:5]), playoff=g[:3] == '004'); out.append(r)
        print(f, len(out), flush=True)
    T = pd.DataFrame(out).dropna(subset=['date']).drop_duplicates(['gid', 'team'])
    T = T[T.date < '2026-11-27']
    T.to_parquet(OUT / 'team_games.parquet'); print(T.groupby(['season', 'playoff']).gid.nunique().to_string())


def k_curves(R):
    """B1: per season and stat, r(first k, rest) and measurement-only expectation."""
    rng = np.random.default_rng(0); res = {s: {} for s in STATS}
    for season, G in R.groupby('season'):
        G = G.sort_values(['team', 'date']); G['k'] = G.groupby('team').cumcount() + 1
        for st in STATS:
            obs, meas = [], []
            W = G.pivot_table(index='team', columns='k', values=st)
            # split-half single-game reliability (random halves of the whole season, 20 draws)
            rh = []
            for _ in range(20):
                msk = rng.random(W.shape) < 0.5
                a = np.nanmean(np.where(msk, W.values, np.nan), 1); b = np.nanmean(np.where(~msk, W.values, np.nan), 1); rh.append(np.corrcoef(a, b)[0, 1])
            rhalf = float(np.mean(rh)); nh = np.nanmean(W.notna().sum(1)) / 2; rho1 = rhalf / (nh - (nh - 1) * rhalf)
            ngames = W.notna().sum(1).median()
            for k in range(1, 41):
                first = W.loc[:, W.columns <= k].mean(1); rest = W.loc[:, W.columns > k].mean(1)
                obs.append(float(np.corrcoef(first, rest)[0, 1]))
                rk = k * rho1 / (1 + (k - 1) * rho1); nr = ngames - k; rr = nr * rho1 / (1 + (nr - 1) * rho1)
                meas.append(float(np.sqrt(rk * rr)))
            res[st][int(season)] = dict(obs=obs, meas=meas, rho1=rho1)
    return res


def analyse():
    T = pd.read_parquet(OUT / 'team_games.parquet'); full = T[(T.season <= 2025)]
    R = full[~full.playoff]; res = {}
    kc = k_curves(R); k70 = lambda c: next((i + 1 for i, v in enumerate(c) if v >= 0.7), None)
    res['B1'] = {}
    for st in STATS:
        ko = [k70(v['obs']) for v in kc[st].values()]; km = [k70(v['meas']) for v in kc[st].values()]
        res['B1'][st] = dict(k70_obs_median=float(np.median([x if x else 41 for x in ko])), k70_meas_median=float(np.median([x if x else 41 for x in km])),
                             k70_obs_by_season={s: k70(v['obs']) for s, v in kc[st].items()},
                             obs_curve_mean=np.round(np.mean([v['obs'] for v in kc[st].values()], 0), 3).tolist(),
                             meas_curve_mean=np.round(np.mean([v['meas'] for v in kc[st].values()], 0), 3).tolist(),
                             rho1_median=float(np.median([v['rho1'] for v in kc[st].values()])))
    # B2: league monthly means (relative to season mean) and window similarity vs ceiling
    R2 = R.copy(); R2['month'] = pd.to_datetime(R2.date).dt.month
    res['B2_monthly'] = {}
    for st in STATS:
        dev = R2[st] - R2.groupby('season')[st].transform('mean')
        g = dev.groupby(R2.month); res['B2_monthly'][st] = {int(m): dict(mean=float(v.mean()), se=float(v.std() / np.sqrt(len(v)))) for m, v in g}
    lags = {1: [], 2: [], 3: []}; ceil = {1: [], 2: [], 3: []}; rng = np.random.default_rng(1)
    for season, G in R.groupby('season'):
        G = G.sort_values(['team', 'date']).copy(); G['w'] = (G.groupby('team').cumcount() // 20).clip(upper=3)
        for st in STATS:
            M = G.pivot_table(index='team', columns='w', values=st); rel = {}
            for w in range(4):
                Gw = G[G.w == w]; h = rng.random(len(Gw)) < 0.5
                a = Gw[h].groupby('team')[st].mean(); b = Gw[~h].groupby('team')[st].mean(); r = a.corr(b); rel[w] = 2 * r / (1 + r)
            for L in (1, 2, 3):
                for w in range(4 - L):
                    lags[L].append(M[w].corr(M[w + L])); ceil[L].append(np.sqrt(max(rel[w], 0) * max(rel[w + L], 0)))
    res['B2_windows'] = {L: dict(r=float(np.nanmean(lags[L])), ceiling=float(np.nanmean(ceil[L])), ratio=float(np.nanmean(lags[L]) / np.nanmean(ceil[L]))) for L in lags}
    # B3: identity from the first k games
    acc = {}
    for k in (1, 2, 3, 5, 8, 10, 15, 20, 30, 40):
        hit = []
        for season, G in R.groupby('season'):
            G = G.sort_values(['team', 'date']).copy(); G['k'] = G.groupby('team').cumcount() + 1
            f = G[G.k <= k].groupby('team')[STATS].mean(); r = G[G.k > k].groupby('team')[STATS].mean()
            mu, sd = r.mean(), r.std(); f, r = (f - mu) / sd, (r - mu) / sd
            for t in f.index:
                dd = ((r - f.loc[t]) ** 2).sum(1); hit.append(dd.idxmin() == t)
        acc[k] = float(np.mean(hit))
    res['B3_identity_accuracy'] = acc
    # B4: playoffs vs last 20 regular-season games
    P = full[full.playoff]; ch = []
    for (season, t), G in P.groupby(['season', 'team']):
        reg = R[(R.season == season) & (R.team == t)].sort_values('date').tail(20)
        if len(G) >= 4 and len(reg) == 20:
            ch.append(G[STATS].mean() - reg[STATS].mean())
    C = pd.DataFrame(ch); rng = np.random.default_rng(2); bs = np.array([C.iloc[rng.integers(0, len(C), len(C))].mean().values for _ in range(2000)])
    res['B4_playoff_change'] = {st: dict(mean=float(C[st].mean()), ci=np.percentile(bs[:, i], [2.5, 97.5]).tolist(), team_seasons=int(len(C)))
                                for i, st in enumerate(STATS)}
    res['B1_excluding_2020_2021'] = {st: float(np.median([(k70(v['obs']) or 41) for s, v in kc[st].items() if s not in (2019, 2020)])) for st in STATS}
    json.dump(res, open(OUT / 'partB.json', 'w'), indent=1, default=float); print(json.dumps({k: v for k, v in res.items() if k != 'B1'}, indent=1, default=float))
    print({st: (v['k70_obs_median'], v['k70_meas_median']) for st, v in res['B1'].items()})


if __name__ == '__main__':
    {'build': build, 'analyse': analyse}[sys.argv[1]]()
