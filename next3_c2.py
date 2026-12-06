"""DUNCAN_NEXT3.md item C2: surprise-absence benchmark (descriptive comparison of DUNCAN (duncan2) and DARKO; no model
change, no free parameter). Protocol: DUNCAN_NEXT3.md (dfd5254). Written and pushed before any result was computed.

Games: the test blocks of next_common.blocks('test') (seasons 2023-2026), each block's test game list P['gid'],
regular season only (game id prefix '002'), all before 2026-11-27. Ratings for a block's games are the ones at that
block's b0.

Definitions as run (ambiguities resolved here, before running):
- Team schedules and minutes come from results/latent/gamelogs.parquet (regular season, rows before 2026-11-27). A
  player "played" a game if he has a row with min > 0.
- Previous 3 games of a team = its previous 3 regular-season games of the same season (a team with fewer than 3
  earlier games that season gives no events, and a game is only used if both teams have 3 previous games).
- Surprise absence of player p for team T in game g: p played >= 24 minutes for T in each of T's previous 3 games, the
  most recent of them is within 4 days of g (date difference <= 4), and p has no row with min > 0 in g. Excluded (not
  a surprise absence of T): (a) p's next appearance (min > 0, before 2026-11-27) after g is for a different team;
  (b) results/latent/transactions.json has a Trade or Waive for p dated after T's most recent previous game and on or
  before g's date. If p never appears again before the holdout he is kept (e.g. a season-ending injury).
- Shares: for each team, each player's mean minutes over the team's previous 3 games (0 for a game he missed) / 48,
  rescaled to sum to 5. "Without": absent players' shares removed (both teams, symmetric) and the rest rescaled to 5.
- Ratings (per 100 possessions; margins are taken as share-weighted net sums with no pace factor, ~100 possessions):
  DUNCAN net_i = th[i] - th[n+i] from results/next/duncan2_ratings/{b0}.npz, th = the mover-pulled theta at b0 that
  duncan2 forecasts with; players not in pids get 0. Home edge = b[1] (duncan2's home intercept), nothing else.
  DARKO net = o_dpm + d_dpm dated before b0 (ms_stint_eval.darko_vec; game margins there use offense o minus defense
  d, so a player's net is o + d); unrated players get o = d = -1 (net -2), as the live code. Home edge = mean final
  home margin of the season's regular-season games before b0 (from gamelogs; 0 if none).
  (The protocol text says "home edge as each model's block calibration"; this run follows the item brief above. As a
  sensitivity the MSE comparison is also given with the same home edge for both models, the DARKO one, so the
  difference there comes from the ratings only.)
- Expected margin (home - away) = home edge + sum home shares x net - sum away shares x net. Unit of analysis = game
  with >= 1 surprise absence (on either side). D = with - without, signed toward the team with the absence (home
  perspective if the home team has one, else away perspective; if both teams have absences, home perspective).
  The outcome is signed the same way.
- Slope: OLS (with intercept) of (with - final margin) on D, so 1 = the model values the absent players right, < 1 =
  it overvalues them (predicts a larger drop than happens), > 1 = undervalues. (The brief's "final - with" on D has
  slope -1 when right; the sign is flipped so it reads as in the protocol.) Game bootstrap, 2000 draws, seed 0.
- MSE of (final - without) per model; DUNCAN - DARKO, paired game bootstrap (same draws). Also MSE of (final - with).
- Top-50 subset: games where at least one surprise-absent player is in the top 50 of the season's regular-season
  minutes before b0.
- Placebo: (game, player) pairs from the same test games where the player met the same streak rule (>= 24 minutes in
  each of the previous 3, most recent within 4 days, same team) and DID play; games with a surprise absence are
  excluded; one pair per game, the number matched to the event count (shuffled with seed 0). D = the change in the
  expected margin if he were removed; same slope regression. Expected slope ~0.
Output: results/next3/c2.json, results/next3/c2_section.md       (PC: python next3_c2.py run)
"""
import sys, json
from collections import defaultdict
from datetime import date
import numpy as np
import pandas as pd

import next_common as nc
import ms_stint_eval as se

OUT = nc.ROOT / 'results/next3'
NB, SEED = 2000, 0


def dd(a, b):
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def load_logs():
    g = pd.read_parquet(nc.LAT / 'gamelogs.parquet')
    g = g[(~g.playoff) & (g.game_id.str[:3] == '002') & (g.game_date.str[:10] < nc.HOLDOUT)].copy()
    g['game_date'] = g.game_date.str[:10]
    return g


def build(g):
    """team -> ordered [(gid, date, season)], (team, gid) -> {player: min>0}, player -> sorted [(date, gid, team)],
    game -> (home, away, home pts - away pts)."""
    sched = defaultdict(list)
    for (t, gid), r in g.groupby(['team_id', 'game_id']).agg(d=('game_date', 'first'), s=('season', 'first')).iterrows():
        sched[t].append((gid, r.d, int(r.s)))
    for t in sched:
        sched[t].sort(key=lambda x: (x[1], x[0]))
    mins = defaultdict(dict); app = defaultdict(list)
    for r in g[g['min'] > 0].itertuples():
        mins[(r.team_id, r.game_id)][r.player_id] = r.min
        app[r.player_id].append((r.game_date, r.game_id, r.team_id))
    for p in app:
        app[p].sort()
    tp = g.groupby(['game_id', 'team_id']).agg(pts=('pts', 'sum'), m=('matchup', 'first')).reset_index()
    game = {}
    for gid, x in tp.groupby('game_id'):
        if len(x) != 2:
            continue
        h = x[x.m.str.contains('vs.')]; a = x[x.m.str.contains('@')]
        if len(h) == 1 and len(a) == 1:
            game[gid] = (int(h.team_id.iloc[0]), int(a.team_id.iloc[0]), float(h.pts.iloc[0] - a.pts.iloc[0]))
    return sched, mins, app, game


def load_trans():
    T = defaultdict(list)
    for x in json.load(open(nc.LAT / 'transactions.json')):
        if x['Transaction_Type'] in ('Trade', 'Waive') and x.get('PLAYER_ID'):
            T[int(x['PLAYER_ID'])].append(x['TRANSACTION_DATE'][:10])
    return T


def prev3(sched, t, gid):
    s = sched.get(t, []); i = next((k for k, x in enumerate(s) if x[0] == gid), None)
    if i is None or i < 3:
        return None
    pr = s[i - 3:i]
    return pr if all(x[2] == s[i][2] for x in pr) else None


def shares(mins, t, pr):
    tot = defaultdict(float)
    for gid, _, _ in pr:
        for p, m in mins[(t, gid)].items():
            tot[p] += m / 3 / 48
    z = sum(tot.values())
    return {p: 5 * v / z for p, v in tot.items()}


def streak(mins, t, pr, gdate):
    """players with >= 24 min for t in each of pr, most recent within 4 days of gdate."""
    if dd(pr[-1][1], gdate) > 4:
        return set()
    S = None
    for gid, _, _ in pr:
        s = {p for p, m in mins[(t, gid)].items() if m >= 24}
        S = s if S is None else S & s
    return S


def margin(sh_h, sh_a, net, edge, drop=()):
    def side(sh):
        k = {p: v for p, v in sh.items() if p not in drop}; z = sum(k.values())
        return sum(5 * v / z * net(p) for p, v in k.items())
    return edge + side(sh_h) - side(sh_a)


def stats(y, D, bs):
    def slope(i):
        return np.polyfit(D[i], y[i], 1)[0]
    b = np.array([slope(i) for i in bs])
    return dict(slope=float(np.polyfit(D, y, 1)[0]), slope_ci=[float(x) for x in np.percentile(b, [2.5, 97.5])],
                intercept=float(np.polyfit(D, y, 1)[1]), mean_D=float(D.mean()), sd_D=float(D.std()),
                mean_y=float(y.mean()))


def summarise(E, label):
    n = len(E); rng = np.random.default_rng(SEED); bs = rng.integers(0, n, (NB, n))
    ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    out = dict(n_games=n, n_absences=int(sum(e['n_abs'] for e in E)))
    if n < 5:
        return out
    fin = np.array([e['final'] for e in E])
    for k in ('duncan', 'darko'):
        w = np.array([e[k]['with'] for e in E]); wo = np.array([e[k]['without'] for e in E]); D = w - wo
        out[k] = stats(w - fin, D, bs)
        out[k]['mse_without'] = float(np.mean((fin - wo) ** 2)); out[k]['mse_with'] = float(np.mean((fin - w) ** 2))
    for tag, key in (('mse_without', 'without'), ('mse_with', 'with'), ('mse_without_same_edge', 'without_se')):
        a = (fin - np.array([e['duncan'][key] for e in E])) ** 2; b = (fin - np.array([e['darko'][key] for e in E])) ** 2
        out[f'd_{tag}_duncan_minus_darko'] = float(a.mean() - b.mean()); out[f'd_{tag}_ci'] = ci(a[bs].mean(1) - b[bs].mean(1))
        if tag == 'mse_without_same_edge':
            out['duncan']['mse_without_same_edge'] = float(a.mean()); out['darko']['mse_without_same_edge'] = float(b.mean())
    print(label, json.dumps({k: v for k, v in out.items()}, default=str)[:600], flush=True)
    return out


def run():
    g = load_logs(); sched, mins, app, game = build(g); TR = load_trans(); Dk = se.load_darko_od()
    events, placebo_pool, n_excl = [], [], defaultdict(int)
    used = set()
    for f, season, b0 in nc.blocks('test'):
        P = dict(np.load(f)); R = dict(np.load(nc.NEXT / 'duncan2_ratings' / f'{b0}.npz'))
        pids = [int(p) for p in R['pids']]; n = len(pids); th = R['th']
        dn = {p: float(th[i] - th[n + i]) for i, p in enumerate(pids)}
        allp = sorted(set(g.player_id.astype(int)))
        o, d = se.darko_vec(Dk, allp, b0); kn = {p: float(o[i] + d[i]) for i, p in enumerate(allp)}
        e_dn = float(R['b'][1])
        sg = g[(g.season == season) & (g.game_date < b0)].game_id.unique()
        hm = [game[x][2] for x in sg if x in game]; e_dk = float(np.mean(hm)) if hm else 0.0
        sm = g[(g.season == season) & (g.game_date < b0)].groupby('player_id')['min'].sum().sort_values(ascending=False)
        top50 = set(sm.index[:50].astype(int))
        models = dict(duncan=(lambda p, dn=dn: dn.get(p, 0.0), e_dn), darko=(lambda p, kn=kn: kn.get(p, -2.0), e_dk))
        for gid, fm in zip([str(x) for x in P['gid']], P['margin']):
            if gid[:3] != '002' or gid not in game or gid in used:
                continue
            h, a, _ = game[gid]; gdate = next(x[1] for x in sched[h] if x[0] == gid)
            assert gdate < nc.HOLDOUT
            pr = {t: prev3(sched, t, gid) for t in (h, a)}
            if pr[h] is None or pr[a] is None:
                continue
            sh = {t: shares(mins, t, pr[t]) for t in (h, a)}
            absn, played = {h: [], a: []}, []
            for t in (h, a):
                for p in streak(mins, t, pr[t], gdate):
                    if p in mins[(t, gid)]:
                        played.append((t, p)); continue
                    nxt = next((x for x in app[p] if x[0] > gdate), None)
                    if nxt is not None and nxt[2] != t:
                        n_excl['next_appearance_other_team'] += 1; continue
                    if any(pr[t][-1][1] < x <= gdate for x in TR.get(p, [])):
                        n_excl['trade_or_waive'] += 1; continue
                    absn[t].append(p)
            drop = absn[h] + absn[a]
            if drop:
                used.add(gid); sgn = 1.0 if absn[h] else -1.0
                e = dict(gid=gid, date=gdate, b0=b0, season=season, final=sgn * float(fm), n_abs=len(drop),
                         absent=[int(p) for p in drop], top50=any(p in top50 for p in drop))
                for k, (net, edge) in models.items():
                    e[k] = dict(**{kk: sgn * margin(sh[h], sh[a], net, ed, dr) for kk, ed, dr in
                                   (('with', edge, ()), ('without', edge, drop), ('without_se', e_dk, drop))},
                                net_absent=[net(p) for p in drop])
                events.append(e)
            elif played:
                placebo_pool.append((gid, gdate, b0, season, float(fm), played, sh, h, a, models, e_dk))
                used.add(gid)
        print(season, b0, 'events so far', len(events), flush=True)
    rng = np.random.default_rng(SEED); order = rng.permutation(len(placebo_pool))[:len(events)]
    plac = []
    for j in order:
        gid, gdate, b0, season, fm, played, sh, h, a, models, e_dk = placebo_pool[j]
        t, p = played[rng.integers(len(played))]; sgn = 1.0 if t == h else -1.0
        e = dict(gid=gid, final=sgn * fm, n_abs=1)
        for k, (net, edge) in models.items():
            e[k] = {kk: sgn * margin(sh[h], sh[a], net, ed, dr) for kk, ed, dr in
                    (('with', edge, ()), ('without', edge, (p,)), ('without_se', e_dk, (p,)))}
        plac.append(e)
    res = dict(item='C2', exclusions=dict(n_excl), all=summarise(events, 'all'),
               top50=summarise([e for e in events if e['top50']], 'top50'),
               placebo=summarise(plac, 'placebo'),
               by_season={str(s): summarise([e for e in events if e['season'] == s], f'season {s}')
                          for s in sorted({e['season'] for e in events})})
    for k in ('duncan', 'darko'):
        na = np.concatenate([e[k]['net_absent'] for e in events])
        res[f'{k}_absent_net_mean'] = float(na.mean())
    res['events'] = [dict(gid=e['gid'], date=e['date'], absent=e['absent'], top50=e['top50'], final=e['final'],
                          duncan=e['duncan'], darko=e['darko']) for e in events]
    nc.jdump(res, OUT / 'c2.json')
    write_md(res)


def write_md(r):
    A, T, Pl = r['all'], r['top50'], r['placebo']
    f2 = lambda x: f'{x:.2f}'; ci = lambda c: f'[{c[0]:.2f}, {c[1]:.2f}]'
    def rows(S):
        return '\n'.join(f"| {k} | {S[k]['n_games'] if 'n_games' in S[k] else ''} | {f2(S[k]['duncan']['slope'])} {ci(S[k]['duncan']['slope_ci'])} | "
                         f"{f2(S[k]['darko']['slope'])} {ci(S[k]['darko']['slope_ci'])} | {f2(S[k]['duncan']['mean_D'])} | {f2(S[k]['darko']['mean_D'])} | "
                         f"{f2(S[k]['d_mse_without_duncan_minus_darko'])} {ci(S[k]['d_mse_without_ci'])} |" for k in S if 'duncan' in S[k])
    S = {'all': A, 'top 50 by minutes': T, 'placebo (player played)': Pl, **{f'season {s}': v for s, v in r['by_season'].items()}}
    md = f"""## C2. Surprise-absence benchmark

Test-block regular-season games 2022-23 to 2025-26. A surprise absence is a player with at least 24 minutes in each of
his team's previous 3 games (the last within 4 days) who has no minutes in this game and is still with the team. Games
with at least one: {A['n_games']} ({A['n_absences']} absences; excluded as moves: {r['exclusions']}). Expected margins use
each team's previous-3-game minutes shares, with and without the absent players, ratings at the block's b0. D is the
predicted cost of the absence (with minus without, toward the team missing the player). Slope is the regression of the
realised shortfall (with-margin minus final margin) on D: 1 means the model values the absent players right, below 1
that it overvalues them, above 1 that it undervalues them. MSE difference is DUNCAN minus DARKO for final margin minus
the without-margin (negative favours DUNCAN), paired game bootstrap, 2,000 draws.

| set | games | DUNCAN slope [95% CI] | DARKO slope [95% CI] | DUNCAN mean D | DARKO mean D | MSE diff [95% CI] |
|---|---|---|---|---|---|---|
{rows(S)}

| set | DUNCAN MSE without | DARKO MSE without | DUNCAN MSE with | DARKO MSE with | MSE diff, same home edge [95% CI] |
|---|---|---|---|---|---|
""" + '\n'.join(f"| {k} | {f2(v['duncan']['mse_without'])} | {f2(v['darko']['mse_without'])} | {f2(v['duncan']['mse_with'])} | "
                f"{f2(v['darko']['mse_with'])} | {f2(v['d_mse_without_same_edge_duncan_minus_darko'])} {ci(v['d_mse_without_same_edge_ci'])} |"
                for k, v in S.items() if 'duncan' in v) + """

### Interpretation

INTERPRETATION
"""
    (OUT / 'c2_section.md').write_text(md)


if __name__ == '__main__':
    if sys.argv[1:] == ['md']:
        write_md(json.load(open(OUT / 'c2.json')))
    else:
        run()
