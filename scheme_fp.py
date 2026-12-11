"""SCHEME_FP.md F1-F3 from actions.py output for both tracked seasons.
  python scheme_fp.py   -> results/scheme/fp.json
Coach changes between 2025-26 and 2026-27 (offseason hires, compiled from public reporting before F2 was computed):
MIL (Jenkins), NOP (Mosley), ORL (Sweeney), CHI (Splitter), DAL (May), POR (Nori). WAS and SAC changed coaches
in-season in 2026-27 (November, December); counted as no offseason change.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from masked_paths import ROOT

ROOTS = {2025: ROOT, 2026: Path.home() / 'code/court-model-2627'}
TOK = ['BS', 'CUT', 'DRIVE', 'POST', 'ISO', 'OFFSCR', 'DHO', 'PASS_ENTRY', 'PASS_KICK', 'PASS_SKIP', 'PASS_SWING', 'PASS_OTHER',
       'SHOT_RIM', 'SHOT_MID', 'SHOT_3']
GRP = ['BS', 'DHO', 'DRIVE', 'POST', 'ISO', 'OFFSCR', 'CUT', 'PASS']
STY = ['pace', 'three_share', 'rim_share', 'mid_share', 'fta_rate', 'ast_share', 'trans_share', 'tov_rate', 'oreb_rate']
COACH_CHANGE = {'MIL', 'NOP', 'ORL', 'CHI', 'DAL', 'POR'}
OUT = ROOT / 'results/scheme'


def load(season):
    r = ROOTS[season] / 'results/scheme'
    A = pd.read_parquet(r / 'actions.parquet'); P = pd.read_parquet(r / 'poss.parquet'); U = pd.read_parquet(r / 'runs.parquet')
    # possession's offense team = team of its offense players (poss.parquet); attach to actions
    pt = P.set_index(['gid', 'k']).team
    A['oteam'] = pt.reindex(list(zip(A.gid, A.k))).values
    return A.dropna(subset=['oteam']), P.dropna(subset=['team']), U.dropna(subset=['team'])


def fingerprint(A, P, gids, league_rows=None):
    a = A[A.gid.isin(gids)]; n = P.gid.isin(gids).sum()
    rates = np.array([100 * (a.token == t).sum() / max(n, 1) for t in TOK])
    g = a[~a.token.str.startswith('SHOT')].copy(); g['grp'] = np.where(g.token.str.startswith('PASS'), 'PASS', g.token)
    g = g.sort_values(['gid', 'k', 't']); nxt = g.groupby(['gid', 'k']).grp.shift(-1)
    M = pd.crosstab(g.grp, nxt).reindex(index=GRP, columns=GRP, fill_value=0).values.astype(float)
    rows = M.sum(1)
    Tm = np.where(rows[:, None] > 0, M / np.maximum(rows[:, None], 1), 0)
    if league_rows is not None:
        Tm[rows < 30] = league_rows[rows < 30]
    return rates, Tm


def league_T(A):
    g = A[~A.token.str.startswith('SHOT')].copy(); g['grp'] = np.where(g.token.str.startswith('PASS'), 'PASS', g.token)
    g = g.sort_values(['gid', 'k', 't']); nxt = g.groupby(['gid', 'k']).grp.shift(-1)
    M = pd.crosstab(g.grp, nxt).reindex(index=GRP, columns=GRP, fill_value=0).values.astype(float)
    return M / M.sum(1, keepdims=True)


def vecs(items):
    R = np.array([r for r, _ in items]); T = np.array([t.ravel() for _, t in items])
    Rz = (R - R.mean(0)) / np.where(R.std(0) > 0, R.std(0), 1)
    return np.hstack([Rz, 3 * T])


def identify(X1, X2):
    d = ((X1[:, None] - X2[None]) ** 2).sum(-1); return (d.argmin(1) == np.arange(len(X1))).astype(float)


def main():
    res = {}; TG = pd.read_parquet(OUT / 'team_games.parquet'); hits = {'fp': [], 'box': []}
    data = {s: load(s) for s in ROOTS}
    for s, (A, P, U) in data.items():
        L = league_T(A); teams = sorted(P.team.unique().astype(int)); halves = {}
        for t in teams:
            gs = sorted(P[P.team == t].gid.unique()); halves[t] = (gs[0::2], gs[1::2])
        it1 = [fingerprint(A, P[P.team == t], halves[t][0], L) for t in teams]; it2 = [fingerprint(A, P[P.team == t], halves[t][1], L) for t in teams]
        X = vecs(it1 + it2); X1, X2 = X[:len(teams)], X[len(teams):]
        fp = np.r_[identify(X1, X2), identify(X2, X1)]
        tg = TG[TG.season == s].set_index(['gid', 'team'])
        b1 = np.array([tg.loc[[(g, t) for g in halves[t][0] if (g, t) in tg.index], STY].mean().values for t in teams])
        b2 = np.array([tg.loc[[(g, t) for g in halves[t][1] if (g, t) in tg.index], STY].mean().values for t in teams])
        B = np.vstack([b1, b2]); B = (B - B.mean(0)) / B.std(0); bx = np.r_[identify(B[:len(teams)], B[len(teams):]), identify(B[len(teams):], B[:len(teams)])]
        res[f'F1_{s}'] = dict(teams=len(teams), fingerprint_acc=float(fp.mean()), box_acc=float(bx.mean()),
                              games_per_half=float(np.median([len(h[0]) for h in halves.values()])))
        hits['fp'].append(fp.reshape(2, -1).mean(0)); hits['box'].append(bx.reshape(2, -1).mean(0))
    f = np.concatenate(hits['fp']); b = np.concatenate(hits['box']); rng = np.random.default_rng(0)
    bs = [np.mean((f - b)[i]) for i in (rng.integers(0, len(f), len(f)) for _ in range(2000))]
    res['F1'] = dict(diff=float(np.mean(f - b)), ci=np.percentile(bs, [2.5, 97.5]).round(3).tolist(),
                     pass_=bool(np.percentile(bs, 2.5) > 0 and all(res[f'F1_{s}']['fingerprint_acc'] > res[f'F1_{s}']['box_acc'] for s in ROOTS)))
    # F2
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet'); gl['game_date'] = gl.game_date.astype(str).str[:10]
    abbr = gl.drop_duplicates('team_id').set_index('team_id').team_abbreviation.to_dict()
    full = {}
    for s, (A, P, U) in data.items():
        L = league_T(A)
        for t in sorted(P.team.unique().astype(int)):
            full[(s, t)] = fingerprint(A, P[P.team == t], P[P.team == t].gid.unique(), L)
    keys = sorted(full); X = vecs([full[k] for k in keys]); ix = {k: i for i, k in enumerate(keys)}
    g26 = gl[(gl.game_date >= '2025-10-01') & (gl.game_date <= '2026-06-30')]; g27 = gl[(gl.game_date >= '2026-10-20') & (gl.game_date <= '2026-11-26')]
    rows = []
    for t in sorted({t for s, t in keys}):
        if (2025, t) in ix and (2026, t) in ix:
            roster = set(g26[g26.team_id == t].player_id); m27 = g27[g27.team_id == t]
            cont = float(m27[m27.player_id.isin(roster)]['min'].sum() / m27['min'].sum())
            rows.append(dict(team=abbr.get(t, str(t)), dist=float(np.linalg.norm(X[ix[(2025, t)]] - X[ix[(2026, t)]])),
                             coach=int(abbr.get(t) in COACH_CHANGE), continuity=cont))
    D = pd.DataFrame(rows); Xr = np.column_stack([np.ones(len(D)), D.coach, D.continuity])
    ols = lambda X_, y_: np.linalg.lstsq(X_, y_, rcond=None)[0]; est = ols(Xr, D.dist.values)
    bb = np.array([ols(Xr[i], D.dist.values[i]) for i in (rng.integers(0, len(D), len(D)) for _ in range(2000))])
    # baseline: own-team distance vs nearest other team distance (is a team closer to itself a year later?)
    own_rank = []
    for t in D.team:
        tid = [k for k, v in abbr.items() if v == t][0]; d = np.linalg.norm(X[ix[(2026, tid)]] - np.array([X[ix[(2025, u)]] for s, u in keys if s == 2025]), axis=1)
        us = [u for s, u in keys if s == 2025]; own_rank.append(int((d < d[us.index(tid)]).sum()) + 1)
    res['F2'] = dict(teams=int(len(D)), coach_changes=int(D.coach.sum()), coach_coef=float(est[1]), coach_ci=np.percentile(bb[:, 1], [2.5, 97.5]).round(3).tolist(),
                     continuity_coef=float(est[2]), continuity_ci=np.percentile(bb[:, 2], [2.5, 97.5]).round(3).tolist(),
                     own_team_rank_median=float(np.median(own_rank)), own_team_top1=float(np.mean(np.array(own_rank) == 1)),
                     table=D.round(3).to_dict('records'), coach_list=sorted(COACH_CHANGE))
    # F3: player action shares, stayers vs movers
    def shares(s):
        A, P, U = data[s]; u = U.groupby('player')[['drive', 'post', 'iso', 'bs']].mean(); n = U.groupby('player').size()
        pa = A[A.token.str.startswith('PASS') | (A.token == 'DHO')]; dho = pa.assign(d=pa.token == 'DHO').groupby('actor').d.mean()
        u['dho'] = dho; return u[n >= 300]
    S1, S2 = shares(2025), shares(2026)
    def team_by(lo, hi):
        g = gl[(gl.game_date >= lo) & (gl.game_date <= hi)]
        m = g.groupby(['player_id', 'team_id'])['min'].sum().reset_index().sort_values('min', ascending=False).drop_duplicates('player_id')
        return dict(zip(m.player_id.astype(int), m.team_id.astype(int)))
    T1, T2 = team_by('2026-01-01', '2026-06-30'), team_by('2026-10-20', '2026-11-26'); res['F3'] = {}
    for c in ['drive', 'post', 'iso', 'bs', 'dho']:
        j = pd.concat([S1[c], S2[c]], axis=1, keys=['a', 'b']).dropna(); j.index = j.index.astype(int)
        j['t1'] = [T1.get(p) for p in j.index]; j['t2'] = [T2.get(p) for p in j.index]; j = j.dropna()
        mv = (j.t1 != j.t2).values; x, y = j.a.values, j.b.values; r = lambda m: np.corrcoef(x[m], y[m])[0, 1]
        st, mo = np.flatnonzero(~mv), np.flatnonzero(mv)
        bsd = [r(rng.choice(st, len(st))) - r(rng.choice(mo, len(mo))) for _ in range(2000)]
        res['F3'][c] = dict(stayers=int(len(st)), movers=int(len(mo)), r_stay=round(float(r(~mv)), 3), r_move=round(float(r(mv)), 3),
                            diff_ci=np.percentile(bsd, [2.5, 97.5]).round(3).tolist())
    json.dump(res, open(OUT / 'fp.json', 'w'), indent=1, default=float); print(json.dumps({k: v for k, v in res.items() if k != 'F2'}, indent=1, default=float))
    print(json.dumps({k: v for k, v in res['F2'].items() if k != 'table'}, indent=1)); print(pd.DataFrame(res['F2']['table']).sort_values('dist').to_string())


if __name__ == '__main__':
    main()
