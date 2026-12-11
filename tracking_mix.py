"""SCHEME_SEASON.md B5: tracking action mix per team-game (2025-26 from January, 2026-27 to 2026-11-26).
Ball screens per 100 possessions (pnr_v3), cuts taken per 100 (decisions_q cut table), passes per possession and
drives per 100 (tracking_metrics event_counts). Possessions from style_season.py's team_games.parquet.
  python tracking_mix.py   -> results/scheme/partB5.json
"""
import json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from masked_paths import ROOT

SEASONS = {2025: ROOT, 2026: Path.home() / 'code/court-model-2627'}   # start-year labels as style_season
MIX = ['screens100', 'cuts100', 'passes_pp', 'drives100']
OUT = ROOT / 'results/scheme'


def table(root, team_of):
    sc = pd.read_parquet(root / 'results/pnr_cov/v3_screens.parquet')
    sc['team'] = [team_of.get((g, int(p))) for g, p in zip(sc.gid, sc.handler)]
    cu = pd.read_parquet(root / 'results/decisions/q_cuts.parquet', columns=['gid', 'player', 'cut']); cu = cu[cu.cut]
    cu['team'] = [team_of.get((g, int(p))) for g, p in zip(cu.gid, cu.player)]
    ev = pickle.load(open(root / 'results/metrics/event_counts.pkl', 'rb')); rows = []
    for g, P in ev.items():
        for p, c in P.items():
            rows.append(dict(gid=g, team=team_of.get((g, int(p))), passes=c.get('passes', 0), drives=c.get('drives', 0)))
    E = pd.DataFrame(rows).dropna().groupby(['gid', 'team'])[['passes', 'drives']].sum()
    T = E.join(sc.dropna(subset=['team']).groupby(['gid', 'team']).size().rename('screens')).join(
        cu.dropna(subset=['team']).groupby(['gid', 'team']).size().rename('cuts')).fillna(0).reset_index()
    T['team'] = T.team.astype(int)
    return T


def main():
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet'); gl['gid'] = gl.game_id.astype(str).str.zfill(10)
    team_of = dict(zip(zip(gl.gid, gl.player_id.astype(int)), gl.team_id.astype(int)))
    TG = pd.read_parquet(OUT / 'team_games.parquet')
    X = []
    for s, root in SEASONS.items():
        T = table(root, team_of).merge(TG[['gid', 'team', 'poss', 'date', 'playoff']], on=['gid', 'team']); T['season'] = s; X.append(T)
    X = pd.concat(X, ignore_index=True)
    X['screens100'] = 100 * X.screens / X.poss; X['cuts100'] = 100 * X.cuts / X.poss; X['passes_pp'] = X.passes / X.poss; X['drives100'] = 100 * X.drives / X.poss
    X.to_parquet(OUT / 'tracking_mix.parquet'); res = {'games': X.groupby(['season', 'playoff']).gid.nunique().to_dict().__repr__()}
    rng = np.random.default_rng(0)
    # 2026-27: first k vs rest
    E = X[(X.season == 2026) & ~X.playoff].sort_values(['team', 'date']).copy(); E['k'] = E.groupby('team').cumcount() + 1
    res['early_2026_27'] = {m: {k: float(E[E.k <= k].groupby('team')[m].mean().corr(E[E.k > k].groupby('team')[m].mean())) for k in range(1, 9)} for m in MIX}
    res['games_per_team_2026_27'] = float(E.groupby('team').size().median())
    # 2025-26: split-half reliability and per-game reliability; playoff change
    L = X[(X.season == 2025)]; Rg = L[~L.playoff]; sh = {}
    for m in MIX:
        rs = []
        for _ in range(50):
            h = rng.random(len(Rg)) < 0.5; rs.append(Rg[h].groupby('team')[m].mean().corr(Rg[~h].groupby('team')[m].mean()))
        r = float(np.mean(rs)); n = Rg.groupby('team').size().median() / 2; rho1 = r / (n - (n - 1) * r)
        k70 = next((k for k in range(1, 83) if k * rho1 / (1 + (k - 1) * rho1) >= 0.7), None)  # games for reliability 0.7
        sh[m] = dict(split_half=r, rho1=rho1, games_for_r70=k70)
    res['reliability_2025_26'] = sh
    ch = []
    for t, G in L[L.playoff].groupby('team'):
        reg = Rg[Rg.team == t].sort_values('date').tail(20)
        if len(G) >= 4 and len(reg) == 20:
            ch.append(G[MIX].mean() - reg[MIX].mean())
    C = pd.DataFrame(ch); bs = np.array([C.iloc[rng.integers(0, len(C), len(C))].mean().values for _ in range(2000)])
    res['playoff_change_2025_26'] = {m: dict(mean=float(C[m].mean()), ci=np.percentile(bs[:, i], [2.5, 97.5]).tolist(), reg_mean=float(Rg[m].mean()), teams=int(len(C)))
                                     for i, m in enumerate(MIX)}
    json.dump(res, open(OUT / 'partB5.json', 'w'), indent=1, default=float); print(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
