"""IGGY_PICK.md F1 robustness (flagged in the paper draft): placebo with the same >= 5 min positive-gain filter as the
absence games, plus per-game statistics for the paper's distribution figure.
  python iggy_placebo_matched.py  ->  results/iggy_pick/placebo_matched.json, placebo_games.csv   (PC)
"""
import json
import numpy as np
import pandas as pd

import iggy_v2 as v2
from iggy_reshuffle import game_stats
from masked_paths import ROOT

OUT = ROOT / 'results/iggy_pick'


def main():
    D, P = v2.load(); reg = D['mode'] == 'regular'
    S1 = v2.strata(D)['a_one_absence']; k1 = set(map(tuple, D.loc[S1, ['gid', 'team']].drop_duplicates().values))
    nab = D.groupby(['gid', 'team']).absent.transform('sum') == 0
    k0 = set(map(tuple, D.loc[reg & nab & (D.n_abs == 0), ['gid', 'team']].drop_duplicates().values))
    rows = []
    for (gid, team), g in D[reg].groupby(['gid', 'team'], sort=False):
        av = ~g.absent.values
        if av.sum() < 5:
            continue
        if (gid, team) in k1 and g.absent.any():
            r = game_stats(g, True); r['group'] = 'one_absence'
        elif (gid, team) in k0:
            r = game_stats(g, False); r['group'] = 'no_absence'
        else:
            continue
        if r['total_pos'] >= 5:
            rows.append(r)
    T = pd.DataFrame(rows)
    T[['group', 'season', 'total_pos', 'top_gain', 'top_share', 'top2_share', 'n_ge3', 'to_starters', 'top_is_starter']].to_csv(OUT / 'placebo_games.csv', index=False)
    res = {}
    for name, G in T.groupby('group'):
        res[name] = dict(n=len(G), total_pos=round(float(G.total_pos.mean()), 2), top_gain_mean=round(float(G.top_gain.mean()), 2),
                         top_gain_median=round(float(G.top_gain.median()), 2), top_share=round(float(G.top_share.mean()), 3),
                         top2_share=round(float(G.top2_share.mean()), 3), n_ge3=round(float(G.n_ge3.mean()), 2),
                         to_starters=round(float(G.to_starters.mean()), 3), top_is_starter=round(float(G.top_is_starter.mean()), 3))
    rng = np.random.default_rng(0); a = T[T.group == 'one_absence']; z = T[T.group == 'no_absence']
    for c in ('top_gain', 'top_share', 'total_pos'):
        bs = [a[c].values[rng.integers(0, len(a), len(a))].mean() - z[c].values[rng.integers(0, len(z), len(z))].mean() for _ in range(2000)]
        res[f'diff_{c}'] = dict(mean=round(float(a[c].mean() - z[c].mean()), 3), ci=np.percentile(bs, [2.5, 97.5]).round(3).tolist())
    json.dump(res, open(OUT / 'placebo_matched.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
