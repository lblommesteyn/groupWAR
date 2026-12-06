"""Causal feasibility pass, part C2 (2026-12-06): is the subbing side's negative net (causal_feas.py part C) mechanical?

Subs enter at dead balls, often at the opponent's free throws after the subbing team's own foul, so the stint that
ends with the sub tends to finish with opponent points. Here, per one-sided within-period substitution:
  - net points of the subbing side in [t-135 s, t-15 s] and in [t-600 s, t-15 s] (score timeline from play-by-play,
    within the same period; windows truncated at the period start),
  - the dead-ball type: the last non-substitution play-by-play event at or before the sub (by event number):
    own foul / opponent foul / own timeout / opponent timeout / own turnover / opponent turnover / FT / other,
  - net points of the subbing side in [t, t+120 s] (what follows; regression to the mean predicts > 0 if subs follow
    runs that are noise).
Output: results/causal/feas2.json.  Run on the PC: python causal_feas2.py
"""
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

V3 = Path(r'C:\Users\LukeB\dev\groupWAR\v3')
sys.path.insert(0, str(V3))
from nba_build_graphs import clock_to_elapsed, parse_score  # noqa: E402
import causal_feas as cf  # noqa: E402

GAMES_FILES = [V3 / 'data/nba/games.parquet'] + [cf.LAT / f'games_{t}.parquet' for t in ('2325', '2526')]
COLS = ['game_id', 'eventnum', 'eventmsgtype', 'period', 'pctimestring', 'score', 'player1_id', 'player1_team_id',
        'player2_id']


def main():
    S, G, _ = cf.load()
    home = {}
    for f in GAMES_FILES:
        g = pd.read_parquet(f).drop_duplicates('game_id')
        for r in g.itertuples():
            home[str(r.game_id).zfill(10)] = (int(r.team_id_home), int(r.team_id_away))
    rows = []
    for f in cf.PBP:
        p = pd.read_parquet(f, columns=COLS)
        p['game_id'] = p.game_id.astype(str).str.zfill(10)
        p = p[p.game_id.isin(S.keys())]
        for gid, ev in p.groupby('game_id', sort=False):
            if gid not in home:
                continue
            h, a = home[gid]
            ev = ev.sort_values(['period', 'eventnum'])
            T, HP, AP, TY, TM, PER = [], [], [], [], [], []
            sc = (0, 0)
            for r in ev.itertuples():
                x = parse_score(r.score)
                if x is not None:
                    sc = x  # (visitor, home)
                T.append(cf.pbase(r.period) + clock_to_elapsed(r.pctimestring, r.period)); HP.append(sc[1]); AP.append(sc[0])
                tm = r.player1_team_id if r.player1_team_id in (h, a) else (r.player1_id if r.player1_id in (h, a) else 0)
                TY.append(r.eventmsgtype); TM.append(tm); PER.append(r.period)
            T, HP, AP, TY, TM, PER = map(np.array, (T, HP, AP, TY, TM, PER))
            on = None
            st = S[gid]
            for i in np.where(TY == 8)[0]:
                tm = TM[i]
                if tm not in (h, a):
                    continue
                side = 0 if tm == h else 1
                # count one-sided subs only: skip if the other team also subs at the same time
                same_t = np.where((TY == 8) & (T == T[i]))[0]
                if any(TM[j] not in (tm, 0) for j in same_t):
                    continue
                if i > 0 and TY[i - 1] == 8 and TM[i - 1] == tm and T[i - 1] == T[i]:
                    continue  # count a multi-player sub once
                t, per = T[i], PER[i]
                if t <= cf.pbase(per) + 1 or t >= cf.pend(per) - 1:
                    continue
                own = lambda k: (HP[k] - AP[k]) if side == 0 else (AP[k] - HP[k])

                def net_at(x):  # own net score at time x (last event at or before x, within game order up to i)
                    k = np.searchsorted(T[:i + 1], x, side='right') - 1
                    return own(k) if k >= 0 else 0
                lo = cf.pbase(per)
                n_short = own(i) - net_at(t - 15) if t - 15 > lo else np.nan
                w = lambda d: net_at(t - 15) - net_at(max(t - d, lo)) if t - 15 > lo else np.nan
                after_k = np.searchsorted(T, min(t + 120, cf.pend(per)), side='right') - 1
                n_after = own(after_k) - own(i)
                j = i - 1
                while j >= 0 and TY[j] == 8:
                    j -= 1
                ty, tt = (TY[j], TM[j]) if j >= 0 else (0, 0)
                kind = {6: 'foul', 9: 'timeout', 5: 'turnover', 3: 'ft', 7: 'violation', 1: 'made_fg', 2: 'missed_fg',
                        4: 'rebound'}.get(ty, 'other')
                if kind in ('foul', 'timeout', 'turnover'):
                    kind += '_own' if tt == tm else '_opp' if tt in (h, a) else '_unk'
                rows.append((gid, G[gid]['season'], per, kind, own(i) - net_at(t - 15) if t - 15 > lo else np.nan,
                             w(135), w(600), n_after, t - lo))
        print('done', f.name, len(rows), flush=True)
    df = pd.DataFrame(rows, columns=['gid', 'season', 'per', 'kind', 'last15', 'w120', 'w585', 'after120', 'into_per'])

    def summ(d):
        out = dict(n=len(d))
        g = d.groupby('gid')
        for c in ('last15', 'w120', 'w585', 'after120'):
            x = d[c].dropna()
            if not len(x):
                continue
            gs = x.groupby(d.loc[x.index, 'gid']).agg(['sum', 'size'])
            m = x.mean()
            se = float(np.sqrt(((gs['sum'] - gs['size'] * m) ** 2).sum()) / len(x))
            out[c] = [round(float(m), 3), round(se, 3)]
        return out
    out = dict(all=summ(df), by_kind={k: summ(d) for k, d in df.groupby('kind') if len(d) > 500},
               by_quarter={int(q): summ(d) for q, d in df.groupby('per') if q <= 4})
    print(json.dumps(out, indent=1))
    json.dump(out, open(cf.OUTD / 'feas2.json', 'w'), indent=1)
    df.to_parquet(cf.OUTD / 'subs.parquet')


if __name__ == '__main__':
    main()
