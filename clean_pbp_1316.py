"""FRESH1516.md data fix: rebuild the running score in the 2013-16 play-by-play from the events.

For those seasons the playbyplayv3 endpoint returns "0" for scoreHome / scoreAway on most non-scoring events (82%)
and on 8% of made shots, so fetch_pbp.py writes "0 - 0" and ms_stints.py reads it as a score reset (15,700 stints
with negative points). Here the score is recomputed per game in (period, eventnum) order: made field goal (type 1)
= 3 if '3PT' in its description else 2, made free throw (type 3, no 'MISS') = 1, side from player1_team_id; written
as "visitor - home" on scoring events and None elsewhere (as the 2023-26 files). ms_stints.py still drops any game
whose stint points do not add up to the official final.
  python clean_pbp_1316.py [TAG]   -> results/latent/pbp_<TAG>c.parquet (default 1316)
"""
import sys
import pandas as pd
from masked_paths import ROOT

LAT = ROOT / 'results/latent'


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else '1316'
    p = pd.read_parquet(LAT / f'pbp_{tag}.parquet')
    g = pd.read_parquet(LAT / f'games_{tag}.parquet').drop_duplicates('game_id').set_index('game_id')
    p = p.sort_values(['game_id', 'period', 'eventnum'], kind='stable').reset_index(drop=True)
    home = p.game_id.map(g.team_id_home).astype(int); away = p.game_id.map(g.team_id_away).astype(int)
    desc = p.homedescription.fillna('') + ' ' + p.visitordescription.fillna('')
    pts = (p.eventmsgtype == 1) * (2 + desc.str.contains('3PT')) + ((p.eventmsgtype == 3) & ~desc.str.contains('MISS')) * 1
    t = p.player1_team_id.fillna(0).astype(int)
    ph, pa = pts * (t == home), pts * (t == away)
    lost = int(((pts > 0) & (t != home) & (t != away)).sum())
    ch, ca = ph.groupby(p.game_id).cumsum(), pa.groupby(p.game_id).cumsum()
    p['score'] = (ca.astype(str) + ' - ' + ch.astype(str)).where(pts > 0, None)
    fin = pd.DataFrame(dict(h=ch, a=ca, gid=p.game_id)).groupby('gid').last()
    ok = (fin.h == g.loc[fin.index, 'pts_home']) & (fin.a == g.loc[fin.index, 'pts_away'])
    print(f'scoring events without a team: {lost}; games whose rebuilt final matches: {int(ok.sum())} of {len(ok)}')
    p.to_parquet(LAT / f'pbp_{tag}c.parquet')


if __name__ == '__main__':
    main()
