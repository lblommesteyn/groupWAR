"""IGGY_PICK.md F1 (reshuffle or like-for-like?) and F2 (calibration of T).
  python iggy_reshuffle.py  ->  results/iggy_pick/reshuffle.json      (PC: rows.parquet, pairs.pkl, probs.parquet)
"""
import json
import numpy as np
import pandas as pd

import iggy_v2 as v2
import iggy_pick as ip
from masked_paths import ROOT

OUT = ROOT / 'results/iggy_pick'


def game_stats(g, absence):
    av = ~g.absent.values; gain = (g.y - g.base).values[av]; pos = np.clip(gain, 0, None); tot = pos.sum()
    srt = np.sort(pos)[::-1]; st = g.startr.values[av] >= 0.5; top = np.argmax(gain)
    r = dict(season=int(g.season.iloc[0]), total_pos=tot, top_gain=srt[0], top_share=srt[0] / tot if tot > 0 else np.nan,
             top2_share=srt[:2].sum() / tot if tot > 0 else np.nan, n_ge3=int((pos >= 3).sum()),
             to_starters=pos[st].sum() / tot if tot > 0 else np.nan, top_is_starter=bool(st[top]))
    if absence:
        ab = g.absent.values; j = np.where(ab)[0][np.argmax(g.base.values[ab])]
        r['absent_starter'] = bool(g.startr.values[j] >= 0.5); r['absent_base'] = g.base.values[j]
    return r


def main():
    D, P = v2.load(); res = {}
    reg = (D['mode'] == 'regular')
    # one-absence games (same filter as iggy_pick) and no-absence placebo
    S1 = v2.strata(D)['a_one_absence']; k1 = set(map(tuple, D.loc[S1, ['gid', 'team']].drop_duplicates().values))
    nab = D.groupby(['gid', 'team']).absent.transform('sum') == 0
    k0 = set(map(tuple, D.loc[reg & nab & (D.n_abs == 0), ['gid', 'team']].drop_duplicates().values))
    A, Z = [], []
    for (gid, team), g in D[reg].groupby(['gid', 'team'], sort=False):
        if (gid, team) in k1:
            av = ~g.absent.values; gain = (g.y - g.base).values[av]
            if np.clip(gain, 0, None).sum() >= 5 and av.sum() >= 5 and g.absent.any():
                A.append(game_stats(g, True))
        elif (gid, team) in k0 and len(g) >= 5:
            Z.append(game_stats(g, False))
    A, Z = pd.DataFrame(A), pd.DataFrame(Z)
    q = lambda s: dict(mean=round(float(s.mean()), 3), median=round(float(s.median()), 3), p25=round(float(s.quantile(.25)), 3), p75=round(float(s.quantile(.75)), 3))
    res['n_games'] = dict(one_absence=len(A), no_absence=len(Z))
    for name, T in (('one_absence', A), ('no_absence_placebo', Z)):
        res[name] = dict(total_positive_gain=q(T.total_pos), top_gain_min=q(T.top_gain), top_share=q(T.top_share),
                         top2_share=q(T.top2_share), players_gaining_3plus=q(T.n_ge3), share_to_starters=q(T.to_starters),
                         top_is_starter=round(float(T.top_is_starter.mean()), 3))
    res['one_absence_by_absent_role'] = {('starter_out' if k else 'bench_out'): dict(
        n=len(T), top_share=round(float(T.top_share.mean()), 3), share_to_starters=round(float(T.to_starters.mean()), 3),
        top_is_starter=round(float(T.top_is_starter.mean()), 3), top_gain_min=round(float(T.top_gain.mean()), 2),
        absent_base=round(float(T.absent_base.mean()), 1)) for k, T in A.groupby('absent_starter')}
    res['by_season'] = {int(s): dict(n=len(T), top_share=round(float(T.top_share.mean()), 3), top_gain=round(float(T.top_gain.mean()), 2),
                                     placebo_top_gain=round(float(Z.loc[Z.season == s, 'top_gain'].mean()), 2))
                        for s, T in A.groupby('season')}
    # starters' "normal" share of positive gain (placebo) vs in absence games
    # Hsub pick == top gainer, from iggy_pick probs (test seasons only there)
    R = pd.read_parquet(OUT / 'probs.parquet')
    tg = R[R.top == 1]; hs = R.loc[R.groupby('g').s_Hsub.idxmax()]
    res['top_is_Hsub_pick_test'] = round(float(np.isin(tg.ix.values, hs.ix.values).mean()), 3)

    # ---- F2 calibration
    bins = [0, .05, .10, .20, .30, .50, 1.0001]; cal = {}
    for name, m in (('validate', R.season == 2025), ('test', R.season >= 2026)):
        E = R[m]; b = pd.cut(E.p_T, bins, right=False)
        T = E.groupby(b, observed=False).agg(n=('top', 'size'), mean_p=('p_T', 'mean'), rate=('top', 'mean'))
        ece = float((T.n * (T.mean_p - T.rate).abs()).sum() / T.n.sum())
        mx = E.loc[E.groupby('g').p_T.idxmax()]
        cal[name] = dict(table=[dict(bin=str(i), n=int(r.n), mean_p=round(float(r.mean_p), 3) if r.n else None,
                                     rate=round(float(r.rate), 3) if r.n else None) for i, r in T.iterrows()],
                         ece=round(ece, 4), mean_max_p=round(float(mx.p_T.mean()), 3), top1=round(float(mx.top.mean()), 3))
        big = [t for t in cal[name]['table'] if t['n'] >= 100]
        cal[name]['worst_big_bin_gap'] = round(max(abs(t['mean_p'] - t['rate']) for t in big), 3) if big else None
    cal['decision_calibrated'] = bool(cal['test']['ece'] <= 0.02 and (cal['test']['worst_big_bin_gap'] or 0) <= 0.05)
    res['calibration_T'] = cal
    json.dump(res, open(OUT / 'reshuffle.json', 'w'), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
