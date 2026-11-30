"""Old vs new skill distribution around real roster moves (descriptive; exploratory development data).

For each receiving team of a real move (in-season 2025-26 trade, or 2025-26 -> 2026-27 offseason move):
  before = team's 10 games before the arrival's first game for it; after = the 10 games from that game.
  composition c = on-court seconds x BORIS offensive mix, summed over players, / total  (6 archetypes, sums to 1)
  pair matrix  M = shared seconds x (mix_i (x) mix_j, symmetrised), / total  (6 x 6, sums to 1)
Player mixes are measured BEFORE the move (months before the move month; 2026 season for offseason moves),
so 'after' = old skills in the new rotation. Swap prediction: arrivals take exactly the departed players' seconds.
Placebo: same team, the two consecutive 10-game windows before 'before' (no forced arrival).
Caveat (AUDIT I3): the BORIS GMM was fitted on both seasons' possessions; fine for description.
Output results/trade_skill/trade_skill.json. PC (needs stints).
"""
import json, pickle
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd

R = Path('results'); LAT = R / 'latent'; OUT = R / 'trade_skill'; OUT.mkdir(exist_ok=True)
K = 6; W = 10
MIX = json.load(open(R / 'archetypes/mix.json'))['players']['off']


def mix_before(pid, date, offseason):
    p = MIX.get(str(pid))
    if p is None:
        return None
    if offseason:
        v = p['by_season'].get('2026')
    else:
        ms = [np.array(v) for m, v in p['by_month'].items() if m < date[:7]]
        v = np.mean(ms, 0) if ms else None
    v = np.array(v if v is not None else p['mix'], float)
    return v / v.sum()


gl = pd.read_parquet(LAT / 'gamelogs.parquet')
gl = gl[~gl.playoff & gl.game_id.str[:5].isin(['00225', '00226'])].copy()
gl['date'] = gl.game_date.astype(str).str[:10]
team_of = {(g, int(p)): int(t) for g, p, t in zip(gl.game_id, gl.player_id, gl.team_id)}

ON, SH = defaultdict(lambda: defaultdict(float)), defaultdict(lambda: defaultdict(float))
for f in ('ms2_stints_2526.pkl', 'ms2_stints_2627.pkl'):
    for s in pickle.load(open(LAT / f, 'rb'))['stints']:
        g = s['game_id']; dt = float(s['t1'] - s['t0'])
        if dt <= 0:
            continue
        for side in s['lineup']:
            ts = [team_of.get((g, int(p))) for p in side]; ts = [t for t in ts if t]
            if not ts:
                continue
            t = max(set(ts), key=ts.count); ps = sorted(int(p) for p in side)
            for a in range(5):
                ON[(g, t)][ps[a]] += dt
                for b in range(a + 1, 5):
                    SH[(g, t)][(ps[a], ps[b])] += dt

tg = gl[['team_id', 'game_id', 'date']].drop_duplicates().sort_values(['team_id', 'date'])
games = {t: list(zip(h.game_id, h.date)) for t, h in tg.groupby('team_id')}
abbr = dict(zip(gl.team_id, gl.team_abbreviation)); name = dict(zip(gl.player_id, gl.player_name))


def window(t, gids, date, offseason):
    on, sh = defaultdict(float), defaultdict(float)
    for g in gids:
        for p, v in ON[(g, t)].items():
            on[p] += v
        for k, v in SH[(g, t)].items():
            sh[k] += v
    mx = {p: mix_before(p, date, offseason) for p in on}
    tot = sum(on.values()); cov = sum(v for p, v in on.items() if mx[p] is not None) / max(tot, 1)
    c = np.zeros(K); M = np.zeros((K, K))
    for p, v in on.items():
        if mx[p] is not None:
            c += v * mx[p]
    for (a, b), v in sh.items():
        if mx[a] is not None and mx[b] is not None:
            o = np.outer(mx[a], mx[b]); M += v * (o + o.T) / 2
    return dict(on=on, mx=mx, c=c / c.sum(), M=M / M.sum(), cov=cov)


def tv(a, b):
    return 0.5 * float(np.abs(a - b).sum())


# moves: first game for a team after playing for another team (same season, or last 2025-26 team -> 2026-27)
gl = gl.sort_values('date'); events = {}
for p, h in gl.groupby('player_id'):
    prev = None
    for t, g, d, sea in zip(h.team_id, h.game_id, h.date, h.game_id.str[:5]):
        if prev is not None and t != prev[0]:
            off = prev[2] != sea
            if off or True:
                events.setdefault((int(t), g), []).append((int(p), int(prev[0]), off))
        prev = (t, g, sea)

res = []
for (t, g0), arr in events.items():
    gs = games[t]; k = [x[0] for x in gs].index(g0); d0 = gs[k][1]; off = arr[0][2]
    if k < 3 * W or k + W > len(gs):
        continue
    aft = [x[0] for x in gs[k:k + W]]; bef = [x[0] for x in gs[k - W:k]]; pre = [x[0] for x in gs[k - 2 * W:k - W]]
    if off and not all(x[0][:5] == '00225' for x in gs[k - W:k]):
        continue
    A = window(t, aft, d0, off); B = window(t, bef, d0, off); P = window(t, pre, d0, off)
    if min(A['cov'], B['cov']) < 0.8:
        continue
    ins = [p for p in A['on'] if p not in B['on']]; outs = [p for p in B['on'] if p not in A['on']]
    arr_sec = sum(A['on'][p] for p, _, _ in arr if p in A['on'])
    if arr_sec < 15 * 60 * 3:           # arrivals must play >= ~45 min total in the 10 games
        continue
    # swap prediction: incoming players take exactly the outgoing players' seconds
    tot_b = sum(B['on'].values()); cs = B['c'] * tot_b
    out_sec = sum(B['on'][p] for p in outs if B['mx'][p] is not None)
    for p in outs:
        if B['mx'][p] is not None:
            cs -= B['on'][p] * B['mx'][p]
    in_w = {p: A['on'][p] for p in ins if A['mx'][p] is not None}
    if in_w:
        s = sum(in_w.values())
        for p, v in in_w.items():
            cs += out_sec * v / s * A['mx'][p]
    cs = np.clip(cs, 0, None); cs /= cs.sum()
    res.append(dict(team=abbr[t], date=d0, offseason=off, arrivals=[name[p] for p, _, _ in arr],
                    arr_from=[abbr.get(f, f) for _, f, _ in arr], arr_min=round(arr_sec / 60, 1),
                    n_in=len(ins), n_out=len(outs), cov=round(min(A['cov'], B['cov']), 3),
                    c_before=B['c'].round(4).tolist(), c_after=A['c'].round(4).tolist(), c_swap=cs.round(4).tolist(),
                    M_before=B['M'].round(5).tolist(), M_after=A['M'].round(5).tolist(),
                    tv_c=tv(A['c'], B['c']), tv_c_placebo=tv(B['c'], P['c']), tv_c_swap=tv(A['c'], cs),
                    tv_M=tv(A['M'], B['M']), tv_M_placebo=tv(B['M'], P['M']),
                    arr_mix=[A['mx'][p].round(3).tolist() for p, _, _ in arr if A['mx'].get(p) is not None]))


def summ(sel):
    x = [r for r in res if sel(r)]
    if not x:
        return None
    f = lambda k: float(np.mean([r[k] for r in x]))
    rng = np.random.default_rng(0); d = np.array([r['tv_c'] - r['tv_c_placebo'] for r in x]); ds = np.array([r['tv_c_swap'] - r['tv_c'] for r in x])
    bs = lambda v: np.percentile([rng.choice(v, len(v)).mean() for _ in range(2000)], [2.5, 97.5]).round(4).tolist()
    return dict(n=len(x), tv_c=f('tv_c'), tv_c_placebo=f('tv_c_placebo'), tv_c_swap=f('tv_c_swap'),
                tv_M=f('tv_M'), tv_M_placebo=f('tv_M_placebo'), move_minus_placebo_ci=bs(d), swap_minus_nochange_ci=bs(ds))


out = dict(events=res, summary=dict(all=summ(lambda r: True), in_season=summ(lambda r: not r['offseason']),
                                     offseason=summ(lambda r: r['offseason'])))
json.dump(out, open(OUT / 'trade_skill.json', 'w'), indent=1)
print(json.dumps(out['summary'], indent=1))
for r in sorted(res, key=lambda r: -r['arr_min'])[:12]:
    print(r['team'], r['date'], 'off' if r['offseason'] else 'in', r['arrivals'], r['arr_from'], r['arr_min'], round(r['tv_c'], 3), round(r['tv_c_placebo'], 3), round(r['tv_c_swap'], 3))
