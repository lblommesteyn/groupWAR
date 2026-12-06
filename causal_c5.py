"""CAUSAL.md C5 (protocol 90daec0): referee crews as an instrument for foul trouble.  python causal_c5.py  (PC)
Needs results/causal/officials_espn.jsonl (fetch_officials_espn.py on the Mac) and results/causal/c2_events.pkl (C2)."""
import json, pickle
from collections import defaultdict

import numpy as np
from nba_api.stats.static import teams as nteams

import causal_common as cc
import causal_feas as cf
import next_common as nc

ESPN = {'GS': 'GSW', 'NY': 'NYK', 'SA': 'SAS', 'NO': 'NOP', 'UTAH': 'UTA', 'WSH': 'WAS'}


def ols(A, y, w=None):
    w = np.ones(len(y)) if w is None else w; sw = np.sqrt(w)
    return np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]


def main():
    S, G, fouls = cf.load()
    TM = nc.games_table()
    tid = {t['abbreviation']: t['id'] for t in nteams.get_teams()}
    off = {}
    for l in open(cf.OUTD / 'officials_espn.jsonl'):
        r = json.loads(l)
        h = tid.get(ESPN.get(r['home'], r['home']))
        if h and r['officials']:
            off[(r['date'], h)] = r['officials']
    games = [g for g in S if g in TM and (G[g]['date'], TM[g][0]) in off and not G[g]['playoff']]
    print('games with crews', len(games), 'of', len(S), flush=True)
    nf = {g: len(fouls[g]) for g in games}
    tot, cnt = defaultdict(float), defaultdict(int)
    for g in games:
        for o in off[(G[g]['date'], TM[g][0])]:
            tot[o] += nf[g]; cnt[o] += 1
    s = {}
    for g in games:
        v = [(tot[o] - nf[g]) / (cnt[o] - 1) for o in off[(G[g]['date'], TM[g][0])] if cnt[o] >= 21]
        if v:
            s[g] = np.mean(v)
    games = [g for g in games if g in s]
    ev = cc.bench_events(qmax=3)
    tb = defaultdict(int)
    for e in ev:
        tb[e['gid']] += e['trouble'] * 1
    # team previous-season net per 100 (stints)
    tn = defaultdict(lambda: [0.0, 0.0])
    for g, st in S.items():
        if g not in TM:
            continue
        h, a = TM[g][0], TM[g][1]; se = G[g]['season']
        for x in st:
            d = x['pts'][0] - x['pts'][1]; p = sum(x['poss_team']) / 2
            tn[(h, se)][0] += d; tn[(h, se)][1] += p; tn[(a, se)][0] -= d; tn[(a, se)][1] += p
    prev = lambda t, se: 100 * tn[(t, se - 1)][0] / tn[(t, se - 1)][1] if tn[(t, se - 1)][1] > 0 else np.nan
    season = np.array([G[g]['season'] for g in games]); seasons = sorted(set(season))
    F = np.column_stack([(season == x).astype(float) for x in seasons])
    z = np.array([s[g] for g in games]); z = (z - z.mean()) / z.std()
    y_tb = np.array([tb[g] for g in games], float)
    gap = np.array([abs(prev(TM[g][0], G[g]['season']) - prev(TM[g][1], G[g]['season'])) for g in games])
    tot_pts = np.array([sum(G[g]['final']) for g in games], float)
    hm = np.array([G[g]['final'][0] - G[g]['final'][1] for g in games], float)
    fpg = np.array([nf[g] for g in games], float)
    # C2 events (duncan2) split by strictness
    E = pickle.load(open(cf.OUTD / 'c2_events.pkl', 'rb'))
    E = [e for e in E if e['trouble'] == 1 and e['gid'] in s]
    med = np.median(z); zg = dict(zip(games, z))
    hi = np.array([zg[e['gid']] > med for e in E])
    xe = -np.array([e['D_duncan'] for e in E]); ye = np.array([e['y'] - e['P_duncan'] - e['D_duncan'] for e in E])
    we = 1 / np.array([e['poss'] for e in E])
    gix = {g: i for i, g in enumerate(games)}; eg = np.array([gix[e['gid']] for e in E])

    def stat(mult):
        A = np.column_stack([F, z]); out = {}
        b = ols(A, y_tb, mult); r = y_tb - A @ b
        out['fs_slope'] = b[-1]
        # F statistic (single instrument) = t^2, heteroskedasticity-naive, on this draw's weights
        Az = np.column_stack([F, z])
        out['fouls_slope'] = ols(Az, fpg, mult)[-1]
        ok = np.isfinite(gap)
        out['gap_slope'] = ols(np.column_stack([F[ok], z[ok]]), gap[ok], mult[ok])[-1]
        out['total_slope'] = ols(Az, tot_pts, mult)[-1]
        out['home_margin_slope'] = ols(Az, hm, mult)[-1]
        m = mult[eg]
        for nm, sel in (('beta_strict', hi), ('beta_lenient', ~hi)):
            A2 = np.column_stack([np.ones(sel.sum()), xe[sel]])
            out[nm] = ols(A2, ye[sel], (we * m)[sel])[-1]
        out['beta_diff'] = out['beta_strict'] - out['beta_lenient']
        return out
    point = stat(np.ones(len(games)))
    A = np.column_stack([F, z]); b = ols(A, y_tb); r = y_tb - A @ b
    se_b = np.sqrt((r ** 2).sum() / (len(r) - A.shape[1]) * np.linalg.inv(A.T @ A)[-1, -1])
    rng = np.random.default_rng(0)
    draws = [stat(np.bincount(rng.integers(0, len(games), len(games)), minlength=len(games)).astype(float)) for _ in range(2000)]
    ci = {k: [round(float(np.percentile([d[k] for d in draws], q)), 4) for q in (2.5, 97.5)] for k in point}
    out = dict(games=len(games), officials=int(sum(1 for o in cnt if cnt[o] >= 21)), mean_trouble_per_game=round(float(y_tb.mean()), 3),
               mean_fouls_per_game=round(float(fpg.mean()), 2), first_stage_F=round(float((b[-1] / se_b) ** 2), 1),
               c2_events=len(E), point={k: round(float(v), 4) for k, v in point.items()}, ci95=ci)
    print(json.dumps(out, indent=1))
    json.dump(out, open(cf.OUTD / 'c5.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
