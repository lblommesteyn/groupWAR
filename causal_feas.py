"""Causal feasibility pass (2026-12-06). Descriptive counts only; no rating model is fit and nothing is tuned.

Questions:
  A. Foul trouble as a lineup shock. Trouble foul = the foul that takes a player to q+1 personal fouls in quarter q
     (2 in Q1, 3 in Q2, 4 in Q3, 5 in Q4; OT not used). How often is the player benched within 30 s, versus after a
     non-trouble foul in the same quarter (same dead-ball opportunity)? How much bench time does trouble add?
  B. Absences of regulars (played >= 20 min in each of the team's previous 5 games, absent today). Counts only;
     pregame-vs-late cannot be told apart without historical injury reports.
  C. Substitution reactivity. At each within-period stint boundary where exactly one side changes players, the net
     points of the subbing side over the stint just ended, and over its last 120 s. Under subs that ignore the score
     both means are 0. Split by whether the sub is "on template": a player's exit falls within 90 s of the median
     time of his corresponding exit (k-th exit of the game) over his previous 10 games.

Data: the fixed 2020-26 stint files (ms2_stints*.pkl) and their play-by-play (v3 pbp.parquet, pbp_2325, pbp_2526).
Only games before 2026-11-27. Output: results/causal/feas.json.  Run on the PC: python causal_feas.py
"""
import json, pickle, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

V3 = Path(r'C:\Users\LukeB\dev\groupWAR\v3')
sys.path.insert(0, str(V3))
from nba_build_graphs import clock_to_elapsed  # noqa: E402

ROOT = Path(__file__).parent
LAT = ROOT / 'results/latent'
OUTD = ROOT / 'results/causal'
HOLDOUT = '2026-11-27'
PBP = [V3 / 'data/nba/pbp.parquet', LAT / 'pbp_2325.parquet', LAT / 'pbp_2526.parquet']
STINTS = ['ms2_stints.pkl', 'ms2_stints_2325.pkl', 'ms2_stints_2526.pkl']
TECH = {11, 12, 16, 17, 18, 19, 25, 30}
COLS = ['game_id', 'eventnum', 'eventmsgtype', 'eventmsgactiontype', 'period', 'pctimestring', 'player1_id',
        'player1_team_id', 'homedescription', 'visitordescription']


def pbase(period):
    return (period - 1) * 720 if period <= 4 else 2880 + (period - 5) * 300


def pend(period):
    return pbase(period) + (720 if period <= 4 else 300)


def load():
    S, G = defaultdict(list), {}
    for f in STINTS:
        d = pickle.load(open(LAT / f, 'rb'))
        for gid, m in d['games'].items():
            if m['date'] < HOLDOUT:
                G[gid] = m
        for s in d['stints']:
            if s['game_id'] in G:
                S[s['game_id']].append(s)
    for gid in S:
        S[gid].sort(key=lambda s: s['t0'])
    fouls = defaultdict(list)
    for f in PBP:
        p = pd.read_parquet(f, columns=COLS)
        p = p[p.eventmsgtype == 6]
        p['game_id'] = p.game_id.astype(str).str.zfill(10)
        p = p[p.game_id.isin(S.keys()) & ~p.eventmsgactiontype.isin(TECH)]
        desc = (p.homedescription.fillna('') + ' ' + p.visitordescription.fillna('')).str.upper()
        p = p[~desc.str.contains('T.FOUL|TECHNICAL|DELAY|TAUNT|DEF. 3 SEC|DEFENSE 3 SECOND', regex=True)]
        p = p[p.player1_id > 0]
        for r in p.sort_values(['game_id', 'period', 'eventnum']).itertuples():
            t = pbase(r.period) + clock_to_elapsed(r.pctimestring, r.period)
            fouls[r.game_id].append((t, r.period, int(r.player1_id), int(r.eventnum)))
        print('pbp', f.name, len(p), flush=True)
    return S, G, fouls


def on_court(st):
    """Per player: list of (entry, exit) intervals; per side: set of players."""
    iv = defaultdict(list)
    for s in st:
        for side in (0, 1):
            for p in s['lineup'][side]:
                if iv[p] and iv[p][-1][1] == s['t0']:
                    iv[p][-1][1] = s['t1']
                else:
                    iv[p].append([s['t0'], s['t1']])
    return iv


def part_a(S, G, fouls):
    ev = []  # (season, trouble, benched30, extra_off_seconds, player, gid, quarter, team_minutes_share)
    for gid, fl in fouls.items():
        iv = on_court(S[gid]); cnt = defaultdict(int)
        gend = S[gid][-1]['t1']
        for t, q, p, _ in fl:
            cnt[p] += 1
            if q > 4 or p not in iv:
                continue
            cur = [x for x in iv[p] if x[0] < t <= x[1] + 1e-9]
            if not cur:
                continue
            ex = cur[0][1]
            if ex >= gend - 1e-9:
                continue
            benched = ex - t <= 30
            nxt = [x[0] for x in iv[p] if x[0] >= ex]
            off = (nxt[0] if nxt else gend) - ex
            trouble = cnt[p] == q + 1
            ev.append((G[gid]['season'], int(trouble), int(benched), off if benched else 0.0, p, gid, q, int(not nxt)))
    df = pd.DataFrame(ev, columns=['season', 'trouble', 'benched', 'off', 'p', 'gid', 'q', 'no_return'])
    nonq = df[(df.trouble == 0)]
    out = {'fouls_on_court': len(df), 'by_quarter': {}}
    for q in (1, 2, 3, 4):
        a, b = df[(df.q == q) & (df.trouble == 1)], nonq[nonq.q == q]
        out['by_quarter'][q] = dict(trouble_n=len(a), trouble_bench30=round(a.benched.mean(), 3),
                                    other_n=len(b), other_bench30=round(b.benched.mean(), 3),
                                    trouble_off_min_when_benched=round(a[a.benched == 1].off.mean() / 60, 2),
                                    other_off_min_when_benched=round(b[b.benched == 1].off.mean() / 60, 2),
                                    trouble_no_return=round(a[a.benched == 1].no_return.mean(), 3))
    tr = df[df.trouble == 1]
    ngames = len({g for g in S})
    shock = tr[tr.benched == 1]
    out.update(games=ngames, trouble_events=len(tr), trouble_benched=len(shock),
               benched_per_team_game=round(len(shock) / (2 * ngames), 3),
               bench_minutes_total=round(shock.off.sum() / 60), players_with_20_benchings=int((shock.p.value_counts() >= 20).sum()),
               players_with_50_benchings=int((shock.p.value_counts() >= 50).sum()),
               per_season={int(k): int(v) for k, v in shock.groupby('season').size().items()})
    return out, shock


def minutes_by_game(S):
    m = {}
    for gid, st in S.items():
        d = defaultdict(float)
        for s in st:
            for side in (0, 1):
                for p in s['lineup'][side]:
                    d[(p, side)] += (s['t1'] - s['t0']) / 60
        m[gid] = d
    return m


def part_b(S, G, M):
    """Regular absences: a player with >= 20 min in each of his last 5 appearances misses games in which >= 3 of his
    last-game teammates played together on one side, before he next appears."""
    import bisect
    games = sorted(S, key=lambda g: (G[g]['date'], g))
    dates = [G[g]['date'] for g in games]
    sides = {g: [{p for (p, s) in M[g] if s == side} for side in (0, 1)] for g in games}
    hist = defaultdict(list)
    for g in games:
        for (p, side), mn in M[g].items():
            hist[p].append((G[g]['date'], g, mn, side))
    absences = []
    for p, h in hist.items():
        for i in range(5, len(h)):
            if min(x[2] for x in h[i - 5:i]) < 20:
                continue
            d0, g0, _, s0 = h[i - 1]
            mates = sides[g0][s0] - {p}
            lo, hi = bisect.bisect_right(dates, d0), bisect.bisect_left(dates, h[i][0])
            missed = [games[j] for j in range(lo, hi) if any(len(x & mates) >= 3 for x in sides[games[j]])]
            if missed:
                absences.append((G[missed[0]]['season'], p, len(missed)))
    df = pd.DataFrame(absences, columns=['season', 'p', 'len'])
    return dict(regular_absence_spells=len(df), missed_games=int(df.len.sum()), spells_1_to_2_games=int((df.len <= 2).sum()),
                per_season={int(k): int(v) for k, v in df.groupby('season').size().items()})


def part_c(S, G):
    rows = []
    for gid, st in S.items():
        iv_ex = defaultdict(list)  # player -> exit times (for template)
        for a, b in zip(st[:-1], st[1:]):
            if a['t1'] != b['t0']:
                continue
            t = a['t1']
            per = next(k for k in range(1, 12) if t < pend(k) + 1e-9)
            if abs(t - pend(per)) < 1e-9 or abs(t - pbase(per)) < 1e-9:
                continue  # period boundary
            ch = [side for side in (0, 1) if a['lineup'][side] != b['lineup'][side]]
            if len(ch) != 1:
                continue
            side = ch[0]
            outs = set(a['lineup'][side]) - set(b['lineup'][side])
            net = a['pts'][side] - a['pts'][1 - side]
            # last-120 s net from the preceding stints of this game
            t_lo = t - 120; n120 = 0.0
            for s in st:
                if s['t1'] <= t_lo or s['t0'] >= t:
                    continue
                frac = (min(s['t1'], t) - max(s['t0'], t_lo)) / max(s['t1'] - s['t0'], 1e-9)
                n120 += frac * (s['pts'][side] - s['pts'][1 - side])
            rows.append((gid, G[gid]['season'], G[gid]['date'], t, per, side, net, n120, a['t1'] - a['t0'],
                         sum(a['poss_team']) / 2, tuple(sorted(outs))))
    df = pd.DataFrame(rows, columns=['gid', 'season', 'date', 't', 'per', 'side', 'net', 'n120', 'dur', 'poss', 'outs'])
    # template: for each player, his k-th exit time in a game vs the median of his k-th exits in his previous 10 games
    ex = []
    for r in df.itertuples():
        for p in r.outs:
            ex.append((p, r.date, r.gid, r.t, r.Index))
    E = pd.DataFrame(ex, columns=['p', 'date', 'gid', 't', 'row']).sort_values(['p', 'date', 'gid', 't'])
    E['k'] = E.groupby(['p', 'gid']).cumcount()
    on_tpl = {}
    for (p, k), g in E.groupby(['p', 'k']):
        ts = g.t.to_numpy(); rws = g.row.to_numpy()
        for i in range(10, len(ts)):
            med = np.median(ts[i - 10:i])
            on_tpl[rws[i]] = on_tpl.get(rws[i], True) and abs(ts[i] - med) <= 90
    df['tpl'] = df.index.map(lambda i: on_tpl.get(i, np.nan))

    def summ(d):
        g = d.groupby('gid')[['net', 'n120']].sum(); n = d.groupby('gid').size()
        k = len(g)
        mean_net, mean120 = d.net.mean(), d.n120.mean()
        # game-clustered SE of the mean
        se = lambda col: float(np.sqrt(((g[col] - n * d[col].mean()) ** 2).sum()) / len(d))
        return dict(n=len(d), games=k, net_mean=round(mean_net, 3), net_se=round(se('net'), 3),
                    last120_mean=round(mean120, 3), last120_se=round(se('n120'), 3))
    out = dict(all=summ(df), on_template=summ(df[df.tpl == True]), off_template=summ(df[df.tpl == False]),  # noqa: E712
               template_share=round(float((df.tpl == True).sum() / df.tpl.notna().sum()), 3),  # noqa: E712
               by_quarter={int(q): summ(d) for q, d in df.groupby('per') if q <= 4},
               q4_close=summ(df[(df.per == 4)]))
    return out


def main():
    S, G, fouls = load()
    print('games', len(S), flush=True)
    A, shock = part_a(S, G, fouls)
    print(json.dumps(A, indent=1), flush=True)
    C = part_c(S, G)
    print(json.dumps(C, indent=1), flush=True)
    M = minutes_by_game(S)
    B = part_b(S, G, M)
    print(json.dumps(B, indent=1), flush=True)
    OUTD.mkdir(parents=True, exist_ok=True)
    json.dump(dict(A=A, B=B, C=C), open(OUTD / 'feas.json', 'w'), indent=1)
    shock.to_parquet(OUTD / 'foul_shocks.parquet')


if __name__ == '__main__':
    main()
