"""Audit of tracking_metrics.py's own holder sequence before its passing features are used (OFFBALL_NEXT.md §5).

tracking_metrics.holders: nearest player of EITHER team within 3.5 ft of a ball below 8 ft, carried through <= 0.6 s
ball dropouts; segments of the same holder; game() drops segments < 0.2 s unless a shot is linked. Passes are counted
only between consecutive segments of the same team, so a defender segment between two attackers turns a completed
pass into a 'lost_pass' for the passer (if within 1.2 s and not near the rim) and removes the pass and its pot_ast.

Variant (clean): a defender segment shorter than 1 s, inside a period, with the same attacking team holding right
before and after, is removed (and the two attacker segments merge if they are the same player). Everything else in
tracking_metrics.game is unchanged. Regular-season games, all 553.
Checks: counts raw vs clean; player-level rates raw vs clean; external agreement with box scores per player over the
season (passes vs AST, lost passes vs TOV, potential assists vs AST).
  python tm_holder_audit.py -> results/holder_audit/tracking_metrics.json, event_counts_clean.pkl
"""
import json, pickle, zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from masked_paths import ROOT, ARCHIVE
import tracking_metrics as tm

OUT = ROOT / 'results/holder_audit'
_orig = tm.holders


def holders_clean(T, P, B, players, on):
    hold, segs = _orig(T, P, B, players, on)
    team = [tm.team_of(on, s[1], s[0]) for s in segs]
    keep = []; removed = 0
    for i, s in enumerate(segs):
        if 0 < i < len(segs) - 1 and team[i - 1] is not None and team[i - 1] == team[i + 1] and team[i] not in (None, team[i - 1]) \
                and P[segs[i - 1][2]] == P[s[1]] == P[segs[i + 1][1]] and T[s[2]] - T[s[1]] < 1000:
            removed += 1; continue
        keep.append(list(s))
    merged = []
    for s in keep:
        if merged and merged[-1][0] == s[0] and P[merged[-1][2]] == P[s[1]] and T[s[1]] - T[merged[-1][2]] <= 1200:
            merged[-1][2] = s[2]
        else:
            merged.append(s)
    return hold, merged


def run(args):
    task, clean = args
    tm.holders = holders_clean if clean else _orig
    b, c = tm.game(task)
    return b.rstrip('/').rsplit('/', 1)[1], c


def tasks():
    SH = tm.SHOTS
    al = [json.loads(l) for l in open(SH / 'alignment.jsonl')]
    xf = [json.loads(l) for l in open(ROOT / 'results/embed/shots_xfg.jsonl')]
    feats = {(r['game_id'], r['event_id']): r for r in map(json.loads, open(SH / 'features.jsonl'))}
    by = defaultdict(list)
    for a, x in zip(al, xf):
        f = feats.get((a['game_id'], a['event_id']))
        if f is not None:
            by[a['game_id']].append(dict(x, release_idx=f['release_idx'], rim_idx=f['rim_idx'], event_id=a['event_id']))
    with zipfile.ZipFile(ARCHIVE) as zz:
        bases = sorted(n.rsplit('tracking.jsonl.gz', 1)[0] for n in zz.namelist() if n.endswith('tracking.jsonl.gz') and '/00225' in n)
    return [(b, by.get(b.rstrip('/').rsplit('/', 1)[1], [])) for b in bases]


def main():
    T_ = tasks(); raw = pickle.load(open(ROOT / 'results/metrics/event_counts.pkl', 'rb'))
    clean = {}
    with ProcessPoolExecutor(8) as ex:
        for gid, c in ex.map(run, [(t, True) for t in T_], chunksize=2):
            clean[gid] = c
    pickle.dump(clean, open(OUT / 'event_counts_clean.pkl', 'wb'))
    gids = sorted(set(clean) & set(raw))
    keys = ('passes', 'catches', 'lost_pass', 'pot_ast', 'touches', 'drives', 'drive_kick', 'help_n', 'cuts')
    tot = {v: {k: sum(c.get(k, 0) for g in gids for c in src[g].values()) for k in keys} for v, src in (('raw', raw), ('clean', clean))}
    # per player season sums
    def season(src):
        S = defaultdict(lambda: defaultdict(float))
        for g in gids:
            for p, c in src[g].items():
                for k in keys:
                    S[p][k] += c.get(k, 0)
        return S
    Sr, Sc = season(raw), season(clean)
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet'); gl = gl[gl.game_id.isin(gids)]
    box = gl.groupby('player_id')[['min', 'ast', 'tov']].sum()
    ps = [p for p in box.index if box.loc[p, 'min'] >= 500 and p in Sr and p in Sc]
    rate = lambda S, k: np.array([36 * S[p][k] / box.loc[p, 'min'] for p in ps])
    b = lambda k: np.array([36 * box.loc[p, k] / box.loc[p, 'min'] for p in ps])
    r = lambda x, y: float(np.corrcoef(x, y)[0, 1])
    R = dict(games=len(gids), totals=tot,
             change_pct={k: 100 * (tot['clean'][k] - tot['raw'][k]) / max(tot['raw'][k], 1) for k in keys},
             players_500min=len(ps),
             player_rate_r_raw_vs_clean={k: r(rate(Sr, k), rate(Sc, k)) for k in ('passes', 'lost_pass', 'pot_ast', 'drives', 'help_n')},
             lost_pass_share={v: float(np.mean([S[p]['lost_pass'] / max(S[p]['passes'] + S[p]['lost_pass'], 1) for p in ps])) for v, S in (('raw', Sr), ('clean', Sc))},
             box_agreement={v: dict(passes_vs_ast=r(rate(S, 'passes'), b('ast')), pot_ast_vs_ast=r(rate(S, 'pot_ast'), b('ast')),
                                    lost_pass_vs_tov=r(rate(S, 'lost_pass'), b('tov')))
                            for v, S in (('raw', Sr), ('clean', Sc))})
    json.dump(R, open(OUT / 'tracking_metrics.json', 'w'), indent=1, default=float)
    print(json.dumps(R, indent=1, default=float))


if __name__ == '__main__':
    main()
