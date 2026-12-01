"""Turn saved BOWEN result files into the .dat tables the LaTeX figures read. No model is run.
Inputs: results/world/bowen_eval.json, bowen_players.json, results/bowen_review/diagnostics.json,
results/bowen_review/miss/*.json, results/context/players.json (names only).
CIs for correlations without a saved bootstrap use the Fisher z approximation, 1/sqrt(n-3).
  .venv/bin/python paper/bowen/make_data.py   (from the repo root)
"""
import json, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'tex/data'
W, R = ROOT / 'results/world', ROOT / 'results/bowen_review'


def fisher(r, n):
    z, se = math.atanh(r), 1 / math.sqrt(n - 3)
    return math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)


def main():
    ev = json.load(open(W / 'bowen_eval.json')); dg = json.load(open(R / 'diagnostics.json'))
    P = json.load(open(W / 'bowen_players.json'))
    # team scheme depth: number of teams with both seasons (as bowen_eval.py computes it)
    teams = {s: {v['team'] for k, v in P.items() if k.endswith(s)} for s in ('2026', '2027')}
    n_teams = len(teams['2026'] & teams['2027'])
    rows = [  # y, label key, r, lo, hi, n, kind (0 = Fisher, 1 = bootstrap)
        ('sh26', ev['reliability_split_half']['2026']['exec_depth'], ev['reliability_split_half']['2026']['players']),
        ('sh27', ev['reliability_split_half']['2027']['exec_depth'], ev['reliability_split_half']['2027']['players']),
        ('cs', ev['cross_season']['exec_depth'], ev['cross_season']['players']),
        ('stay', ev['stayers']['exec_depth_r'], ev['stayers']['n']),
        ('move', ev['movers']['exec_depth_r'], ev['movers']['n']),
        ('dsh26', ev['reliability_split_half']['2026']['exec_ft'], ev['reliability_split_half']['2026']['players']),
        ('dsh27', ev['reliability_split_half']['2027']['exec_ft'], ev['reliability_split_half']['2027']['players']),
        ('dcs', ev['cross_season']['exec_ft'], ev['cross_season']['players']),
        ('dmove', ev['movers']['exec_ft_r'], ev['movers']['n']),
        ('tsd', ev['team_scheme_depth_cross_season_r'], n_teams),
        ('sown_move', ev['movers']['scheme_r_own_prev'], ev['movers']['n']),
        ('sown_stay', ev['stayers']['scheme_r_own_prev'], ev['stayers']['n']),
    ]
    out = []
    for key, r, n in rows:
        lo, hi = fisher(r, n); out.append((key, r, lo, hi, n, 0))
    sf = dg['scheme_follows_new_team']
    out.append(('snew_lso', sf['leave_self_out']['r'], *sf['leave_self_out']['ci'], sf['leave_self_out']['n'], 1))
    out.append(('sold_lso', sf['old_team_leave_self_out']['r'], *sf['old_team_leave_self_out']['ci'], sf['old_team_leave_self_out']['n'], 1))
    for k, v in dg['cross_situation_consistency'].items():
        out.append((k, v['r'], *v['ci'], v['n'], 1))
    with open(OUT / 'corr.dat', 'w') as f:
        f.write('key r lo hi n boot\n')
        for i, (k, r, lo, hi, n, b) in enumerate(out):
            f.write(f'{k} {r:.3f} {lo:.3f} {hi:.3f} {n} {b}\n')
    # two panels for the dot plot, top row first: (a) the player's deviation, (b) scheme and situations
    for name, keys in (('corr_a', ['sh26', 'sh27', 'cs', 'stay', 'move', 'dsh26', 'dsh27', 'dcs', 'dmove']),
                       ('corr_b', ['tsd', 'sown_stay', 'sown_move', 'snew_lso', 'sold_lso', 'onball_vs_help',
                                   'perimeter_vs_help', 'onball_vs_perimeter', 'help_vs_interior'])):
        d = {o[0]: o for o in out}
        with open(OUT / f'{name}.dat', 'w') as f:
            f.write('y key r em ep n boot\n')
            for i, k in enumerate(keys):
                _, r, lo, hi, n, b = d[k]
                f.write(f'{len(keys) - 1 - i} {k} {r:.3f} {r - lo:.3f} {hi - r:.3f} {n} {b}\n')
    # split-half scatter, signed depth, 2025-26 and 2026-27
    for s in ('2026', '2027'):
        with open(OUT / f'split_{s}.dat', 'w') as f:
            f.write('odd even\n')
            for k, v in P.items():
                if k.endswith(s):
                    f.write(f"{v['half_d'][0]:.3f} {v['half_d'][1]:.3f}\n")
    # movers and stayers: signed depth deviation 2025-26 vs 2026-27
    for grp in ('movers', 'stayers'):
        with open(OUT / f'{grp}.dat', 'w') as f:
            f.write('s26 s27\n')
            for k, v in P.items():
                if not k.endswith('2026'):
                    continue
                w = P.get(k[:-4] + '2027')
                if w is None:
                    continue
                if (v['team'] != w['team']) == (grp == 'movers'):
                    f.write(f"{v['exec_depth']:.3f} {w['exec_depth']:.3f}\n")
    # named players with the largest signed depth deviation, 2025-26 (names from the context page)
    names = {r['id']: r['name'] for r in json.load(open(ROOT / 'results/context/players.json'))['players']}
    S = [(v['exec_depth'], int(k.split('_')[0]), v) for k, v in P.items() if k.endswith('2026') and not str(names.get(int(k.split('_')[0]), '0')).isdigit()]
    S.sort(key=lambda x: x[0])
    pick = S[:6] + S[-6:]
    with open(OUT / 'players.dat', 'w') as f:
        f.write('y name dev odd even nxt frames\n')
        for i, (d, pid, v) in enumerate(pick):
            w = P.get(f'{pid}_2027'); nxt = f"{w['exec_depth']:.3f}" if w else 'nan'
            f.write(f"{i} {{{names[pid]}}} {d:.3f} {v['half_d'][0]:.3f} {v['half_d'][1]:.3f} {nxt} {v['frames']}\n")
    # miss distribution
    h = json.load(open(R / 'miss/miss_hist.json'))['rows']
    with open(OUT / 'misshist.dat', 'w') as f:
        f.write('x scheme baseline\n')
        for r in h:
            f.write(f"{r['miss_ft'] + 0.5} {100 * r['scheme_share']:.3f} {100 * r['baseline_share']:.3f}\n")
    t = json.load(open(R / 'miss/miss_time.json'))['rows']
    with open(OUT / 'misstime.dat', 'w') as f:
        f.write('x median p90 frames\n')
        for r in t:
            f.write(f"{r['seconds'] + 1} {r['median_ft']} {r['p90_ft']} {r['frames']}\n")
    print('teams in both seasons', n_teams, '; rows', len(out))


if __name__ == '__main__':
    main()
