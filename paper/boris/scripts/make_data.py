"""Turn saved BORIS result files into the .dat tables used by the paper's pgfplots figures.

No model is refit here. Inputs (all read-only):
  results/archetypes/mix.json          archetype_mix.py output (mixture profiles, per-player mixes, contexts)
  results/archetypes/validate.json     boris_validate.py output (split-half and teammate-shift replication)
  results/context/players.json         player names (player_context.py)
  results/corrected/movers_trk.json    corrected_movers_trk.py output
  results/iggy_v2/eval.json            iggy_v2.py output (archetype arms)
  results/trade_skill/trade_skill.json trade_skill.py output
  paper/boris/sources/ms_movers_trk_pc.json   copy of results/latent/ms_movers_trk.json (PC)
  paper/boris/sources/trk_bench_round1_pc.json copy of results/trk/bench_round1.json (PC)
Derived quantities computed here (summaries of saved files, labelled in the paper): cross-season correlation of
per-season mixes, stickiness summary, entropy and maximum share, handler-context shifts, Fisher-z intervals.
  .venv/bin/python paper/boris/scripts/make_data.py      (from the repo root)
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'paper/boris/tex/data'
SRC = ROOT / 'paper/boris/sources'
OUT.mkdir(parents=True, exist_ok=True)

mix = json.load(open(ROOT / 'results/archetypes/mix.json'))
val = json.load(open(ROOT / 'results/archetypes/validate.json'))
names = {str(p['id']): p['name'] for p in json.load(open(ROOT / 'results/context/players.json'))['players']}
OFFN = ['One-touch swing', 'Second-side creator', 'Interior off-ball', 'Spacer', 'Interior hub', 'Lead handler']
DEFN = ['Low man', 'Ball pressure', 'Rim protector', 'Perimeter stay-home', 'Point-of-attack contain']
summary = {}


def fisher(r, n):
    z = np.arctanh(r); s = 1 / np.sqrt(n - 3)
    return np.tanh(z - 1.96 * s), np.tanh(z + 1.96 * s)


# ---------------------------------------------------------------- reliability: split-half (saved) and cross-season (derived)
for side, k, nm in (('off', 6, OFFN), ('def', 5, DEFN)):
    pl = mix['players'][side]
    both = [v for v in pl.values() if '2026' in v['by_season'] and '2027' in v['by_season']]
    A = np.array([v['by_season']['2026'] for v in both]); B = np.array([v['by_season']['2027'] for v in both])
    cs = [float(np.corrcoef(A[:, c], B[:, c])[0, 1]) for c in range(k)]
    sh = val[side]['mix_split_half_r']; nsh = len(pl)
    th = val[side]['teammate_shift_half_r']; nth = val[side]['teammate_shift_half_n']
    ts = val[side]['teammate_shift_season_r']; nts = val[side]['teammate_shift_season_n']
    summary[side] = dict(players=len(pl), cross_season_n=len(both), cross_season_r=[round(x, 3) for x in cs])
    with open(OUT / f'rel_{side}.dat', 'w') as f:
        f.write('y name sh sh_lo sh_hi cs cs_lo cs_hi\n')
        for c in range(k):
            lo, hi = fisher(sh[c], nsh); lo2, hi2 = fisher(cs[c], len(both))
            f.write(f'{c} {{{nm[c]}}} {sh[c]:.3f} {sh[c] - lo:.3f} {hi - sh[c]:.3f} {cs[c]:.3f} {cs[c] - lo2:.3f} {hi2 - cs[c]:.3f}\n')
    with open(OUT / f'shift_{side}.dat', 'w') as f:
        f.write('y name half half_lo half_hi season season_lo season_hi\n')
        for c in range(k):
            lo, hi = fisher(th[c], nth); lo2, hi2 = fisher(ts[c], nts)
            f.write(f'{c} {{{nm[c]}}} {th[c]:.3f} {th[c] - lo:.3f} {hi - th[c]:.3f} {ts[c]:.3f} {ts[c] - lo2:.3f} {hi2 - ts[c]:.3f}\n')

# ---------------------------------------------------------------- stickiness, entropy, concentration of mixes
for side in ('off', 'def'):
    pl = mix['players'][side]
    st = np.array([v['stick'] for v in pl.values() if v['stick'][0] is not None])
    ent = np.array([v['entropy'] for v in pl.values()]); mx = np.array([max(v['mix']) for v in pl.values()])
    n = np.array([v['n'] for v in pl.values()])
    summary[side].update(stick_obs_mean=round(float(st[:, 0].mean()), 3), stick_chance_mean=round(float(st[:, 1].mean()), 3),
                         stick_excess_p10_50_90=np.percentile(st[:, 0] - st[:, 1], [10, 50, 90]).round(3).tolist(),
                         entropy_median=float(np.median(ent)), entropy_p10_90=np.percentile(ent, [10, 90]).round(3).tolist(),
                         maxshare_median=round(float(np.median(mx)), 3), maxshare_p10_90=np.percentile(mx, [10, 90]).round(3).tolist(),
                         poss_median=float(np.median(n)), poss_min=int(n.min()), poss_max=int(n.max()))
    M = np.array([v['mix'] for v in pl.values()])
    summary[side].update(share_sd=M.std(0).round(3).tolist(), share_p10=np.percentile(M, 10, 0).round(3).tolist(),
                         share_p90=np.percentile(M, 90, 0).round(3).tolist())
    np.savetxt(OUT / f'stick_{side}.dat', st, fmt='%.3f', header='obs chance', comments='')

# ---------------------------------------------------------------- example mixes
EX = ['Rudy Gobert', 'Jarrett Allen', 'Nikola Jokic', 'Domantas Sabonis', 'Victor Wembanyama', 'Draymond Green',
      'Duncan Robinson', 'Mikal Bridges', 'Stephen Curry', 'LeBron James', 'Shai Gilgeous-Alexander', 'Jalen Brunson']
pid = {v: k for k, v in names.items()}
with open(OUT / 'examples.dat', 'w') as f:
    f.write('y name ' + ' '.join(f'a{c}' for c in range(6)) + ' n\n')
    for i, nmx in enumerate(EX):
        v = mix['players']['off'][pid[nmx]]
        f.write(f'{i} {{{nmx}}} ' + ' '.join(f'{x:.3f}' for x in v['mix']) + f' {v["n"]}\n')
summary['examples'] = {nmx: dict(n=mix['players']['off'][pid[nmx]]['n'], mix=mix['players']['off'][pid[nmx]]['mix'],
                                 def_mix=mix['players']['def'][pid[nmx]]['mix']) for nmx in EX}

# ---------------------------------------------------------------- context: another lead handler on the floor
w = [v['with_handler'] for v in mix['players']['off'].values() if 'with_handler' in v]
d = np.array([np.array(x['with_']) - np.array(x['without']) for x in w])
m, s = d.mean(0), d.std(0, ddof=1) / np.sqrt(len(d))
with open(OUT / 'handler.dat', 'w') as f:
    f.write('y name mean ci\n')
    for c in range(6):
        f.write(f'{c} {{{OFFN[c]}}} {100 * m[c]:.2f} {100 * 1.96 * s[c]:.2f}\n')
se = np.array([x['se'] for x in w])
summary['handler'] = dict(players=len(w), mean_shift_pts=(100 * m).round(2).tolist(), ci_pts=(100 * 1.96 * s).round(2).tolist(),
                          frac_abs_z_gt2=(np.abs(d / se) > 2).mean(0).round(3).tolist())
mm = [c for v in mix['players']['off'].values() for c in v['mates']]
d2 = np.array([np.array(x['with_']) - np.array(x['without']) for x in mm]); se2 = np.array([x['se'] for x in mm])
md = [c for v in mix['players']['def'].values() for c in v['mates']]
d3 = np.array([np.array(x['with_']) - np.array(x['without']) for x in md]); se3 = np.array([x['se'] for x in md])
summary['mates'] = dict(off_contexts=len(mm), off_frac_abs_z_gt2=(np.abs(d2 / se2) > 2).mean(0).round(3).tolist(),
                        def_contexts=len(md), def_frac_abs_z_gt2=(np.abs(d3 / se3) > 2).mean(0).round(3).tolist())

# ---------------------------------------------------------------- movers pull: original grid (PC) and corrected run
mt = json.load(open(SRC / 'ms_movers_trk_pc.json'))['arms']
rows = [('off+0.15_def+0.15', 'Both, pre-declared (0.15, 0.15)'), ('off+0.30_def+0.30', 'Both, stronger (0.30, 0.30)'),
        ('off+0.15_def+0.00', 'BORIS only (0.15, 0)'), ('off+0.30_def+0.00', 'BORIS only (0.30, 0)'),
        ('off+0.00_def+0.15', 'BOWEN only (0, 0.15)'), ('off+0.00_def+0.30', 'BOWEN only (0, 0.30)'),
        ('off-0.15_def+0.00', 'BORIS placebo ($-$0.15, 0)'), ('off-0.15_def-0.15', 'Both placebo ($-$0.15, $-$0.15)')]
base = mt['off+0.00_def+0.00']['movers']
with open(OUT / 'movers.dat', 'w') as f:
    f.write('y name gain lo hi\n')
    for i, (a, lab) in enumerate(rows):
        g = 1e4 * (mt[a]['movers'] - base); lo, hi = [1e4 * x for x in mt[a]['movers_vs_duncan2_ci']]
        f.write(f'{i} {{{lab}}} {g:.3f} {g - lo:.3f} {hi - g:.3f}\n')
grid = np.zeros((4, 4))
B = [-0.15, 0.0, 0.15, 0.3]
with open(OUT / 'movers_grid.dat', 'w') as f:
    f.write('boff bdef gain\n')
    for i, bo in enumerate(B):
        for j, bd in enumerate(B):
            g = 1e4 * (mt[f'off{bo:+.2f}_def{bd:+.2f}']['movers'] - base); grid[i, j] = g
            f.write(f'{bo} {bd} {g:.3f}\n')
        f.write('\n')
summary['movers_grid_gain_1e4'] = grid.round(3).tolist()
co = json.load(open(ROOT / 'results/corrected/movers_trk.json'))
summary['corrected'] = dict(events=co['events'], tx=co['strata']['tx'])

# ---------------------------------------------------------------- downstream uses
iv = json.load(open(ROOT / 'results/iggy_v2/eval.json'))['q2']
tb = json.load(open(SRC / 'trk_bench_round1_pc.json'))['arms']
ts = json.load(open(ROOT / 'results/trade_skill/trade_skill.json'))['summary']
summary['iggy_v2_q2'] = {k: iv[k] for k in ('de_arrivals_and_openers', 'd_arrival_returner_rows', 'e_season_opener', 'all')}
summary['trk_bench'] = {a: tb[a] for a in ('base', 'Boff_0.3', 'Boff_0.6', 'C', 'D', 'H', 'darko')}
summary['trade_skill'] = ts
json.dump(summary, open(OUT / 'summary.json', 'w'), indent=1)
print(json.dumps({k: summary[k] for k in ('off', 'def', 'handler', 'mates')}, indent=1))
