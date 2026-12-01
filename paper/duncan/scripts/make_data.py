"""Figure data for the DUNCAN paper. Read-only on saved results; nothing is refit.

Inputs (copies of PC result files; pass the directory holding them):
  PC/msb/msb_*.npz, PC/msb/duncan2_*.npz      per-game calibrated predictions, 6,057-game benchmark (ms_bench / ms_duncan2)
  PC/trk/bench*.json                          trk_bench.py rounds
  results/benchmarks/ms_stint_eval.json, ms_trk.json, results/corrected/*.json (repo)
Intervals: paired game bootstrap, 2,000 draws, seed 0 (as in the repository's scripts).
  .venv/bin/python paper/duncan/scripts/make_data.py <PC copy dir>
"""
import glob, json, os, sys
import numpy as np

PC = sys.argv[1]
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
OUT = os.path.join(ROOT, 'paper/duncan/tex/data')
fs = sorted(glob.glob(os.path.join(PC, 'msb', 'msb_*.npz')))
ARMS = ['rapm', 'spm_prior', 'spm', 'spm_luck', 'spm_lpit', 'spm_lpit_h', 'spm_bio', 'spm_sq', 'kal', 'kal_bio', 'kal_sq',
        'kal_sq_fitr', 'darko_cal', 'duncan2']
cat = {k: [] for k in ARMS + ['win', 'margin', 'season']}
for f in fs:
    d = np.load(f)
    for k in ARMS + ['win', 'margin']:
        cat[k].append(d[k])
    cat['season'].append(np.full(len(d['win']), int(os.path.basename(f).split('_')[1])))
c = {k: np.concatenate(v) for k, v in cat.items()}
d2 = np.load(os.path.join(PC, 'msb', 'duncan2_3000_1.0.npz'))
assert (d2['win'] == c['win']).all()
c['d2'] = d2['p']
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
c['blend'] = 1 / (1 + np.exp(-(lg(c['spm_lpit_h']) + lg(c['darko_cal'])) / 2))
w = c['win']
ll = lambda p: -np.log(np.clip(np.where(w == 1, p, 1 - p), 1e-9, 1))
L = {k: ll(v) for k, v in c.items() if k not in ('win', 'margin', 'season')}
rng = np.random.default_rng(0)
bs = rng.integers(0, len(w), (2000, len(w)))


def diff(a, b, idx=None):
    d = L[a] - L[b]
    if idx is None:
        q = np.percentile(d[bs].mean(1), [2.5, 97.5]); return d.mean(), q[0], q[1]
    b2 = np.random.default_rng(0).integers(0, len(idx), (2000, len(idx)))
    dd = d[idx]; q = np.percentile(dd[b2].mean(1), [2.5, 97.5]); return dd.mean(), q[0], q[1]


# 1. ablation: each arm minus DARKO (x 1000)
rows = [('rapm', 'RAPM, no prior'), ('spm_prior', 'box prior alone'), ('spm', 'box prior + RAPM'),
        ('spm_luck', '+ full luck, earlier seasons'), ('spm_lpit', '+ full luck, point in time'),
        ('spm_lpit_h', 'DUNCAN-1: + half luck'), ('spm_bio', '+ bio/draft prior'), ('spm_sq', '+ shot-quality luck'),
        ('kal', 'Kalman filter'), ('kal_bio', 'Kalman + bio'), ('kal_sq', 'Kalman + shot quality'),
        ('kal_sq_fitr', 'Kalman + sq + lineup fit'), ('d2', 'DUNCAN-2 ($\\lambda$ 3000)'), ('blend', 'mean(DUNCAN-1, DARKO)')]
with open(os.path.join(OUT, 'ablation.dat'), 'w') as fo:
    fo.write('y arm ll d lo hi\n')
    for i, (k, lab) in enumerate(reversed(rows)):
        m, lo, hi = diff(k, 'darko_cal')
        fo.write(f'{i} {k} {L[k].mean():.4f} {1000*m:.2f} {1000*lo:.2f} {1000*hi:.2f}\n')
print('ablation labels (bottom to top):', [lab for _, lab in reversed(rows)])

# 2. per season: arm minus DARKO
with open(os.path.join(OUT, 'season.dat'), 'w') as fo:
    fo.write('season n darko d1 d2 blend d1m d1lo d1hi d2m d2lo d2hi bm blo bhi\n')
    for s in range(2021, 2027):
        idx = np.flatnonzero(c['season'] == s)
        out = [s, len(idx)] + [f'{L[k][idx].mean():.4f}' for k in ('darko_cal', 'spm_lpit_h', 'd2', 'blend')]
        for k in ('spm_lpit_h', 'd2', 'blend'):
            out += [f'{1000*v:.2f}' for v in diff(k, 'darko_cal', idx)]
        fo.write(' '.join(map(str, out)) + '\n')

# 3. shrinkage grid
with open(os.path.join(OUT, 'grid.dat'), 'w') as fo:
    fo.write('lam k ll r2\n')
    for f in sorted(glob.glob(os.path.join(PC, 'msb', 'duncan2_*_*.npz'))):
        lam, k = os.path.basename(f)[8:-4].split('_')
        d = np.load(f); p = d['p']
        fo.write(f'{lam} {k} {ll(p).mean():.5f} {1e3*float(d["stint_r2"]):.3f}\n')
    fo.write(f'darko nan {L["darko_cal"].mean():.5f} {1e3*float(d["stint_r2_darko"]):.3f}\n')

# 4. stint R2 per season (ms_stint_eval.json, raw points target)
se = json.load(open(os.path.join(ROOT, 'results/benchmarks/ms_stint_eval.json')))['y']
with open(os.path.join(OUT, 'stint_season.dat'), 'w') as fo:
    fo.write('season rapm spm duncan darko\n')
    for s in ('2021', '2022', '2023', '2024', '2025', '2026'):
        fo.write(f'{s} ' + ' '.join(f'{1e3*se[s][k]:.3f}' for k in ('rapm', 'spm', 'spm_lpit_h', 'darko')) + '\n')

# 5. tracking: stint-R2 gains (x 1e-4) with CIs
tb = json.load(open(os.path.join(PC, 'trk', 'bench.json')))['arms']
r1 = json.load(open(os.path.join(PC, 'trk', 'bench_round1.json')))['arms']
base = tb['base']['stint_r2']
trk = [('A2_0.25', r1, 'shot-quality target (2s, 0.25)'), ('Aall_0.5', r1, 'shot-quality target (all, 0.5)'),
       ('Boff_0.3', r1, 'offense involvement weights'), ('C', tb, 'role-aware box prior'),
       ('D', tb, 'similarity prior'), ('H', tb, 'tracking mover pull'),
       ('Bdef_0.6', tb, 'defense weights, tracking'), ('BdefBOX_0.6', tb, 'defense weights, box proxy'),
       ('BdefBOXP_0.6', tb, 'box proxy + tracking paint')]
with open(os.path.join(OUT, 'trk.dat'), 'w') as fo:
    fo.write('y arm g lo hi\n')
    for i, (k, src, lab) in enumerate(reversed(trk)):
        a = src[k]; lo, hi = a['r2_gain_vs_base_ci']
        fo.write(f'{i} {k} {1e4*(a["stint_r2"]-base):.2f} {1e4*lo:.2f} {1e4*hi:.2f}\n')
print('trk labels (bottom to top):', [lab for _, _, lab in reversed(trk)])

# 6. movers: stint-R2 gains on mover stints (x 1e-4), corrected (transaction-time movers) runs
mv = json.load(open(os.path.join(ROOT, 'results/corrected/movers.json')))['held']['tx']
mt = json.load(open(os.path.join(ROOT, 'results/corrected/movers_trk.json')))['strata']['tx']
rows = [  # (label, gain, ci)
    ('flat 0.5 pull vs none; 5 held events', mv['d2_3000']['r2'] - mv['nopull_3000']['r2'], mv['d2_3000']['gain_vs_nopull_3000_ci']),
    ('DUNCAN-2 vs DARKO; 5 held events', mv['d2_3000']['r2'] - mv['darko']['r2'], mv['d2_3000']['gain_vs_darko_ci']),
    ('tracking pull vs flat; 2026 events', mt['trk_3000']['r2'] - mt['flat_3000']['r2'], mt['trk_3000']['gain_vs_flat_3000_ci']),
    ('reversed (placebo) vs flat; 2026 events', mt['placebo_3000']['r2'] - mt['flat_3000']['r2'], mt['placebo_3000']['gain_vs_flat_3000_ci']),
    ('flat pull vs DARKO; 2026 events', mt['flat_3000']['r2'] - mt['darko']['r2'], mt['flat_3000']['gain_vs_darko_ci']),
]
with open(os.path.join(OUT, 'movers.dat'), 'w') as fo:
    fo.write('y g lo hi\n')
    for i, (lab, g, ci) in enumerate(reversed(rows)):
        fo.write(f'{i} {1e4*g:.2f} {1e4*ci[0]:.2f} {1e4*ci[1]:.2f}\n')
print('movers labels (bottom to top):', [r[0] for r in reversed(rows)])
