"""Descriptive companion to FAMILIARITY.md: test-row residuals (actual pts/100 minus DUNCAN-2 ratings prediction,
no familiarity term) by offense / defense familiarity quintile (possession-weighted); garbage time (g20) excluded; test seasons only.
  python fam_bins.py  ->  results/pop/familiar_bins.json   (PC)
"""
import json
import numpy as np
import ms_spm as sp
from ms_fix import FData
from pop_familiar import Fam, garbage_flags
from pop_synergy import fit, OUT, DST, TUNE_SEASONS

Dt = FData(); n = Dt.n; FM = Fam(Dt); keep = ~garbage_flags('g20')
blocks = sorted({f.stem.split('_')[2]: int(f.stem.split('_')[1]) for f in OUT.glob('msb_*.npz')}.items())[::3]
R, FO, FD, W, GI = [], [], [], [], []
for b0, season in blocks:
    if season in TUNE_SEASONS:
        continue
    cut = sp.dnum(b0)
    tr = np.flatnonzero((Dt.DAY < cut) & keep); te = np.flatnonzero((Dt.DAY >= cut) & (Dt.DAY < cut + 30) & keep)
    if len(te) < 1000:
        continue
    y = Dt.luck_target(cut, 0.5); m = Dt.spm_prior(cut, y)
    th, _, b = fit(Dt, tr, y, m, cut)
    pred = b[0] + b[1] * Dt.H[te] + th[Dt.O[te]].sum(1) + th[n + Dt.D[te]].sum(1)
    F = FM.rows_at(te, FM.table(cut))
    R.append(Dt.Y[te] - pred); FO.append(F[:, 0]); FD.append(F[:, 1]); W.append(Dt.W[te]); GI.append(Dt.GI[te])
    print(b0, len(te), flush=True)
R, FO, FD, W, GI = map(np.concatenate, (R, FO, FD, W, GI))
rng = np.random.default_rng(0); out = {}; NB = 5
mu_all = {}
for name, F in (('offense', FO), ('defense', FD)):
    o = np.argsort(F); c = np.cumsum(W[o]) / W.sum(); dec = np.empty(len(F), int); dec[o] = np.minimum((c * NB).astype(int), NB - 1)
    ug, inv = np.unique(GI, return_inverse=True); rows = []
    for k in range(NB):
        mk = dec == k
        num = np.bincount(inv[mk], W[mk] * R[mk], len(ug)); den = np.bincount(inv[mk], W[mk], len(ug))
        bs = []
        for _ in range(1000):
            s = rng.integers(0, len(ug), len(ug)); bs.append(num[s].sum() / den[s].sum())
        rows.append(dict(bin=k + 1, fam_median=round(float(np.median(F[mk])), 3), poss=float(W[mk].sum()),
                         resid=round(float(num.sum() / den.sum()), 3), ci=np.percentile(bs, [2.5, 97.5]).round(3).tolist()))
    out[name] = rows; out[name + '_mean'] = round(float((W * R).sum() / W.sum()), 3); print(name, [(r["bin"], r['resid'], r['ci']) for r in rows], flush=True)
out['note'] = 'resid = possession-weighted mean of actual pts/100 minus ratings-only prediction; defense rows are points allowed by that defensive five'
json.dump(out, open(DST / 'familiar_bins.json', 'w'), indent=1)
