"""Freeze the duncan-state win-probability map for the live shadow (DSTATE_SHADOW.md), exactly as live_calib_v2.json was
made for duncan-2 (calibrate_live.py --lam 3000, k 1.0): the 2024-25 and 2025-26 test blocks, duncan-state ratings fit at
each block start, pregame margins from previous-10-game minutes (ms_fit.Pregame), one logistic fit.
Run once before the first shadow forecast; never refit.   python calibrate_dstate.py   (PC)
Writes results/latent/live_calib_dstate.json."""
import json, pickle

import numpy as np
from sklearn.linear_model import LogisticRegression

import dstate as d3
import ms_spm as sp
from calibrate_live import OUT, SEASONS, our_margin
from ms_fit import Pregame


def main():
    Dt = sp.Data(); Z = d3.state_matrix(d3.FIXED); assert len(Z) == len(Dt.Y)
    PG = Pregame(None)
    saved = pickle.load(open(OUT / 'spm_ratings.pkl', 'rb'))   # same block set as live_calib_v2 (1,079 games)
    x, y = [], []
    for f in sorted(OUT.glob('msb_*.npz')):
        season, b0 = int(f.stem.split('_')[1]), f.stem.split('_')[2]
        if season not in SEASONS or 'spm_lpit_h' not in saved.get(b0, {}):
            continue
        m, th, coef = d3.fit(Dt, sp.dnum(b0), Z)
        P = np.load(f); n0 = len(x)
        for g, w in zip(P['gid'], P['win']):
            T = PG.teams(g)
            if T is None:
                continue
            x.append(our_margin(Dt.pix, th, coef[:2], T)); y.append(int(w))
        print(season, b0, len(x) - n0, 'games', flush=True)
    x, y = np.array(x), np.array(y)
    mdl = LogisticRegression(C=1e4).fit(x[:, None], y)
    p = mdl.predict_proba(x[:, None])[:, 1]
    out = dict(games=len(y), seasons=SEASONS, lam=d3.LAM, k=1.0,
               ours=dict(intercept=float(mdl.intercept_[0]), slope=float(mdl.coef_[0, 0]),
                         in_sample_ll=float(-np.mean(np.log(np.where(y == 1, p, 1 - p))))))
    json.dump(out, open(OUT / 'live_calib_dstate.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
