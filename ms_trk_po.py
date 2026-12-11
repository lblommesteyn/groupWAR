"""TRK_PRIOR_PO.md: ms_trk2's harness with a player-owned tracking prior.
  python ms_trk_po.py   (PC; needs results/po/po_games.parquet and ms_trk2's inputs) -> results/latent/ms_trk_po.json
Arms: spm_lpit_h (reference), po_prev, po_both, all_both (ms_trk2's original full feature set, both seasons).
"""
import json
from datetime import date
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

import ms_spm as sp
import ms_trk2 as base

PO = ['drive', 'post', 'iso', 'bs', 'dho', 'cut_dq', 'speed', 'acc']


class TrkPO(base.Trk):
    def __init__(self, Dt):
        super().__init__(Dt)
        X = pd.read_parquet(base.ROOT / 'results/po/po_games.parquet'); self.X = X
        gl = pd.read_parquet(base.OUT / 'gamelogs.parquet'); gl['gid'] = gl.game_id.astype(str).str.zfill(10)
        self.mins = dict(zip(zip(gl.gid, gl.player_id.astype(int)), gl['min']))
        self._po = {}

    def po_feats(self, cut, current):
        cut_s = str(date.fromordinal(cut)); X = self.X[(self.X.date < '2026-07-01') | ((self.X.date < cut_s) & current)]
        X = X[X.date < cut_s]
        g = X.groupby('player').sum(numeric_only=True)
        F = pd.DataFrame(index=g.index)
        for c in ('drive', 'post', 'iso', 'bs'):
            F[c] = g[c] / g.runs.where(g.runs > 0)
        F['dho'] = g.dho / g.passes.where(g.passes > 0); F['cut_dq'] = g.cut_dq_sum / g.cut_n.where(g.cut_n > 0)
        F['speed'] = (X.speed * X.phys_n).groupby(X.player).sum() / g.phys_n.where(g.phys_n > 0); F['acc'] = (X.acc * X.phys_n).groupby(X.player).sum() / g.phys_n.where(g.phys_n > 0)
        ok = (g.runs >= 300) & (g.phys_n >= 5)
        F = F[ok].fillna(F[ok].mean())
        mins = X.assign(m=[self.mins.get((a, int(b)), 0.0) for a, b in zip(X.gid, X.player)]).groupby('player').m.sum()
        return {int(p): {**{f: float(F.loc[p, f]) for f in PO}, 'minutes': float(mins.get(p, 0.0))} for p in F.index}

    def adjust_po(self, cut, y, m, current):
        key = ('po', cut, id(y), current)
        if key in self._po:
            return self._po[key]
        Dt = self.Dt; d = self.po_feats(cut, current)
        rows = np.flatnonzero(Dt.DAY < cut); th, _ = Dt.ridge(rows, y, np.zeros(2 * Dt.n), sp.LAM_TARGET, cut)
        ps = [p for p in d if p in Dt.pix]; idx = np.array([Dt.pix[p] for p in ps]); n = Dt.n
        F = np.array([[d[p][f] for f in PO] for p in ps]); F = (F - F.mean(0)) / (F.std(0) + 1e-9)
        w = np.minimum([d[p]['minutes'] for p in ps], 1500); adj = np.zeros(2 * n); info = dict(players=len(ps))
        for blk, sign in ((0, 1), (1, -1)):
            res = sign * (th[blk * n + idx] - m[blk * n + idx])
            reg = RidgeCV(alphas=np.logspace(0, 4, 9)).fit(F, res, sample_weight=w)
            adj[blk * n + idx] = sign * reg.predict(F); info[f'r2_{blk}'] = round(float(reg.score(F, res, sample_weight=w)), 3)
        self._po[key] = (adj, info); return adj, info


def fit(Dt, T, arm, cut, lam):
    y = Dt.luck_target(cut, 0.5); m = Dt.spm_prior(cut, y); info = {}
    if arm in ('po_prev', 'po_both'):
        adj, info = T.adjust_po(cut, y, m, current=arm == 'po_both'); m = m + adj
    elif arm == 'all_both':
        adj, info = T.adjust(cut, y, m, current=True); m = m + adj
    th, b = Dt.ridge(np.flatnonzero(Dt.DAY < cut), y, m, lam, cut)
    return th, b, info


if __name__ == '__main__':
    base.ARMS = ['spm_lpit_h', 'po_prev', 'po_both', 'all_both']
    base.fit = fit
    base.Trk = TrkPO
    base.OUT_NAME = 'ms_trk_po.json'
    base.main()
