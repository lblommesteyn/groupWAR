"""DUNCAN_NEXT3.md A4: archetype pooling. Protocol: DUNCAN_NEXT3.md (commit dfd5254), harness as DUNCAN_NEXT.md.

duncan2 (half-strength point-in-time luck target, SPM prior, lambda 3000, 0.5 mover pull) with a cell term added to
the SPM prior m (the prior of the final fit; the plain-RAPM target ridge itself is unchanged). At each cutoff (the
validation cutoff and b0 separately):
  - box prior m and RAPM target theta_T exactly as ms_spm.Data._spm_prior (bio=False);
  - cluster: players with >= 300 decayed box minutes (ms_spm.box_features at the cutoff) are clustered by
    sklearn KMeans(n_clusters=10, random_state=0, n_init=10) on their box features standardised by the mean and sd of
    those players; every other player (including players with no game before the cutoff, whose features are the
    league-shrunk defaults) is assigned to the nearest centroid (same standardisation; KMeans.predict);
  - age band at the cutoff (next2_n2.N2Data.ages: bio.parquet, season-level): < 23, [23, 28), [28, 32), >= 32,
    unknown = a fifth band. Cell = cluster x band (50 cells);
  - per side (offense o, defense d separately, raw units: d = points allowed, so a cell of good defenders has a
    negative d residual) and per player i: residual r_i = theta_T,i - m_i; possessions P_i = the player's possessions
    on that side in all rows before the cutoff, weighted by the ridge's recency decay (0.5^(age/365 d)) - i.e. the
    same row weights the RAPM target was fit with;
  - n_c = sum_{i in c} P_i / 1000; mean_c = sum_{i in c} P_i r_i / sum_{i in c} P_i (0 for an empty cell);
  - m_i += n_c / (n_c + K) * mean_c[cell(i)] for every player (all players, any minutes), per side.
K in {1, 5, 25}, chosen by pooled calibrated game log loss on the tuning blocks (harness criterion), frozen in
results/next3/a4_frozen.json before any test block. Check: K = 1e18 reproduces results/next/duncan2 p.
Per block we also save the cell term spread (possession-weighted sd over players with P > 0, per side), the number of
non-empty cells and the median n_c.
Outputs: results/next3/a4_{K}/{b0}.npz, results/next3/a4_frozen.json, results/next3/a4_test.json.
  python next3_a4.py check | tune | freeze | test | summary      (PC)
"""
import json, sys, time
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge

import ms_spm as sp
import next_common as nc
from next2_n2 import N2Data
from next3_c1 import NEXT3, save, cmp, load3

KS = [1.0, 5.0, 25.0]
FROZEN = NEXT3 / 'a4_frozen.json'
BANDS = (23.0, 28.0, 32.0)
arm = lambda K: f'a4_{K:g}'


class A4Data(N2Data):
    K = 1e18

    def set_K(self, K):
        self.K = K; self._pc = {}

    def _base(self, cut, y):
        """(theta_T, box prior m, cell term per side) for this cutoff; cached across K."""
        if not hasattr(self, '_bc'):
            self._bc = {}
        key = (cut, id(y))
        if key not in self._bc:
            self._bc = {k: v for k, v in self._bc.items() if k[0] >= cut - 40}
            rows = np.flatnonzero(self.DAY < cut)
            th, _ = self.ridge(rows, y, np.zeros(2 * self.n), sp.LAM_TARGET, cut)
            F, mins = self.box_features(cut)
            ok = mins > 50
            mu, sd = F[ok].mean(0), F[ok].std(0) + 1e-9
            Z = (F - mu) / sd; sw = np.minimum(mins[ok], 3000)
            n = self.n; m = np.zeros(2 * n)
            for blk, sign in ((0, 1), (1, -1)):
                t = sign * th[blk * n:(blk + 1) * n]
                pred = Ridge(alpha=10.0).fit(Z[ok], t[ok], sample_weight=sw).predict(Z)
                low = ok & (mins < 300)
                pred[~ok] = np.average(pred[low], weights=np.maximum(mins[low], 1)) if low.any() else 0.0
                m[blk * n:(blk + 1) * n] = sign * pred
            # cells
            big = mins >= 300
            cmu, csd = F[big].mean(0), F[big].std(0) + 1e-9
            km = KMeans(n_clusters=10, random_state=0, n_init=10).fit((F[big] - cmu) / csd)
            lab = km.predict((F - cmu) / csd)
            a = self.ages(cut)
            band = np.where(np.isnan(a), 4, np.searchsorted(BANDS, np.nan_to_num(a), side='right'))
            cell = lab * 5 + band
            w = self.W[rows] * 0.5 ** ((cut - self.DAY[rows]) / sp.HL)
            P = [np.bincount(self.O[rows].ravel(), np.repeat(w, 5), n), np.bincount(self.D[rows].ravel(), np.repeat(w, 5), n)]
            cells = []
            for s in (0, 1):
                r = th[s * n:(s + 1) * n] - m[s * n:(s + 1) * n]
                pc = np.bincount(cell, P[s], 50); sr = np.bincount(cell, P[s] * r, 50)
                cells.append((pc / 1000, np.where(pc > 0, sr / np.maximum(pc, 1e-12), 0.0)))
            self._bc[key] = dict(th=th, m=m, cell=cell, cells=cells, P=P, sizes=np.bincount(lab[big], minlength=10))
        return self._bc[key]

    def cell_term(self, cut, y):
        B = self._base(cut, y); n = self.n; t = np.zeros(2 * n)
        for s in (0, 1):
            nc_, mean = B['cells'][s]
            t[s * n:(s + 1) * n] = (nc_ / (nc_ + self.K) * mean)[B['cell']]
        return t

    def _spm_prior(self, cut, y, bio=False):
        assert not bio
        return self._base(cut, y)['m'] + self.cell_term(cut, y)


def run(which, Ks, check=False):
    Dt = A4Data()
    for f, season, b0 in nc.blocks(which):
        t0 = time.time(); B = nc.Block(Dt, f, season, b0)
        ref_p = np.load(nc.NEXT / 'duncan2' / f'{b0}.npz')['p']
        line = [f'ref {nc.ll(ref_p, B.yt).mean():.4f}']
        for K in ([1e18] if check else []) + list(Ks):
            Dt.set_K(K)
            thv, bv, _, _, _ = nc.duncan2(Dt, B.vcut, B.vr)
            th, b, _, _, _ = nc.duncan2(Dt, B.cut, B.tr)
            r = B.score(Dt, Dt.pred_rows(thv, bv, B.vr), Dt.pred_rows(th, b, B.tr))
            if K == 1e18:
                line.append(f'[K=inf check max|p - duncan2| {np.abs(r["p"] - ref_p).max():.2e}]'); continue
            y = Dt.luck_target(B.cut, 0.5); bc = Dt._base(B.cut, y); tm = Dt.cell_term(B.cut, y); n = Dt.n
            sd = [float(np.sqrt(np.average(tm[s * n:(s + 1) * n] ** 2, weights=bc['P'][s]))) for s in (0, 1)]
            ncs = bc['cells'][0][0]
            save(arm(K), B, r, term_rms_o=sd[0], term_rms_d=sd[1], cells_nonempty=int((ncs > 0).sum()),
                 n_c_median=float(np.median(ncs[ncs > 0])), cluster_sizes=bc['sizes'])
            line.append(f'K{K:g} {nc.ll(r["p"], B.yt).mean():.4f} (term rms o {sd[0]:.2f} d {sd[1]:.2f})')
        print(season, b0, ' '.join(line), f'{time.time() - t0:.0f}s', flush=True)
        if check:
            break


def tune_table():
    T = {}
    for K in KS:
        c = cmp(arm(K), 'tune', darko=False)
        T[arm(K)] = dict(log_loss=c['log_loss']['arm'], ref_log_loss=c['log_loss']['ref'], d_log_loss=c['arm_minus_ref']['d_log_loss'],
                         d_log_loss_ci=c['arm_minus_ref']['d_log_loss_ci'], stint_r2=c['stint_r2']['arm'],
                         ref_stint_r2=c['stint_r2']['ref'])
    return T


def freeze():
    assert not FROZEN.exists(), 'already frozen'
    T = tune_table()
    K = min(KS, key=lambda K: T[arm(K)]['log_loss'])
    nc.jdump(dict(protocol='DUNCAN_NEXT3.md A4 (dfd5254)', criterion='pooled calibrated game log loss, tuning blocks 2020-21 + 2021-22',
                  grid=KS, chosen=dict(K=K), tuning=T, lam=nc.LAM, k_mv=nc.K_MV,
                  readings=dict(kmeans='sklearn KMeans(n_clusters=10, random_state=0, n_init=10) on box features standardised over players with >= 300 decayed minutes; others by KMeans.predict',
                                age_bands='<23, [23,28), [28,32), >=32, unknown (next2_n2 ages, season-level)',
                                n_c='sum over the cell of each player\'s side possessions in rows before the cutoff, weighted by the ridge recency decay (HL 365 d), / 1000; per side',
                                mean_c='possession-weighted (same weights) mean of theta_target - box prior over the cell, per side (raw o and d units)',
                                applies_to='every player\'s prior m (final fit); the RAPM target ridge is unchanged')), FROZEN)
    print(json.dumps(json.load(open(FROZEN)), indent=1))


DIAG = ('term_rms_o', 'term_rms_d', 'cells_nonempty', 'n_c_median')


def summary():
    Fz = json.load(open(FROZEN)); K = Fz['chosen']['K']
    res = dict(frozen=Fz['chosen'], A4=cmp(arm(K), 'test'))
    for which in ('test', 'tune'):
        A = load3(arm(K), which)
        res[f'diagnostic_{which}_blocks'] = {k: float(np.mean([x[k] for x in A])) for k in DIAG}
    nc.jdump(res, NEXT3 / 'a4_test.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'check':
        run('tune', [], check=True)
    elif cmd == 'tune':
        run('tune', KS)
    elif cmd == 'freeze':
        freeze()
    elif cmd == 'test':
        run('test', [json.load(open(FROZEN))['chosen']['K']])
    else:
        summary()
