"""DUNCAN_NEXT2.md N2: age-dependent drift. Protocol: DUNCAN_NEXT2.md (commit 0c803d0), harness as DUNCAN_NEXT.md.

duncan2 (half-strength point-in-time luck target, SPM prior, lambda 3000, 0.5 mover pull) where players under 24 at
the cutoff get a shorter recency half-life HL_young = HL * h (HL = 365 days), h in {0.33, 0.5, 0.75} chosen on the
tuning blocks, on
  - their box features (ms_spm.box_features: each game-log row of a young player decays with HL_young), and
  - their plus-minus rows: in every ridge (the SPM prior's RAPM target and the final fit) each player's normal
    equation weights the rows with his own half-life. A row is shared by ten players, so one row weight cannot carry
    ten half-lives; instead the ridge is solved as the estimating equations
        sum_r w_r^(j) x_rj (y_r - b0 - b1 H_r - x_r theta) = lam (theta_j - m_j)   for every player column j
        sum_r w_r [1, H_r] (y_r - b0 - b1 H_r - x_r theta) = 0                     (intercept, home: base HL)
    with w^(j) = possessions x 0.5^(age / HL_j). With no young player this is exactly the normal equations of
    ms_spm.Data.ridge (dense solve; the intercept gets lsqr's damping lam / SC^2 so the solutions agree).
Age at the cutoff from results/latent/bio.parquet as ms_spm.bio_features does (latest row with season <= the cutoff's
season, age + seasons elapsed; season-level resolution). Unknown age = no drift.
Diagnostic (per block, players on court in the test block, weights = their test-block possessions):
  rating change per month = raw ratings at b0 minus raw ratings at the validation cutoff (30 days earlier), per side
  ((d_o - d_d) / 2, points per 100), young (< 24) vs the rest, duncan2 vs N2;
  realised change = coefficient of (young on offense - young on defense) in a possession-weighted regression (with
  intercept and home) of the test-block stint residuals (half-luck target at b0) on the month-old duncan2 ratings
  (how much young players beat their month-old rating per side); the same coefficient on each arm's own b0 ratings
  (what drift is left unexplained; 0 = tracked).
Test also saves n2_exact_ref (duncan2 by the dense solver, h = 1) as a secondary reference (see summary()).
Outputs: results/next2/{arm}/{b0}.npz, results/next2/n2_frozen.json, results/next2/n2_test.json.
  python next2_n2.py tune | freeze | test | summary      (PC for tune / test)
"""
import json, sys, time
from datetime import date
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

import ms_spm as sp
import next_common as nc
from next2_n3 import NEXT2, save, cmp, load2

HS = [0.33, 0.5, 0.75]
YOUNG = 24.0
FROZEN = NEXT2 / 'n2_frozen.json'


class N2Data(nc.NData):
    h = 1.0
    force_pp = False

    def set_h(self, h, force_pp=False):
        self.h, self.force_pp = h, force_pp; self._pc = {}

    def ages(self, cut):
        if not hasattr(self, '_ages'):
            self._ages = {}
        if cut not in self._ages:
            if not hasattr(self, '_bio2'):
                b = pd.read_parquet(sp.OUT / 'bio.parquet'); b = b[b.player_id.isin(self.pix) & b.age.notna()]
                self._bio2 = {pid: g.sort_values('season') for pid, g in b.groupby('player_id')}
            d = date.fromordinal(int(cut)); se = d.year + (d.month >= 8)
            a = np.full(self.n, np.nan)
            for pid, g in self._bio2.items():
                r = g[g.season <= se]; r = r.iloc[-1] if len(r) else g.iloc[0]
                a[self.pix[pid]] = r.age + (se - r.season)
            self._ages[cut] = a
        return self._ages[cut]

    def young(self, cut):
        a = self.ages(cut)
        return np.where(np.isnan(a), False, a < YOUNG)

    def box_features(self, cut):
        if self.h == 1.0:
            return super().box_features(cut)
        m = self.gl_day < cut; p = self.gl_p[m]; n = self.n
        hl = np.where(self.young(cut)[p], sp.HL * self.h, sp.HL)
        w = 0.5 ** ((cut - self.gl_day[m]) / hl)
        mins = np.bincount(p, w * self.gl_min[m], n); games = np.bincount(p, w, n)
        F = []
        for c in sp.BOX:
            s = np.bincount(p, w * self.gl[c][m], n)
            mu = s.sum() / mins.sum()
            F.append(36 * (s + sp.K_MIN * mu) / (mins + sp.K_MIN))
        pts, fga, fta = (np.bincount(p, w * self.gl[c][m], n) for c in ('pts', 'fga', 'fta'))
        tsa = 2 * (fga + 0.44 * fta); lts = pts.sum() / tsa.sum()
        ts = (pts + 100 * lts) / (tsa + 100)
        F += [ts, F[0] * ts, mins / np.maximum(games, 1e-9), np.log1p(mins)]
        return np.column_stack(F), mins

    def ridge(self, rows, y, m, lam, cut):
        if self.h == 1.0 and not self.force_pp:
            return super().ridge(rows, y, m, lam, cut)
        n2 = 2 * self.n; age = cut - self.DAY[rows]
        Xa = hstack([self.X[rows], csr_matrix(np.column_stack([np.ones(len(rows)), self.H[rows]]))]).tocsr()
        res = y[rows] - self.X[rows] @ m
        wb = self.W[rows] * 0.5 ** (age / sp.HL)
        A = (Xa.T @ csr_matrix(Xa.multiply(wb[:, None]))).toarray(); v = Xa.T @ (wb * res)
        yc = np.flatnonzero(self.young(cut))
        if self.h != 1.0 and len(yc):
            wy = self.W[rows] * 0.5 ** (age / (sp.HL * self.h))
            cols = np.r_[yc, yc + self.n]
            Xy = Xa[:, cols]
            A[cols] = (Xy.T @ csr_matrix(Xa.multiply(wy[:, None]))).toarray(); v[cols] = Xy.T @ (wy * res)
        A[np.arange(n2), np.arange(n2)] += lam
        A[n2, n2] += lam / sp.SC ** 2; A[n2 + 1, n2 + 1] += lam / sp.SC ** 2
        sol = np.linalg.solve(A, v)
        return m + sol[:n2], sol[n2:]


def side_change(Dt, th_new, th_old):
    n = Dt.n
    return ((th_new[:n] - th_old[:n]) - (th_new[n:] - th_old[n:])) / 2


def young_coef(Dt, rows, resid, young):
    x = young[Dt.O[rows]].sum(1).astype(float) - young[Dt.D[rows]].sum(1)
    A = np.column_stack([np.ones(len(rows)), Dt.H[rows], x]); sw = np.sqrt(Dt.W[rows])
    return float(np.linalg.lstsq(A * sw[:, None], resid * sw, rcond=None)[0][2])


def run(which, hs, check=False, exact=False):
    Dt = N2Data()
    for i, (f, season, b0) in enumerate(nc.blocks(which)):
        t0 = time.time(); B = nc.Block(Dt, f, season, b0)
        ref_p = np.load(nc.NEXT / 'duncan2' / f'{b0}.npz')['p']
        yv, yt = Dt.young(B.vcut), Dt.young(B.cut)
        tp = np.bincount(np.r_[Dt.O[B.tr].ravel(), Dt.D[B.tr].ravel()], np.tile(np.repeat(Dt.W[B.tr], 5), 2), Dt.n)   # test possessions
        on = tp > 0
        ylt = Dt.luck_target(B.cut, 0.5)[B.tr]
        Dt.set_h(1.0)
        _, bv0, _, thv0, _ = nc.duncan2(Dt, B.vcut, B.vr); _, b00, _, th00, _ = nc.duncan2(Dt, B.cut, B.tr)
        realised = young_coef(Dt, B.tr, ylt - Dt.pred_rows(thv0, bv0, B.tr), yt)
        line = [f'ref ll {nc.ll(ref_p, B.yt).mean():.4f} young {int((yt & on).sum())}/{int(on.sum())} realised {realised:+.2f}']
        todo = ([(1.0, True)] if (check and i == 0) or exact else []) + [(h, False) for h in hs]
        for h, fpp in todo:
            Dt.set_h(h, fpp)
            thv, bv, _, thv_raw, _ = nc.duncan2(Dt, B.vcut, B.vr)
            th, b, _, th_raw, _ = nc.duncan2(Dt, B.cut, B.tr)
            r = B.score(Dt, Dt.pred_rows(thv, bv, B.vr), Dt.pred_rows(th, b, B.tr))
            if fpp and exact:
                save('n2_exact_ref', B, r); line.append(f'exact-ref {nc.ll(r["p"], B.yt).mean():.4f}'); continue
            if fpp:
                line.append(f'[dense-solver check h=1: max|dp| {np.abs(r["p"] - ref_p).max():.2e}, '
                            f'max|dth| {np.abs(th_raw - th00).max():.2e}]'); continue
            ch, ch0 = side_change(Dt, th_raw, thv_raw), side_change(Dt, th00, thv0)
            wy, wo = tp * (yt & on), tp * (~yt & on)
            save(f'n2_{h:g}', B, r, young_n=int((yt & on).sum()), on_n=int(on.sum()),
                 chg_young=np.average(ch, weights=wy), chg_old=np.average(ch, weights=wo),
                 chg_young_ref=np.average(ch0, weights=wy), chg_old_ref=np.average(ch0, weights=wo),
                 realised=realised, left_ref=young_coef(Dt, B.tr, ylt - Dt.pred_rows(th00, b00, B.tr), yt),
                 left=young_coef(Dt, B.tr, ylt - Dt.pred_rows(th_raw, b, B.tr), yt), young_poss_share=wy.sum() / tp.sum())
            line.append(f'h{h:g} {nc.ll(r["p"], B.yt).mean():.4f} chg y {np.average(ch, weights=wy):+.2f} (ref {np.average(ch0, weights=wy):+.2f})')
        print(season, b0, ' '.join(line), f'{time.time() - t0:.0f}s', flush=True)


def tune_table():
    T = {}
    for h in HS:
        c = cmp(f'n2_{h:g}', 'tune', darko=False)
        T[f'n2_{h:g}'] = dict(log_loss=c['log_loss']['arm'], ref_log_loss=c['log_loss']['ref'], d_log_loss=c['arm_minus_ref']['d_log_loss'],
                              d_log_loss_ci=c['arm_minus_ref']['d_log_loss_ci'], stint_r2=c['stint_r2']['arm'])
    return T


def freeze():
    assert not FROZEN.exists(), 'already frozen'
    T = tune_table()
    h = min(HS, key=lambda h: T[f'n2_{h:g}']['log_loss'])
    nc.jdump(dict(protocol='DUNCAN_NEXT2.md N2 (0c803d0)', criterion='pooled calibrated game log loss, tuning blocks 2020-21 + 2021-22',
                  grid=HS, chosen=dict(h=h), young_age=YOUNG, hl=sp.HL, tuning=T, lam=nc.LAM, k_mv=nc.K_MV), FROZEN)
    print(json.dumps(dict(h=h)), json.dumps(T, indent=1))


DIAG = ('chg_young', 'chg_old', 'chg_young_ref', 'chg_old_ref', 'realised', 'left', 'left_ref', 'young_poss_share')


def summary():
    Fz = json.load(open(FROZEN)); h = Fz['chosen']['h']; arm = f'n2_{h:g}'
    res = dict(frozen=Fz['chosen'], N2=cmp(arm, 'test'),
               # secondary, added 2026-12-05 before any test block: duncan2's lsqr (atol/btol 1e-7) stops early
               # (max |dp| 1.45e-3 vs a tight solve, n2_solver_check.py); N2 uses an exact dense solve, so the arm is
               # also compared with duncan2 solved exactly by the same dense solver (h = 1).
               N2_vs_exact_ref=nc.compare(arm, which='test', arm_dir=f'../next2/{arm}', ref_dir='../next2/n2_exact_ref', darko=False))
    for which in ('test', 'tune'):
        A = load2(arm, which)
        res[f'diagnostic_{which}_blocks'] = {k: float(np.mean([x[k] for x in A])) for k in DIAG}
        res[f'diagnostic_{which}_blocks']['blocks'] = len(A)
    nc.jdump(res, NEXT2 / 'n2_test.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'tune':
        run('tune', HS, check=True)
    elif cmd == 'freeze':
        freeze()
    elif cmd == 'test':
        run('test', [json.load(open(FROZEN))['chosen']['h']], exact=True)
    else:
        summary()
