"""DUNCAN_NEXT3.md A1: train on game outcomes too. Protocol: DUNCAN_NEXT3.md (commit dfd5254), harness as DUNCAN_NEXT.md.

duncan2's raw ratings (before the mover pull) are refit at each cutoff c by minimising

  J(theta, b, a, beta) = [ sum_r w_r (y_r - yhat_r)^2 + lam |theta - m|^2 + lam |b|^2 / SC^2 ] / s2
                         + kappa * sum_g w_g * logloss(sigmoid(a + beta * M_g(theta, b)), win_g)

  rows r: all stint rows before c; y = Dt.luck_target(c, 0.5) (half-strength point-in-time luck target), yhat_r =
  b0 + b1 H_r + sum offense theta - sum defense theta (the duncan2 design, ms_spm.Data.ridge); w_r = possessions x
  0.5^(age / 365); m = Dt.spm_prior(c, y); lam = 3000; b = (intercept, home) with lsqr's negligible damping lam / SC^2
  (SC = 1000) so that kappa = 0 is exactly duncan2's ridge.
  games g: all games before c (every game with stint rows before c); w_g = 0.5^(age / 365) (no possession factor);
  M_g = sum over the game's stint sides of +-possessions x yhat / 100 (home +), i.e. Dt.game_margins, linear in
  (theta, b): M = G [theta; b] with G = A Xt (A: games x rows aggregation, Xt = [X, 1, H]).
  The mover pull (theta <- m + 0.5 (theta - m), movers as nc.movers) is applied after, as duncan2. The internal (a,
  beta) are discarded; the block calibration is then fit as usual (B.score on the validation games).

Interpretation choices (recorded before any tuning result):
  * Scaling. The protocol writes "sum w (y - yhat)^2 / s2 + kappa ... + lam |theta - m|^2" and requires that kappa
    = 0 reproduce duncan2. Dividing only the squared-error term by s2 would change duncan2's ridge balance, so the whole
    duncan2 objective (squared error + ridge penalty) is divided by s2; kappa = 0 is then exactly duncan2.
  * Units of kappa ("one game's log loss per average stint row's weighted squared error"): s2 = mean over the rows
    before c of w_r e_r^2 at the duncan2 solution at that cutoff (the average stint row's weighted squared error),
    so an average row contributes 1 and one game of weight 1 contributes kappa x its log loss. (Equivalently s2 =
    the possession-weighted residual variance and the game term scaled by the mean row weight; identical objective.)
    s2 is computed from the exact (dense) duncan2 solution at the same cutoff, then held fixed.
  * Solver. scipy L-BFGS-B with analytic gradients, started from the duncan2 solution (nc.duncan2's lsqr theta, b at
    that cutoff; (a, beta) from a w_g-weighted logistic fit of wins on the duncan2 game margins). The variables are
    preconditioned by a fixed linear change of variables (theta, b) = phi* + L^-T u, L L^T = 2 Q (Q = the ridge
    Hessian / 2, dense, 2n + 2 square; phi* its exact minimiser = duncan2 solved exactly), and (a, beta) scaled by
    their initial curvature. This is a reparametrisation only; the minimiser is the same. The squared-error part is
    evaluated exactly as const + |u|^2 / 2 (algebraic identity), which removes cancellation in the objective.
    Tolerances: ftol 1e-15, gtol 1e-7, maxiter 20000, maxcor 30.
  * Reference. duncan2's own lsqr (atol / btol 1e-7) is only ~1e-3 accurate in p (n2_solver_check.py), so the grid
    also includes kappa = 0 solved by the same L-BFGS (arm a1_k0 = duncan2 solved tightly). It is not a candidate; the
    primary comparison is against duncan2 as registered, a1_k0 is a secondary reference (reported in summary).
  * Sanity check (tune, block 1, before anything else): exact dense duncan2 vs a tight lsqr; kappa = 0 L-BFGS vs the
    exact solution; algebraic objective vs a direct sparse evaluation; analytic gradient vs finite differences.
Grid kappa in {0.25, 1, 4, 16}, chosen by pooled calibrated game log loss on the tuning blocks (2020-21, 2021-22).
Per block diagnostics: internal (a, beta), L-BFGS iterations / status, possession-weighted RMS rating change vs
exact duncan2 at b0 (players on court in the test block), in-sample (pre-cutoff, w_g-weighted) game log loss of the
internal map for kappa vs the exact duncan2 with its own fitted map.
Outputs: results/next3/{arm}/{b0}.npz, results/next3/a1_frozen.json, results/next3/a1_test.json.
  python next3_a1.py check | tune | freeze | test | summary      (PC)
"""
import json, sys, time
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression

import ms_spm as sp
import next_common as nc

NEXT3 = nc.ROOT / 'results/next3'
KAPPAS = [0.25, 1.0, 4.0, 16.0]
FROZEN = NEXT3 / 'a1_frozen.json'
OPT = dict(ftol=1e-15, gtol=1e-7, maxiter=20000, maxcor=30)


def save(arm, B, res, **extra):
    d = NEXT3 / arm; d.mkdir(parents=True, exist_ok=True)
    keep = {k: v for k, v in res.items() if k in ('p', 'mhat', 'sse', 'xv', 'xt', 'cal')}
    np.savez(d / f'{B.b0}.npz', gid=np.array(B.test), win=B.yt, margin=B.mt_final, sst=B.sst, season=B.season, **keep, **extra)


def cmp(arm, which, darko=True, ref='duncan2', ref_dir=None):
    return nc.compare(arm, ref=ref, which=which, arm_dir=f'../next3/{arm}', ref_dir=ref_dir, darko=darko)


def load3(arm, which):
    return nc.load_arm(f'../next3/{arm}', which)


def arm_name(k):
    return f'a1_k{k:g}'


def softplus(z):
    return np.logaddexp(0, z)


def sigmoid(z):
    return 0.5 * (1 + np.tanh(z / 2))


class Cut:
    """Everything at one cutoff that does not depend on kappa."""

    def __init__(self, Dt, c, win_rows):
        n2 = 2 * Dt.n
        _, b_l, m, th_l, mv = nc.duncan2(Dt, c, win_rows)          # duncan2 as registered (lsqr), raw theta
        self.m, self.mv, self.n2 = m, mv, n2
        y = Dt.luck_target(c, 0.5)
        rows = np.flatnonzero(Dt.DAY < c); self.rows = rows
        w = Dt.W[rows] * 0.5 ** ((c - Dt.DAY[rows]) / sp.HL)
        Xt = hstack([Dt.X[rows], csr_matrix(np.column_stack([np.ones(len(rows)), Dt.H[rows]]))]).tocsr()
        Q = (Xt.T @ csr_matrix(Xt.multiply(w[:, None]))).toarray()
        pen = np.r_[np.full(n2, nc.LAM), np.full(2, nc.LAM / sp.SC ** 2)]
        Q[np.diag_indices_from(Q)] += pen
        mt = np.r_[m, 0.0, 0.0]
        rhs = Xt.T @ (w * (y[rows] - Dt.X[rows] @ m))
        cf = cho_factor(Q, lower=True)
        self.phi_star = mt + cho_solve(cf, rhs)                       # exact duncan2 (dense)
        self.phi_lsqr = np.r_[th_l, b_l]
        e = y[rows] - Xt @ self.phi_star
        self.Jq_star = float(np.sum(w * e ** 2) + np.sum(pen * (self.phi_star - mt) ** 2))
        self.s2 = float(np.mean(w * e ** 2))
        self.L = np.linalg.cholesky(2 * Q)                            # 2Q = L L^T
        self.Xt, self.w, self.y, self.mt, self.pen = Xt, w, y[rows], mt, pen
        # games before c
        gi_rows = Dt.GI[rows]; ug, inv = np.unique(gi_rows, return_inverse=True)
        sgn = np.where(Dt.H[rows] == 1, 1.0, -1.0) * Dt.W[rows] / 100
        A = csr_matrix((sgn, (inv, np.arange(len(rows)))), shape=(len(ug), len(rows)))
        self.G = (A @ Xt).tocsr(); self.GT = self.G.T.tocsr()
        gids = [Dt.gids[i] for i in ug]
        self.win = Dt.win(gids).astype(float)
        gday = np.bincount(inv, Dt.DAY[rows], len(ug)) / np.bincount(inv, minlength=len(ug))
        self.wg = 0.5 ** ((c - gday) / sp.HL)
        M0 = self.G @ self.phi_star
        lr = LogisticRegression(C=1e6).fit(M0[:, None], self.win, sample_weight=self.wg)
        self.ab_star = np.r_[lr.intercept_, lr.coef_.ravel()]
        self.ll_star = float(np.sum(self.wg * (softplus(self.ab_star[0] + self.ab_star[1] * M0) - self.win * (self.ab_star[0] + self.ab_star[1] * M0))) / self.wg.sum())
        M1 = self.G @ self.phi_lsqr
        lr = LogisticRegression(C=1e6).fit(M1[:, None], self.win, sample_weight=self.wg)
        self.ab_lsqr = np.r_[lr.intercept_, lr.coef_.ravel()]

    # objective in J' = s2 * (J - Jq*/s2) = |u|^2/2 + kappa s2 sum w_g ll_g ; phi = phi* + L^-T u
    def phi_of(self, u):
        return self.phi_star + solve_triangular(self.L, u, lower=True, trans='T')

    def u_of(self, phi):
        return self.L.T @ (phi - self.phi_star)

    def fg(self, x, kappa, sc):
        u, ab = x[:self.n2 + 2], x[self.n2 + 2:] / sc
        phi = self.phi_of(u)
        f = 0.5 * u @ u; gu = u.copy(); gab = np.zeros(2)
        if kappa > 0:
            M = self.G @ phi; z = ab[0] + ab[1] * M
            k = kappa * self.s2
            f += k * np.sum(self.wg * (softplus(z) - self.win * z))
            r = k * self.wg * (sigmoid(z) - self.win)
            gu += solve_triangular(self.L, ab[1] * (self.GT @ r), lower=True)
            gab = np.array([r.sum(), r @ M])
        return f, np.r_[gu, gab / sc]

    def solve(self, kappa, start='lsqr'):
        phi0, ab0 = (self.phi_lsqr, self.ab_lsqr) if start == 'lsqr' else (self.phi_star, self.ab_star)
        sc = np.ones(2)
        if kappa > 0:   # scale (a, beta) by their initial curvature
            M = self.G @ phi0; z = ab0[0] + ab0[1] * M; v = kappa * self.s2 * self.wg * sigmoid(z) * (1 - sigmoid(z))
            sc = np.sqrt(np.array([v.sum(), v @ M ** 2]))
        x0 = np.r_[self.u_of(phi0), ab0 * sc]
        res = minimize(self.fg, x0, args=(kappa, sc), jac=True, method='L-BFGS-B', options=OPT)
        phi = self.phi_of(res.x[:self.n2 + 2]); ab = res.x[self.n2 + 2:] / sc
        return phi, ab, res

    def J_direct(self, phi, ab, kappa):
        """Protocol objective evaluated directly (sparse), for the check."""
        e = self.y - self.Xt @ phi
        J = (np.sum(self.w * e ** 2) + np.sum(self.pen * (phi - self.mt) ** 2)) / self.s2
        if kappa > 0:
            z = ab[0] + ab[1] * (self.G @ phi)
            J += kappa * np.sum(self.wg * (softplus(z) - self.win * z))
        return J

    def insample_ll(self, phi, ab):
        z = ab[0] + ab[1] * (self.G @ phi)
        return float(np.sum(self.wg * (softplus(z) - self.win * z)) / self.wg.sum())

    def pulled(self, phi):
        th, b = phi[:self.n2], phi[self.n2:]
        k = np.where(np.r_[self.mv, self.mv], nc.K_MV, 1.0)
        return self.m + k * (th - self.m), b


def check():
    """Block 1 sanity checks (before tuning)."""
    import scipy.sparse.linalg as sl
    Dt = nc.NData()
    f, season, b0 = nc.blocks('tune')[0]; B = nc.Block(Dt, f, season, b0)
    C = Cut(Dt, B.cut, B.tr)
    # exact dense vs tight lsqr
    orig = sp.lsqr
    sp.lsqr = lambda *a, **k: orig(*a, **{**k, 'atol': 1e-12, 'btol': 1e-12, 'iter_lim': 50000})
    y = Dt.luck_target(B.cut, 0.5); th_t, b_t = Dt.ridge(C.rows, y, C.m, nc.LAM, B.cut)
    sp.lsqr = orig
    print(b0, 'dense exact vs tight lsqr: max|dphi| %.2e' % np.abs(C.phi_star - np.r_[th_t, b_t]).max())
    print(b0, 'duncan2 lsqr (1e-7) vs exact: max|dphi| %.2e' % np.abs(C.phi_lsqr - C.phi_star).max(), 's2 %.1f rows %d games %d' % (C.s2, len(C.rows), len(C.win)))
    phi0, ab0, res = C.solve(0.0)
    print(b0, 'kappa=0 L-BFGS from lsqr: max|dphi| vs exact %.2e, iters %d, %s' % (np.abs(phi0 - C.phi_star).max(), res.nit, res.message))
    rng = np.random.default_rng(1)
    for kappa in KAPPAS:
        sc = np.array([1.0, 30.0])
        x = np.r_[rng.normal(0, 3, C.n2 + 2), C.ab_star * sc]
        phi = C.phi_of(x[:C.n2 + 2]); ab = x[C.n2 + 2:] / sc
        f1, g = C.fg(x, kappa, sc)
        Jd = C.J_direct(phi, ab, kappa) - C.Jq_star / C.s2
        d = rng.normal(0, 1, len(x)); h = 1e-4
        fd = (C.fg(x + h * d, kappa, sc)[0] - C.fg(x - h * d, kappa, sc)[0]) / (2 * h)
        print(b0, f'kappa {kappa:g}: algebraic J {f1 / C.s2:.6f} vs direct {Jd:.6f}; directional grad {g @ d:.6f} vs fd {fd:.6f}')
    # kappa=0 arm reproduces duncan2 p within the lsqr error
    Cv = Cut(Dt, B.vcut, B.vr)
    phv, _, _ = Cv.solve(0.0)
    tv, bv = Cv.pulled(phv); tt, bt = C.pulled(phi0)
    r = B.score(Dt, Dt.pred_rows(tv, bv, B.vr), Dt.pred_rows(tt, bt, B.tr))
    ref_p = np.load(nc.NEXT / 'duncan2' / f'{b0}.npz')['p']
    print(b0, 'kappa=0 arm vs saved duncan2 p: max|dp| %.2e (lsqr error scale ~1e-3)' % np.abs(r['p'] - ref_p).max())
    tv, bv = Cv.pulled(Cv.phi_lsqr); tt, bt = C.pulled(C.phi_lsqr)
    r = B.score(Dt, Dt.pred_rows(tv, bv, B.vr), Dt.pred_rows(tt, bt, B.tr))
    print(b0, 'lsqr start pulled vs saved duncan2 p: max|dp| %.2e (should be 0)' % np.abs(r['p'] - ref_p).max())


def run(which, kappas):
    Dt = nc.NData()
    for i, (f, season, b0) in enumerate(nc.blocks(which)):
        t0 = time.time(); B = nc.Block(Dt, f, season, b0)
        ref_p = np.load(nc.NEXT / 'duncan2' / f'{b0}.npz')['p']
        Cv, Ct = Cut(Dt, B.vcut, B.vr), Cut(Dt, B.cut, B.tr)
        tp = np.bincount(np.r_[Dt.O[B.tr].ravel(), Dt.D[B.tr].ravel()], np.tile(np.repeat(Dt.W[B.tr], 5), 2), Dt.n)
        line = [f'ref ll {nc.ll(ref_p, B.yt).mean():.4f}']
        for kappa in [0.0] + list(kappas):
            phv, abv, rv = Cv.solve(kappa); pht, abt, rt = Ct.solve(kappa)
            tv, bv = Cv.pulled(phv); tt, bt = Ct.pulled(pht)
            r = B.score(Dt, Dt.pred_rows(tv, bv, B.vr), Dt.pred_rows(tt, bt, B.tr))
            dth = pht[:Dt.n * 2] - Ct.phi_star[:Dt.n * 2]
            net = (dth[:Dt.n] - dth[Dt.n:]) / 2
            rms = float(np.sqrt(np.average(net ** 2, weights=tp))) if tp.sum() > 0 else 0.0
            save(arm_name(kappa), B, r, ab_v=abv, ab_t=abt, nit_v=rv.nit, nit_t=rt.nit, ok_v=rv.success, ok_t=rt.success,
                 msg_t=str(rt.message), rms_change=rms, s2_t=Ct.s2, s2_v=Cv.s2, ab_star_t=Ct.ab_star,
                 insample_ll_t=Ct.insample_ll(pht, abt) if kappa > 0 else Ct.ll_star, insample_ll_ref_t=Ct.ll_star,
                 max_dphi_lsqr_t=np.abs(Ct.phi_lsqr - Ct.phi_star).max())
            line.append(f'k{kappa:g} {nc.ll(r["p"], B.yt).mean():.4f} it {rv.nit}/{rt.nit}{"" if rv.success and rt.success else "!"} '
                        f'beta {abt[1]:.3f} rms {rms:.2f}')
        print(season, b0, ' '.join(line), f'{time.time() - t0:.0f}s', flush=True)


def tune_table():
    T = {}
    for k in [0.0] + KAPPAS:
        c = cmp(arm_name(k), 'tune', darko=False)
        T[arm_name(k)] = dict(log_loss=c['log_loss']['arm'], ref_log_loss=c['log_loss']['ref'], d_log_loss=c['arm_minus_ref']['d_log_loss'],
                              d_log_loss_ci=c['arm_minus_ref']['d_log_loss_ci'], stint_r2=c['stint_r2']['arm'],
                              d_stint_r2=c['arm_minus_ref'].get('d_stint_r2'), margin_rmse=c['margin_rmse']['arm'])
    return T


def freeze():
    assert not FROZEN.exists(), 'already frozen'
    T = tune_table()
    k = min(KAPPAS, key=lambda k: T[arm_name(k)]['log_loss'])
    nc.jdump(dict(protocol='DUNCAN_NEXT3.md A1 (dfd5254)', criterion='pooled calibrated game log loss, tuning blocks 2020-21 + 2021-22',
                  grid=KAPPAS, chosen=dict(kappa=k), tuning=T, lam=nc.LAM, k_mv=nc.K_MV, hl=sp.HL, solver=OPT,
                  interpretation=['whole duncan2 objective (squared error + ridge penalty) divided by s2, so kappa = 0 is exactly duncan2',
                                  's2 = mean over rows before the cutoff of w_r e_r^2 at the exact duncan2 solution (average row = 1 unit)',
                                  'w_g = 0.5^(age/365) per game, no possession factor; games = all games with rows before the cutoff',
                                  'L-BFGS-B started from duncan2 lsqr solution, preconditioned by the ridge Cholesky factor (reparametrisation)',
                                  'a1_k0 (kappa = 0 solved tightly) is a secondary reference, not a candidate; primary reference duncan2 as registered']), FROZEN)
    print(json.dumps(dict(kappa=k)), json.dumps(T, indent=1))


DIAG = ('rms_change', 'nit_t', 'insample_ll_t', 'insample_ll_ref_t', 's2_t')


def summary():
    Fz = json.load(open(FROZEN)); k = Fz['chosen']['kappa']; arm = arm_name(k)
    res = dict(frozen=Fz['chosen'], A1=cmp(arm, 'test'), A1_vs_k0=cmp(arm, 'test', darko=False, ref_dir='../next3/a1_k0'),
               k0_vs_duncan2=cmp('a1_k0', 'test', darko=False))
    for which in ('test', 'tune'):
        A = load3(arm, which)
        d = {key: float(np.mean([x[key] for x in A])) for key in DIAG}
        d['beta_t'] = float(np.mean([x['ab_t'][1] for x in A])); d['beta_star_t'] = float(np.mean([x['ab_star_t'][1] for x in A]))
        d['all_converged'] = bool(all(bool(x['ok_t']) and bool(x['ok_v']) for x in A)); d['blocks'] = len(A)
        res[f'diagnostic_{which}_blocks'] = d
    nc.jdump(res, NEXT3 / 'a1_test.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'check':
        check()
    elif cmd == 'tune':
        run('tune', KAPPAS)
    elif cmd == 'freeze':
        freeze()
    elif cmd == 'test':
        run('test', [json.load(open(FROZEN))['chosen']['kappa']])
    else:
        summary()
