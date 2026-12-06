"""DUNCAN_NEXT3.md A3: shared-skill mechanism ratings (N5 with shared noise). Protocol: DUNCAN_NEXT3.md (commit
dfd5254), harness as DUNCAN_NEXT.md; N5 as DUNCAN_NEXT2.md / next2_n5.py (imported, not edited).

Per cutoff and mechanism k (tov, ft, rim, three, oth2, oreb) everything is as N5: rows, row weights x recency decay,
targets, SPM prior m_k (plain ridge lambda sp.LAM_TARGET -> box map), intercept + home with N5's tiny penalty
(lam_k (b / sp.SC)^2, as lsqr damp on the SC-scaled columns), and the frozen N5 lambdas lam_k (results/next2/
n5_frozen.json: tov 10000, ft 300, rim 10000, three 3000, oth2 3000, oreb 10000). N5 minimises, jointly over k,
  J = sum_k [ |sqrt(w_k) (y_k - X theta_k - C b_k)|^2 + lam_k (|theta_k - m_k|^2 + |b_k / SC|^2) ].
A3 minimises the same J under a rank-r constraint per side: with D_s = (theta_k - m_k on side s's n players)_k
(n x 6, s = offense, defense), D_s = U_s V_s^T, U_s n x r, V_s 6 x r (offense and defense have their own U and V).
How the N5 lambdas map onto the factor: the penalty is kept exactly as N5's penalty on the deviations,
  sum_k lam_k |U_s v_sk|^2 = sum_i u_i^T (sum_k lam_k v_sk v_sk^T) u_i,
i.e. a ridge on each player's factor row u_i with metric P_s = V_s^T diag(lam) V_s (for orthonormal V and equal
lambdas this is plain lam |U|^2). V carries no penalty of its own.
Alternating minimisation of J (each step exact, solved from the per-mechanism weighted Gram matrices):
  U-step: U_o, U_d and the 12 intercept/home terms jointly (the six mechanisms' rows together).
  V-step: V and the intercept/home terms, per mechanism. "V step unpenalised" is read as: no penalty term on V itself;
          the V-step minimises the same J, whose lambda term depends on V only through the deviations U v_k. (Dropping
          that term in the V-step would make the two steps minimise different objectives, the trace non-monotone,
          and r = 6 could not reproduce N5; under this reading r = 6 is exactly N5 and J falls every step.)
Initialisation: rank-r truncated SVD of N5's unpulled (theta - m) per side (U = left vectors x singular values,
V = right vectors), b = N5's; then 20 iterations (U-step then V-step). Objective trace saved per block/cutoff.
Then as N5: duncan2 mover pull per mechanism (movers halfway to the mechanism prior); composition map refit on all
rows before the cutoff with A3's unpulled in-sample predictions (next2_n5.gram / compose); pulled predictions ->
block calibration.
  A3   composed prediction replaces duncan2.
  A3h  duncan2 + 0.5 (A3 - duncan2) on the stint predictions (r frozen for A3; no free parameter).
r in {1, 2, 3}, chosen by pooled calibrated game log loss of A3 on the tuning blocks (2020-21, 2021-22).
Sanity: r = 6 on tuning block 1 reproduces N5 (step `sanity`).
Outputs: results/next3/{a3, a3h}/{b0}.npz, results/next3/a3_tune/{b0}.npz, a3_frozen.json, a3_sanity.json,
a3_test.json.
  python next3_a3.py tune | sanity | freeze | test | summary      (PC for tune / sanity / test)
"""
import json, sys, time
import numpy as np
from scipy.linalg import cho_factor, cho_solve

import ms_spm as sp
import next_common as nc
from next2_n5 import MECH, N5Data, design, gram, compose, ref_preds, ll_of
from next2_n5 import FROZEN as N5_FROZEN

NEXT3 = nc.ROOT / 'results/next3'
FROZEN = NEXT3 / 'a3_frozen.json'
RANKS = [1, 2, 3]
ITERS = 20
LAM = json.load(open(N5_FROZEN))['chosen']['lam']
LV = np.array([LAM[k] for k in MECH])


def save(arm, B, res, **extra):
    d = NEXT3 / arm; d.mkdir(parents=True, exist_ok=True)
    keep = {k: v for k, v in res.items() if k in ('p', 'mhat', 'sse', 'xv', 'xt', 'cal')}
    np.savez(d / f'{B.b0}.npz', gid=np.array(B.test), win=B.yt, margin=B.mt_final, sst=B.sst, season=B.season, **keep, **extra)


def cmp(arm, which, ref='duncan2', ref_dir=None, darko=True):
    return nc.compare(arm, ref=ref, which=which, arm_dir=f'../next3/{arm}', ref_dir=ref_dir, darko=darko)


class Base:
    """Per cutoff: N5's priors, N5 solutions and the per-mechanism Gram quantities (deviation form, r = y - X m)."""

    def __init__(self, Dt, cut, win_rows):
        n = Dt.n; self.n = n; self.cut = cut
        Y = Dt.mech_y(cut); tr = np.flatnonzero(Dt.DAY < cut)
        mv = nc.movers(Dt, cut, win_rows); self.kmv = np.where(np.r_[mv, mv], nc.K_MV, 1.0)
        self.m, self.th5, self.b5 = [], [], []
        G, Q, R, g, h, c = [], [], [], [], [], []
        for mech in MECH:
            y, wt = Y[mech]; rows = tr[wt[tr] > 0]
            th0, _ = Dt.wridge(rows, y, wt, np.zeros(2 * n), sp.LAM_TARGET, cut)
            m = Dt.box_prior(cut, th0)
            th, b = Dt.wridge(rows, y, wt, m, LAM[mech], cut)          # = next2_n5.mech_fits (unpulled)
            self.m.append(m); self.th5.append(th); self.b5.append(b)
            w = wt[rows] * 0.5 ** ((cut - Dt.DAY[rows]) / sp.HL)
            X = Dt.X[rows]; C = np.column_stack([np.ones(len(rows)), Dt.H[rows]])
            r = y[rows] - X @ m; Xw = X.multiply(w[:, None]).tocsr()
            G.append((X.T @ Xw).toarray()); Q.append(np.asarray(Xw.T @ C)); R.append(C.T @ (C * w[:, None]))
            g.append(np.asarray(Xw.T @ r).ravel()); h.append(C.T @ (w * r)); c.append(float(w @ r ** 2))
        self.G = np.stack(G); self.Q = np.stack(Q); self.R = np.stack(R)
        self.g = np.stack(g); self.h = np.stack(h); self.c = np.array(c)
        self.m = np.stack(self.m); self.th5 = np.stack(self.th5); self.b5 = np.stack(self.b5)

    def objective(self, Dv, b):
        """J for deviations Dv (6 x 2n) and intercepts b (6 x 2)."""
        J = 0.0
        for k in range(6):
            d = Dv[k]
            J += (self.c[k] - 2 * d @ self.g[k] - 2 * b[k] @ self.h[k] + d @ self.G[k] @ d + 2 * d @ self.Q[k] @ b[k]
                  + b[k] @ self.R[k] @ b[k] + LV[k] * (d @ d + b[k] @ b[k] / sp.SC ** 2))
        return float(J)


def devs(U, V, n):
    """U = (U_o, U_d) n x r, V = (V_o, V_d) 6 x r -> deviations 6 x 2n."""
    return np.concatenate([V[0] @ U[0].T, V[1] @ U[1].T], 1)


def u_step(Bs, V):
    n = Bs.n; r = V[0].shape[1]; nr = n * r; N = 2 * nr + 12
    M = np.zeros((N, N)); rhs = np.zeros(N)
    sl = [slice(0, n), slice(n, 2 * n)]; us = [slice(0, nr), slice(nr, 2 * nr)]
    for s in (0, 1):
        for t in (0, 1):
            Wst = np.einsum('ka,kb->kab', V[s], V[t]).reshape(6, r * r)
            blk = np.tensordot(Wst, Bs.G[:, sl[s], sl[t]].reshape(6, n * n), (0, 0))      # (r r, n n)
            M[us[s], us[t]] = blk.reshape(r, r, n, n).transpose(2, 0, 3, 1).reshape(nr, nr)
        P = np.einsum('k,ka,kb->ab', LV, V[s], V[s])
        M[us[s], us[s]] += np.kron(np.eye(n), P)
        rhs[us[s]] = np.einsum('ki,ka->ia', Bs.g[:, sl[s]], V[s]).ravel()
    for k in range(6):
        bk = slice(2 * nr + 2 * k, 2 * nr + 2 * k + 2)
        for s in (0, 1):
            X = np.einsum('ij,a->iaj', Bs.Q[k][sl[s]], V[s][k]).reshape(nr, 2)
            M[us[s], bk] = M[us[s], bk] + X; M[bk, us[s]] = M[bk, us[s]] + X.T
        M[bk, bk] = Bs.R[k] + LV[k] / sp.SC ** 2 * np.eye(2); rhs[bk] = Bs.h[k]
    sol = cho_solve(cho_factor(M), rhs)
    return (sol[:nr].reshape(n, r), sol[nr:2 * nr].reshape(n, r)), sol[2 * nr:].reshape(6, 2)


def v_step(Bs, U):
    n = Bs.n; r = U[0].shape[1]
    Bm = np.zeros((2 * n, 2 * r)); Bm[:n, :r] = U[0]; Bm[n:, r:] = U[1]
    Vo, Vd, b = np.zeros((6, r)), np.zeros((6, r)), np.zeros((6, 2))
    for k in range(6):
        GB = Bs.G[k] @ Bm
        A = np.block([[Bm.T @ GB + LV[k] * Bm.T @ Bm, Bm.T @ Bs.Q[k]],
                      [Bs.Q[k].T @ Bm, Bs.R[k] + LV[k] / sp.SC ** 2 * np.eye(2)]])
        sol = np.linalg.solve(A, np.r_[Bm.T @ Bs.g[k], Bs.h[k]])
        Vo[k], Vd[k], b[k] = sol[:r], sol[r:2 * r], sol[2 * r:]
    return (Vo, Vd), b


def a3_fit(Bs, r, iters=ITERS):
    n = Bs.n; D5 = Bs.th5 - Bs.m
    U, V = [], []
    for s in (0, 1):
        Us, S, Vt = np.linalg.svd(D5[:, s * n:(s + 1) * n].T, full_matrices=False)
        U.append(Us[:, :r] * S[:r]); V.append(Vt[:r].T)
    b = Bs.b5.copy()
    trace = [Bs.objective(devs(U, V, n), b)]
    for _ in range(iters):
        U, b = u_step(Bs, V)
        V, b = v_step(Bs, U)
        trace.append(Bs.objective(devs(U, V, n), b))
    th = Bs.m + devs(U, V, n)
    return th, b, np.array(trace), V


def fits_of(Bs, th, b):
    """next2_n5-style fits dict: (mech, lam) -> (pulled theta, b, unpulled theta)."""
    return {(mech, LAM[mech]): (Bs.m[k] + Bs.kmv * (th[k] - Bs.m[k]), b[k], th[k]) for k, mech in enumerate(MECH)}


def composed(Dt, B, Fv, Ft):
    keys = [(m, LAM[m]) for m in MECH]
    Gv, gv = gram(Dt, Fv, keys, B.vcut); Gt, gt = gram(Dt, Ft, keys, B.cut)
    iv, bv = compose(Gv, gv, range(6)); it, bt = compose(Gt, gt, range(6))
    return design(Dt, Fv, keys, B.vr, True) @ bv, design(Dt, Ft, keys, B.tr, True) @ bt, bt


def tune():
    Dt = N5Data(); d = NEXT3 / 'a3_tune'; d.mkdir(parents=True, exist_ok=True)
    for f, season, b0 in nc.blocks('tune'):
        t0 = time.time(); B = nc.Block(Dt, f, season, b0)
        Bv, Bt = Base(Dt, B.vcut, B.vr), Base(Dt, B.cut, B.tr)
        rv, rt = ref_preds(Dt, B)
        pv, pt, _ = composed(Dt, B, fits_of(Bv, Bv.th5, Bv.b5), fits_of(Bt, Bt.th5, Bt.b5))
        out = dict(n=len(B.test), season=season, ll_n5=ll_of(B, Dt.game_margins(pv, B.vr, B.val), Dt.game_margins(pt, B.tr, B.test)),
                   obj_n5_v=Bv.objective(Bv.th5 - Bv.m, Bv.b5), obj_n5_t=Bt.objective(Bt.th5 - Bt.m, Bt.b5))
        msg = [f'n5 {out["ll_n5"] / len(B.test):.4f}']
        for r in RANKS:
            thv, bv_, trv, _ = a3_fit(Bv, r); tht, bt_, trt, Vt = a3_fit(Bt, r)
            pv, pt, _ = composed(Dt, B, fits_of(Bv, thv, bv_), fits_of(Bt, tht, bt_))
            out[f'll_{r}'] = ll_of(B, Dt.game_margins(pv, B.vr, B.val), Dt.game_margins(pt, B.tr, B.test))
            out[f'llh_{r}'] = ll_of(B, Dt.game_margins(rv + 0.5 * (pv - rv), B.vr, B.val), Dt.game_margins(rt + 0.5 * (pt - rt), B.tr, B.test))
            out[f'trace_v_{r}'], out[f'trace_t_{r}'] = trv, trt; out[f'V_o_{r}'], out[f'V_d_{r}'] = Vt
            msg.append(f'r{r} {out[f"ll_{r}"] / len(B.test):.4f}/{out[f"llh_{r}"] / len(B.test):.4f}')
        np.savez(d / f'{b0}.npz', **out)
        ref = nc.ll(np.load(nc.NEXT / 'duncan2' / f'{b0}.npz')['p'], B.yt).mean()
        print(season, b0, f'ref {ref:.4f}', *msg, f'{time.time() - t0:.0f}s', flush=True)


def sanity():
    """r = 6 on tuning block 1 (b0 cutoff): should reproduce N5 up to the lsqr tolerance of N5's solve."""
    Dt = N5Data(); f, season, b0 = nc.blocks('tune')[0]; B = nc.Block(Dt, f, season, b0)
    Bv, Bt = Base(Dt, B.vcut, B.vr), Base(Dt, B.cut, B.tr)
    res = dict(block=b0)
    thv, bv_, trv, _ = a3_fit(Bv, 6); tht, bt_, trt, _ = a3_fit(Bt, 6)
    p5v, p5t, _ = composed(Dt, B, fits_of(Bv, Bv.th5, Bv.b5), fits_of(Bt, Bt.th5, Bt.b5))
    pav, pat, _ = composed(Dt, B, fits_of(Bv, thv, bv_), fits_of(Bt, tht, bt_))
    sel = np.flatnonzero(np.abs(Bt.th5 - Bt.m).sum(0) > 0)
    res.update(obj_n5_b0=Bt.objective(Bt.th5 - Bt.m, Bt.b5), trace_r6_b0=trt.tolist(), trace_r6_vcut=trv.tolist(),
               max_abs_theta_diff_b0=float(np.abs(tht - Bt.th5).max()),
               max_abs_theta_n5_dev_b0=float(np.abs(Bt.th5 - Bt.m).max()),
               corr_dev_b0=float(np.corrcoef((tht - Bt.m)[:, sel].ravel(), (Bt.th5 - Bt.m)[:, sel].ravel())[0, 1]),
               max_abs_stint_pred_diff_test_rows=float(np.abs(pat - p5t).max()),
               ll_n5=ll_of(B, Dt.game_margins(p5v, B.vr, B.val), Dt.game_margins(p5t, B.tr, B.test)) / len(B.test),
               ll_a3_r6=ll_of(B, Dt.game_margins(pav, B.vr, B.val), Dt.game_margins(pat, B.tr, B.test)) / len(B.test))
    nc.jdump(res, NEXT3 / 'a3_sanity.json'); print(json.dumps(res, indent=1))


def freeze():
    assert not FROZEN.exists(), 'already frozen'
    Z = [np.load(NEXT3 / 'a3_tune' / f'{b0}.npz') for _, _, b0 in nc.blocks('tune')]
    N = sum(int(z['n']) for z in Z)
    L = {r: sum(float(z[f'll_{r}']) for z in Z) / N for r in RANKS}
    Lh = {r: sum(float(z[f'llh_{r}']) for z in Z) / N for r in RANKS}
    ref = np.mean(np.concatenate([nc.ll(np.load(nc.NEXT / 'duncan2' / f'{b0}.npz')['p'],
                                        np.load(nc.NEXT / 'duncan2' / f'{b0}.npz')['win']) for _, _, b0 in nc.blocks('tune')]))
    best = min(RANKS, key=lambda r: L[r]); z1 = Z[0]
    san = json.load(open(NEXT3 / 'a3_sanity.json')) if (NEXT3 / 'a3_sanity.json').exists() else None
    nc.jdump(dict(
        protocol='DUNCAN_NEXT3.md A3 (dfd5254)',
        criterion='pooled calibrated game log loss of A3, tuning blocks 2020-21 + 2021-22, r in {1, 2, 3}',
        chosen=dict(r=best), n5_lam=LAM, iterations=ITERS, k_mv=nc.K_MV, a3h_weight=0.5,
        lambda_mapping='penalty sum_k lam_k |U_s v_sk|^2 = sum_i u_i^T (V_s^T diag(lam) V_s) u_i (N5 penalty on the deviations, exactly); '
                       'intercept/home penalty lam_k (b/SC)^2 as N5',
        v_step_reading='V has no penalty of its own; the V-step minimises the same objective J (whose lambda term involves V '
                       'only through U v_k), so both steps descend J and r = 6 equals N5',
        init='rank-r truncated SVD of N5 unpulled (theta - m) per side, U = left vectors x singular values, b = N5',
        tuning=dict(games=N, duncan2_log_loss=float(ref), n5_log_loss=sum(float(z['ll_n5']) for z in Z) / N,
                    a3_log_loss={str(r): L[r] for r in RANKS}, a3h_log_loss={str(r): Lh[r] for r in RANKS}),
        block1=dict(b0=nc.blocks('tune')[0][2], objective_n5_b0=float(z1['obj_n5_t']),
                    objective_trace_b0={str(r): z1[f'trace_t_{r}'].tolist() for r in RANKS}),
        sanity_r6=san), FROZEN)
    print(best, json.dumps(L), json.dumps(Lh), ref)


def test():
    r = json.load(open(FROZEN))['chosen']['r']; Dt = N5Data()
    for f, season, b0 in nc.blocks('test'):
        t0 = time.time(); B = nc.Block(Dt, f, season, b0)
        Bv, Bt = Base(Dt, B.vcut, B.vr), Base(Dt, B.cut, B.tr)
        thv, bv_, trv, _ = a3_fit(Bv, r); tht, bt_, trt, Vt = a3_fit(Bt, r)
        pv, pt, beta = composed(Dt, B, fits_of(Bv, thv, bv_), fits_of(Bt, tht, bt_))
        rv, rt = ref_preds(Dt, B)
        res = B.score(Dt, pv, pt); save('a3', B, res, beta=beta, trace_t=trt, V_o=Vt[0], V_d=Vt[1])
        rh = B.score(Dt, rv + 0.5 * (pv - rv), rt + 0.5 * (pt - rt)); save('a3h', B, rh)
        ref = nc.ll(np.load(nc.NEXT / 'duncan2' / f'{b0}.npz')['p'], B.yt).mean()
        print(season, b0, f'ref ll {ref:.4f} a3 {nc.ll(res["p"], B.yt).mean():.4f} a3h {nc.ll(rh["p"], B.yt).mean():.4f}',
              'beta', np.round(beta, 1), f'{time.time() - t0:.0f}s', flush=True)


def summary():
    Fz = json.load(open(FROZEN)); res = dict(frozen=Fz['chosen'])
    res['A3'] = cmp('a3', 'test'); res['A3h'] = cmp('a3h', 'test')
    res['A3_minus_N5'] = cmp('a3', 'test', ref='n5', ref_dir='../next2/n5', darko=False)['arm_minus_ref']
    res['A3h_minus_N5h'] = cmp('a3h', 'test', ref='n5h', ref_dir='../next2/n5h', darko=False)['arm_minus_ref']
    res['A3_minus_A3h'] = nc.compare('a3', ref='a3h', which='test', arm_dir='../next3/a3', ref_dir='../next3/a3h',
                                     darko=False)['arm_minus_ref']
    A = nc.load_arm('../next3/a3', 'test')
    res['composition_beta_mean_test'] = dict(zip(['intercept'] + MECH, np.mean([x['beta'] for x in A], 0).round(3).tolist()))
    for s, key in ((0, 'V_o'), (1, 'V_d')):     # loadings, sign-fixed so the largest |entry| of each column is positive
        Vs = []
        for x in A:
            V = x[key] / np.linalg.norm(x[key], axis=0, keepdims=True)
            Vs.append(V * np.sign(V[np.abs(V).argmax(0), range(V.shape[1])]))
        res[f'{key}_mean_unit_loadings'] = {m: np.mean(Vs, 0)[k].round(3).tolist() for k, m in enumerate(MECH)}
    nc.jdump(res, NEXT3 / 'a3_test.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    dict(tune=tune, sanity=sanity, freeze=freeze, test=test, summary=summary)[sys.argv[1]]()
