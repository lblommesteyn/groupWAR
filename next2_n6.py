"""DUNCAN_NEXT2.md N6: learned DUNCAN-DARKO blend on the logit scale (protocol commit 0c803d0).

  logit p = c0 + c1 logit p_duncan2 + c2 logit p_darko
p_duncan2 = the round-1 reference arm's calibrated p (results/next/duncan2), p_darko = darko_cal (results/next/darko,
= the msb file's darko_cal). c fit once by unpenalised maximum likelihood on all tuning-block games (2020-21, 2021-22),
frozen in results/next2/n6_frozen.json, then applied to the test blocks.
Margin prediction (secondary, my choice; the protocol does not say how N6 gets a margin): OLS of the final margin on
(1, duncan2 mhat, darko mhat) over the same tuning games, frozen with c. N6 changes no rating, so it has no stint
prediction and no stint R2 (the verdict's stint condition is vacuous, as for the round-1 50/50 blend).
Comparators: duncan2 (primary), darko_cal, and the fixed 50/50 probability blend (results/next/m3_blend5050).
Outputs go to results/next2/n6 (the harness's arm name '../next2/n6' resolves there).
  python next2_n6.py tune | test      (PC; seconds)
"""
import json, sys
import numpy as np
from scipy.optimize import minimize

import next_common as nc

N2 = nc.ROOT / 'results/next2'
FROZEN = N2 / 'n6_frozen.json'
ARM = '../next2/n6'
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
sig = lambda x: 1 / (1 + np.exp(-x))


def inputs(which):
    R, D = nc.load_arm('duncan2', which), nc.load_arm('darko', which)
    for r, d in zip(R, D):
        assert (r['gid'] == d['gid']).all()
    cat = lambda L, k: np.concatenate([x[k] for x in L])
    return R, D, np.column_stack([np.ones(len(cat(R, 'p'))), lg(cat(R, 'p')), lg(cat(D, 'p'))]), cat(R, 'win'), \
        np.column_stack([np.ones(len(cat(R, 'p'))), cat(R, 'mhat'), cat(D, 'mhat')]), cat(R, 'margin')


def tune():
    assert not FROZEN.exists(), 'already frozen'
    _, _, X, y, M, mg = inputs('tune')
    nll = lambda c: float(np.mean(nc.ll(sig(X @ c), y)))
    grad = lambda c: X.T @ (sig(X @ c) - y) / len(y)
    opt = minimize(nll, np.array([0.0, 0.5, 0.5]), jac=grad, method='BFGS', options=dict(gtol=1e-10))
    c = opt.x
    H = (X * (sig(X @ c) * (1 - sig(X @ c)))[:, None]).T @ X
    se_c = np.sqrt(np.diag(np.linalg.inv(H)))
    beta = np.linalg.lstsq(M, mg, rcond=None)[0]
    ref = dict(duncan2=float(np.mean(nc.ll(sig(X[:, 1]), y))), darko_cal=float(np.mean(nc.ll(sig(X[:, 2]), y))),
               blend5050=float(np.mean(nc.ll((sig(X[:, 1]) + sig(X[:, 2])) / 2, y))))
    nc.jdump(dict(protocol='DUNCAN_NEXT2.md N6 (0c803d0)', criterion='unpenalised ML on all tuning-block games (2020-21 + 2021-22)',
                  tuning_games=int(len(y)), c=[float(x) for x in c], c_se_asymptotic=[float(x) for x in se_c],
                  tuning_log_loss=opt.fun, tuning_log_loss_refs=ref, optimizer=dict(success=bool(opt.success), nit=int(opt.nit)),
                  margin_ols=[float(x) for x in beta], margin_note='final margin ~ 1 + duncan2 mhat + darko mhat, tuning games (secondary only)',
                  clip='p clipped to [1e-6, 1 - 1e-6] before logit'), FROZEN)
    print(json.dumps(json.load(open(FROZEN)), indent=1))


def test():
    Fz = json.load(open(FROZEN)); c, beta = np.array(Fz['c']), np.array(Fz['margin_ols'])
    R, D, _, _, _, _ = inputs('test')
    for (f, season, b0), r, d in zip(nc.blocks('test'), R, D):
        p = sig(c[0] + c[1] * lg(r['p']) + c[2] * lg(d['p']))
        mhat = beta[0] + beta[1] * r['mhat'] + beta[2] * d['mhat']
        dd = N2 / 'n6'; dd.mkdir(parents=True, exist_ok=True)
        np.savez(dd / f'{b0}.npz', gid=r['gid'], win=r['win'], margin=r['margin'], sst=r['sst'], season=season, p=p, mhat=mhat)
    res = dict(frozen_c=Fz['c'], frozen_margin_ols=Fz['margin_ols'])
    res['N6'] = nc.compare(ARM, which='test')
    res['blend5050'] = nc.compare('m3_blend5050', which='test')
    res['N6_minus_blend5050'] = nc.compare(ARM, ref='m3_blend5050', which='test', darko=False)['arm_minus_ref']
    nc.jdump(res, N2 / 'n6_test.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    dict(tune=tune, test=test)[sys.argv[1]]()
