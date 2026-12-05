"""N2 pre-freeze check: does the dense solver (h=1, force_pp) match duncan2's lsqr when lsqr is run to tight tolerance?"""
import numpy as np, scipy.sparse.linalg as sl
import ms_spm as sp, next_common as nc
from next2_n2 import N2Data
Dt = N2Data()
f, season, b0 = next(iter(nc.blocks('tune'))); B = nc.Block(Dt, f, season, b0)
def fit():
    thv, bv, _, _, _ = nc.duncan2(Dt, B.vcut, B.vr); th, b, _, thr, _ = nc.duncan2(Dt, B.cut, B.tr)
    return B.score(Dt, Dt.pred_rows(thv, bv, B.vr), Dt.pred_rows(th, b, B.tr))['p'], thr
Dt.set_h(1.0); p_lo, t_lo = fit()
orig = sp.lsqr
sp.lsqr = lambda *a, **k: orig(*a, **{**k, 'atol': 1e-12, 'btol': 1e-12, 'iter_lim': 50000})
Dt.set_h(1.0); p_hi, t_hi = fit()
sp.lsqr = orig
Dt.set_h(1.0, True); p_de, t_de = fit()
print(b0, 'lsqr1e-7 vs tight  max|dp| %.2e max|dth| %.2e' % (abs(p_lo-p_hi).max(), abs(t_lo-t_hi).max()))
print(b0, 'dense    vs tight  max|dp| %.2e max|dth| %.2e' % (abs(p_de-p_hi).max(), abs(t_de-t_hi).max()))
