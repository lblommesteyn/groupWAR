"""DUNCAN_NEXT2.md N1: per-stat memory (DARKO-style components) in duncan2's box prior (protocol commit 0c803d0).

The SPM prior's features are ablate_bench.comp_features: for each box stat c in ms_spm.BOX a per-36 rate with its own
exponential half-life h_c and league shrinkage K_c (pseudo-minutes), plus minutes per game and log1p(minutes) at the
365-day half-life; instead of ms_spm.Data.box_features (one 365-day half-life, K = 250, plus true shooting and
points x TS). Everything else as duncan2: plain-RAPM target (lambda 3000, half-strength point-in-time luck target),
minutes-weighted ridge (alpha 10) on standardised features over players with > 50 decayed minutes, final ridge
lambda 3000 toward the prior, 0.5 mover pull, block calibration.
Grid per stat as ablate_bench: h in HLS = (30, 60, 120, 240, 480) days, K in KS = (50, 150, 400, 1000).
Selection (harness criterion: pooled calibrated game log loss on the tuning blocks). The joint grid (20^11) cannot be
searched, so: coordinate descent over the stats in ms_spm.BOX order, each step trying all 20 (h, K) pairs for one stat
with the others fixed and keeping the best (a change only if it strictly lowers the tuning log loss); start from
results/ablate/comp_params.json (ablate_bench.tune on 2019-20, before the tuning blocks); at most 3 sweeps, stopping
early after a sweep with no change.
Outputs: results/next2/n1/ (harness arm '../next2/n1'), results/next2/n1_search.json, n1_frozen.json, n1_test.json.
  python next2_n1.py check | tune | test | summary      (PC)
"""
import json, sys, time
import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression

import ms_spm as sp
import ablate_bench as ab
import next_common as nc

N2 = nc.ROOT / 'results/next2'
FROZEN = N2 / 'n1_frozen.json'
ARM = '../next2/n1'
MAX_SWEEPS = 3


class Cut:
    """Everything at one cutoff that does not depend on the per-stat parameters."""

    def __init__(self, Dt, cut, win_rows):
        self.cut = cut
        self.y = Dt.luck_target(cut, 0.5)
        self.rows = np.flatnonzero(Dt.DAY < cut)
        self.th0 = Dt.ridge(self.rows, self.y, np.zeros(2 * Dt.n), sp.LAM_TARGET, cut)[0]   # plain-RAPM target
        _, self.mins = Dt.box_features(cut)
        self.k = np.where(np.r_[(mv := nc.movers(Dt, cut, win_rows)), mv], nc.K_MV, 1.0)
        self.Dt = Dt; self.gi = np.flatnonzero(Dt.gl_day < cut)            # gamelog rows before the cutoff
        self.p, self.age = Dt.gl_p[self.gi], cut - Dt.gl_day[self.gi]
        w = 0.5 ** (self.age / sp.HL); mins = np.bincount(self.p, w * Dt.gl_min[self.gi], Dt.n); games = np.bincount(self.p, w, Dt.n)
        self.tail = [mins / np.maximum(games, 1e-9), np.log1p(mins)]
        self.col = {}
        self.n = Dt.n

    def column(self, c, h, K):
        """= ablate_bench.comp_features column for stat c (cached)."""
        if (c, h, K) not in self.col:
            w = 0.5 ** (self.age / h)
            s = np.bincount(self.p, w * self.Dt.gl[c][self.gi], self.n); mins = np.bincount(self.p, w * self.Dt.gl_min[self.gi], self.n)
            mu = s.sum() / mins.sum(); self.col[(c, h, K)] = 36 * (s + K * mu) / (mins + K)
        return self.col[(c, h, K)]

    def features(self, params):
        return np.column_stack([self.column(c, *params[c]) for c in sp.BOX] + self.tail)

    def prior(self, F):
        """ablate_bench.prior / ms_spm.Data._spm_prior with features F."""
        ok = self.mins > 50
        mu, sd = F[ok].mean(0), F[ok].std(0) + 1e-9; Z = (F - mu) / sd; sw = np.minimum(self.mins[ok], 3000)
        n = self.n; m = np.zeros(2 * n)
        for blk, sign in ((0, 1), (1, -1)):
            t = sign * self.th0[blk * n:(blk + 1) * n]
            pred = Ridge(alpha=10.0).fit(Z[ok], t[ok], sample_weight=sw).predict(Z)
            low = ok & (self.mins < 300)
            pred[~ok] = np.average(pred[low], weights=np.maximum(self.mins[low], 1)) if low.any() else 0.0
            m[blk * n:(blk + 1) * n] = sign * pred
        return m

    def fit(self, Dt, F):
        m = self.prior(F)
        th, b = Dt.ridge(self.rows, self.y, m, nc.LAM, self.cut)
        return m + self.k * (th - m), b


class Blk:
    def __init__(self, Dt, f, season, b0):
        self.B = nc.Block(Dt, f, season, b0)
        self.cv, self.ct = Cut(Dt, self.B.vcut, self.B.vr), Cut(Dt, self.B.cut, self.B.tr)

    def run(self, Dt, params=None, full=False):
        Fv = self.cv.features(params) if params else Dt.box_features(self.B.vcut)[0]
        Ft = self.ct.features(params) if params else Dt.box_features(self.B.cut)[0]
        thv, bv = self.cv.fit(Dt, Fv); th, b = self.ct.fit(Dt, Ft)
        B = self.B
        if full:
            return B.score(Dt, Dt.pred_rows(thv, bv, B.vr), Dt.pred_rows(th, b, B.tr))
        xv, xt = Dt.game_margins(Dt.pred_rows(thv, bv, B.vr), B.vr, B.val), Dt.game_margins(Dt.pred_rows(th, b, B.tr), B.tr, B.test)
        return LogisticRegression(C=1e4).fit(xv[:, None], B.yv).predict_proba(xt[:, None])[:, 1]


def pooled(Dt, blks, params):
    return float(np.mean(np.concatenate([nc.ll(b.run(Dt, params), b.B.yt) for b in blks])))


def check():
    """box_features path reproduces duncan2 exactly; comp path runs."""
    Dt = nc.NData(); f, season, b0 = nc.blocks('tune')[0]; b = Blk(Dt, f, season, b0)
    ref = np.load(nc.NEXT / 'duncan2' / f'{b0}.npz')['p']
    print('box path max|p - duncan2|', np.abs(b.run(Dt) - ref).max(), 'comp_params ll', nc.ll(b.run(Dt, ab.comp_params()), b.B.yt).mean(),
          'duncan2 ll', nc.ll(ref, b.B.yt).mean(), flush=True)


def tune():
    assert not FROZEN.exists(), 'already frozen'
    t00 = time.time(); Dt = nc.NData()
    blks = [Blk(Dt, *x) for x in nc.blocks('tune')]
    ref = float(np.mean(np.concatenate([nc.ll(np.load(nc.NEXT / 'duncan2' / f'{b.B.b0}.npz')['p'], b.B.yt) for b in blks])))
    params = {c: tuple(v) for c, v in ab.comp_params().items()}
    start = dict(params); best = start_ll = pooled(Dt, blks, params)
    print(f'setup {time.time() - t00:.0f}s; duncan2 tuning ll {ref:.5f}; comp_params start {best:.5f}', flush=True)
    log = []
    for sweep in range(MAX_SWEEPS):
        changed = False
        for c in sp.BOX:
            t0 = time.time(); res = {}
            for h in ab.HLS:
                for K in ab.KS:
                    res[(h, K)] = best if (h, K) == params[c] else pooled(Dt, blks, {**params, c: (h, K)})
            arg = min(res, key=res.get)
            if res[arg] < best:
                changed |= arg != params[c]; params[c] = arg; best = res[arg]
            log.append(dict(sweep=sweep, stat=c, chosen=list(params[c]), log_loss=best,
                            tried={f'{h},{K}': v for (h, K), v in res.items()}))
            print(sweep, c, 'chosen', params[c], f'll {best:.5f}', f'{time.time() - t0:.0f}s', flush=True)
        if not changed:
            break
    nc.jdump(log, N2 / 'n1_search.json')
    nc.jdump(dict(protocol='DUNCAN_NEXT2.md N1 (0c803d0)', criterion='pooled calibrated game log loss, tuning blocks 2020-21 + 2021-22',
                  search=f'coordinate descent over ms_spm.BOX order, all 20 (half-life, K) pairs per stat, start comp_params.json, max {MAX_SWEEPS} sweeps',
                  sweeps_run=sweep + 1, params={c: list(v) for c, v in params.items()}, tuning_log_loss=best,
                  start_params={c: list(v) for c, v in start.items()}, start_tuning_log_loss=start_ll,
                  duncan2_tuning_log_loss=ref, grid=dict(half_life=list(ab.HLS), K=list(ab.KS))), FROZEN)
    print(json.dumps(json.load(open(FROZEN)), indent=1), f'{time.time() - t00:.0f}s', flush=True)


def test():
    Fz = json.load(open(FROZEN)); params = {c: tuple(v) for c, v in Fz['params'].items()}
    Dt = nc.NData()
    for x in nc.blocks('all'):          # tuning blocks re-run with the frozen params (for the tuning-block table)
        t0 = time.time(); b = Blk(Dt, *x); r = b.run(Dt, params, full=True)
        nc.save_block(ARM, b.B, r)
        print(x[1], x[2], f"n1 {nc.ll(r['p'], b.B.yt).mean():.4f} duncan2 {nc.ll(np.load(nc.NEXT / 'duncan2' / f'{x[2]}.npz')['p'], b.B.yt).mean():.4f}",
              f'{time.time() - t0:.0f}s', flush=True)


def summary():
    Fz = json.load(open(FROZEN)); res = dict(frozen=Fz['params'])
    res['N1'] = nc.compare(ARM, which='test')
    res['N1_tune_blocks'] = nc.compare(ARM, which='tune', darko=False)
    nc.jdump(res, N2 / 'n1_test.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    dict(check=check, tune=tune, test=test, summary=summary)[sys.argv[1]]()
