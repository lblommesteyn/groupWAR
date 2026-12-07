"""HILLCLIMB.md: coordinate descent of duncan-2's settings on pregame log loss (tuning blocks), then one confirmation.

  python hill.py search     (PC) -> results/hill/log.jsonl, results/hill/frozen.json   (commit frozen.json)
  python hill.py confirm    (PC) -> results/hill/confirm.json  (test blocks; 2015-16 via fresh1516.py hill)
"""
import json, sys, time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import ms_spm as sp
import ms_stint_eval as se
import next_common as nc
import next4 as n4
from ms_fit import Pregame

OUT = nc.ROOT / 'results/hill'
GRID = [('cal', ['block', '90d', 'expanding']), ('lam', [1000.0, 2000.0, 3000.0, 5000.0, 8000.0]),
        ('hl', [180.0, 365.0, 730.0]), ('alpha', [0.0, 0.25, 0.5, 0.75, 1.0]), ('k', [0.25, 0.5, 0.75, 1.0]),
        ('mins', ['l5', 'l10', 'l20', 'ewm10'])]
D2 = dict(cal='block', lam=3000.0, hl=365.0, alpha=0.5, k=0.5, mins='l10')
GUARD = 0.0003


class PG2(Pregame):
    """ms_fit.Pregame with the minutes projection as an option (l10 reproduces it)."""

    def __init__(self, Dt, scheme='l10', gamelogs='gamelogs.parquet'):
        gl = pd.read_parquet(sp.OUT / gamelogs)
        gl = gl[gl['min'] > 0].sort_values('game_date')
        g = gl.groupby('player_id')['min']
        if scheme.startswith('ewm'):
            span = int(scheme[3:]); proj = g.transform(lambda s: s.shift(1).ewm(span=span, min_periods=1).mean())
        else:
            w = int(scheme[1:]); proj = g.transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
        gl['proj'] = proj.fillna(12.0)
        self.by_game = {gg: d for gg, d in gl.groupby('game_id')}
        self.Dt = Dt


class Climber:
    def __init__(self, Dt, PGs, Dk, blocks):
        self.Dt, self.PGs, self.Dk, self.B = Dt, PGs, Dk, blocks
        self.prior, self.theta, self.marg, self.dmarg = {}, {}, {}, {}
        self.ok = [(np.array([PGs['l10'].teams(g) is not None for g in B.val]),
                    np.array([PGs['l10'].teams(g) is not None for g in B.test])) for B in blocks]

    def fit(self, j, which, lam, hl, alpha, k):
        key = (j, which, lam, hl, alpha, k)
        if key not in self.theta:
            B, Dt = self.B[j], self.Dt
            cut, rows = (B.vcut, B.vr) if which == 'v' else (B.cut, B.tr)
            sp.HL = hl
            y = Dt.luck_target(cut, alpha)
            pk = (cut, hl, alpha)
            if pk not in self.prior:
                self.prior[pk] = Dt._spm_prior(cut, y)
            m = self.prior[pk]
            th, b, _ = n4.gridge(Dt, cut, y, m, lam=lam)
            mv = nc.movers(Dt, cut, rows); kk = np.where(np.r_[mv, mv], k, 1.0)
            self.theta[key] = (m + kk * (th - m), b)
            sp.HL = 365.0
        return self.theta[key]

    def margins(self, j, c):
        key = (j, c['lam'], c['hl'], c['alpha'], c['k'], c['mins'])
        if key not in self.marg:
            B, PG = self.B[j], self.PGs[c['mins']]; iv, it = self.ok[j]
            fv = self.fit(j, 'v', c['lam'], c['hl'], c['alpha'], c['k']); ft = self.fit(j, 't', c['lam'], c['hl'], c['alpha'], c['k'])
            self.marg[key] = (np.array([PG.ours(*fv, g) for g, o in zip(B.val, iv) if o]),
                              np.array([PG.ours(*ft, g) for g, o in zip(B.test, it) if o]))
        return self.marg[key]

    def darko_margins(self, j, mins):
        key = (j, mins)
        if key not in self.dmarg:
            B, PG = self.B[j], self.PGs[mins]; iv, it = self.ok[j]
            self.dmarg[key] = (np.array([PG.darko(self.Dk, B.vcut_s, g) for g, o in zip(B.val, iv) if o]),
                               np.array([PG.darko(self.Dk, B.b0, g) for g, o in zip(B.test, it) if o]))
        return self.dmarg[key]

    def probs(self, c, darko=False, score=None):
        """Per scored block: (p, y) with the calibration pool option. Blocks are processed chronologically."""
        out, hist = {}, []
        for j, B in enumerate(self.B):
            iv, it = self.ok[j]
            xv, xt = self.darko_margins(j, c['mins']) if darko else self.margins(j, c)
            hist.append((xv, B.yv[iv]))
            if score is not None and j not in score:
                continue
            pool = hist[-1:] if c['cal'] == 'block' else hist[-3:] if c['cal'] == '90d' else hist
            X = np.concatenate([h[0] for h in pool]); Y = np.concatenate([h[1] for h in pool])
            p = LogisticRegression(C=1e4).fit(X[:, None], Y).predict_proba(xt[:, None])[:, 1]
            out[j] = (p, B.yt[it])
        return out

    def ll(self, c, score, darko=False):
        P = self.probs(c, darko, score)
        return float(np.mean(np.concatenate([nc.ll(p, y) for p, y in P.values()]))), P


def setup(which_blocks):
    Dt = nc.NData(); Dk = se.load_darko_od()
    PGs = {s: PG2(Dt, s) for _, v in GRID if _ == 'mins' for s in v}
    blocks = [nc.Block(Dt, f, season, b0) for w in which_blocks for f, season, b0 in nc.blocks(w)]
    order = np.argsort([B.b0 for B in blocks]); blocks = [blocks[i] for i in order]
    return Climber(Dt, PGs, Dk, blocks)


def search():
    OUT.mkdir(parents=True, exist_ok=True); C = setup(['tune']); tune = set(range(len(C.B)))
    log = open(OUT / 'log.jsonl', 'w')
    cur = dict(D2); best, _ = C.ll(cur, tune); start = best
    log.write(json.dumps(dict(step='start', cfg=cur, ll=best)) + '\n'); print('start', best, flush=True)
    for it in range(3):
        moved = False
        for name, vals in GRID:
            res = {}
            for v in vals:
                c = dict(cur, **{name: v}); t0 = time.time(); res[v], _ = C.ll(c, tune)
                log.write(json.dumps(dict(step=f'pass{it}', param=name, value=v, cfg=c, ll=res[v])) + '\n'); log.flush()
                print(it, name, v, round(res[v], 5), f'{time.time() - t0:.0f}s', flush=True)
            v = min(res, key=res.get)
            if res[v] <= best - GUARD and v != cur[name]:
                cur[name] = v; best = res[v]; moved = True; print('  move', name, v, round(best, 5), flush=True)
        if not moved:
            break
    dk = {(cal, m): C.ll(dict(D2, cal=cal, mins=m), tune, darko=True)[0] for cal in GRID[0][1] for m in GRID[5][1]}
    dbest = min(dk, key=dk.get)
    fr = dict(frozen=cur, tuning_ll=best, tuning_ll_d2=start, passes=it + 1,
              darko_tuning={f'{a}|{b}': v for (a, b), v in dk.items()}, darko_best=dict(cal=dbest[0], mins=dbest[1]))
    nc.jdump(fr, OUT / 'frozen.json'); print(json.dumps(fr, indent=1))


def confirm():
    fr = json.load(open(OUT / 'frozen.json')); C = setup(['tune', 'test'])
    test = {j for j, B in enumerate(C.B) if B.season not in nc.TUNE_SEASONS}
    cf = fr['frozen']; dkc = dict(D2, **fr['darko_best'])
    arms = {'frozen': C.probs(cf, score=test), 'd2': C.probs(D2, score=test), 'darko_best': C.probs(dkc, darko=True, score=test),
            'darko_d2opts': C.probs(D2, darko=True, score=test)}
    P2 = C.probs(cf, darko=True, score=test)   # DARKO under the frozen calibration / minutes
    arms['darko_frozenopts'] = P2
    arms['blend_frozen'] = {j: ((arms['frozen'][j][0] + P2[j][0]) / 2, P2[j][1]) for j in test}
    ks = sorted(test); L = {a: [nc.ll(*arms[a][j]) for j in ks] for a in arms}
    rng = np.random.default_rng(0); bb = rng.integers(0, len(ks), (2000, len(ks)))

    def diff(a, b):
        s = np.array([(x - y).sum() for x, y in zip(L[a], L[b])]); n = np.array([len(x) for x in L[a]])
        bd = s[bb].sum(1) / n[bb].sum(1)
        return dict(d=round(float(s.sum() / n.sum()), 5), ci=[round(float(x), 5) for x in np.percentile(bd, [2.5, 97.5])])
    res = dict(games=int(sum(len(x) for x in L['d2'])), log_loss={a: round(float(np.mean(np.concatenate(v))), 5) for a, v in L.items()},
               primary_frozen_minus_d2=diff('frozen', 'd2'), frozen_minus_darko_best=diff('frozen', 'darko_best'),
               d2_minus_darko_d2opts=diff('d2', 'darko_d2opts'), blend_frozen_minus_darko_frozenopts=diff('blend_frozen', 'darko_frozenopts'),
               frozen_minus_darko_frozenopts=diff('frozen', 'darko_frozenopts'))
    res['primary_pass'] = res['primary_frozen_minus_d2']['ci'][1] < 0
    nc.jdump(res, OUT / 'confirm.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    {'search': search, 'confirm': confirm}[sys.argv[1]]()
