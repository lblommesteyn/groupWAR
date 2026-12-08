"""PNR_COVERAGE.md: type-dependent ball-screen coverage rule, scored with a doubly robust policy value.

  python pnr_cov.py dev        train 2026-01-19..03-31, score 2026-04-01..06-13 -> results/pnr_cov/dev.json
"""
import json, pickle, sys
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression, Ridge

from masked_paths import ROOT

OUT = ROOT / 'results/pnr_cov'
COV = ['drop', 'switch', 'show', 'blitz', 'soft']
CHOICE = ['drop', 'switch', 'show', 'blitz']
HT = ['shooter-driver', 'shooter', 'driver', 'neither']
ST = ['roller', 'popper']
HOOP = np.array([41.75, 0.0])
RIM_BINS = [20, 23, 26, 30]


def box_rates(gl, start):
    g = gl[(gl.game_date < start) & (gl.game_date >= str(pd.Timestamp(start) - pd.Timedelta(days=365))[:10]) & (gl.playoff == 0)]
    t = g.groupby('player_id')[['min', 'fg3a', 'fg3m', 'fta']].sum()
    lg = t.fg3m.sum() / t.fg3a.sum()
    t = t[t['min'] >= 500]
    return pd.DataFrame({'three': 36 * t.fg3a / t['min'] * (t.fg3m + 150 * lg) / (t.fg3a + 150),
                         'fta': 36 * t.fta / t['min'], 'fg3a': 36 * t.fg3a / t['min']})


def load():
    E = [e for e in pickle.load(open(ROOT / 'results/pnr/events.pkl', 'rb')) if np.isfinite(e['pts'])]
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet')
    gl = gl[gl.game_date < '2026-11-27']
    gl['game_id'] = gl.game_id.astype(str).str.zfill(10)
    date = dict(zip(gl.game_id, gl.game_date.astype(str).str[:10]))
    team = dict(zip(zip(gl.game_id, gl.player_id.astype(int)), gl.team_id.astype(int)))
    df = pd.DataFrame(E)
    df['date'] = df.gid.map(date)
    df['dteam'] = [team.get((g, p)) for g, p in zip(df.gid, df.ds)]
    df['oteam'] = [team.get((g, p)) for g, p in zip(df.gid, df.handler)]
    df['rim'] = np.hypot(df.x - HOOP[0], df.y - HOOP[1])
    df['rbin'] = np.digitize(df.rim, RIM_BINS)
    miss = df.date.isna() | df.dteam.isna() | df.oteam.isna()
    print('screens', len(df), 'missing date/team', int(miss.sum()), flush=True)
    return df[~miss].reset_index(drop=True), gl


def types(df, R, thr):
    h = df.handler.map(lambda p: R.index.__contains__(p))
    sh = df.handler.map(R.three.to_dict()); dr = df.handler.map(R.fta.to_dict()); sc = df.screener.map(R.fg3a.to_dict())
    ht = np.where(~h, 'unknown', np.where(sh > thr['three'], np.where(dr > thr['fta'], 'shooter-driver', 'shooter'),
                                          np.where(dr > thr['fta'], 'driver', 'neither')))
    st = np.where(sc.fillna(-1) > thr['fg3a'], 'popper', 'roller')
    return ht, st


def shares(df, key, k, lg):
    out = {}
    for v, g in df.groupby(key):
        c = g["cov"].value_counts()
        out[v] = [(c.get(x, 0) + k * lg[x]) / (len(g) + k) for x in COV]
    return out


class Rule:
    def fit(self, tr):
        self.tr = tr
        self.lg = tr["cov"].value_counts(normalize=True).to_dict()
        self.ds_sh = shares(tr, 'ds', 30, self.lg); self.dt_sh = shares(tr, 'dteam', 100, self.lg)
        self.cats = {c: sorted(tr[c].unique()) for c in ('handler', 'oteam', 'dteam')}
        X = self.Xout(tr, tr["cov"].values)
        self.m = Ridge(alpha=10.0).fit(X, tr.pts.values)
        self.e = LogisticRegression(C=1.0, max_iter=2000).fit(self.Xps(tr), tr["cov"].values)
        # rule per cell
        coef = self.m.coef_[:len(HT + ['unknown']) * len(ST) * len(COV)].reshape(len(HT) + 1, len(ST), len(COV))
        self.table, self.pi = {}, {}
        for i, h in enumerate(HT + ['unknown']):
            for j, s in enumerate(ST):
                cell = tr[(tr.ht == h) & (tr.st == s)]
                n = cell["cov"].value_counts().to_dict()
                self.table[f'{h}|{s}'] = {c: dict(n=int(n.get(c, 0)), effect=round(float(coef[i, j, COV.index(c)]), 4)) for c in COV}
                ok = [c for c in CHOICE if n.get(c, 0) >= 100]
                self.pi[(h, s)] = 'drop' if h == 'unknown' or not ok else min(ok, key=lambda c: coef[i, j, COV.index(c)])
        mu = {c: float(self.m.predict(self.Xout(tr, np.full(len(tr), c))).mean()) for c in CHOICE}
        self.uniform = min(CHOICE, key=mu.get); self.uniform_means = mu
        return self

    def Xout(self, d, cov):
        n = len(d); cols = []
        hi = np.array([(HT + ['unknown']).index(h) for h in d.ht]); si = np.array([ST.index(s) for s in d.st])
        ci = np.array([COV.index(c) for c in cov])
        cell = sparse.csr_matrix((np.ones(n), (np.arange(n), (hi * len(ST) + si) * len(COV) + ci)), shape=(n, (len(HT) + 1) * len(ST) * len(COV)))
        cols.append(cell)
        for c in ('handler', 'oteam', 'dteam'):
            idx = {v: k for k, v in enumerate(self.cats[c])}
            j = np.array([idx.get(v, -1) for v in d[c]]); ok = j >= 0
            cols.append(sparse.csr_matrix((np.ones(ok.sum()), (np.flatnonzero(ok), j[ok])), shape=(n, len(idx))))
        cols.append(sparse.csr_matrix(np.eye(len(RIM_BINS) + 1)[d.rbin.values]))
        return sparse.hstack(cols).tocsr()

    def Xps(self, d):
        cell = np.zeros((len(d), (len(HT) + 1) * len(ST)))
        cell[np.arange(len(d)), [(HT + ['unknown']).index(h) * len(ST) + ST.index(s) for h, s in zip(d.ht, d.st)]] = 1
        lgv = [self.lg.get(x, 0) for x in COV]
        ds = np.array([self.ds_sh.get(v, lgv) for v in d.ds]); dt = np.array([self.dt_sh.get(v, lgv) for v in d.dteam])
        return np.hstack([cell, ds, dt, np.eye(len(RIM_BINS) + 1)[d.rbin.values]])

    def score(self, te, seed=0, B=2000):
        pi = np.array([self.pi[(h, s)] for h, s in zip(te.ht, te.st)])
        P = self.e.predict_proba(self.Xps(te)); cls = list(self.e.classes_)
        Y = te.pts.values; m_obs = self.m.predict(self.Xout(te, te["cov"].values))

        def psi(pol):
            mp = self.m.predict(self.Xout(te, pol)); ep = np.clip(P[np.arange(len(te)), [cls.index(c) for c in pol]], 0.02, 1)
            w = (te["cov"].values == pol) / ep
            return mp + w * (Y - m_obs), w
        pr, w = psi(pi); pu, _ = psi(np.full(len(te), self.uniform))
        dA, dB = 100 * (pr - Y), 100 * (pr - pu)
        ug, gi = np.unique(te.gid.values, return_inverse=True)
        sA, sB, n = np.bincount(gi, dA), np.bincount(gi, dB), np.bincount(gi)
        rng = np.random.default_rng(seed); bA, bB = [], []
        for _ in range(B):
            k = rng.integers(0, len(ug), len(ug)); bA.append(sA[k].sum() / n[k].sum()); bB.append(sB[k].sum() / n[k].sum())
        out = {}
        for name, est, bs in (('A_rule_minus_observed', dA.mean(), bA), ('B_rule_minus_uniform', dB.mean(), bB)):
            bs = np.array(bs); p = 2 * min((bs >= 0).mean(), (bs <= 0).mean())
            out[name] = dict(per100=round(float(est), 3), ci=np.percentile(bs, [2.5, 97.5]).round(3).tolist(), p=round(float(max(p, 1 / B)), 4))
        ps = sorted([out[k]['p'] for k in out])
        for k in out:  # Holm over two
            r = sorted(out, key=lambda q: out[q]['p']).index(k)
            out[k]['p_holm'] = round(min(1.0, max(ps[i] * (2 - i) for i in range(r + 1))), 4)
            out[k]['pass'] = out[k]['p_holm'] < 0.05 and out[k]['ci'][1] < 0
        ess = w.sum() ** 2 / (w ** 2).sum()
        out.update(n=int(len(te)), games=int(len(ug)), follow_share=round(float((te["cov"].values == pi).mean()), 4), ess_matched=round(float(ess), 1),
                   observed_pts=round(float(Y.mean()), 4), uniform=self.uniform)
        return out


def dev():
    df, gl = load()
    tr = df[(df.date >= '2026-01-19') & (df.date <= '2026-03-31') & df.gid.str.startswith('002')].copy()
    te = df[(df.date >= '2026-04-01') & (df.date <= '2026-06-13')].copy()
    R = box_rates(gl, '2026-01-19')
    hc = tr.handler.value_counts(); sc = tr.screener.value_counts()
    hp = [p for p in hc[hc >= 100].index if p in R.index]; sp = [p for p in sc[sc >= 100].index if p in R.index]
    thr = dict(three=float(R.loc[hp, 'three'].median()), fta=float(R.loc[hp, 'fta'].median()), fg3a=float(R.loc[sp, 'fg3a'].median()))
    for d in (tr, te):
        d['ht'], d['st'] = types(d, R, thr)
    print('train', len(tr), 'test', len(te), 'thresholds', thr, flush=True)
    print('train types', tr.ht.value_counts().to_dict(), tr.st.value_counts().to_dict(), flush=True)
    rule = Rule().fit(tr)
    res = dict(thresholds=thr, n_train=len(tr), rule={f'{h}|{s}': c for (h, s), c in rule.pi.items()}, uniform=rule.uniform,
               uniform_train_means={k: round(v, 4) for k, v in rule.uniform_means.items()}, table=rule.table,
               dev=rule.score(te), train_types=tr.ht.value_counts().to_dict())
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / 'dev.json', 'w'), indent=1)
    print(json.dumps({k: res[k] for k in ('rule', 'uniform', 'uniform_train_means', 'dev')}, indent=1))


if __name__ == '__main__':
    {'dev': dev}[sys.argv[1]]()
