"""Rescore ms_bench 2025-26 blocks with as-published DARKO values (DARKO_HISTORY.md, as-published rescore protocol).
Needs results/benchmarks/darko_published.json (darko_published.py) and the stints (PC).
  python darko_pub_rescore.py   ->  results/benchmarks/darko_pub_rescore.json
"""
import bisect, json
from collections import defaultdict
from datetime import date, timedelta
import numpy as np
from sklearn.linear_model import LogisticRegression

import ms_bench as mb
from masked_paths import ROOT

K, COVER = 10, 0.90
B0 = ['2026-03-20', '2026-04-19', '2026-05-19']
import sys
PUB = json.load(open(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results/benchmarks/darko_published.json"))
D = mb.load_darko()
S, G, secs = mb.load()


def our_at(p, d, strict):
    """our copy's latest value dated before d (strict) or on/before d."""
    if p not in D:
        return None
    j = (bisect.bisect_left if strict else bisect.bisect_right)(D[p][0], d) - 1
    return D[p][1][j] if j >= 0 else None


def strength(gids, val):
    x, cov = [], []
    for g in gids:
        v, c, tt = [], 0.0, 0.0
        for side in secs[g]:
            tot = sum(side.values()) / 5 or 1.0; s = 0.0
            for p, t in side.items():
                r, has = val(p)
                s += t * r; c += t * has; tt += t
            v.append(s / tot)
        x.append(v[0] - v[1]); cov.append(c / tt if tt else 0)
    return np.array(x), np.array(cov)


ll = lambda p, y: -np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-9, 1))
lgt = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1 - 1e-6))
rows, vdiff, blocks = [], [], {}
for b0 in B0:
    lo = (date.fromisoformat(b0) - timedelta(days=K)).strftime('%Y%m%d'); hi = b0.replace('-', '')
    pub = {}
    for k, r in sorted(PUB.items()):  # sorted by ts: later snapshot overwrites
        if r['status'] != 'ok' or not (lo <= r['ts'][:8] <= hi):
            continue
        past = [x for x in r['rows'] if x[0] < b0]
        if past:
            pub[int(r['pid'])] = (past[-1][0], past[-1][1])
    hind = lambda p: ((our_at(p, b0, True) if our_at(p, b0, True) is not None else mb.UNRATED), 0.0)
    def pubv(p):
        return (pub[p][1], 1.0) if p in pub else hind(p)
    def match(p):
        if p in pub:
            v = our_at(p, pub[p][0], False)
            return ((v if v is not None else mb.UNRATED), 1.0)
        return hind(p)
    for p, (dd, v) in pub.items():
        m = our_at(p, dd, False)
        if m is not None:
            vdiff.append(abs(v - m))
    P = dict(np.load(mb.OUT / f'msb_2026_{b0}.npz')); test = list(P['gid'])
    vcut = str(date.fromisoformat(b0) - timedelta(days=30))
    val = sorted((g for g in G if vcut <= G[g]['date'] < b0), key=lambda g: G[g]['date'])
    y_val = np.array([int(G[g]['final'][0] > G[g]['final'][1]) for g in val])
    cal = LogisticRegression(C=1e4).fit(mb.darko_strength(D, secs, val, vcut)[:, None], y_val)
    xh, _ = strength(test, hind)
    re_ = cal.predict_proba(xh[:, None])[:, 1]
    repro = float(np.abs(re_ - P['darko_cal']).max())
    xp, cov = strength(test, pubv); xm, _ = strength(test, match)
    q = cov >= COVER
    blocks[b0] = dict(n_pub_players=len(pub), games=len(test), qualifying=int(q.sum()), repro_max_abs=repro,
                      median_cover=float(np.median(cov)))
    print(b0, blocks[b0], flush=True)
    for i in np.where(q)[0]:
        rows.append(dict(b0=b0, gid=str(test[i]), y=int(P['win'][i]), margin=float(P['margin'][i]),
                         darko_hind=float(re_[i]), darko_pub=float(cal.predict_proba([[xp[i]]])[0, 1]),
                         darko_match=float(cal.predict_proba([[xm[i]]])[0, 1]), duncan2=float(P['duncan2'][i])))

y = np.array([r['y'] for r in rows]); M = np.array([r['margin'] for r in rows])
A = {a: np.array([r[a] for r in rows]) for a in ('darko_hind', 'darko_match', 'darko_pub', 'duncan2')}
L = {a: ll(p, y) for a, p in A.items()}
rng = np.random.default_rng(0); bs = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
def diff(a, b):
    d = L[a] - L[b]
    return dict(mean=round(float(d.mean()), 4), ci=np.percentile([d[i].mean() for i in bs], [2.5, 97.5]).round(4).tolist())
res = dict(blocks=blocks, n_games=len(y), log_loss={a: round(float(v.mean()), 4) for a, v in L.items()},
           margin_r={a: round(float(np.corrcoef(lgt(p), M)[0, 1]), 3) for a, p in A.items()},
           pub_minus_match=diff('darko_pub', 'darko_match'), pub_minus_hind=diff('darko_pub', 'darko_hind'),
           duncan2_minus_pub=diff('duncan2', 'darko_pub'), duncan2_minus_hind=diff('duncan2', 'darko_hind'),
           duncan2_minus_match=diff('duncan2', 'darko_match'),
           value_abs_diff_pub_vs_match=dict(n=len(vdiff), median=round(float(np.median(vdiff)), 3), p90=round(float(np.percentile(vdiff, 90)), 3)))

# secondary: stability inside the season (same player, snapshots in different months, rows before the earlier one)
by = defaultdict(list)
for r in PUB.values():
    if r['status'] == 'ok':
        by[r['pid']].append(r)
st = []
for pid, rs in by.items():
    rs = sorted(rs, key=lambda r: r['ts'])
    for a, b in zip(rs, rs[1:]):
        if a['ts'][:6] == b['ts'][:6]:
            continue
        ad = dict(map(tuple, a['rows'])); bd = dict(map(tuple, b['rows']))
        com = [d for d in ad if d in bd]
        if com:
            dd = np.abs([ad[d] - bd[d] for d in com])
            st.append(dict(pid=pid, a=a['ts'][:8], b=b['ts'][:8], n=len(com), share_equal=float((dd < 1e-4).mean()), max_abs=float(dd.max())))
res['stability'] = dict(pairs=len(st), rows=int(sum(s['n'] for s in st)),
                        share_rows_equal=round(float(sum(s['share_equal'] * s['n'] for s in st) / max(1, sum(s['n'] for s in st))), 4),
                        pairs_all_equal=int(sum(s['share_equal'] == 1 for s in st)),
                        median_max_abs=round(float(np.median([s['max_abs'] for s in st])), 4) if st else None)
json.dump(res, open(ROOT / 'results/benchmarks/darko_pub_rescore.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
