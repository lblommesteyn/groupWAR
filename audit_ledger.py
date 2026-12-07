"""AUDIT.md (2026-12-07) A4: one ledger of every arm saved on the 29 test blocks.

Every directory under results/next, results/next2, results/next3 with a file for all 29 test blocks holding 'p' and a
'gid' equal to duncan2's is an arm (plus the 50/50 probability blends duncan2+DARKO and c1+DARKO, built here).
For each: test log loss minus duncan2 (and minus darko_cal), with
  game bootstrap (as nc.compare: 2,000 draws, seed 0) and block-cluster bootstrap (resample the 29 blocks, 2,000 draws,
  seed 0), two-sided p from the block bootstrap (share of draws on the other side of 0, doubled), Holm across arms.
Saved arms that are tuning-grid copies of the same model are kept (an honest count of looks); reference arms
(duncan2, darko, exact refs) are listed but not counted.  python audit_ledger.py
"""
import json
import numpy as np
import next_common as nc

REF_LIKE = {'duncan2', 'darko', 'n2_exact_ref', 'darko_k0', 'm1b_ref', 'm1b_darko', 'duncan2_ratings', 'w_prep'}


def load(d):
    out = []
    for f, s, b0 in nc.blocks('test'):
        z = d / f'{b0}.npz'
        if not z.exists():
            return None
        x = np.load(z, allow_pickle=True)
        if 'p' not in x.files or 'gid' not in x.files:
            return None
        out.append(x)
    return out


def main():
    R = load(nc.NEXT / 'duncan2'); D = load(nc.NEXT / 'darko')
    y = np.concatenate([r['win'] for r in R]); blk = np.concatenate([np.full(len(r['win']), i) for i, r in enumerate(R)])
    gid = [r['gid'] for r in R]
    pr = np.concatenate([r['p'] for r in R]); pd_ = np.concatenate([r['p'] for r in D])
    arms = {}
    for root in ('next', 'next2', 'next3'):
        for d in sorted((nc.ROOT / 'results' / root).iterdir()):
            if not d.is_dir() or d.name in REF_LIKE:
                continue
            A = load(d)
            if A is None or any(len(a['gid']) != len(g) or (a['gid'].astype(str) != g.astype(str)).any() for a, g in zip(A, gid)):
                continue
            arms[f'{root}/{d.name}'] = np.concatenate([a['p'] for a in A])
    arms['blend_d2_darko'] = (pr + pd_) / 2
    if 'next3/c1' in arms:
        arms['blend_c1_darko'] = (arms['next3/c1'] + pd_) / 2
    Lr, Ld = nc.ll(pr, y), nc.ll(pd_, y)
    N = len(y); rng = np.random.default_rng(0); bs = rng.integers(0, N, (2000, N))
    nb = len(R); idx = [np.flatnonzero(blk == i) for i in range(nb)]; ns = np.array([len(i) for i in idx])
    bb = np.random.default_rng(0).integers(0, nb, (2000, nb))

    def stats(d):
        g = d[bs].mean(1); sums = np.array([d[i].sum() for i in idx]); b = sums[bb].sum(1) / ns[bb].sum(1)
        p = min(1.0, 2 * min((b >= 0).mean(), (b <= 0).mean()))
        return dict(d=float(d.mean()), ci_game=np.percentile(g, [2.5, 97.5]).round(5).tolist(),
                    ci_block=np.percentile(b, [2.5, 97.5]).round(5).tolist(), p_block=float(p))
    rows = {}
    for k, p in arms.items():
        L = nc.ll(np.clip(p, 1e-6, 1 - 1e-6), y)
        rows[k] = dict(vs_duncan2=stats(L - Lr), vs_darko=stats(L - Ld))
    rows['darko_vs_duncan2'] = dict(vs_duncan2=stats(Ld - Lr))
    for key in ('vs_duncan2', 'vs_darko'):
        ks = sorted([k for k in rows if key in rows[k] and k != 'darko_vs_duncan2'], key=lambda k: rows[k][key]['p_block'])
        m = len(ks); run = 0.0
        for i, k in enumerate(ks):
            run = max(run, min(1.0, (m - i) * rows[k][key]['p_block']))
            rows[k][key]['p_holm'] = run
    res = dict(arms_counted=len(arms), games=int(N), blocks=nb, rows=rows)
    nc.jdump(res, nc.ROOT / 'results/audit/ledger.json')
    print(f'{len(arms)} arms, {N} games')
    print(f'{"arm":28s} {"d vs d2":>9s} {"game CI":>22s} {"block CI":>22s} {"p_blk":>6s} {"holm":>6s} | {"vs darko":>9s} {"holm":>6s}')
    for k in sorted(rows, key=lambda k: rows[k]['vs_duncan2']['d']):
        a = rows[k]['vs_duncan2']; b = rows[k].get('vs_darko', {})
        print(f'{k:28s} {a["d"]:+9.5f} {str(a["ci_game"]):>22s} {str(a["ci_block"]):>22s} {a["p_block"]:6.3f} '
              f'{a.get("p_holm", float("nan")):6.3f} | {b.get("d", float("nan")):+9.5f} {b.get("p_holm", float("nan")):6.3f}')


if __name__ == '__main__':
    main()
