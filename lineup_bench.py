"""LINEUP.md: within-team ordering of five-man units, duncan-2 vs DARKO, on the 44 ms_bench blocks.
  python lineup_bench.py     (PC) -> results/lineup/summary.json
"""
import json, pickle
from collections import defaultdict
import numpy as np

import ms_stint_eval as se
import next_common as nc

OUT = nc.ROOT / 'results/lineup'
FILES = ('ms2_stints.pkl', 'ms2_stints_2325.pkl', 'ms2_stints_2526.pkl')
MIN_POSS = 50


def main():
    Dt = nc.NData(); Dk = se.load_darko_od(); TM = nc.games_table(); n = Dt.n
    by_game = defaultdict(list)
    for f in FILES:
        for s in pickle.load(open(nc.LAT / f, 'rb'))['stints']:
            by_game[s['game_id']].append(s)
    rows, blk_meta = [], []
    BL = [x for w in ('tune', 'test') for x in nc.blocks(w)]
    for bi, (f, season, b0) in enumerate(BL):
        B = nc.Block(Dt, f, season, b0)
        Rt = np.load(nc.NEXT / 'duncan2_ratings' / f'{b0}.npz'); assert (Rt['pids'] == np.array(Dt.pids)).all()
        th = Rt['th']; oD, dD = th[:n], th[n:]
        o, d = se.darko_vec(Dk, Dt.pids, b0); oK, dK = o, -d
        _, mins = Dt.box_features(B.cut); rot = mins >= 500
        sdD, sdK = (oD - dD)[rot].std(), (oK - dK)[rot].std(); sdP = (sdD + sdK) / 2
        oN = (oD / sdD + oK / sdK) / 2 * sdP; dN = (dD / sdD + dK / sdK) / 2 * sdP
        U = defaultdict(lambda: np.zeros(8))  # off poss, pts for, def poss, pts against, opp def sum*poss, opp off sum*poss, closing poss, total
        for g in B.test:
            if g not in TM:
                continue
            ht, at = TM[g][0], TM[g][1]
            for s in by_game.get(g, []):
                lu = [tuple(Dt.pix[p] for p in side) for side in s['lineup']]
                late = s['t0'] >= 2580 and abs(s['score0'][1] - s['score0'][0]) <= 10
                for k, t in ((0, ht), (1, at)):
                    me, op = lu[k], lu[1 - k]
                    po, pdf = s['poss_team'][k], s['poss_team'][1 - k]
                    u = U[(t, tuple(sorted(me)))]
                    u += [po, s['pts'][k], pdf, s['pts'][1 - k], po * dN[list(op)].sum(), pdf * oN[list(op)].sum(),
                          (po + pdf) if late else 0.0, po + pdf]
        for (t, me), u in U.items():
            if u[0] < MIN_POSS or u[2] < MIN_POSS:
                continue
            me = list(me)
            real = 100 * (u[1] / u[0] - u[3] / u[2])
            adj = real - u[4] / u[0] + u[5] / u[2]   # remove opponents' (neutral) ratings, points per 100
            rows.append((bi, season, t, adj, oD[me].sum() - dD[me].sum(), oK[me].sum() - dK[me].sum(), u[7], u[6] / u[7]))
        print(season, b0, len([r for r in rows if r[0] == bi]), 'units', flush=True)
    R = np.array(rows, float)
    OUT.mkdir(parents=True, exist_ok=True); np.save(OUT / 'units.npy', R)
    nb = len(BL)

    def pairs(mask):
        """Per block: weighted correct for D and K, total weight."""
        acc = np.zeros((nb, 4))
        for bi in range(nb):
            r = R[(R[:, 0] == bi) & mask]
            for t in np.unique(r[:, 2]):
                q = r[r[:, 2] == t]
                for i in range(len(q)):
                    for j in range(i + 1, len(q)):
                        da = q[i, 3] - q[j, 3]
                        if da == 0:
                            continue
                        w = min(q[i, 6], q[j, 6])
                        acc[bi] += [w * (np.sign(q[i, 4] - q[j, 4]) == np.sign(da)), w * (np.sign(q[i, 5] - q[j, 5]) == np.sign(da)), w, 1]
        return acc
    bb = np.random.default_rng(0).integers(0, nb, (2000, nb))
    tune_b = np.array([s in nc.TUNE_SEASONS for _, s, _ in BL])

    def summ(acc, sel):
        a = acc[sel]; a = a[a[:, 2] > 0]; k = len(a); i = np.random.default_rng(0).integers(0, k, (2000, k))
        bd = (a[i, 0].sum(1) - a[i, 1].sum(1)) / a[i, 2].sum(1)
        return dict(pairs=int(a[:, 3].sum()), pairs_weight=float(a[:, 2].sum()), duncan=round(float(a[:, 0].sum() / a[:, 2].sum()), 4),
                    darko=round(float(a[:, 1].sum() / a[:, 2].sum()), 4),
                    d=round(float((a[:, 0].sum() - a[:, 1].sum()) / a[:, 2].sum()), 4),
                    ci=[round(float(x), 4) for x in np.percentile(bd, [2.5, 97.5])])
    res = {}
    for name, mask in (('all_units', np.ones(len(R), bool)), ('closing_units', R[:, 7] >= 0.5)):
        acc = pairs(mask)
        res[name] = {w: summ(acc, sel) for w, sel in (('pooled', np.ones(nb, bool)), ('tune', tune_b), ('test', ~tune_b))}
    # secondary: weighted correlation
    def wcorr(x, y, w):
        mx, my = np.average(x, weights=w), np.average(y, weights=w)
        return np.sum(w * (x - mx) * (y - my)) / np.sqrt(np.sum(w * (x - mx) ** 2) * np.sum(w * (y - my) ** 2))
    idx = [np.flatnonzero(R[:, 0] == b) for b in range(nb)]
    bb = np.random.default_rng(0).integers(0, nb, (2000, nb))
    cd = [wcorr(R[np.concatenate([idx[b] for b in d]), 4], R[np.concatenate([idx[b] for b in d]), 3], R[np.concatenate([idx[b] for b in d]), 6])
          - wcorr(R[np.concatenate([idx[b] for b in d]), 5], R[np.concatenate([idx[b] for b in d]), 3], R[np.concatenate([idx[b] for b in d]), 6]) for d in bb[:500]]
    res['corr'] = dict(duncan=round(float(wcorr(R[:, 4], R[:, 3], R[:, 6])), 4), darko=round(float(wcorr(R[:, 5], R[:, 3], R[:, 6])), 4),
                       ci_diff_500draws=[round(float(x), 4) for x in np.percentile(cd, [2.5, 97.5])])
    res['units'] = int(len(R)); res['closing_units'] = int((R[:, 7] >= 0.5).sum())
    nc.jdump(res, OUT / 'summary.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
