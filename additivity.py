"""How additive is basketball? Part 1: lineup level (Dec 2026).

Questions, all out of sample on the pop_synergy blocks (every 3rd ms_bench block; tune on the 2020-21 and 2021-22
seasons, score 2022-23 onward with the tuned choice fixed):
  1. Noise ceiling. A stint row's points per 100 varies as  Var(y_i) = tau^2 + kappa / poss_i : true variation plus
     possession luck. Fitting deviations from the block mean on 1/poss estimates tau^2 and kappa, and so the largest
     possession-weighted R^2 any model of these rows could reach. DUNCAN-2 and every interaction model are reported
     as a share of that ceiling.
  2. Learned interactions on top of DUNCAN-2 (lambda 3000, box prior, half-strength luck target, as pop_synergy's
     base). A low-rank factorization model is fitted to DUNCAN-2's training residuals:
        offense pairs  sum_{i<j in O} <u_i, u_j>   defense pairs  sum_{i<j in D} <v_i, v_j>
        offense x defense  <sum_O a_i, sum_D c_j>
     with player embeddings that are free per player ('id'), a learned map of box/role skills ('skill', so it
     generalises to pairs never seen together), or both ('both'). Rank K, L2 penalty chosen on the tuning seasons.
     Side arms: offense terms only, defense terms only (embeddings 'both').
  3. Where the gain is: test rows whose offensive five-man unit, or any teammate pair, never appeared in training.
Metric: possession-weighted SSE of raw points per 100 on test rows vs the additive base, 95% CI by resampling games.
Output: results/pop/additivity.json (+ additivity.log)        python additivity.py [every]   (PC, CPU)
"""
import json, sys, time
import numpy as np
import torch

import ms_spm as sp
import pop_synergy as ps
from masked_paths import ROOT

DST = ROOT / 'results/pop'
RANK = 4
LAMS = [1e-3, 3e-3, 1e-2, 3e-2]
KINDS = ['id', 'skill', 'both']
SIDES = ['off', 'def']                 # side-only arms use kind 'both'
TRAIN_DAYS = 3 * 365                   # residual model trained on the last three seasons before the cutoff
STEPS, LR = 250, 0.05
torch.set_num_threads(int(__import__("os").environ.get("TORCH_THREADS", "8")))


def noise_ceiling(y, w):
    """Possession-weighted R^2 ceiling from Var(y) = tau^2 + kappa/w (weighted least squares on squared deviations)."""
    mu = np.average(y, weights=w); dev = (y - mu) ** 2
    X = np.column_stack([np.ones_like(w), 1.0 / w])
    beta = np.linalg.lstsq(X * np.sqrt(w)[:, None], dev * np.sqrt(w), rcond=None)[0]
    tau2, kappa = max(beta[0], 0.0), beta[1]
    sst = np.sum(w * dev)
    return dict(tau2=float(tau2), kappa=float(kappa), sigma_pp=float(np.sqrt(max(kappa, 0)) / 100),
                ceiling_r2=float(tau2 * w.sum() / sst))


def train_fm(kind, sides, O, D, Z, r, w, lam, n):
    """Low-rank interaction model on residuals r (rows), weights w. Returns a predict(O, D) function."""
    g = torch.Generator().manual_seed(0)
    sd = float(np.sqrt(np.average(r ** 2, weights=w)))
    Ot, Dt_ = torch.as_tensor(O, dtype=torch.long), torch.as_tensor(D, dtype=torch.long)
    rt = torch.as_tensor(r / sd, dtype=torch.float32); wt = torch.as_tensor(w / w.mean(), dtype=torch.float32)
    Zt = torch.as_tensor(Z, dtype=torch.float32); k = Z.shape[1]
    P = {}
    for nm in ('u', 'v', 'a', 'c'):
        if kind in ('id', 'both'):
            P['E' + nm] = (0.01 * torch.randn(n, RANK, generator=g)).requires_grad_()
        if kind in ('skill', 'both'):
            P['A' + nm] = (0.01 * torch.randn(k, RANK, generator=g)).requires_grad_()

    def emb(nm, Zs):
        e = 0
        if 'E' + nm in P:
            e = e + P['E' + nm]
        if 'A' + nm in P:
            e = e + Zs @ P['A' + nm]
        return e

    def pairs(U):                                  # rows x 5 x R -> sum over pairs of dot products
        S = U.sum(1)
        return 0.5 * ((S * S).sum(-1) - (U * U).sum((1, 2)))

    def forward(Oi, Di, Zs):
        out = 0
        if 'off' in sides:
            out = out + pairs(emb('u', Zs)[Oi])
        if 'def' in sides:
            out = out + pairs(emb('v', Zs)[Di])
        if 'cross' in sides:
            out = out + (emb('a', Zs)[Oi].sum(1) * emb('c', Zs)[Di].sum(1)).sum(-1)
        return out

    opt = torch.optim.Adam(list(P.values()), lr=LR)
    for _ in range(STEPS):
        opt.zero_grad()
        loss = (wt * (rt - forward(Ot, Dt_, Zt)) ** 2).mean() + lam * sum((p ** 2).sum() for p in P.values())
        loss.backward(); opt.step()

    def predict(O2, D2):
        with torch.no_grad():
            return sd * forward(torch.as_tensor(O2, dtype=torch.long), torch.as_tensor(D2, dtype=torch.long), Zt).numpy()
    return predict


def unit_keys(U):
    s = np.sort(U, 1).astype(np.int64)
    return s[:, 0] * 1_000_000_000_000 + s[:, 1] * 100_000_000 + s[:, 2] * 1_000_000 + s[:, 3] * 10_000 + s[:, 4]


def pair_keys(U, n):
    s = np.sort(U, 1).astype(np.int64)
    i, j = np.triu_indices(5, 1)
    return s[:, i] * n + s[:, j]                   # rows x 10


def main():
    every = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    Dt = ps.PData(); n = Dt.n
    blocks = sorted({f.stem.split('_')[2]: int(f.stem.split('_')[1]) for f in ps.OUT.glob('msb_*.npz')}.items())[::every]
    arms = [f'{k}_{l:g}' for k in KINDS for l in LAMS] + [f'{s}_{l:g}' for s in SIDES for l in LAMS]
    per, ceil = [], {}
    DST.mkdir(parents=True, exist_ok=True)
    for b0, season in blocks:
        t0 = time.time(); cut = sp.dnum(b0)
        tr = np.flatnonzero(Dt.DAY < cut); te = np.flatnonzero((Dt.DAY >= cut) & (Dt.DAY < cut + 30))
        if len(te) < 1000:
            continue
        y = Dt.luck_target(cut, 0.5); m = Dt.spm_prior(cut, y)
        th, _, b = ps.fit(Dt, tr, y, m, cut)
        base = lambda r: b[0] + b[1] * Dt.H[r] + th[Dt.O[r]].sum(1) + th[n + Dt.D[r]].sum(1)
        yt, wt = Dt.Y[te], Dt.W[te]
        pred = {'base': base(te)}
        # residual model data: recent training rows, luck-adjusted target, recency-decayed possession weights
        rr = tr[Dt.DAY[tr] >= cut - TRAIN_DAYS]
        res = y[rr] - base(rr); wr = Dt.W[rr] * 0.5 ** ((cut - Dt.DAY[rr]) / sp.HL)
        Z = Dt.roles(cut)
        for kind in KINDS:
            for lam in LAMS:
                f = train_fm(kind, ('off', 'def', 'cross'), Dt.O[rr], Dt.D[rr], Z, res, wr, lam, n)
                pred[f'{kind}_{lam:g}'] = pred['base'] + f(Dt.O[te], Dt.D[te])
        for side in SIDES:
            for lam in LAMS:
                f = train_fm('both', (side,), Dt.O[rr], Dt.D[rr], Z, res, wr, lam, n)
                pred[f'{side}_{lam:g}'] = pred['base'] + f(Dt.O[te], Dt.D[te])
        # novelty of test rows relative to ALL training rows
        seen_u = set(unit_keys(Dt.O[tr]).tolist())
        seen_p = set(pair_keys(Dt.O[tr], n).ravel().tolist())
        new_unit = np.array([k not in seen_u for k in unit_keys(Dt.O[te]).tolist()])
        pk = pair_keys(Dt.O[te], n)
        new_pair = np.array([any(int(x) not in seen_p for x in row) for row in pk])
        E = np.column_stack([(yt - pred[a]) ** 2 for a in ['base'] + arms])
        per.append(dict(b0=b0, season=season, gi=Dt.GI[te], w=wt, E=E, y=yt, new_unit=new_unit, new_pair=new_pair))
        d = {a: round(float(np.sum(wt * (E[:, 0] - E[:, j + 1]))) / 1e6, 2) for j, a in enumerate(arms)}
        print(b0, season, f'{len(te)} rows, new unit {new_unit.mean():.2f}, new pair {new_pair.mean():.2f};',
              'SSE gain vs base (x1e6):', d, f'{time.time() - t0:.0f}s', flush=True)

    all_arms = ['base'] + arms

    def pooled(seasons, mask=None):
        P = [p for p in per if p['season'] in seasons]
        if not P:
            return None
        gi = np.concatenate([p['gi'] for p in P]); w = np.concatenate([p['w'] for p in P])
        E = np.concatenate([p['E'] for p in P]); yy = np.concatenate([p['y'] for p in P])
        mk = np.concatenate([p[mask] for p in P]) if mask else np.ones(len(w), bool)
        gi, w, E, yy = gi[mk], w[mk], E[mk], yy[mk]
        ug, inv = np.unique(gi, return_inverse=True)
        G = np.stack([np.bincount(inv, w * E[:, j], len(ug)) for j in range(E.shape[1])], 1)
        tot = G.sum(0); rng = np.random.default_rng(0)
        bs = np.array([G[rng.integers(0, len(ug), len(ug))].sum(0) for _ in range(2000)])
        sst = np.sum(w * (yy - np.average(yy, weights=w)) ** 2)
        out = dict(rows=int(len(w)), games=int(len(ug)), base_r2=round(float(1 - tot[0] / sst), 5),
                   ceiling=noise_ceiling(yy, w))
        for j, a in enumerate(all_arms[1:], 1):
            rel = (bs[:, 0] - bs[:, j]) / bs[:, 0]
            out[a] = dict(sse_gain_pct=round(100 * float((tot[0] - tot[j]) / tot[0]), 4),
                          ci_pct=np.round(100 * np.percentile(rel, [2.5, 97.5]), 4).tolist())
        return out

    seasons = sorted({p['season'] for p in per})
    tune = pooled(ps.TUNE_SEASONS)
    chosen = {g: max((a for a in arms if a.startswith(g + '_')), key=lambda a: tune[a]['sse_gain_pct'])
              for g in KINDS + SIDES}
    test_s = set(seasons) - ps.TUNE_SEASONS
    res = dict(blocks=[p['b0'] for p in per], rank=RANK, lams=LAMS, train_days=TRAIN_DAYS, tune=tune, chosen=chosen,
               test_all=pooled(test_s), test_new_unit=pooled(test_s, 'new_unit'),
               test_new_pair=pooled(test_s, 'new_pair'),
               test_by_season={int(s): pooled({s}) for s in sorted(test_s)})
    json.dump(res, open(DST / 'additivity.json', 'w'), indent=1)
    show = lambda r: {k: r[k] for k in ('rows', 'base_r2', 'ceiling')} | {g: r[a] for g, a in chosen.items()}
    print(json.dumps(dict(chosen=chosen, test_all=show(res['test_all']), test_new_unit=show(res['test_new_unit']),
                          test_new_pair=show(res['test_new_pair'])), indent=1))


if __name__ == '__main__':
    main()
