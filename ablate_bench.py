"""Rating-model ablation on the 6-season benchmark (ABLATE.md, frozen in 4f59ecb). PC, CPU.
Arms written to results/ablate/abl_<season>_<b0>.npz (the shared msb_*.npz block files are only read).
  python ablate_bench.py tune        choose per-stat decay / shrinkage for `comp` on 2019-20 cutoffs only
  python ablate_bench.py run [arms]  score arms on every block (default: all)
  python ablate_bench.py summary     pooled and per-season comparison -> results/ablate/summary.json
"""
import json, pickle, sys
from datetime import date, timedelta
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
import ms_spm as sp
import ms_stint_eval as se
from masked_paths import ROOT

OUT = ROOT / 'results/ablate'; LAT = ROOT / 'results/latent'
LAM2, K_ALL = 10000.0, 0.7
HLS, KS = (30, 60, 120, 240, 480), (50, 150, 400, 1000)
PRIOR_ARMS = ['dup', 'comp', 'wm', 'mask', 'comp_wm']
ARMS = PRIOR_ARMS + ['lineup_res', 'blend_dd', 'stack']


# ---------------- features ----------------
def comp_params():
    return json.load(open(OUT / 'comp_params.json'))


def comp_features(Dt, cut, params):
    m = Dt.gl_day < cut; p = Dt.gl_p[m]; n = Dt.n; age = cut - Dt.gl_day[m]; F = []
    for c in sp.BOX:
        h, K = params[c]; w = 0.5 ** (age / h)
        s = np.bincount(p, w * Dt.gl[c][m], n); mins = np.bincount(p, w * Dt.gl_min[m], n)
        mu = s.sum() / mins.sum(); F.append(36 * (s + K * mu) / (mins + K))
    w = 0.5 ** (age / sp.HL); mins = np.bincount(p, w * Dt.gl_min[m], n); games = np.bincount(p, w, n)
    F += [mins / np.maximum(games, 1e-9), np.log1p(mins)]
    return np.column_stack(F)


SEQ = None


def seq_features(Dt, cut_s, kind):
    global SEQ
    if SEQ is None:
        SEQ = pickle.load(open(OUT / 'seqfeat.pkl', 'rb'))
    r = SEQ[cut_s]; X = np.full((Dt.n, r[kind].shape[1]), np.nan)
    for p, v in zip(r['pids'], r[kind]):
        if p in Dt.pix:
            X[Dt.pix[p]] = v
    mu = np.nanmean(X, 0)
    return np.where(np.isnan(X), mu, X)


def arm_features(Dt, arm, cut, cut_s):
    if arm == 'dup':
        return Dt.box_features(cut)[0]
    if arm == 'comp':
        return comp_features(Dt, cut, comp_params())
    if arm in ('wm', 'mask'):
        return seq_features(Dt, cut_s, arm)
    if arm == 'comp_wm':
        return np.column_stack([comp_features(Dt, cut, comp_params()), seq_features(Dt, cut_s, 'wm')])


RAPM_CACHE = {}


def prior(Dt, cut, y, F):
    """DUNCAN-2's SPM step with features F: ridge of plain RAPM o / -d on standardized F (minutes from box_features)."""
    key = (cut, id(y))
    if key not in RAPM_CACHE:                     # plain RAPM target is identical for every prior arm at a cutoff
        RAPM_CACHE.clear() if len(RAPM_CACHE) > 4 else None
        RAPM_CACHE[key] = Dt.ridge(np.flatnonzero(Dt.DAY < cut), y, np.zeros(2 * Dt.n), sp.LAM_TARGET, cut)[0]
    th = RAPM_CACHE[key]
    _, mins = Dt.box_features(cut); ok = mins > 50
    mu, sd = F[ok].mean(0), F[ok].std(0) + 1e-9; Z = (F - mu) / sd; sw = np.minimum(mins[ok], 3000)
    n = Dt.n; m = np.zeros(2 * n)
    for blk, sign in ((0, 1), (1, -1)):
        t = sign * th[blk * n:(blk + 1) * n]
        pred = Ridge(alpha=10.0).fit(Z[ok], t[ok], sample_weight=sw).predict(Z)
        low = ok & (mins < 300)
        pred[~ok] = np.average(pred[low], weights=np.maximum(mins[low], 1)) if low.any() else 0.0
        m[blk * n:(blk + 1) * n] = sign * pred
    return m


def fit_prior_arm(Dt, arm, cut, cut_s):
    y = Dt.luck_target(cut, 0.5); m = prior(Dt, cut, y, arm_features(Dt, arm, cut, cut_s))
    th, b = Dt.ridge(np.flatnonzero(Dt.DAY < cut), y, m, LAM2, cut)
    return m + K_ALL * (th - m), b


# ---------------- comp tuning (2019-20 only) ----------------
def tune():
    Dt = sp.Data(); res = {}
    cuts = [sp.dnum(d) for d in ('2020-01-01', '2020-02-01', '2020-03-01')]
    for c in sp.BOX:
        errs = {}
        for h in HLS:
            for K in KS:
                e = w_ = 0.0
                for cut in cuts:
                    past = Dt.gl_day < cut; fut = (Dt.gl_day >= cut) & (Dt.gl_day < cut + 30)
                    age = cut - Dt.gl_day[past]; p = Dt.gl_p[past]; ww = 0.5 ** (age / h)
                    s = np.bincount(p, ww * Dt.gl[c][past], Dt.n); mn = np.bincount(p, ww * Dt.gl_min[past], Dt.n)
                    mu = s.sum() / mn.sum(); est = 36 * (s + K * mu) / (mn + K)
                    fs = np.bincount(Dt.gl_p[fut], Dt.gl[c][fut], Dt.n); fm = np.bincount(Dt.gl_p[fut], Dt.gl_min[fut], Dt.n)
                    ok = (fm >= 60) & (mn > 0)
                    e += np.sum(fm[ok] * (est[ok] - 36 * fs[ok] / fm[ok]) ** 2); w_ += fm[ok].sum()
                errs[(h, K)] = e / w_
        best = min(errs, key=errs.get)
        res[c] = list(best)
        print(c, 'best half-life', best[0], 'pseudo-minutes', best[1], f'err {errs[best]:.4f}', flush=True)
    OUT.mkdir(parents=True, exist_ok=True); json.dump(res, open(OUT / 'comp_params.json', 'w'), indent=1)


# ---------------- lineup residual ----------------
def lineup_res_margins(Dt, cut, th, b, F, train_days=365, epochs=3, seed=0, gis=None):
    import torch, torch.nn as nn
    torch.manual_seed(seed); n = Dt.n
    _, mins = Dt.box_features(cut); ok = mins > 50
    Z = (F - F[ok].mean(0)) / (F[ok].std(0) + 1e-9); Z = np.clip(Z, -5, 5)
    tok = np.column_stack([th[:n], -th[n:], Z]).astype(np.float32)                    # per player
    y = Dt.luck_target(cut, 0.5)
    def pred_rows(r):
        return b[0] + b[1] * Dt.H[r] + th[Dt.O[r]].sum(1) + th[n + Dt.D[r]].sum(1)
    rows = np.flatnonzero((Dt.DAY < cut) & (Dt.DAY >= cut - train_days))
    res = (y[rows] - pred_rows(rows)).astype(np.float32); w = Dt.W[rows].astype(np.float32)
    class Net(nn.Module):
        def __init__(s):
            super().__init__(); s.inp = nn.Linear(tok.shape[1] + 1, 32)
            s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(32, 4, 64, 0.0, batch_first=True), 2); s.out = nn.Linear(32, 1)
        def forward(s, x):
            return s.out(s.enc(s.inp(x)).mean(1)).squeeze(-1)
    def batch(r):
        T = torch.as_tensor(tok)
        o = T[torch.as_tensor(Dt.O[r], dtype=torch.long)]; d = T[torch.as_tensor(Dt.D[r], dtype=torch.long)]
        side = torch.cat([torch.ones(len(r), 5, 1), -torch.ones(len(r), 5, 1)], 1)
        return torch.cat([torch.cat([o, d], 1), side], -1)
    net = Net(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01); rng = np.random.default_rng(seed)
    for _ in range(epochs):
        perm = rng.permutation(len(rows))
        for s in range(0, len(rows), 1024):
            idx = perm[s:s + 1024]
            x = batch(rows[idx]); t = torch.as_tensor(res[idx]); ww = torch.as_tensor(w[idx])
            loss = (ww * (net(x) - t) ** 2).sum() / ww.sum()
            opt.zero_grad(); loss.backward(); opt.step()
    out = np.zeros(len(gis))
    with torch.no_grad():
        for k, gi in enumerate(gis):
            r = np.array(Dt.rows_of[gi]); yh = pred_rows(r) + net(batch(r)).numpy()
            out[k] = np.sum(np.where(Dt.H[r] == 1, 1, -1) * Dt.W[r] * yh / 100)
    return out


# ---------------- run ----------------
def run(arms):
    Dt = sp.Data(); G = Dt.G; gix = {g: i for i, g in enumerate(Dt.gids)}; Dk = se.load_darko_od()
    win = lambda gs: np.array([int(G[g]['final'][0] > G[g]['final'][1]) for g in gs])
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    for f in sorted(LAT.glob('msb_*.npz')):
        season, b0 = f.stem.split('_')[1], f.stem.split('_')[2]; P = np.load(f)
        of = OUT / f'abl_{season}_{b0}.npz'; A = dict(np.load(of)) if of.exists() else dict(gid=P['gid'], win=P['win'], margin=P['margin'],
                                                                                         duncan2=P['duncan2'], darko_cal=P['darko_cal'])
        test = list(P['gid']); vcut_s = str(date.fromisoformat(b0) - timedelta(days=sp.VAL_DAYS))
        val = [g for g in Dt.gids if vcut_s <= G[g]['date'] < b0]; cut, vcut = sp.dnum(b0), sp.dnum(vcut_s)
        gv, gt = [gix[g] for g in val], [gix[g] for g in test]; yv = win(val)
        for arm in [a for a in arms if a in PRIOR_ARMS + ['lineup_res']]:
            if arm == 'lineup_res':
                thv, bv = fit_prior_arm(Dt, 'dup', vcut, vcut_s); th, b = fit_prior_arm(Dt, 'dup', cut, b0)
                xv = lineup_res_margins(Dt, vcut, thv, bv, Dt.box_features(vcut)[0], gis=gv)
                xt = lineup_res_margins(Dt, cut, th, b, Dt.box_features(cut)[0], gis=gt)
            else:
                thv, bv = fit_prior_arm(Dt, arm, vcut, vcut_s); xv = Dt.margins(thv, bv, gv)
                th, b = fit_prior_arm(Dt, arm, cut, b0); xt = Dt.margins(th, b, gt)
            cal = LogisticRegression(C=1e4).fit(xv[:, None], yv)
            A[arm] = cal.predict_proba(xt[:, None])[:, 1]; A[arm + '_xv'] = xv; A[arm + '_xt'] = xt
        if 'blend_dd' in arms:
            A['blend_dd'] = 1 / (1 + np.exp(-(lg(A['duncan2']) + lg(A['darko_cal'])) / 2))
        if 'stack' in arms:
            o, d = se.darko_vec(Dk, Dt.pids, vcut_s); dv = Dt.margins(np.concatenate([o, -d]), (0.0, 0.0), gv)
            o, d = se.darko_vec(Dk, Dt.pids, b0); dt_ = Dt.margins(np.concatenate([o, -d]), (0.0, 0.0), gt)
            # duncan2 validation margins = dup arm's (pipeline check guarantees equivalence)
            feats_v = [A['dup_xv'], dv] + [A[a + '_xv'] for a in ('comp', 'wm', 'mask', 'comp_wm')]
            feats_t = [A['dup_xt'], dt_] + [A[a + '_xt'] for a in ('comp', 'wm', 'mask', 'comp_wm')]
            Xv, Xt = np.column_stack(feats_v), np.column_stack(feats_t)
            mu, sd = Xv.mean(0), Xv.std(0) + 1e-9
            st = LogisticRegression(C=1.0).fit((Xv - mu) / sd, yv)
            A['stack'] = st.predict_proba((Xt - mu) / sd)[:, 1]
        np.savez(of, **A)
        print(season, b0, len(test), ' '.join(f'{a} {np.mean(-np.log(np.clip(np.where(A["win"] == 1, A[a], 1 - A[a]), 1e-9, 1))):.4f}'
                                           for a in ['duncan2', 'darko_cal'] + [x for x in ARMS if x in A]), flush=True)


def summary():
    fs = sorted(OUT.glob('abl_*.npz')); A = [dict(np.load(f)) for f in fs]
    seasons = np.concatenate([[f.stem.split('_')[1]] * len(a['win']) for f, a in zip(fs, A)])
    arms = ['duncan2', 'darko_cal'] + [x for x in ARMS if all(x in a for a in A)]
    w = np.concatenate([a['win'] for a in A]); mg = np.concatenate([a['margin'] for a in A])
    p = {k: np.concatenate([a[k] for a in A]) for k in arms}
    ll = {k: -np.log(np.clip(np.where(w == 1, v, 1 - v), 1e-9, 1)) for k, v in p.items()}
    lg = lambda v: np.log(np.clip(v, 1e-6, 1 - 1e-6) / np.clip(1 - v, 1e-6, 1))
    rng = np.random.default_rng(0); bs = rng.integers(0, len(w), (2000, len(w)))
    R = dict(games=int(len(w)), blocks=len(fs), arms={})
    if 'dup' in p:
        R['pipeline_check_max_abs_dp_dup_vs_duncan2'] = float(np.abs(p['dup'] - p['duncan2']).max())
    for k in arms:
        r = dict(log_loss=float(ll[k].mean()), margin_r=float(np.corrcoef(lg(p[k]), mg)[0, 1]))
        for ref in ('duncan2', 'darko_cal'):
            if k == ref:
                continue
            d = ll[k] - ll[ref]
            r[f'vs_{ref}'] = dict(d=float(d.mean()), ci=[float(x) for x in np.percentile([d[i].mean() for i in bs], [2.5, 97.5])])
        r['per_season'] = {s: float(ll[k][seasons == s].mean()) for s in sorted(set(seasons))}
        r['seasons_better_than_duncan2'] = int(sum(ll[k][seasons == s].mean() < ll['duncan2'][seasons == s].mean() for s in set(seasons))) if k != 'duncan2' else None
        r['promising'] = bool(k not in ('duncan2', 'darko_cal') and r['vs_duncan2']['ci'][1] < 0 and r['seasons_better_than_duncan2'] >= 4) if k != 'duncan2' else None
        R['arms'][k] = r
    json.dump(R, open(OUT / 'summary.json', 'w'), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'tune':
        tune()
    elif cmd == 'run':
        run(sys.argv[2:] or ARMS)
    else:
        summary()
