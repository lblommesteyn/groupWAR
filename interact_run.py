"""Train and evaluate the possession-interaction pilot (protocol frozen in INTERACT.md before any model was trained).
  python interact_run.py train interact 0     (mode, seed) -> results/interact/net_{mode}_{seed}.pt
  python interact_run.py eval                 -> results/interact/eval.json, preds.npz
  python interact_run.py examples             -> results/interact/examples/*.png
  python interact_run.py train geo 0 / eval_geo -> section 8 follow-up (engineered-geometry baseline) -> eval_geo.json
"""
import json, os, sys, time
import numpy as np
import torch
from masked_paths import ROOT
import interact_model as im

OUT = ROOT / 'results/interact'; STEPS, BS, LR, SEEDS = int(os.environ.get('INTERACT_STEPS', 4000)), 128, 3e-4, (0, 1)
SMOKE = int(os.environ.get('INTERACT_SMOKE', 0)); NETDIR = OUT / ('smoke' if SMOKE else '.')
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'


def load(name):
    d = dict(np.load(OUT / f'{name}.npz'))
    if SMOKE and name.startswith('test'):
        d = {k: v[:SMOKE] for k, v in d.items()}
    d['G3'] = np.c_[d['G'], d['feed']].astype(np.float32)
    return d


def gstats():
    G = np.load(OUT / 'train.npz')['G']; sc = G[:, 0][G[:, 0] >= 0]
    return (float(sc.mean()), float(sc.std()), float(G[:, 1].mean()), float(G[:, 1].std()))


def tens(d, b, gs):
    feat, g, X = im.build_inputs(d['X'][b], d['M'][b], d['S'][b], d['G3'][b], gs)
    return feat.to(DEV), g.to(DEV), X.to(DEV)


def train(mode, seed, until=None):
    """Resumable (checkpoint every call); identical schedule and batch sequence to a single uninterrupted run."""
    d = load('train'); v = load('val'); gs = gstats(); ck = NETDIR / f'partial_{mode}_{seed}.pt'
    net = im.Net(mode).to(DEV); opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=0.05)
    if ck.exists():
        st = torch.load(ck, map_location=DEV, weights_only=False)
        net.load_state_dict(st['net']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
        rng = np.random.default_rng(); rng.bit_generator.state = st['rng']; torch.set_rng_state(st['torch'].cpu()); start = st['step']; log = st['log']
    else:
        torch.manual_seed(seed); rng = np.random.default_rng(seed); start = 0; log = []
    stop = min(STEPS, until or STEPS); t0 = time.time()
    for step in range(start, stop):
        b = rng.choice(len(d['X']), BS, replace=False)
        feat, g, X = tens(d, b, gs)
        Y = torch.as_tensor(d['Y'][b].astype(np.float32), device=DEV); YM = torch.as_tensor(d['YM'][b], device=DEV); L = torch.as_tensor(d['L'][b], device=DEV)
        loss, parts = im.losses(net(feat, g, X), X[:, -1], Y, YM, L)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if step % 500 == 0 or step == STEPS - 1:
            with torch.no_grad():
                vb = np.random.default_rng(0).choice(len(v['X']), 2048, replace=False); fv, gv, Xv = tens(v, vb, gs)
                vl, vp = im.losses(net(fv, gv, Xv), Xv[:, -1], torch.as_tensor(v['Y'][vb].astype(np.float32), device=DEV),
                                   torch.as_tensor(v['YM'][vb], device=DEV), torch.as_tensor(v['L'][vb], device=DEV))
            log.append(dict(step=step, train=parts, val=vp, sec=round(time.time() - t0)))
            print(mode, seed, log[-1], flush=True)
    if stop < STEPS:
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), rng=rng.bit_generator.state,
                        torch=torch.get_rng_state(), step=stop, log=log), ck)
        print('checkpoint at', stop, flush=True); return
    torch.save(dict(state=net.state_dict(), log=log, steps=STEPS, bs=BS, lr=LR, gstats=gs), NETDIR / f'net_{mode}_{seed}.pt')
    if ck.exists():
        ck.unlink()


def predict(net, d, gs, bs=1024):
    out = dict(modes=[], ml=[], rec=[], pen=[], oc=[])
    with torch.no_grad():
        for s in range(0, len(d['X']), bs):
            b = np.arange(s, min(s + bs, len(d['X']))); feat, g, X = tens(d, b, gs)
            modes, ml, rec, pen, oc = net(feat, g, X)
            last = X[:, -1][:, :, None, None]
            out['modes'].append((modes + last).cpu().numpy().astype(np.float16)); out['ml'].append(ml.softmax(-1).cpu().numpy().astype(np.float16))
            out['rec'].append(rec.softmax(-1).cpu().numpy())
            out['pen'].append(torch.exp(im.noisy_or_logp(pen)[0]).cpu().numpy()); out['oc'].append(torch.exp(im.noisy_or_logp(oc)[0]).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def traj_metrics(modes, ml, Y, YM):
    """modes [N,11,K,10,2] absolute; returns per-window minADE6/minFDE6 and most-likely-mode ADE by agent group."""
    fut = Y.astype(np.float32).transpose(0, 2, 1, 3)[:, :, None]; m = YM.transpose(0, 2, 1)[:, :, None].astype(np.float32)
    e = np.linalg.norm(modes.astype(np.float32) - fut, axis=-1)
    ade = (e * m).sum(-1) / np.maximum(m.sum(-1), 1); fde = np.where(m[..., -1] > 0, e[..., -1], np.nan)
    top = ml.astype(np.float32).argmax(-1)
    ade1 = np.take_along_axis(ade, top[..., None], -1)[..., 0]
    grp = dict(attackers=slice(0, 5), defenders=slice(5, 10), ball=slice(10, 11))
    return {g: dict(minADE6=ade[:, s].min(-1).mean(1), minFDE6=np.nanmean(np.nanmin(fde[:, s], -1), 1), ADE_top=ade1[:, s].mean(1)) for g, s in grp.items()}


def extrap_events(tr, te):
    """baseline event models on extrapolated geometry, fit on the training split (tiny logistic models)."""
    def F(d):
        f = im.extrap_features(d['X']); return f
    ftr, fte = F(tr), F(te)
    def recX(f):
        return np.stack([f['dball_min'], f['dball_end'], f['nd_end'], f['now_ball']], -1) / 20     # [N,5,4]
    def fit_rec():
        w = torch.zeros(4, requires_grad=True); bnone = torch.zeros(1, requires_grad=True)
        X = torch.as_tensor(recX(ftr), dtype=torch.float32); y = torch.as_tensor(tr['L'][:, 0].astype(np.int64))
        o = torch.optim.LBFGS([w, bnone], max_iter=200)
        def cl():
            o.zero_grad(); z = torch.cat([X @ w, bnone.expand(len(X), 1)], 1); l = torch.nn.functional.cross_entropy(z, y); l.backward(); return l
        o.step(cl); return w.detach(), bnone.detach()
    w, bn = fit_rec(); Xte = torch.as_tensor(recX(fte), dtype=torch.float32)
    rec = torch.cat([Xte @ w, bn.expand(len(Xte), 1)], 1).softmax(-1).numpy()
    from sklearn.linear_model import LogisticRegression
    def simple(f, d):
        return np.c_[f['rim_min'].min(1), np.linalg.norm(np.asarray(d['X'], np.float32)[:, -1, 10] - np.array(im.HOOP), axis=-1),
                     f['dball_end'].min(1), np.take_along_axis(f['nd_end'], f['dball_end'].argmin(1)[:, None], 1)[:, 0]]
    pen = LogisticRegression(max_iter=1000).fit(simple(ftr, tr), tr['L'][:, 1]).predict_proba(simple(fte, te))[:, 1]
    oc = LogisticRegression(max_iter=1000).fit(simple(ftr, tr), tr['L'][:, 2]).predict_proba(simple(fte, te))[:, 1]
    E = im.extrapolate(te['X'])
    fut = te['Y'].astype(np.float32); m = te['YM'].astype(np.float32); e = np.linalg.norm(E - fut, axis=-1)
    ade = (e * m).sum(1) / np.maximum(m.sum(1), 1); fde = np.where(m[:, -1] > 0, e[:, -1], np.nan)
    grp = dict(attackers=slice(0, 5), defenders=slice(5, 10), ball=slice(10, 11))
    traj = {g: dict(ADE=ade[:, s].mean(1), FDE=np.nanmean(fde[:, s], 1)) for g, s in grp.items()}
    return dict(rec=rec, pen=pen, oc=oc), traj


def ll_rec(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-7, 1))


def ll_bin(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7); return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot(diff, games, reps=2000, seed=0):
    ug = np.unique(games); gi = {g: np.flatnonzero(games == g) for g in ug}; rng = np.random.default_rng(seed)
    bs = [diff[np.concatenate([gi[g] for g in rng.choice(ug, len(ug))])].mean() for _ in range(reps)]
    return [float(x) for x in np.percentile(bs, [2.5, 97.5])]


def perturb(d, kind, seed=0):
    """test-time sensitivity: noise / dropped observations / 2.5 Hz history; carry-forward recomputed inside the window."""
    rng = np.random.default_rng(seed); X = d['X'].astype(np.float32).copy(); M = d['M'].copy(); S = d['S'].astype(np.float32).copy()
    if kind == 'noise0.5ft':
        X[:, :, :10] += rng.normal(0, 0.5, X[:, :, :10].shape) * M[:, :, :10, None]
    else:
        drop = np.zeros_like(M)
        if kind == 'drop20pct':
            drop[:, :, :10] = rng.random(M[:, :, :10].shape) < 0.2
        if kind == '2.5Hz':
            drop[:, 0:9:2] = True
        drop[:, -1] = False
        M = M & ~drop
        for f in range(1, X.shape[1]):
            keep = M[:, f]
            X[:, f] = np.where(keep[..., None], X[:, f], X[:, f - 1]); S[:, f] = np.where(keep, S[:, f], S[:, f - 1] + 1)
    e = dict(d); e['X'] = X; e['M'] = M; e['S'] = S
    return e


def evaluate():
    gs = gstats(); tr = load('train'); R = dict(budget=dict(steps=STEPS, batch=BS, lr=LR, seeds=list(SEEDS)))
    nets = {}
    for mode in ('temporal', 'interact'):
        for s in SEEDS:
            ck = torch.load(NETDIR / f'net_{mode}_{s}.pt', map_location=DEV); n = im.Net(mode).to(DEV); n.load_state_dict(ck['state']); n.eval(); nets[(mode, s)] = n
    pooled = {k: [] for k in ('game', 'feed')}; per = {}
    store = {}
    for split in ('test_2526', 'test_2627'):
        te = load(split); ex_ev, ex_tr = extrap_events(tr, te)
        P = {m: [predict(nets[(m, s)], te, gs) for s in SEEDS] for m in ('temporal', 'interact')}
        store[split] = (te, P, ex_ev, ex_tr)
    for split, (te, P, ex_ev, ex_tr) in store.items():
        y = te['L'].astype(int); r = {}
        for m in ('temporal', 'interact'):
            avg = lambda k: np.mean([p[k] for p in P[m]], 0)
            r[m] = dict(rec=ll_rec(avg('rec'), y[:, 0]), pen=ll_bin(avg('pen'), y[:, 1]), oc=ll_bin(avg('oc'), y[:, 2]),
                        rec_acc=(avg('rec').argmax(1) == y[:, 0]).astype(float),
                        traj=[traj_metrics(p['modes'], p['ml'], te['Y'], te['YM']) for p in P[m]],
                        rec_seed=[float(ll_rec(p['rec'], y[:, 0]).mean()) for p in P[m]])
        r['extrap'] = dict(rec=ll_rec(ex_ev['rec'], y[:, 0]), pen=ll_bin(ex_ev['pen'], y[:, 1]), oc=ll_bin(ex_ev['oc'], y[:, 2]),
                           rec_acc=(ex_ev['rec'].argmax(1) == y[:, 0]).astype(float))
        base = np.bincount(y[:, 0], minlength=6) / len(y)
        r['constant'] = dict(rec=ll_rec(np.tile(np.bincount(tr['L'][:, 0], minlength=6) / len(tr['L']), (len(y), 1)), y[:, 0]),
                             pen=ll_bin(np.full(len(y), tr['L'][:, 1].mean()), y[:, 1]), oc=ll_bin(np.full(len(y), tr['L'][:, 2].mean()), y[:, 2]))
        per[split] = (te, r, ex_tr)
    def summarize(splits):
        te_g = np.concatenate([per[s][0]['game'] for s in splits]); out = {}
        cat = lambda m, k: np.concatenate([per[s][1][m][k] for s in splits])
        for k in ('rec', 'pen', 'oc'):
            out[k] = {m: float(cat(m, k).mean()) for m in ('constant', 'extrap', 'temporal', 'interact')}
            dlt = cat('interact', k) - cat('temporal', k); out[k]['interact_minus_temporal'] = float(dlt.mean()); out[k]['ci'] = boot(dlt, te_g)
            out[k]['pct'] = 100 * float(dlt.mean()) / out[k]['temporal']
            dx = cat('temporal', k) - cat('extrap', k); out[k]['temporal_minus_extrap'] = float(dx.mean()); out[k]['ci_temporal_vs_extrap'] = boot(dx, te_g)
        out['rec_acc'] = {m: float(cat(m, 'rec_acc').mean()) for m in ('extrap', 'temporal', 'interact')}
        out['rec_seed_ll'] = {m: [float(np.mean([per[s][1][m]['rec_seed'][i] for s in splits])) for i in range(len(SEEDS))] for m in ('temporal', 'interact')}
        tj = {}
        for g in ('attackers', 'defenders', 'ball'):
            ex = np.concatenate([per[s][2][g]['ADE'] for s in splits]); exf = np.concatenate([per[s][2][g]['FDE'] for s in splits])
            tj[g] = dict(extrap_ADE=float(np.nanmean(ex)), extrap_FDE=float(np.nanmean(exf)))
            for m in ('temporal', 'interact'):
                for met in ('minADE6', 'minFDE6', 'ADE_top'):
                    v = np.mean([np.concatenate([per[s][1][m]['traj'][i][g][met] for s in splits]) for i in range(len(SEEDS))], 0)
                    tj[g][f'{m}_{met}'] = float(np.nanmean(v))
                    if m == 'interact':
                        vt = np.mean([np.concatenate([per[s][1]['temporal']['traj'][i][g][met] for s in splits]) for i in range(len(SEEDS))], 0)
                        ok = np.isfinite(v) & np.isfinite(vt); tj[g][f'{met}_interact_minus_temporal'] = float((v - vt)[ok].mean()); tj[g][f'{met}_ci'] = boot((v - vt)[ok], te_g[ok])
        out['trajectory_ft'] = tj; out['windows'] = int(len(te_g)); out['games'] = int(len(np.unique(te_g)))
        return out
    R['pooled'] = summarize(['test_2526', 'test_2627']); R['feed_2025_26'] = summarize(['test_2526']); R['feed_2026_27'] = summarize(['test_2627'])
    p = R['pooled']['rec']; R['primary'] = dict(metric='next-receiver log loss, pooled test', interact=p['interact'], temporal=p['temporal'],
                                               delta=p['interact_minus_temporal'], pct=p['pct'], ci=p['ci'],
                                               scale_criterion_met=bool(p['pct'] <= -1 and p['ci'][1] < 0 and
                                                                        R['feed_2025_26']['rec']['interact_minus_temporal'] < 0 and R['feed_2026_27']['rec']['interact_minus_temporal'] < 0))
    # sensitivity (seed 0 of each model, pooled)
    sens = {}
    for kind in ('none', 'noise0.5ft', 'drop20pct', '2.5Hz'):
        row = {}
        for m in ('temporal', 'interact'):
            lls, ades = [], []
            for split in ('test_2526', 'test_2627'):
                te = per[split][0]; te2 = te if kind == 'none' else perturb(te, kind)
                pr = predict(nets[(m, 0)], te2, gs); lls.append(ll_rec(pr['rec'], te['L'][:, 0].astype(int)))
                ades.append(traj_metrics(pr['modes'], pr['ml'], te['Y'], te['YM'])['defenders']['minADE6'])
            row[m] = dict(rec_ll=float(np.concatenate(lls).mean()), defenders_minADE6=float(np.concatenate(ades).mean()))
        sens[kind] = row
    R['sensitivity_seed0'] = sens
    json.dump(R, open(NETDIR / 'eval.json', 'w'), indent=1, default=float)
    np.savez_compressed(NETDIR / 'preds_seed0.npz', **{f'{split}_{m}_{k}': predict(nets[(m, 0)], per[split][0], gs)[k] for split in per for m in ('temporal', 'interact') for k in ('rec', 'modes', 'ml')})
    print(json.dumps({k: R[k] for k in ('primary', 'sensitivity_seed0')}, indent=1, default=float))


def examples(per_cat=3):
    """Automatically selected test windows (seed-0 models): largest interact gains / losses in receiver log loss,
    confident interact errors, random. Illustrations only."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    P = np.load(NETDIR / 'preds_seed0.npz'); exdir = OUT / 'examples'; exdir.mkdir(exist_ok=True)
    items = []
    for split in ('test_2526', 'test_2627'):
        te = load(split); y = te['L'].astype(int)
        pt, pi = P[f'{split}_temporal_rec'], P[f'{split}_interact_rec']
        gain = ll_rec(pt, y[:, 0]) - ll_rec(pi, y[:, 0])
        for j in range(len(y)):
            items.append((split, j, gain[j], pi[j].max(), pi[j].argmax() != y[j, 0]))
    gains = np.array([x[2] for x in items]); rng = np.random.default_rng(0)
    cats = dict(interact_gain=list(np.argsort(-gains)[:per_cat]), interact_loss=list(np.argsort(gains)[:per_cat]),
                confident_interact_error=[i for i in np.argsort(-np.array([x[3] if x[4] else 0 for x in items]))[:per_cat]],
                random=list(rng.choice(len(items), per_cat, replace=False)))
    cache = {}
    names = ['O1', 'O2', 'O3', 'O4', 'O5', 'none']
    index = []
    for cat, idxs in cats.items():
        fig, axes = plt.subplots(1, per_cat, figsize=(6 * per_cat, 6.5))
        for ax, ii in zip(np.atleast_1d(axes), idxs):
            split, j = items[ii][0], items[ii][1]
            te = cache.setdefault(split, load(split)); X = te['X'][j].astype(float); Y = te['Y'][j].astype(float); L = te['L'][j]
            ax.add_patch(plt.Rectangle((0, -25), 47, 50, fill=False, lw=0.6, color='#999'))
            ax.add_patch(plt.Circle((41.75, 0), 0.75, fill=False, color='#999')); ax.add_patch(plt.Rectangle((28, -8), 19, 16, fill=False, lw=0.6, color='#999'))
            for a in range(11):
                col = '#2458b8' if a < 5 else '#c0392b' if a < 10 else '#e08a00'
                ax.plot(X[:, a, 0], X[:, a, 1], color=col, lw=1, alpha=0.5)
                ax.plot(np.r_[X[-1, a, 0], Y[:, a, 0]], np.r_[X[-1, a, 1], Y[:, a, 1]], color=col, lw=2)
                for m, ls in (('interact', '--'), ('temporal', ':')):
                    md = P[f'{split}_{m}_modes'][j, a].astype(float); top = P[f'{split}_{m}_ml'][j, a].astype(float).argmax()
                    ax.plot(np.r_[X[-1, a, 0], md[top, :, 0]], np.r_[X[-1, a, 1], md[top, :, 1]], color=col, lw=1.2, ls=ls)
                ax.text(X[-1, a, 0] + 0.6, X[-1, a, 1] + 0.6, (names[a] if a < 5 else f'D{a - 4}' if a < 10 else 'ball'), fontsize=7, color=col)
            pi, pt = P[f'{split}_interact_rec'][j], P[f'{split}_temporal_rec'][j]
            ax.set_title(f"{split} #{j}  actual next receiver: {names[L[0]]}  pen {L[1]}  open {L[2]}\n"
                         f"interact P(actual) {pi[L[0]]:.2f} (top {names[pi.argmax()]})   temporal P(actual) {pt[L[0]]:.2f} (top {names[pt.argmax()]})", fontsize=8)
            ax.set_xlim(-1, 48); ax.set_ylim(-26, 26); ax.set_aspect('equal'); ax.axis('off')
            index.append(dict(category=cat, split=split, window=int(j), game=int(te['game'][j]), actual=names[L[0]],
                              p_interact=float(pi[L[0]]), p_temporal=float(pt[L[0]])))
        fig.suptitle(f'{cat}: thin = 2 s history, thick = actual 2 s future, dashed = interact most likely mode, dotted = temporal', fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(exdir / f'{cat}.png', dpi=110); plt.close(fig)
    json.dump(index, open(exdir / 'index.json', 'w'), indent=1)
    print('examples written', len(index))


def clean_mask(d, vmax=35.0):
    """True for windows with no player moving faster than vmax ft/s between consecutive frames (history or future)."""
    X = d['X'][:, :, :10].astype(np.float32); Y = np.where(d['YM'][:, :, :10, None], d['Y'][:, :, :10].astype(np.float32), np.nan)
    P = np.concatenate([X, Y], 1); step = np.linalg.norm(np.diff(P, axis=1), axis=-1) / 0.2
    return ~(np.nan_to_num(step, nan=0.0) > vmax).any((1, 2))


def evaluate_geo():
    """INTERACT.md section 8 (frozen before training): interaction vs geo vs temporal, same test windows."""
    gs = gstats(); MODES = ('temporal', 'geo', 'interact'); per = {}
    nets = {}
    for m in MODES:
        for s in SEEDS:
            ck = torch.load(NETDIR / f'net_{m}_{s}.pt', map_location=DEV); n = im.Net(m).to(DEV); n.load_state_dict(ck['state']); n.eval(); nets[(m, s)] = n
    for split in ('test_2526', 'test_2627'):
        te = load(split); y = te['L'].astype(int); r = {}
        for m in MODES:
            P = [predict(nets[(m, s)], te, gs) for s in SEEDS]
            avg = lambda k: np.mean([p[k] for p in P], 0)
            tj = [traj_metrics(p['modes'], p['ml'], te['Y'], te['YM']) for p in P]
            r[m] = dict(rec=ll_rec(avg('rec'), y[:, 0]), pen=ll_bin(avg('pen'), y[:, 1]), oc=ll_bin(avg('oc'), y[:, 2]),
                        acc=(avg('rec').argmax(1) == y[:, 0]).astype(float),
                        rec_seed=[float(ll_rec(p['rec'], y[:, 0]).mean()) for p in P],
                        **{f'ade_{g}': np.mean([t[g]['minADE6'] for t in tj], 0) for g in ('attackers', 'defenders', 'ball')})
            del P, tj
        per[split] = dict(r=r, game=te['game'], clean=clean_mask(te))
        print(split, 'done', flush=True)
    def summ(splits, clean_only=False):
        sel = {s: (per[s]['clean'] if clean_only else np.ones(len(per[s]['game']), bool)) for s in splits}
        cat = lambda m, k: np.concatenate([per[s]['r'][m][k][sel[s]] for s in splits])
        g = np.concatenate([per[s]['game'][sel[s]] for s in splits]); out = dict(windows=int(len(g)), games=int(len(np.unique(g))))
        for k in ('rec', 'pen', 'oc', 'ade_attackers', 'ade_defenders', 'ade_ball'):
            v = {m: cat(m, k) for m in MODES}; ok = np.all([np.isfinite(v[m]) for m in MODES], 0)
            o = {m: float(v[m][ok].mean()) for m in MODES}
            for a, b in (('interact', 'geo'), ('geo', 'temporal'), ('interact', 'temporal')):
                dl = v[a][ok] - v[b][ok]; o[f'{a}_minus_{b}'] = float(dl.mean()); o[f'{a}_minus_{b}_pct'] = 100 * float(dl.mean()) / o[b]
                o[f'{a}_minus_{b}_ci'] = boot(dl, g[ok])
            gap = o['temporal'] - o['interact']; o['gap_closed_by_geo'] = float((o['temporal'] - o['geo']) / gap) if abs(gap) > 1e-9 else None
            out[k] = o
        out['acc'] = {m: float(cat(m, 'acc').mean()) for m in MODES}
        out['rec_seed_ll'] = {m: [float(np.mean([per[s]['r'][m]['rec_seed'][i] for s in splits])) for i in range(len(SEEDS))] for m in MODES}
        return out
    R = dict(pooled=summ(['test_2526', 'test_2627']), feed_2025_26=summ(['test_2526']), feed_2026_27=summ(['test_2627']),
             clean_2025_26=summ(['test_2526'], True), clean_2026_27=summ(['test_2627'], True))
    p = R['pooled']['rec']
    R['primary'] = dict(metric='next-receiver log loss, pooled test, interaction - geo', interact=p['interact'], geo=p['geo'], temporal=p['temporal'],
                        delta=p['interact_minus_geo'], pct=p['interact_minus_geo_pct'], ci=p['interact_minus_geo_ci'],
                        gap_closed_by_geo=p['gap_closed_by_geo'],
                        learned_interaction_adds=bool(p['interact_minus_geo_pct'] <= -1 and p['interact_minus_geo_ci'][1] < 0 and
                                                      R['feed_2025_26']['rec']['interact_minus_geo'] < 0 and R['feed_2026_27']['rec']['interact_minus_geo'] < 0))
    json.dump(R, open(NETDIR / 'eval_geo.json', 'w'), indent=1, default=float)
    print(json.dumps(R['primary'], indent=1, default=float))


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        train(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else None)
    elif sys.argv[1] == 'eval':
        evaluate()
    elif sys.argv[1] == 'eval_geo':
        evaluate_geo()
    elif sys.argv[1] == 'examples':
        examples()
