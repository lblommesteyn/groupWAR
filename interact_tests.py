"""Synthetic and automated checks for the possession-interaction pilot (INTERACT.md).
  python interact_tests.py
 1. no future in inputs: perturbing frames after t leaves every input of the window at t unchanged (real game)
 2. carry-forward: an unobserved coordinate equals the last observed value of that agent in the run
 3. temporal model isolation: changing another agent's history leaves an agent's outputs exactly unchanged;
    the interaction model's outputs change
 4. permutation equivariance: permuting attacker slots permutes trajectory and per-attacker outputs (both modes)
 5. constant-velocity extrapolation is exact on linear motion
 6. toy world: defenders copy their attacker's position 1.2 s later, so 6 of the 10 future defender frames are fixed by
    the attacker's observed history. With equal budgets the interaction model should forecast defenders much better
    (it can see the attacker); attackers similar (their futures are random).
"""
import numpy as np
import torch
from masked_paths import ROOT
import interact_data as idt
import interact_model as im

torch.manual_seed(0)
GS = (12.0, 6.0, 5.0, 4.0)
ok = lambda c, m: print(('PASS ' if c else 'FAIL ') + m) or bool(c)


def window_inputs(w, j):
    return [w[k][j] for k in ('X', 'M', 'S', 'G')]


def t_future():
    gid = sorted(p.stem for p in idt.F.glob('00226*.npz'))[3]
    d = np.load(idt.F / f'{gid}.npz'); pos, ball, pe, meta = (d[k] for k in ('pos', 'ball', 'pe', 'meta'))
    pos, ball, pe = pos.astype(np.float32), ball.astype(np.float32), pe.astype(np.float32)
    w0 = idt.windows(pos, ball, pe, meta)
    j = len(w0['X']) // 2; t_now = int(w0['idx'][j][1]); i = int(np.flatnonzero(meta[:, 1] == t_now)[0])
    rng = np.random.default_rng(1)
    pos2, ball2, pe2 = pos.copy(), ball.copy(), pe.copy()
    pos2[i + 1:] += rng.normal(0, 5, pos2[i + 1:].shape); ball2[i + 1:] += rng.normal(0, 5, ball2[i + 1:].shape)
    pe2[i + 1:] = rng.choice([0.5, 1.5], pe2[i + 1:].shape)
    w1 = idt.windows(pos2, ball2, pe2, meta)
    same = all(np.array_equal(a, b) for a, b in zip(window_inputs(w0, j), window_inputs(w1, j)))
    changed_targets = not np.array_equal(w0['Y'][j], w1['Y'][j])
    r1 = ok(same and changed_targets, f'future perturbation (game {gid}, window {j}): inputs identical, targets changed')
    # carry-forward
    X, M = w0['X'].astype(np.float32), w0['M']
    bad = 0; n = 0
    for b in range(len(X)):
        for f in range(1, 10):
            for a in range(10):
                if not M[b, f, a]:
                    n += 1; bad += not np.allclose(X[b, f, a], X[b, f - 1, a])
    r2 = ok(n > 0 and bad == 0, f'carry-forward: {n} unobserved agent-frames equal the previous carried value')
    return r1 and r2


def rand_batch(B=4):
    X = np.cumsum(np.random.default_rng(0).normal(0, 1, (B, 10, 11, 2)), 1) + np.array([30, 0])
    M = np.ones((B, 10, 11), bool); S = np.zeros((B, 10, 11)); G = np.tile([[12, 5, 0]], (B, 1)).astype(np.float32)
    return X.astype(np.float32), M, S, G


def outputs(net, X, M, S, G):
    feat, g, Xt = im.build_inputs(X, M, S, G, GS)
    with torch.no_grad():
        return [o.numpy() for o in net(feat, g, Xt)]


def t_isolation_and_equivariance():
    X, M, S, G = rand_batch()
    res = []
    for mode in ('temporal', 'interact'):
        net = im.Net(mode).eval(); o0 = outputs(net, X, M, S, G)
        X2 = X.copy(); X2[:, :, 7] += 6.0                                    # move defender 2 (slot 7)
        o1 = outputs(net, X2, M, S, G)
        others = [a for a in range(11) if a != 7]
        unchanged = np.allclose(o0[0][:, others], o1[0][:, others], atol=1e-5) and np.allclose(o0[2], o1[2], atol=1e-5)
        res.append(ok(unchanged if mode == 'temporal' else not unchanged,
                      f'{mode}: other agents\' outputs {"unchanged" if unchanged else "change"} when one defender moves'))
        perm = [2, 0, 4, 1, 3]; full = perm + list(range(5, 11))
        o2 = outputs(net, X[:, :, full], M[:, :, full], S[:, :, full], G)
        eq = np.allclose(o2[0], o0[0][:, full], atol=1e-4) and np.allclose(o2[2][:, :5], o0[2][:, perm], atol=1e-4) and np.allclose(o2[3], o0[3][:, perm], atol=1e-4)
        res.append(ok(eq, f'{mode}: permuting attacker slots permutes outputs'))
    return all(res)


def t_extrapolation():
    t = np.arange(10, dtype=np.float32)
    X = np.zeros((1, 10, 11, 2), np.float32); X[0, :, :, 0] = 10 + 1.5 * t[:, None]; X[0, :, :, 1] = -3 + 0.5 * t[:, None]
    E = im.extrapolate(X); want = np.stack([10 + 1.5 * (9 + np.arange(1, 11)), -3 + 0.5 * (9 + np.arange(1, 11))], -1)
    return ok(np.allclose(E[0, :, 0], want), 'constant-velocity extrapolation exact on linear motion')


def toy(n, rng):
    """attackers: smooth random walks; defender a+5 copies attacker a's position 6 frames (1.2 s) later."""
    T = 22; A = np.zeros((n, T, 11, 2), np.float32)
    v = rng.normal(0, 1.2, (n, 5, 2)); p = rng.uniform([15, -20], [40, 20], (n, 5, 2))
    for t in range(T):
        v = 0.8 * v + rng.normal(0, 0.6, v.shape); p = p + v; A[:, t, :5] = p
    for t in range(T):
        src = max(t - 6, 0); A[:, t, 5:10] = A[:, src, :5] + np.array([2.0, 0])
    A[:, :, 10] = A[:, :, 0] + 1
    return A[:, :10], A[:, 10:20 + 0][:, :10]


def t_toy(steps=800):
    rng = np.random.default_rng(0); Xtr, Ytr = toy(4000, rng); Xte, Yte = toy(800, rng)
    M = np.ones(Xtr.shape[:3], bool); S = np.zeros(Xtr.shape[:3], np.float32); G = np.tile([[12, 5, 0]], (len(Xtr), 1)).astype(np.float32)
    YM = torch.ones(len(Xtr), 10, 11, dtype=torch.bool); Lb = torch.zeros(len(Xtr), 3, dtype=torch.long); Lb[:, 0] = 5
    feat, g, Xt = im.build_inputs(Xtr, M, S, G, GS); Y = torch.as_tensor(Ytr)
    fte, gte, Xtte = im.build_inputs(Xte, M[:800], S[:800], G[:800], GS)
    res = {}
    for mode in ('temporal', 'interact'):
        torch.manual_seed(0); net = im.Net(mode); opt = torch.optim.AdamW(net.parameters(), 1e-3); r = np.random.default_rng(0)
        for _ in range(steps):
            b = r.choice(len(Xtr), 64, replace=False)
            loss, _ = im.losses(net(feat[b], g[b], Xt[b]), Xt[b][:, -1], Y[b], YM[b], Lb[b]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            modes, ml, *_ = net(fte, gte, Xtte)
        fut = (torch.as_tensor(Yte) - Xtte[:, -1][:, None]).permute(0, 2, 1, 3)[:, :, None]
        ade = (modes - fut).norm(dim=-1).mean(-1).min(-1).values                                       # [B,11]
        res[mode] = (float(ade[:, :5].mean()), float(ade[:, 5:10].mean()))
    print('   toy minADE6 (attackers, defenders) ft:', {k: tuple(round(x, 2) for x in v) for k, v in res.items()})
    return ok(res['interact'][1] < 0.7 * res['temporal'][1], 'toy follower world: interaction model forecasts defenders much better than temporal')


if __name__ == '__main__':
    r = [t_future(), t_isolation_and_equivariance(), t_extrapolation(), t_toy()]
    print('all passed' if all(r) else 'FAILURES')
