"""Holder cleaning and decision-time (causal) inputs for holes.py frames. Opt-in via environment variables read by
screen_nav.frames and offball.frames, so default outputs are unchanged:
  HOLDER_CLEAN=1  defender "holder" spells inside an offensive possession that last < 1.0 s and are followed by the
                  offense holding the ball again are relabelled: to the attacker who held before and after if it is the
                  same player (dribble / contact near a defender), else to no holder (ball in flight or loose).
                  Longer defender spells, and spells after which the offense never holds again, are kept (real
                  steals, deflections that end the possession).
  CAUSAL=1        velocity = backward difference over 0.2 s (no future frame); defender assignment = forward-filtered
                  HMM posterior (same emission model, a, b, s from results/matchups/player.json, P(stay) 0.97) instead
                  of the Viterbi path, which uses the whole possession; conf = filtered posterior of that choice.
                  Interpolated coordinates (pe > 0.5) use a later sample; callers drop such actors at the decision frame.
"""
import json, os
import numpy as np
from masked_paths import ROOT

HOOP = np.array([41.75, 0.0]); RHO = 0.97
MAX_SPELL_MS = 1000


def spells(meta):
    """Defender-holder spells inside offensive possessions: list of dicts with frame range and classification."""
    k, t, h = meta[:, 0], meta[:, 1], meta[:, 2]; off = meta[:, 5:10]; de = meta[:, 10:15]
    is_off = (off == h[:, None]).any(1); is_def = (de == h[:, None]).any(1) & (h != 0)
    out = []; i = 0; T = len(t)
    while i < T:
        if not is_def[i]:
            i += 1; continue
        j = i
        while j + 1 < T and is_def[j + 1] and k[j + 1] == k[i]:
            j += 1
        prev = next((q for q in range(i - 1, -1, -1) if k[q] == k[i] and is_off[q]), None)
        nxt = next((q for q in range(j + 1, T) if k[q] == k[i] and is_off[q]), None)
        out.append(dict(a=i, b=j, ms=int(t[j] - t[i]) + 200, prev=prev, next=nxt,
                        same_attacker=prev is not None and nxt is not None and h[prev] == h[nxt]))
        i = j + 1
    return out


def clean_holder(meta):
    h = meta[:, 2].copy(); S = spells(meta)
    for s in S:
        if s['next'] is None or s['ms'] >= MAX_SPELL_MS:
            continue
        h[s['a']:s['b'] + 1] = meta[s['prev'], 2] if s['same_attacker'] else 0
    return h


def causal_velocity(pos, meta):
    k, t = meta[:, 0], meta[:, 1]; v = np.full(pos.shape, np.nan, dtype=float)   # NaN when no earlier frame in the run
    j = np.searchsorted(t, t - 200)
    for i in range(len(t)):
        q = j[i]
        if q < i and k[q] == k[i] and abs(t[i] - t[q] - 200) <= 60:
            v[i] = (pos[i] - pos[q]) / ((t[i] - t[q]) / 1000)
    return v


def filtered_assign(pos, ball, meta):
    em = json.load(open(ROOT / 'results/matchups/player.json'))['em']; a, b, s = em['a'], em['b'], em['s']
    O, D = pos[:, :5], pos[:, 5:]
    mu = HOOP + a * (O - HOOP) + b * (ball - HOOP)[:, None]
    ll = -((D[:, :, None] - mu[:, None]) ** 2).sum(-1) / (2 * s ** 2)       # [T, 5 def, 5 att]
    T = len(pos); asg = np.zeros((T, 5), np.int8); conf = np.zeros((T, 5), np.float32)
    trans = np.full((5, 5), (1 - RHO) / 4); np.fill_diagonal(trans, RHO)
    k = meta[:, 0]; alpha = None
    for i in range(T):
        new = i == 0 or k[i] != k[i - 1]
        lik = np.exp(ll[i] - ll[i].max(1, keepdims=True))                   # [5 def, 5 att]
        alpha = lik if new else (alpha @ trans) * lik
        alpha = alpha / alpha.sum(1, keepdims=True)
        asg[i] = alpha.argmax(1); conf[i] = alpha.max(1)
    return asg, conf


def apply(F, gid, ball=None):
    """Modify a frames dict in place according to the environment flags."""
    if os.environ.get('HOLDER_CLEAN') == '1':
        F['meta'] = F['meta'].copy(); F['meta'][:, 2] = clean_holder(F['meta'])
    if os.environ.get('CAUSAL') == '1':
        F['vel'] = causal_velocity(F['pos'], F['meta'])
        bl = ball if ball is not None else F.get('ball')
        F['asg'], F['conf'] = filtered_assign(F['pos'], bl, F['meta'])
    return F
