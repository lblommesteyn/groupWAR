"""Frozen evaluation of CUT and HELP (OFFBALL.md section 3, committed 26d199b before any result).
  python offball_eval.py dev    repeatability, transfer, redundancy (P1+P2) + outcome models fit on P2
  python offball_eval.py test   P3 prediction, team/role control, chronological repeatability (run once)
Outputs results/offball/eval_dev.json, eval_test.json.
"""
import json, pickle, sys
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from masked_paths import ROOT
from offball_quality import ok_cut, ok_help
from screen_nav_eval import darko_at, boot_r, game_folds

OUT = ROOT / 'results/offball'
P2, P3, END = '2026-03-01', '2026-03-23', '2026-04-13'
SEED = 0
CUT_CTX = ['c_rim', 'c_y', 'c_speed', 'h_rim', 'ball_x', 'ball_y', 'c_gap', 'd_paint', 'mates_open0', 'A0', 'shot_clock', 'period', 'sec_in_poss']
HELP_CTX = ['j_drv', 'j_rim', 'j_side', 'j_y', 'man_rim', 'man_corner', 'man_gap', 'drv_speed', 'drv_rim0', 'dur', 'shot_clock', 'period', 'sec_in_poss']
CUTOFF = {('P1',): P2, ('P1', 'P2'): P3, ('P3',): END}


def per(d):
    return 'P1' if d < P2 else 'P2' if d < P3 else 'P3' if d < END else None


# ---------------- data ----------------
def epv_tables():
    v3 = np.load(ROOT / 'results/epv/v3.npz'); c = np.load(ROOT / 'results/epv/out3/epv3_cf.npz')
    games = v3['games']; gi = c['gi']; meta = c['meta']; fold = c['fold']; ok = c['kind'] != 2; yv = c['y'].astype(float)
    epv = c['epv'].astype(float); cal = np.zeros_like(epv)
    for f in np.unique(fold):                       # pnr.py / poss_lab calibration: other folds' linear map
        tr = ok & (fold != f); a, b = np.polyfit(epv[tr], yv[tr], 1); cal[fold == f] = a * epv[fold == f] + b
    E = defaultdict(list); P = {}
    for i in range(len(epv)):
        key = (str(games[gi[i]]), int(meta[i, 0])); E[key].append((int(meta[i, 1]), cal[i])); P[key] = yv[i]
    E = {k: (np.array([x[0] for x in sorted(v)]), np.array([x[1] for x in sorted(v)])) for k, v in E.items()}
    return E, P


def epv_at(E, gid, k, t):
    v = E.get((gid, k))
    if v is None:
        return np.nan
    j = int(np.argmin(np.abs(v[0] - t)))
    return float(v[1][j]) if abs(v[0][j] - t) <= 400 else np.nan


def load():
    C = [e for e in pickle.load(open(OUT / 'cuts.pkl', 'rb')) if ok_cut(e)]
    H = [e for e in pickle.load(open(OUT / 'helps.pkl', 'rb')) if ok_help(e)]
    E, P = epv_tables()
    for e in C:
        e['per'] = per(e['date']); a, b = epv_at(E, e['gid'], e['k'], e['ts']), epv_at(E, e['gid'], e['k'], e['ts'] + 2000)
        e['d_epv'] = b - a; e['pts'] = P.get((e['gid'], e['k']), np.nan)
    D = {}
    for e in H:
        e['per'] = per(e['date'])
        if e['drive'] not in D:
            a, b = epv_at(E, e['gid'], e['k'], e['t']), epv_at(E, e['gid'], e['k'], e['t'] + 2000)
            D[e['drive']] = dict(d_epv=b - a, pts=P.get((e['gid'], e['k']), np.nan))
        e.update(D[e['drive']])
    C = [e for e in C if e['per']]; H = [e for e in H if e['per']]
    return C, H


def win(rows, pers):
    return [e for e in rows if e['per'] in pers]


GL = None


def gamelogs():
    global GL
    if GL is None:
        g = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet'); GL = g[(g.season == 2026) & (~g.playoff)]
    return GL


def box_at(cutoff):
    g = gamelogs(); g = g[g.game_date < cutoff]
    cols = ['pts', 'ast', 'fg3a', 'fga', 'oreb', 'stl', 'blk', 'dreb', 'pf', 'fta']
    s = g.groupby('player_id')[['min'] + cols].sum(); n = g.groupby('player_id').size()
    out = s[cols].div(s['min'].clip(lower=1), axis=0) * 36; out['mpg'] = s['min'] / n
    return out.to_dict('index')


PG = {}


def pergame():
    if not PG:
        PG['ev'] = pickle.load(open(ROOT / 'results/metrics/event_counts.pkl', 'rb'))
        PG['grav'] = pickle.load(open(ROOT / 'results/epv/gravity_pg.pkl', 'rb'))
        PG['ob'] = pickle.load(open(ROOT / 'results/epv/offball_pg.pkl', 'rb'))
        PG['date'] = {g: v['date'] for g, v in pickle.load(open(ROOT / 'results/embed/player_games.pkl', 'rb')).items()}
    return PG


def tracking_rates(pers):
    """Existing per-game tracking features summed over regular-season games in the window."""
    G = pergame(); S = defaultdict(lambda: defaultdict(float))
    for gid, d in G['date'].items():
        if not gid.startswith('00225') or per(d) not in pers:
            continue
        for p, c in G['ev'].get(gid, {}).items():
            for k_, v in c.items():
                S[p][k_] += v
            S[p]['games'] += 1
        for p, c in G['grav'].get(gid, {}).items():
            S[p]['grav'] += c['grav']; S[p]['grav_n'] += c['grav_n']
        for p, c in G['ob'].get(gid, {}).items():
            for k_ in ('ob_off', 'ob_off_n', 'ob_def', 'ob_def_n'):
                S[p][k_] += c.get(k_, 0.0)
    r = lambda a, b: a / b if b > 0 else np.nan
    return {p: dict(cut_rate=r(100 * s['cuts'], s['offball_frames']), cut_fed=r(s['cut_fed'], s['cuts']),
                    grav=r(s['grav'], s['grav_n']), ob_off=r(s['ob_off'], s['ob_off_n']),
                    help_move=r(s['help_move'], s['help_n']), beaten_pg=r(s['beaten'], s['games']),
                    co_res=r(s['co_res'], s['co_n']), ob_def=r(s['ob_def'], s['ob_def_n']))
            for p, s in S.items()}


# ---------------- measures ----------------
def hgb():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, random_state=SEED)


def help_extra(rows, cutoff):
    """man's 3PA per 36 before the cutoff; defending team's mean collapse in the window excluding the player."""
    bx = box_at(cutoff); T = defaultdict(lambda: [0.0, 0]); TP = defaultdict(lambda: [0.0, 0])
    for e in rows:
        T[e['def_team']][0] += e['collapse']; T[e['def_team']][1] += 1
        TP[(e['def_team'], e['helper'])][0] += e['collapse']; TP[(e['def_team'], e['helper'])][1] += 1
    lg = float(np.mean([e['collapse'] for e in rows]))
    out = []
    for e in rows:
        s, n = T[e['def_team']]; s2, n2 = TP[(e['def_team'], e['helper'])]
        out.append([bx.get(e['man'], {}).get('fg3a', np.nan), (s - s2) / (n - n2) if n - n2 >= 50 else lg])
    return np.array(out, float)


def residuals(rows, kind, cutoff):
    key = 'space' if kind == 'cut' else 'collapse'; ctx = CUT_CTX if kind == 'cut' else HELP_CTX
    X = np.array([[e[c] if not (c == 'shot_clock' and e[c] < 0) else np.nan for c in ctx] for e in rows], float)
    if kind == 'help':
        X = np.hstack([X, help_extra(rows, cutoff)])
    y = np.array([e[key] for e in rows], float); f = game_folds(rows); r = np.empty(len(rows))
    for j in range(5):
        r[f == j] = y[f == j] - hgb().fit(X[f != j], y[f != j]).predict(X[f == j])
    return r


ROLES = {'cut': ('cutter', 'cdef', 'holder'), 'help': ('helper', 'driver', 'man')}


def design(rows, roles):
    idx = {}
    for role in roles:
        for e in rows:
            idx.setdefault((role, e[role]), len(idx))
    I = [i for i in range(len(rows)) for _ in roles]; J = [idx[(role, e[role])] for e in rows for role in roles]
    return sparse.csr_matrix((np.ones(len(I)), (I, J)), shape=(len(rows), len(idx))), idx


def pick_alpha(rows, r, roles):
    X, _ = design(rows, roles); f = game_folds(rows); best = None
    for a in (3, 10, 30, 100, 300):
        err = sum(((r[f == j] - Ridge(alpha=a).fit(X[f != j], r[f != j]).predict(X[f == j])) ** 2).sum() for j in range(5))
        best = (a, err) if best is None or err < best[1] else best
    return best[0]


def coefs(rows, r, alpha, roles):
    X, idx = design(rows, roles); m = Ridge(alpha=alpha).fit(X, r)
    return {p: float(m.coef_[j]) for (role, p), j in idx.items() if role == roles[0]}


def measure(rows_all, kind, pers):
    rows = win(rows_all, pers); r = residuals(rows, kind, CUTOFF[pers]); a = pick_alpha(rows, r, ROLES[kind])
    return coefs(rows, r, a, ROLES[kind]), a, rows, r


# ---------------- outcome models ----------------
class Feats:
    def __init__(self, C, H, pers, m_cut, m_help):
        self.cut = CUTOFF[pers]; self.box = box_at(self.cut); self.trk = tracking_rates(pers)
        self.m = dict(cut=m_cut, help=m_help)
        cw, hw = win(C, pers), win(H, pers)
        self.n = dict(cut=Counter(e['cutter'] for e in cw), help=Counter(e['helper'] for e in hw))
        self.g = dict(cut=defaultdict(set), help=defaultdict(set))
        for e in cw:
            self.g['cut'][e['cutter']].add(e['gid'])
        for e in hw:
            self.g['help'][e['helper']].add(e['gid'])

    def opp(self, kind, p):
        n = self.n[kind].get(p, 0); return [np.log1p(n), n / max(1, len(self.g[kind].get(p, ())))]


def x_cut(e, F, with_m, mvals=None):
    c, h = e['cutter'], e['holder']; bc = F.box.get(c, {}); tc = F.trk.get(c, {})
    x = [e[k] if not (k == 'shot_clock' and e[k] < 0) else np.nan for k in CUT_CTX]
    x += [darko_at(c, F.cut)[1], darko_at(h, F.cut)[1], F.box.get(h, {}).get('ast', np.nan)]
    x += [bc.get(k, np.nan) for k in ('pts', 'ast', 'fg3a', 'fga', 'oreb', 'mpg')]
    x += [tc.get(k, np.nan) for k in ('cut_rate', 'cut_fed', 'grav', 'ob_off')] + F.opp('cut', c)
    if with_m:
        x.append((mvals or F.m['cut']).get(c, 0.0))
    return x


def drive_rows(H):
    D = defaultdict(list)
    for e in H:
        D[e['drive']].append(e)
    return [v for v in D.values() if len(v) >= 3]


def x_help(rows, F, with_m, mvals=None):
    e = rows[0]; d = e['driver']; bd = F.box.get(d, {})
    x = [e['drv_speed'], e['drv_rim0'], e['dur'], e['shot_clock'] if e['shot_clock'] >= 0 else np.nan, e['period'], e['sec_in_poss']]
    x += [np.mean([r[k] for r in rows]) for k in ('j_drv', 'j_rim', 'man_gap')]
    x += [darko_at(d, F.cut)[1], bd.get('pts', np.nan), bd.get('fta', np.nan)]
    per_h = []
    for r in rows:
        p = r['helper']; b = F.box.get(p, {}); t = F.trk.get(p, {})
        per_h.append([darko_at(p, F.cut)[0]] + [b.get(k, np.nan) for k in ('stl', 'blk', 'dreb', 'pf', 'mpg')]
                     + [t.get(k, np.nan) for k in ('help_move', 'beaten_pg', 'co_res', 'ob_def')] + F.opp('help', p)
                     + ([(mvals or F.m['help']).get(p, 0.0)] if with_m else []))
    return x + list(np.nanmean(np.array(per_h, float), axis=0))


def matrix(kind, rows, F, with_m, fill=None, mvals=None):
    X = np.array([x_cut(e, F, with_m, mvals) if kind == 'cut' else x_help(e, F, with_m, mvals) for e in rows], float)
    fill = np.nanmean(X, axis=0) if fill is None else fill
    fill = np.where(np.isnan(fill), 0.0, fill)
    return np.where(np.isnan(X), fill, X), fill


def target(kind, row, key):
    e = row if kind == 'cut' else row[0]
    if key == 'resp':
        return e['space'] if kind == 'cut' else float(np.mean([r['collapse'] for r in row]))
    return e[key]


def gid_of(kind, row):
    return row['gid'] if kind == 'cut' else row[0]['gid']


def fit(kind, rows, F, with_m, key):
    rows = [r for r in rows if np.isfinite(target(kind, r, key))]
    X, fill = matrix(kind, rows, F, with_m); y = np.array([target(kind, r, key) for r in rows])
    sc = StandardScaler().fit(X); Xs = sc.transform(X)
    f = game_folds([{'gid': gid_of(kind, r)} for r in rows]); best = None
    for a in (1, 10, 100, 1000):
        err = sum(((y[f == j] - Ridge(alpha=a).fit(Xs[f != j], y[f != j]).predict(Xs[f == j])) ** 2).sum() for j in range(5))
        best = (a, err) if best is None or err < best[1] else best
    return dict(m=Ridge(alpha=best[0]).fit(Xs, y), sc=sc, fill=fill, alpha=best[0], n=len(rows))


def pred(M, kind, rows, F, with_m, mvals=None):
    X, _ = matrix(kind, rows, F, with_m, M['fill'], mvals); return M['m'].predict(M['sc'].transform(X))


# ---------------- repeatability ----------------
def split_coefs(rows, r, alpha, kind, assign):
    roles = ROLES[kind]; out = []
    for part in (0, 1):
        ix = [i for i, a in enumerate(assign) if a == part]; sub = [rows[i] for i in ix]
        out.append((coefs(sub, r[ix], alpha, roles), Counter(e[roles[0]] for e in sub)))
    return out


def r_between(m1, m2, n1, n2, min_n):
    ps = [p for p in m1 if p in m2 and n1.get(p, 0) >= min_n and n2.get(p, 0) >= min_n]
    return boot_r([m1[p] for p in ps], [m2[p] for p in ps])


def halves(rows, actor):
    order = defaultdict(list)
    for e in sorted(rows, key=lambda e: (e['date'], e['gid'])):
        if e['gid'] not in order[e[actor]]:
            order[e[actor]].append(e['gid'])
    return [order[e[actor]].index(e['gid']) % 2 for e in rows]


def placebo(rows, kind, rng):
    if kind == 'help':
        by = defaultdict(list)
        for i, e in enumerate(rows):
            by[e['drive']].append(i)
        lab = [e['helper'] for e in rows]; new = list(lab)
        for ix in by.values():
            perm = rng.permutation(len(ix))
            for a, b in zip(ix, perm):
                new[a] = lab[ix[b]]
        return [{**e, 'helper': p} for e, p in zip(rows, new)]
    # cut: credited to a random other off-ball attacker on the floor at the cut
    out = []
    for e in rows:
        out.append({**e, 'cutter': int(rng.choice(e['_others'])) if e.get('_others') else e['cutter']})
    return out


def attach_others(C):
    by = defaultdict(list)
    for e in C:
        by[e['gid']].append(e)
    for gid, rows in by.items():
        meta = np.load(ROOT / f'results/holes/{gid}.npz')['meta']; tix = {int(t): i for i, t in enumerate(meta[:, 1])}
        for e in rows:
            i = tix.get(e['t'])
            if i is None:
                e['_others'] = []; continue
            off = [int(x) for x in meta[i, 5:10]]
            e['_others'] = [p for p in off if p not in (e['cutter'], e['holder'])]


def dev():
    C, H = load()
    R = dict(protocol_commit='26d199b', counts={k: {p: sum(e['per'] == p for e in rows) for p in ('P1', 'P2', 'P3')} for k, rows in (('cut', C), ('help', H))})
    pers = ('P1', 'P2')
    attach_others(win(C, pers))
    for kind, rows_all, mn, mn_t in (('cut', C, 25, 15), ('help', H, 60, 40)):
        actor = ROLES[kind][0]
        m12, a12, rows, r = measure(rows_all, kind, pers)
        out = dict(alpha=a12, players=len(m12))
        hv = halves(rows, actor)
        (h0, c0), (h1, c1) = split_coefs(rows, r, a12, kind, hv)
        out['split_half'] = r_between(h0, h1, c0, c1, mn)
        key = 'space' if kind == 'cut' else 'collapse'
        raw = [defaultdict(list), defaultdict(list)]
        for e, h in zip(rows, hv):
            raw[h][e[actor]].append(e[key])
        out['raw_split_half'] = r_between(*[{p: np.mean(v) for p, v in d.items()} for d in raw], *[{p: len(v) for p, v in d.items()} for d in raw], mn)
        rng = np.random.default_rng(SEED); pr = []
        for _ in range(20):
            fake = placebo(rows, kind, rng); hf = halves(fake, actor)
            (f0, d0), (f1, d1) = split_coefs(fake, r, a12, kind, hf); x = r_between(f0, f1, d0, d1, mn)
            if x:
                pr.append(x['r'])
        out['placebo_mean_r'] = float(np.mean(pr)); out['placebo_range'] = [float(min(pr)), float(max(pr))]
        team = defaultdict(Counter)
        for e in rows:
            team[e[actor]][e['off_team' if kind == 'cut' else 'def_team']] += 1
        tm = {p: c.most_common(1)[0][0] for p, c in team.items()}
        def centre(mv, cnt):
            acc = defaultdict(list)
            for p, v in mv.items():
                acc[tm[p]].append((v, max(cnt.get(p, 0), 1)))
            mean = {t: np.average([v for v, _ in l], weights=[w for _, w in l]) for t, l in acc.items()}
            return {p: v - mean[tm[p]] for p, v in mv.items()}
        out['team_centred'] = r_between(centre(h0, c0), centre(h1, c1), c0, c1, mn)
        # transfer
        teams = sorted({e['def_team' if kind == 'cut' else 'off_team'] for e in rows})
        perm = np.random.default_rng(SEED).permutation(len(teams)); grp = {teams[i]: int(j < len(teams) // 2) for j, i in enumerate(perm)}
        opp_key = 'def_team' if kind == 'cut' else 'off_team'
        (o0, oc0), (o1, oc1) = split_coefs(rows, r, a12, kind, [grp[e[opp_key]] for e in rows])
        out['transfer_opponents'] = r_between(o0, o1, oc0, oc1, mn_t)
        if kind == 'cut':
            fav = {p: Counter(e['holder'] for e in rows if e['cutter'] == p).most_common(1)[0][0] for p in {e['cutter'] for e in rows}}
            asg = [int(e['holder'] == fav[e['cutter']]) for e in rows]
        else:
            bx = box_at(P3); med = np.nanmedian([bx.get(e['driver'], {}).get('ast', np.nan) for e in rows])
            asg = [int(bx.get(e['driver'], {}).get('ast', 0) > med) for e in rows]
        (q0, qc0), (q1, qc1) = split_coefs(rows, r, a12, kind, asg)
        out['transfer_context'] = r_between(q0, q1, qc0, qc1, mn_t)
        moved = {p: c for p, c in team.items() if sum(v >= mn for v in c.values()) >= 2}
        out['transfer_teams'] = dict(n=len(moved), result='insufficient (fewer than 10 players meeting the threshold on two teams)') if len(moved) < 10 else None
        if len(moved) >= 10:
            tA = {p: c.most_common(2) for p, c in moved.items()}
            asg = [None if e[actor] not in moved else (0 if e['off_team' if kind == 'cut' else 'def_team'] == tA[e[actor]][0][0] else 1 if e['off_team' if kind == 'cut' else 'def_team'] == tA[e[actor]][1][0] else None) for e in rows]
            (t0, tc0), (t1, tc1) = split_coefs(rows, r, a12, kind, asg)
            out['transfer_teams'] = r_between(t0, t1, tc0, tc1, mn)
        # redundancy: measure vs existing player features (W = P1+P2)
        F = Feats(C, H, pers, m12 if kind == 'cut' else {}, m12 if kind == 'help' else {})
        cnt = Counter(e[actor] for e in rows); ps = [p for p in m12 if cnt[p] >= (50 if kind == 'cut' else 120)]
        def pf(p):
            b = F.box.get(p, {}); t = F.trk.get(p, {})
            if kind == 'cut':
                return [darko_at(p, P3)[1]] + [b.get(k, np.nan) for k in ('pts', 'ast', 'fg3a', 'fga', 'oreb', 'mpg')] + [t.get(k, np.nan) for k in ('cut_rate', 'cut_fed', 'grav', 'ob_off')] + F.opp('cut', p)
            return [darko_at(p, P3)[0]] + [b.get(k, np.nan) for k in ('stl', 'blk', 'dreb', 'pf', 'mpg')] + [t.get(k, np.nan) for k in ('help_move', 'beaten_pg', 'co_res', 'ob_def')] + F.opp('help', p)
        X = np.array([pf(p) for p in ps], float); X = np.where(np.isnan(X), np.nanmean(X, 0), X); y = np.array([m12[p] for p in ps])
        pr_ = np.empty(len(y))
        for tr, te in KFold(5, shuffle=True, random_state=SEED).split(X):
            sc = StandardScaler().fit(X[tr]); pr_[te] = Ridge(alpha=10).fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
        out['redundancy_cv_r2'] = dict(r2=float(1 - ((y - pr_) ** 2).sum() / ((y - y.mean()) ** 2).sum()), n=len(ps))
        R[kind] = out
    # outcome models on P2 with W = P1
    mc1, _, _, _ = measure(C, 'cut', ('P1',)); mh1, _, _, _ = measure(H, 'help', ('P1',))
    F1 = Feats(C, H, ('P1',), mc1, mh1)
    fits = {}
    for kind, rows in (('cut', win(C, ('P2',))), ('help', drive_rows(win(H, ('P2',))))):
        for key in ('d_epv', 'pts', 'resp'):
            fits[(kind, key)] = {m: fit(kind, rows, F1, m == 'B', key) for m in ('A', 'B')}
    R['outcome_fit_P2'] = {f'{k}/{t}': {m: dict(alpha=v[m]['alpha'], n=v[m]['n']) for m in v} for (k, t), v in fits.items()}
    pickle.dump(fits, open(OUT / 'outcome_models.pkl', 'wb'))
    json.dump(R, open(OUT / 'eval_dev.json', 'w'), indent=1, default=float)
    print(json.dumps(R, indent=1, default=float))


def test():
    C, H = load(); fits = pickle.load(open(OUT / 'outcome_models.pkl', 'rb'))
    mc, _, rc, _ = measure(C, 'cut', ('P1', 'P2')); mh, _, rh, _ = measure(H, 'help', ('P1', 'P2'))
    F = Feats(C, H, ('P1', 'P2'), mc, mh)
    R = dict(protocol_commit='26d199b')
    rng = np.random.default_rng(SEED)
    for kind, rows in (('cut', win(C, ('P3',))), ('help', drive_rows(win(H, ('P3',))))):
        # team/role control values: each player's measure replaced by a random other player's in the same team x role tercile
        actor = ROLES[kind][0]; mv = mc if kind == 'cut' else mh; base = rc if kind == 'cut' else rh
        team = defaultdict(Counter)
        for e in base:
            team[e[actor]][e['off_team' if kind == 'cut' else 'def_team']] += 1
        if kind == 'cut':
            rate = {p: F.opp('cut', p)[1] for p in mv}
        else:
            rate = {p: F.box.get(p, {}).get('dreb', np.nan) for p in mv}
        vals = np.array([v for v in rate.values() if np.isfinite(v)]); q = np.nanpercentile(vals, [33.3, 66.7])
        grp = defaultdict(list)
        for p in mv:
            t_ = team[p].most_common(1)[0][0] if p in team else None
            grp[(t_, int(np.searchsorted(q, rate.get(p, np.nan))) if np.isfinite(rate.get(p, np.nan)) else -1)].append(p)
        R[kind] = {}
        for key in ('d_epv', 'pts', 'resp'):
            rr = [r for r in rows if np.isfinite(target(kind, r, key))]
            y = np.array([target(kind, r, key) for r in rr])
            pa = pred(fits[(kind, key)]['A'], kind, rr, F, False); pb = pred(fits[(kind, key)]['B'], kind, rr, F, True)
            ea, eb = (y - pa) ** 2, (y - pb) ** 2
            g = np.array([gid_of(kind, r) for r in rr]); ug = np.unique(g); gi = {x: np.flatnonzero(g == x) for x in ug}
            bs = [eb[ix].mean() - ea[ix].mean() for ix in (np.concatenate([gi[x] for x in rng.choice(ug, len(ug))]) for _ in range(2000))]
            d = float(eb.mean() - ea.mean()); lo, hi = np.percentile(bs, [2.5, 97.5])
            res = dict(n=len(rr), games=len(ug), mse_A=float(ea.mean()), mse_B=float(eb.mean()), delta=d, delta_pct=100 * d / ea.mean(),
                       ci=[float(lo), float(hi)], mse_constant=float(((y - y.mean()) ** 2).mean()))
            if key == 'd_epv':
                res['meets_minimum'] = bool(d <= -0.001 * ea.mean() and hi < 0)
                ctrl = []
                crng = np.random.default_rng(SEED)
                for _ in range(20):
                    cv = {}
                    for ps in grp.values():
                        perm = crng.permutation(len(ps))
                        for a, b in zip(ps, perm):
                            cv[a] = mv[ps[b]]
                    pc = pred(fits[(kind, key)]['B'], kind, rr, F, True, cv); ctrl.append(float(((y - pc) ** 2).mean() - ea.mean()))
                res['control_delta_mean'] = float(np.mean(ctrl)); res['control_delta_range'] = [float(min(ctrl)), float(max(ctrl))]
                res['beats_control'] = bool(d < np.mean(ctrl))
            R[kind][key] = res
        m3, _, r3, _ = measure(C if kind == 'cut' else H, kind, ('P3',))
        mn = 25 * 2 if kind == 'cut' else 60 * 2
        R[kind]['chronological_P1P2_vs_P3'] = r_between(mv, m3, Counter(e[actor] for e in base), Counter(e[actor] for e in r3), mn // 2)
    json.dump(R, open(OUT / 'eval_test.json', 'w'), indent=1, default=float)
    print(json.dumps(R, indent=1, default=float))


if __name__ == '__main__':
    {'dev': dev, 'test': test}[sys.argv[1]]()
