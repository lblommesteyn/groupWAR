"""DUNCAN_NEXT.md M1: the Part-4 composed lineup-fit delta (additivity_more.py `points`, direct_fit) on top of real
DUNCAN-2 ratings, everything fit on rows before each cutoff.

Per cutoff c (validation start and b0): skills Z = additivity_deep.skills10 at c; per mechanism (tov, ft, rim, three,
oreb, efg) the additive ridge on all rows before c plus pair10 terms on its residuals (last 3 seasons), penalties
additivity_more.LAM / RIDGE_LAM (additivity_more.fit_block); composition maps points/possession ~ mechanism
predictions without (add) and with (fit) the pair terms, fit on the last 3 seasons before c (as stage_points).
Fit delta of a stint row = composed(fit) - composed(add), x 100 (points per 100).
  M1a  realised lineups: duncan2 stint prediction + s x delta on validation and test rows -> block calibration.
  M1b  pregame (ms_fit.Pregame: players who played, minutes = mean of previous 10 games): duncan2 pregame margin
       + s x (F_home - F_away); F_team = mean over the team's 5-man units in its previous 10 games (any date before the
       game, units whose five all played this game), weighted by seconds on court, of the unit's net fit
       (additivity_more.unit_fit with the fit composition: offense fit - defense fit, vs an average opponent).
       Compared with duncan2 (and DARKO) in the same pregame harness on the same games.
s in {0, 0.5, 1} chosen per arm on the tuning blocks by pooled calibrated game log loss.
Data: only the fixed 2020-26 stint files (role events, shooting events, mechanism rows); games tables before 2026-11-27.
  python next_m1.py tune | test | summary     (PC)
"""
import json, pickle, sys, time
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression

import ms_spm as sp
import ms_stint_eval as se
import next_common as nc

FILES3 = ('ms2_stints.pkl', 'ms2_stints_2325.pkl', 'ms2_stints_2526.pkl')
import possession_additivity as pa
pa.FILES = FILES3                                   # shooting_events reads pa.FILES at call time
import pop_synergy as ps
import additivity_deep as ad
import additivity_more as am
from ms_fit import Pregame

SS = [0.0, 0.5, 1.0]
FROZEN = nc.NEXT / 'm1_frozen.json'


class NPData(nc.NData):
    """NData + role events (pop_synergy.PData) from the fixed 2020-26 files only."""
    roles = ps.PData.roles

    def __init__(self):
        super().__init__()
        ev = defaultdict(lambda: np.zeros(4))
        for f in FILES3:
            d = pickle.load(open(nc.LAT / f, 'rb'))
            for s in d['stints']:
                dy = sp.dnum(d['games'][s['game_id']]['date'])
                for k in (0, 1):
                    pp = s['poss_team'][k]
                    if pp <= 0:
                        continue
                    rim = defaultdict(int)
                    for sh in s.get('shots', ([], []))[k]:
                        if sh[1] <= 4 and not sh[2]:
                            rim[sh[0]] += 1
                    for p in s['lineup'][k]:
                        if p not in self.pix:
                            continue
                        u = s['use'].get(p, (0, 0, 0)); sh3 = s['shoot'].get(p, (0, 0, 0, 0))
                        ev[(self.pix[p], dy)] += [pp, u[0] + 0.44 * u[1] + u[2], sh3[0], rim[p]]
        keys = np.array(list(ev.keys())); vals = np.array(list(ev.values()))
        self.RE_p, self.RE_day, self.RE = keys[:, 0], keys[:, 1], vals


class Mech:
    """Mechanism fits and composition maps at one cutoff."""

    def __init__(self, Dt, R, SE, cut):
        self.Z = ad.skills10(Dt, SE, cut); self.fits = am.fit_block(R, self.Z, cut); n = Dt.n
        rr = np.flatnonzero((R['DAY'] < cut) & (R['DAY'] >= cut - pa.TRAIN_DAYS))
        w = am.dec(R, R['poss'], rr, cut); yP = R['pts'][rr] / R['poss'][rr]
        self.beta = {}
        for tag in ('add', 'fit'):
            X = self.cols(R['O'][rr], R['D'][rr], R['H'][rr], tag == 'fit')
            self.beta[tag] = np.linalg.lstsq(X * np.sqrt(w)[:, None], yP * np.sqrt(w), rcond=None)[0]
        self.n = n

    def cols(self, O, D, H, with_fit):
        out = [np.ones(len(O))]
        for m in am.MECH:
            base, c = self.fits[m]; th, b = base.theta, base.b; n = len(th) // 2
            p = b[0] + b[1] * H + th[O].sum(1) + th[n + D].sum(1)
            if with_fit:
                p = p + am.pair_pred(self.Z, O, D, c)
            out.append(p)
        return np.column_stack(out)

    def delta(self, Dt, rows):
        O, D, H = Dt.O[rows], Dt.D[rows], Dt.H[rows]
        return 100 * (self.cols(O, D, H, True) @ self.beta['fit'] - self.cols(O, D, H, False) @ self.beta['add'])

    def unit_net(self, U):
        off, de = am.unit_fit(self.Z, self.fits, self.beta['fit'], np.asarray(U))
        return off - de


class Units:
    """(game, team) -> [(unit tuple, seconds)] from the mechanism rows; team -> sorted game dates / ids."""

    def __init__(self, R):
        self.by = defaultdict(list)
        for r in range(len(R['H'])):
            self.by[(str(R['gids'][R['GI'][r]]).zfill(10), int(R['team_o'][r]))].append((tuple(sorted(R['O'][r])), R['dur'][r]))
        T = nc.games_table(); self.T = T
        self.sched = defaultdict(list)
        for g, (h, a, d) in T.items():
            if g[:3] in ('002', '004'):
                self.sched[h].append((d, g)); self.sched[a].append((d, g))
        for t in self.sched:
            self.sched[t].sort()

    def recent(self, team, d, k=10):
        return [g for dd, g in self.sched[team] if dd < d][-k:]


def team_fits(Dt, PG, U, mech, gids):
    """F_home - F_away per game (None if Pregame has no teams)."""
    need, spec = set(), {}
    for g in gids:
        T = PG.teams(g)
        if T is None or g not in U.T:
            spec[g] = None; continue
        h, a, d = U.T[g]; side = []
        for team, players in ((h, T[0]), (a, T[1])):
            played = {Dt.pix[p] for p, _ in players if p in Dt.pix}
            us = defaultdict(float)
            for pg in U.recent(team, d):
                for u, sec in U.by.get((pg, team), []):
                    if set(u) <= played:
                        us[u] += sec
            side.append(us); need |= set(us)
        spec[g] = side
    need = sorted(need)
    val = dict(zip(need, mech.unit_net(np.array(need)) if need else []))
    out = {}
    for g, side in spec.items():
        if side is None:
            out[g] = None; continue
        f = [sum(val[u] * s for u, s in us.items()) / sum(us.values()) if us else 0.0 for us in side]
        out[g] = f[0] - f[1]
    return out


def score_pre(xv, yv, mv, xt):
    cal = LogisticRegression(C=1e4).fit(np.asarray(xv)[:, None], yv)
    c = np.polyfit(xv, mv, 1)
    return cal.predict_proba(np.asarray(xt)[:, None])[:, 1], np.polyval(c, xt)


def run(which, ss_a, ss_b):
    Dt = NPData(); Dk = se.load_darko_od()
    R = am.build(Dt.pix, files=FILES3); SE = ad.shooting_events(Dt.pix); U = Units(R); PG = Pregame(Dt)
    assert R['DAY'].max() < sp.dnum(nc.HOLDOUT)
    print('mechanism rows', len(R['H']), flush=True)
    for f, season, b0 in nc.blocks(which):
        t0 = time.time(); B = nc.Block(Dt, f, season, b0)
        Rt = np.load(nc.NEXT / 'duncan2_ratings' / f'{b0}.npz')
        assert (Rt['pids'] == np.array(Dt.pids)).all()
        Mv, Mt = Mech(Dt, R, SE, B.vcut), Mech(Dt, R, SE, B.cut)
        dv, dt = Mv.delta(Dt, B.vr), Mt.delta(Dt, B.tr)
        bv, bt = Dt.pred_rows(Rt['thv'], Rt['bv'], B.vr), Dt.pred_rows(Rt['th'], Rt['b'], B.tr)
        line = []
        for s in ss_a:
            r = B.score(Dt, bv + s * dv, bt + s * dt)
            nc.save_block(f'm1a_{s}', B, r, delta_sd=np.sqrt(np.average(dt ** 2, weights=Dt.W[B.tr])))
            line.append(f'a{s} {nc.ll(r["p"], B.yt).mean():.4f}')
        # pregame
        fv, ft = team_fits(Dt, PG, U, Mv, B.val), team_fits(Dt, PG, U, Mt, B.test)
        V = [(i, g) for i, g in enumerate(B.val) if fv[g] is not None]; T = [(i, g) for i, g in enumerate(B.test) if ft[g] is not None]
        iv, it = [i for i, _ in V], [i for i, _ in T]
        base_v = np.array([PG.ours(Rt['thv'], Rt['bv'], g) for _, g in V]); base_t = np.array([PG.ours(Rt['th'], Rt['b'], g) for _, g in T])
        dk_v = np.array([PG.darko(Dk, B.vcut_s, g) for _, g in V]); dk_t = np.array([PG.darko(Dk, b0, g) for _, g in T])
        Fv = np.array([fv[g] for _, g in V]); Ft = np.array([ft[g] for _, g in T])
        yv, mv = B.yv[iv], B.mv_final[iv]
        common = dict(gid=np.array([g for _, g in T]), win=B.yt[it], margin=B.mt_final[it], season=season)
        for name, xv, xt in [('m1b_ref', base_v, base_t), ('m1b_darko', dk_v, dk_t)] + \
                            [(f'm1b_{s}', base_v + s * Fv, base_t + s * Ft) for s in ss_b]:
            p, mh = score_pre(xv, yv, mv, xt)
            d = nc.NEXT / name; d.mkdir(parents=True, exist_ok=True)
            np.savez(d / f'{b0}.npz', p=p, mhat=mh, F=Ft, **common)
            line.append(f'{name} {nc.ll(p, B.yt[it]).mean():.4f}')
        print(season, b0, f'ref {nc.ll(np.load(nc.NEXT / "duncan2" / f"{b0}.npz")["p"], B.yt).mean():.4f}', ' '.join(line),
              f'pregame games {len(T)}/{len(B.test)}', f'{time.time() - t0:.0f}s', flush=True)


def tune_table():
    T = {}
    for s in SS:
        c = nc.compare(f'm1a_{s}', which='tune', darko=False)
        T[f'm1a_{s}'] = dict(log_loss=c['log_loss']['arm'], d_vs_duncan2=c['arm_minus_ref']['d_log_loss'], stint_r2=c['stint_r2']['arm'])
        c = nc.compare(f'm1b_{s}', ref='m1b_ref', which='tune', darko=False)
        T[f'm1b_{s}'] = dict(log_loss=c['log_loss']['arm'], d_vs_duncan2_pre=c['arm_minus_ref']['d_log_loss'], games=c['games'])
    return T


def freeze():
    assert not FROZEN.exists(), 'already frozen'
    T = tune_table()
    ch = {k: min(SS, key=lambda s: T[f'{k.lower()}_{s}']['log_loss']) for k in ('M1a', 'M1b')}
    nc.jdump(dict(protocol='DUNCAN_NEXT.md M1 (2e5eb53)', criterion='pooled calibrated game log loss, tuning blocks 2020-21 + 2021-22',
                  grid=SS, chosen_s=ch, tuning=T, mech_lams=am.LAM, ridge_lam=am.RIDGE_LAM, train_days=pa.TRAIN_DAYS), FROZEN)
    print(json.dumps(ch), json.dumps(T, indent=1))


def summary():
    Fz = json.load(open(FROZEN)); ch = Fz['chosen_s']; res = dict(frozen=ch)
    res['M1a'] = nc.compare(f"m1a_{ch['M1a']}", which='test')
    res['M1b'] = nc.compare(f"m1b_{ch['M1b']}", ref='m1b_ref', which='test', darko_dir='m1b_darko')
    res['M1b']['note'] = 'ref = duncan2 in the pregame harness; darko_cal entry = DARKO in the same pregame harness'
    res['M1b_ref_minus_darko_pre'] = nc.compare('m1b_ref', ref='m1b_darko', which='test', darko=False)['arm_minus_ref']
    res['delta_sd_test'] = float(np.mean([a['delta_sd'] for a in nc.load_arm(f"m1a_{ch['M1a']}", 'test')]))
    nc.jdump(res, nc.NEXT / 'm1_test.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'tune':
        run('tune', SS, SS)
    elif cmd == 'freeze':
        freeze()
    elif cmd == 'test':
        Fz = json.load(open(FROZEN))['chosen_s']
        run('test', [Fz['M1a']], [Fz['M1b']])
    else:
        summary()
