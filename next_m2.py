"""DUNCAN_NEXT.md M2: role-scaled shrinkage. Per-player ridge penalty lam_i = 3000 exp(-a z_i) (same for the player's
offense and defense columns), implemented by column scaling (next_common.ridge_scaled, same lsqr solver), on top of
duncan2 (half luck target, SPM prior, 0.5 mover pull).
  M2m  z = standardised log1p(decayed minutes)                       (box_features at the cutoff, point-in-time)
  M2u  z = mean(standardised log1p(decayed minutes), standardised usage per 36 = FGA + 0.44 FTA + TOV)
Standardisation over players with > 50 decayed minutes (the SPM prior's set), unweighted; z clipped to [-3, 3].
a in {0.25, 0.5, 1.0} per arm, chosen by pooled calibrated game log loss on the tuning blocks.
Diagnostic: star bias = mean(ours net - DARKO net) over the 50 players with the most decayed minutes at b0
(ours net = theta_o - theta_d, DARKO net = o_dpm + d_dpm, both points per 100), averaged over blocks.
  python next_m2.py tune | freeze | test | summary      (PC for tune/test)
"""
import json, sys, time
import numpy as np
import ms_spm as sp
import ms_stint_eval as se
import next_common as nc

AS = [0.25, 0.5, 1.0]
VARIANTS = ['m', 'u']
FROZEN = nc.NEXT / 'm2_frozen.json'


def zscore(Dt, cut, variant):
    F, mins = Dt.box_features(cut); ok = mins > 50
    st = lambda v: (v - v[ok].mean()) / (v[ok].std() + 1e-12)
    zm = st(np.log1p(mins))
    if variant == 'm':
        z = zm
    else:
        use = F[:, sp.BOX.index('fga')] + 0.44 * F[:, sp.BOX.index('fta')] + F[:, sp.BOX.index('tov')]
        z = (zm + st(use)) / 2
    return np.clip(z, -3, 3), mins


def scale_of(z, a):
    s = np.exp(a * z / 2)            # lam_i = LAM / s_i^2 = LAM exp(-a z_i)
    return np.r_[s, s]


def star_bias(Dt, Dk, th, mins, asof):
    top = np.argsort(-mins)[:50]; o, d = se.darko_vec(Dk, Dt.pids, asof)
    return float(np.mean((th[:Dt.n] - th[Dt.n:])[top] - (o + d)[top]))


def run(which, configs):
    Dt = nc.NData(); Dk = se.load_darko_od()
    for f, season, b0 in nc.blocks(which):
        t0 = time.time(); B = nc.Block(Dt, f, season, b0)
        R = np.load(nc.NEXT / 'duncan2_ratings' / f'{b0}.npz')
        _, mins_t = zscore(Dt, B.cut, 'm')
        line = [f'ref ll {nc.ll(np.load(nc.NEXT / "duncan2" / f"{b0}.npz")["p"], B.yt).mean():.4f}']
        for variant, a in configs:
            zv, _ = zscore(Dt, B.vcut, variant); zt, _ = zscore(Dt, B.cut, variant)
            thv, bv, _, _, _ = nc.duncan2(Dt, B.vcut, B.vr, scale_of(zv, a))
            th, b, _, _, _ = nc.duncan2(Dt, B.cut, B.tr, scale_of(zt, a))
            r = B.score(Dt, Dt.pred_rows(thv, bv, B.vr), Dt.pred_rows(th, b, B.tr))
            nc.save_block(f'm2{variant}_{a}', B, r, star_bias=star_bias(Dt, Dk, th, mins_t, b0),
                          star_bias_ref=star_bias(Dt, Dk, R['th'], mins_t, b0))
            line.append(f'{variant}{a} {nc.ll(r["p"], B.yt).mean():.4f}')
        print(season, b0, ' '.join(line), f'{time.time() - t0:.0f}s', flush=True)


def tune_table():
    out = {}
    for v in VARIANTS:
        for a in AS:
            c = nc.compare(f'm2{v}_{a}', which='tune', darko=False)
            out[f'm2{v}_{a}'] = dict(log_loss=c['log_loss']['arm'], ref_log_loss=c['log_loss']['ref'],
                                     d_log_loss=c['arm_minus_ref']['d_log_loss'], stint_r2=c['stint_r2']['arm'])
    return out


def freeze():
    assert not FROZEN.exists(), 'already frozen'
    T = tune_table()
    chosen = {f'M2{v}': min(AS, key=lambda a: T[f'm2{v}_{a}']['log_loss']) for v in VARIANTS}
    nc.jdump(dict(protocol='DUNCAN_NEXT.md M2 (2e5eb53)', criterion='pooled calibrated game log loss, tuning blocks 2020-21 + 2021-22',
                  grid=AS, chosen_a=chosen, tuning=T, lam=nc.LAM, k_mv=nc.K_MV, z_clip=3), FROZEN)
    print(json.dumps(chosen))


def summary():
    Fz = json.load(open(FROZEN)); res = dict(frozen=Fz['chosen_a'])
    for v in VARIANTS:
        a = Fz['chosen_a'][f'M2{v}']; arm = f'm2{v}_{a}'
        c = nc.compare(arm, which='test')
        A = nc.load_arm(arm, 'test')
        c['star_bias'] = dict(before=float(np.mean([x['star_bias_ref'] for x in A])), after=float(np.mean([x['star_bias'] for x in A])))
        c['star_bias_tune_blocks'] = dict(before=float(np.mean([x['star_bias_ref'] for x in nc.load_arm(arm, 'tune')])),
                                          after=float(np.mean([x['star_bias'] for x in nc.load_arm(arm, 'tune')])))
        res[f'M2{v}'] = c
    nc.jdump(res, nc.NEXT / 'm2_test.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'tune':
        run('tune', [(v, a) for v in VARIANTS for a in AS])
    elif cmd == 'freeze':
        freeze()
    elif cmd == 'test':
        Fz = json.load(open(FROZEN))
        run('test', [(v, Fz['chosen_a'][f'M2{v}']) for v in VARIANTS])
    else:
        summary()
