"""Input-quality report for screen navigation (SCREEN_NAV.md section 2). No outcomes are read.
Player-level sensitivity checks use only the development periods P1+P2 (before 2026-03-23), never the test period.
  python screen_nav_quality.py  -> results/screen_nav/quality.json
"""
import json, pickle
from collections import Counter, defaultdict
import numpy as np
from masked_paths import ROOT

OUT = ROOT / 'results/screen_nav'
TEST_START = '2026-03-23'


def eligible(e, resp='gap08', held='held08'):
    return (e['gid'].startswith('00225') and not e['ds_takes'] and e[held] and np.isfinite(e[resp]))


def fresh(e):
    return max(e['pe_t0'][0], e['pe_t0'][1], e['pe_08'][0], e['pe_08'][1]) <= 0.5


def pmeans(E, key='gap08', filt=lambda e: True, min_n=30):
    by = defaultdict(list)
    for e in E:
        if filt(e):
            by[e['dh']].append(e[key])
    return {p: (np.mean(v), len(v)) for p, v in by.items() if len(v) >= min_n}


def corr_common(a, b):
    c = sorted(set(a) & set(b))
    if len(c) < 5:
        return None, len(c)
    return float(np.corrcoef([a[p][0] for p in c], [b[p][0] for p in c])[0, 1]), len(c)


def main():
    E = pickle.load(open(OUT / 'events.pkl', 'rb')); E2 = pickle.load(open(OUT / 'events_step2.pkl', 'rb'))
    R = {}
    reg = [e for e in E if e['gid'].startswith('00225')]
    R['screens'] = dict(all=len(E), regular_season=len(reg), playoffs_playin=len(E) - len(reg),
                        games=len({e['gid'] for e in E}), date_range=[min(e['date'] for e in E), max(e['date'] for e in E)])
    R['coverage_mix_regular'] = dict(Counter(e['cov'] for e in reg))
    # eligibility funnel
    f = dict(regular=len(reg))
    a = [e for e in reg if not e['ds_takes']]; f['not_ds_switch'] = len(a)
    b = [e for e in a if e['held08'] and np.isfinite(e['gap08'])]; f['response_frame_with_ball'] = len(b)
    c = [e for e in b if fresh(e)]; f['H_and_DH_observed_t0_and_response'] = len(c)
    R['eligibility_funnel'] = f
    # missingness of the response
    m = Counter()
    for e in a:
        if not np.isfinite(e['gap08']):
            m['no frame at t0+0.8 s in the same run (possession end / gap / out of half-court)'] += 1
        elif not e['held08']:
            m['handler no longer holds the ball at t0+0.8 s'] += 1
    R['response_missing'] = {k: dict(n=v, share=v / len(a)) for k, v in m.items()}
    # coordinate freshness
    pe = lambda key, j: np.array([e[key][j] for e in b if np.isfinite(e[key][j])])
    R['freshness'] = {f'{who}@{when}': dict(observed_share=float((pe(key, j) <= 0.5).mean()), p90_pe_ft=float(np.percentile(pe(key, j), 90)),
                                             max_pe_ft=float(pe(key, j).max()))
                      for who, j in (('H', 0), ('DH', 1), ('S', 2), ('DS', 3)) for when, key in (('pre', 'pe_pre'), ('t0', 'pe_t0'), ('t0+0.8', 'pe_08'))}
    # defender assignment
    conf = np.array([e['conf_dh'] for e in b])
    R['assignment'] = dict(dh_conf_median=float(np.median(conf)), dh_conf_below_0_6=float((conf < .6).mean()),
                           dh_is_nearest_defender_at_t0=float(np.mean([e['dh_nearest'] for e in b])),
                           pre_gap_ft_median=float(np.median([e['gap0'] for e in b])),
                           pre_gap_over_10ft=float(np.mean([e['gap0'] > 10 for e in b])))
    # possession boundary
    R['possession_boundary'] = dict(screen_within_1s_of_halfcourt_possession_start=float(np.mean([e['sec_in_poss'] < 1 for e in b])),
                                    shot_clock_missing=float(np.mean([e['shot_clock'] < 0 for e in b])),
                                    shot_clock_under_4s=float(np.mean([0 <= e['shot_clock'] < 4 for e in b])))
    # source-side quality flags at sampled frames
    Q = pickle.load(open(OUT / 'archive_quality.pkl', 'rb'))
    qs = [q for g in Q.values() for q in g.values()]
    R['archive_quality_sample'] = dict(games=len(Q), frames=len(qs),
                                       source_interpolated=float(np.mean([q['si'] is True for q in qs])),
                                       source_interpolated_unknown=float(np.mean([q['si'] is None for q in qs])),
                                       clock_interpolated=float(np.mean([q['ci'] is True for q in qs])),
                                       all_ten_and_ball_observed=float(np.mean([q['all10'] is True for q in qs])),
                                       observed_players_median=float(np.median([q['obs'] for q in qs if q['obs'] is not None])))
    # sampling-rate sensitivity: 2.5 Hz detection vs 5 Hz
    idx = defaultdict(list)
    for e in E2:
        idx[(e['gid'], e['k'], e['handler'], e['screener'])].append(e)
    hit, cov_same, pairs = 0, 0, []
    for e in reg:
        cand = [x for x in idx.get((e['gid'], e['k'], e['handler'], e['screener']), []) if abs(x['t'] - e['t']) <= 600]
        if cand:
            x = min(cand, key=lambda x: abs(x['t'] - e['t'])); hit += 1; cov_same += x['cov'] == e['cov']
            if eligible(e) and eligible(x):
                pairs.append((e['gap08'], x['gap08'], e['dh'] == x['dh']))
    reg2 = [e for e in E2 if e['gid'].startswith('00225')]
    pr = np.array([(p[0], p[1]) for p in pairs])
    R['sampling_2p5hz'] = dict(screens_5hz=len(reg), screens_2p5hz=len(reg2), share_5hz_found_at_2p5hz=hit / len(reg),
                               coverage_label_same_when_found=cov_same / max(hit, 1),
                               same_dh_when_both_eligible=float(np.mean([p[2] for p in pairs])),
                               gap08_r_matched=float(np.corrcoef(pr[:, 0], pr[:, 1])[0, 1]),
                               gap08_mean_abs_diff_ft=float(np.mean(np.abs(pr[:, 0] - pr[:, 1]))))
    # player-level sensitivity (development periods only)
    dev = [e for e in reg if e['date'] < TEST_START]
    dev2 = [e for e in reg2 if e['date'] < TEST_START]
    base = pmeans(dev, filt=eligible)
    R['player_sensitivity_dev'] = dict(
        players_with_30=len(base),
        fresh_only_vs_all=corr_common(base, pmeans(dev, filt=lambda e: eligible(e) and fresh(e)))[0],
        hz2p5_vs_5hz=corr_common(base, pmeans(dev2, filt=eligible))[0],
        gap06_vs_gap08=corr_common(pmeans(dev, 'gap06', lambda e: eligible(e, 'gap06', 'held06')), base)[0],
        gap10_vs_gap08=corr_common(pmeans(dev, 'gap10', lambda e: eligible(e, 'gap10', 'held10')), base)[0],
        conf_ge_0_6_vs_all=corr_common(base, pmeans(dev, filt=lambda e: eligible(e) and e['conf_dh'] >= .6))[0])
    R['response_distribution_dev'] = dict(gap08_median=float(np.median([e['gap08'] for e in dev if eligible(e)])),
                                          gap08_p10_p90=[float(np.percentile([e['gap08'] for e in dev if eligible(e)], q)) for q in (10, 90)],
                                          beaten08_share=float(np.mean([e['beaten08'] for e in dev if eligible(e)])))
    json.dump(R, open(OUT / 'quality.json', 'w'), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == '__main__':
    main()
