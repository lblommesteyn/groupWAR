"""Automated input checks for OFFBALL.md (no outcomes read; player-level checks use P1+P2 only, before 2026-03-23).
Checks: possession/team consistency, event timing, tracking freshness, plausible movement, pass sequences (holder
transitions), sampling rate (2.5 Hz), assignment uncertainty.     python offball_quality.py -> results/offball/quality.json
"""
import json, pickle
from collections import Counter, defaultdict
import numpy as np
from masked_paths import ROOT

OUT = ROOT / 'results/offball'; TEST = '2026-03-23'; VMAX = 35.0


def ok_cut(e):
    return e['team_ok'] and np.isfinite(e['space']) and e['vmax'] <= VMAX and e['cdef'] >= 0


def ok_help(e):
    return e['team_ok'] and e['vmax'] <= VMAX and not e['man_is_driver']


def pmean(rows, who, key, ok, min_n):
    d = defaultdict(list)
    for e in rows:
        if ok(e):
            d[e[who]].append(e[key])
    return {p: np.mean(v) for p, v in d.items() if len(v) >= min_n}


def r_common(a, b):
    c = sorted(set(a) & set(b))
    return (float(np.corrcoef([a[p] for p in c], [b[p] for p in c])[0, 1]), len(c)) if len(c) > 4 else (None, len(c))


def pass_sequences(gids):
    """Holder transitions in holes frames: same-team passes, implied ball speed, cross-team changes inside a possession."""
    HOOP = np.array([41.75, 0.0]); n = Counter(); speeds = []
    for gid in gids:
        d = np.load(ROOT / f'results/holes/{gid}.npz'); meta = d['meta']; pos = d['pos'].astype(float)
        k, t, h = meta[:, 0], meta[:, 1], meta[:, 2]; ids = meta[:, 5:15]
        last = None
        for i in range(len(t)):
            if h[i] == 0:
                continue
            if last is not None and k[last] == k[i] and h[last] != h[i] and t[i] - t[last] <= 2500:
                a = np.flatnonzero(ids[last] == h[last]); b = np.flatnonzero(ids[i] == h[i])
                if len(a) and len(b):
                    if a[0] < 5 and b[0] < 5:
                        n['same_team_transition'] += 1
                        dist = np.linalg.norm(pos[i, b[0]] - pos[last, a[0]]); sp = dist / max((t[i] - t[last]) / 1000, 0.2)
                        speeds.append(sp); n['pass_speed_over_70ftps'] += sp > 70
                    else:
                        n['holder_on_defense_inside_offense_possession'] += 1
                else:
                    n['holder_not_in_lineup'] += 1
            last = i
    sp = np.array(speeds)
    return dict(transitions=dict(n), implied_pass_speed_ftps_median=float(np.median(sp)), p99=float(np.percentile(sp, 99)))


def main():
    C = pickle.load(open(OUT / 'cuts.pkl', 'rb')); Hh = pickle.load(open(OUT / 'helps.pkl', 'rb'))
    C2 = pickle.load(open(OUT / 'cuts_step2.pkl', 'rb')); H2 = pickle.load(open(OUT / 'helps_step2.pkl', 'rb'))
    R = {}
    R['cuts'] = dict(n=len(C), team_consistent=float(np.mean([e['team_ok'] for e in C])),
                     response_frame_missing=float(np.mean([not np.isfinite(e['space']) for e in C])),
                     cutter_defender_unassigned=float(np.mean([e['cdef'] < 0 for e in C])),
                     implausible_speed_gt35=float(np.mean([e['vmax'] > VMAX for e in C])),
                     vmax_p99=float(np.percentile([e['vmax'] for e in C], 99)),
                     cutter_observed_all_frames=float(np.mean([max(e['pe_c']) <= .5 for e in C])),
                     defender_observed=float(np.nanmean([max(e['pe_d']) <= .5 for e in C if e['cdef'] >= 0])),
                     assign_conf_median=float(np.nanmedian([e['conf'] for e in C])),
                     assign_is_nearest=float(np.mean([e['assign_is_nearest'] for e in C])),
                     fed_share=float(np.mean([e['fed'] for e in C])),
                     eligible=sum(ok_cut(e) for e in C))
    drives = {e['drive']: e for e in Hh}
    R['helps'] = dict(rows=len(Hh), drives=len(drives), team_consistent=float(np.mean([e['team_ok'] for e in Hh])),
                      helper_assigned_to_driver=float(np.mean([e['man_is_driver'] for e in Hh])),
                      implausible_speed_gt35=float(np.mean([e['vmax'] > VMAX for e in Hh])),
                      drive_duration_median_s=float(np.median([e['dur'] for e in drives.values()])),
                      observed_driver_and_helper=float(np.mean([max(e['pe_h'] + e['pe_j']) <= .5 for e in Hh])),
                      assign_conf_median=float(np.median([e['conf'] for e in Hh])), assign_is_nearest=float(np.mean([e['assign_is_nearest'] for e in Hh])),
                      eligible=sum(ok_help(e) for e in Hh))
    gids = sorted({e['gid'] for e in C})
    R['pass_sequences_sample'] = pass_sequences(gids[::20])
    # sampling: event matching and player-level means at 2.5 Hz (dev only)
    idx = defaultdict(list)
    for e in C2:
        idx[(e['gid'], e['cutter'])].append(e['t'])
    R['sampling_cuts'] = dict(n_5hz=len(C), n_2p5hz=len(C2),
                              found_at_2p5hz=float(np.mean([any(abs(x - e['t']) <= 600 for x in idx.get((e['gid'], e['cutter']), [])) for e in C])))
    dv = lambda rows: [e for e in rows if e['date'] < TEST]
    a, b = pmean(dv(C), 'cutter', 'space', ok_cut, 30), pmean(dv(C2), 'cutter', 'space', ok_cut, 30)
    R['sampling_cuts']['player_mean_space_r'] = r_common(a, b)
    hi = defaultdict(list)
    for e in H2:
        hi[e['gid']].append(e['t'])
    R['sampling_helps'] = dict(drives_5hz=len(drives), drives_2p5hz=len({e['drive'] for e in H2}),
                               found_at_2p5hz=float(np.mean([any(abs(x - e['t']) <= 600 for x in hi.get(e['gid'], [])) for e in drives.values()])))
    a, b = pmean(dv(Hh), 'helper', 'collapse', ok_help, 50), pmean(dv(H2), 'helper', 'collapse', ok_help, 50)
    R['sampling_helps']['player_mean_collapse_r'] = r_common(a, b)
    # assignment uncertainty (dev): high-confidence-only and nearest-attacker definitions
    R['assignment_sensitivity'] = dict(
        help_conf_ge_0_6_vs_all=r_common(pmean(dv(Hh), 'helper', 'collapse', ok_help, 50),
                                         pmean(dv(Hh), 'helper', 'collapse', lambda e: ok_help(e) and e['conf'] >= .6, 50)),
        help_nearest_assignment_vs_all=r_common(pmean(dv(Hh), 'helper', 'collapse', ok_help, 50),
                                                pmean(dv(Hh), 'helper', 'collapse', lambda e: ok_help(e) and e['assign_is_nearest'], 50)),
        cut_conf_ge_0_6_vs_all=r_common(pmean(dv(C), 'cutter', 'space', ok_cut, 30),
                                        pmean(dv(C), 'cutter', 'space', lambda e: ok_cut(e) and e['conf'] >= .6, 30)),
        cut_defender_differs_if_nearest=float(np.mean([e['cdef'] != e['cdef_near'] for e in C if e['cdef'] >= 0])))
    R['freshness_sensitivity'] = dict(
        cut_observed_only_vs_all=r_common(pmean(dv(C), 'cutter', 'space', ok_cut, 30),
                                          pmean(dv(C), 'cutter', 'space', lambda e: ok_cut(e) and max(e['pe_c']) <= .5, 30)),
        help_observed_only_vs_all=r_common(pmean(dv(Hh), 'helper', 'collapse', ok_help, 50),
                                           pmean(dv(Hh), 'helper', 'collapse', lambda e: ok_help(e) and max(e['pe_h'] + e['pe_j']) <= .5, 50)))
    json.dump(R, open(OUT / 'quality.json', 'w'), indent=1, default=float)
    print(json.dumps(R, indent=1, default=float))


if __name__ == '__main__':
    main()
