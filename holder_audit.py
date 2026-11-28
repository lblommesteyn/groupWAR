"""Audit of defender "holder" frames in holes.py possessions and their downstream effects (HOLDER_AUDIT section of
OFFBALL_NEXT.md). Automated only.
  python holder_audit.py spells      classify every defender-holder spell (regular season)
  python holder_audit.py downstream  compare events built with raw vs cleaned holder (and causal inputs)
Outputs results/holder_audit/{spells,downstream}.json
"""
import json, pickle, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from masked_paths import ROOT
import holder_fix as hf

OUT = ROOT / 'results/holder_audit'


def game_spells(gid):
    d = np.load(ROOT / f'results/holes/{gid}.npz'); meta = d['meta']; pos = d['pos'].astype(float); ball = d['ball'].astype(float)
    h = meta[:, 2]; off = meta[:, 5:10]; de = meta[:, 10:15]
    S = hf.spells(meta); rows = []
    for s in S:
        i = s['a']; j = int(np.flatnonzero(de[i] == h[i])[0])
        db = np.linalg.norm(pos[i, 5 + j] - ball[i]); da = np.linalg.norm(pos[i, :5] - ball[i], axis=1)
        rows.append(dict(ms=s['ms'], resumes=s['next'] is not None, same_attacker=s['same_attacker'],
                         def_ball_ft=float(db), att_ball_ft=float(da.min()), attacker_within_3_5=bool(da.min() < 3.5)))
    n_frames = len(meta); n_def = int(((de == h[:, None]).any(1) & (h != 0)).sum())
    n_off = int((off == h[:, None]).any(1).sum())
    return gid, rows, n_frames, n_def, n_off


def spells_report():
    gids = sorted(p.stem for p in (ROOT / 'results/holes').glob('00225*.npz'))
    R = []; nf = nd = no = 0
    with ProcessPoolExecutor(8) as ex:
        for gid, rows, a, b, c in ex.map(game_spells, gids, chunksize=8):
            R += rows; nf += a; nd += b; no += c
    ms = np.array([r['ms'] for r in R])
    cls = Counter()
    for r in R:
        if not r['resumes']:
            cls['ends offense holding (possession-ending: steal/deflection kept)'] += 1
        elif r['ms'] >= hf.MAX_SPELL_MS:
            cls['>= 1 s, offense regains (kept; ambiguous)'] += 1
        elif r['same_attacker']:
            cls['< 1 s, same attacker before and after (relabelled to him)'] += 1
        else:
            cls['< 1 s, different attacker after (relabelled to no holder: pass / loose ball)'] += 1
    out = dict(games=len(gids), frames=nf, frames_with_offense_holder=no / nf, frames_with_defender_holder=nd / nf,
               spells=len(R), spell_ms_median=float(np.median(ms)), spell_ms_p90=float(np.percentile(ms, 90)),
               classes={k: dict(n=v, share=v / len(R)) for k, v in cls.items()},
               attacker_also_within_3_5ft=float(np.mean([r['attacker_within_3_5'] for r in R])),
               short_resumed_attacker_within_3_5ft=float(np.mean([r['attacker_within_3_5'] for r in R if r['resumes'] and r['ms'] < hf.MAX_SPELL_MS])),
               defender_to_ball_ft_median=float(np.median([r['def_ball_ft'] for r in R])))
    OUT.mkdir(parents=True, exist_ok=True); json.dump(out, open(OUT / 'spells.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


def downstream():
    """Raw vs cleaned holder (and cleaned + causal) for the holder-dependent event sets. Dev window only for players."""
    from offball_quality import ok_cut, ok_help
    dev = lambda e: e['gid'].startswith('00225') and e['date'] < '2026-03-23'
    load = lambda f: pickle.load(open(f, 'rb'))
    S0, S1 = load(ROOT / 'results/screen_nav/events.pkl'), load(ROOT / 'results/screen_nav/events_clean.pkl')
    C0, C1 = load(ROOT / 'results/offball/cuts.pkl'), load(ROOT / 'results/offball/cuts_clean.pkl')
    H0, H1, H2 = (load(ROOT / f'results/offball/helps{s}.pkl') for s in ('', '_clean', '_clean_causal'))
    def match(a, b, key, tol=600):
        idx = defaultdict(list)
        for e in b:
            idx[tuple(e[x] for x in key)].append(e['t'])
        return float(np.mean([any(abs(t - e['t']) <= tol for t in idx.get(tuple(e[x] for x in key), [])) for e in a]))
    def pm(rows, who, key, ok, mn):
        d = defaultdict(list)
        for e in rows:
            if dev(e) and ok(e):
                d[e[who]].append(e[key])
        return {p: np.mean(v) for p, v in d.items() if len(v) >= mn}
    def rc(a, b):
        c = sorted(set(a) & set(b)); return dict(r=float(np.corrcoef([a[p] for p in c], [b[p] for p in c])[0, 1]), n=len(c))
    reg = lambda rows: [e for e in rows if e['gid'].startswith('00225')]
    nav_ok = lambda e: not e['ds_takes'] and e['held08'] and np.isfinite(e['gap08'])
    drives = lambda rows: len({e['drive'] for e in rows})
    R = dict(
        screens=dict(raw=len(reg(S0)), clean=len(reg(S1)), raw_found_in_clean=match(reg(S0), reg(S1), ('gid', 'handler', 'screener')),
                     clean_found_in_raw=match(reg(S1), reg(S0), ('gid', 'handler', 'screener')),
                     nav_eligible=[sum(map(nav_ok, reg(S0))), sum(map(nav_ok, reg(S1)))],
                     player_mean_gap_r=rc(pm(S0, 'dh', 'gap08', nav_ok, 30), pm(S1, 'dh', 'gap08', nav_ok, 30))),
        cuts=dict(raw=len(C0), clean=len(C1), raw_found_in_clean=match(C0, C1, ('gid', 'cutter')), clean_found_in_raw=match(C1, C0, ('gid', 'cutter')),
                  player_mean_space_r=rc(pm(C0, 'cutter', 'space', ok_cut, 30), pm(C1, 'cutter', 'space', ok_cut, 30))),
        drives=dict(raw=drives(H0), clean=drives(H1), clean_causal=drives(H2),
                    raw_found_in_clean=match(list({e['drive']: e for e in H0}.values()), list({e['drive']: e for e in H1}.values()), ('gid', 'driver')),
                    clean_found_in_raw=match(list({e['drive']: e for e in H1}.values()), list({e['drive']: e for e in H0}.values()), ('gid', 'driver')),
                    player_mean_collapse_r_raw_vs_clean=rc(pm(H0, 'helper', 'collapse', ok_help, 50), pm(H1, 'helper', 'collapse', ok_help, 50)),
                    player_mean_collapse_r_clean_vs_causal=rc(pm(H1, 'helper', 'collapse', ok_help, 50), pm(H2, 'helper', 'collapse', ok_help, 50))))
    # causal inputs: how much do the decision-time predictors and the assignment change (matched help rows)
    idx = {(e['gid'], e['t'], e['helper']): e for e in H2}
    pairs = [(e, idx[(e['gid'], e['t'], e['helper'])]) for e in H1 if (e['gid'], e['t'], e['helper']) in idx]
    R['causal_vs_smoothed'] = dict(matched_rows=len(pairs), share_of_clean=len(pairs) / len(H1),
                                   same_assigned_man=float(np.mean([a['man'] == b['man'] for a, b in pairs])),
                                   drv_speed_r=float(np.corrcoef(*np.array([(a['drv_speed'], b['drv_speed']) for a, b in pairs if np.isfinite(b['drv_speed'])]).T)[0, 1]),
                                   drv_speed_missing_causal=float(np.mean([not np.isfinite(b['drv_speed']) for _, b in pairs])),
                                   drv_speed_mean=[float(np.mean([a['drv_speed'] for a, b in pairs if np.isfinite(b['drv_speed'])])), float(np.nanmean([b['drv_speed'] for _, b in pairs]))],
                                   man_gap_r=float(np.corrcoef([a['man_gap'] for a, b in pairs], [b['man_gap'] for a, b in pairs])[0, 1]),
                                   assign_conf_median=[float(np.median([a['conf'] for a, _ in pairs])), float(np.median([b['conf'] for _, b in pairs]))])
    json.dump(R, open(OUT / 'downstream.json', 'w'), indent=1, default=float)
    print(json.dumps(R, indent=1, default=float))


if __name__ == '__main__':
    spells_report() if sys.argv[1] == 'spells' else downstream()
