"""Referee crews per game (BoxScoreSummaryV2 Officials) for the fixed 2020-26 stint games -> results/causal/officials.json.
Resumable; 0.6 s pause between calls.   python fetch_officials.py   (PC)"""
import json, pickle, time
from pathlib import Path

from nba_api.stats.endpoints import boxscoresummaryv2 as b

ROOT = Path(__file__).parent
OUT = ROOT / 'results/causal/officials.json'
gids = []
for f in ('ms2_stints.pkl', 'ms2_stints_2325.pkl', 'ms2_stints_2526.pkl'):
    gids += list(pickle.load(open(ROOT / 'results/latent' / f, 'rb'))['games'])
D = json.load(open(OUT)) if OUT.exists() else {}
for i, g in enumerate(sorted(set(gids))):
    if g in D:
        continue
    for tries in range(4):
        try:
            o = b.BoxScoreSummaryV2(game_id=g, timeout=30).get_normalized_dict().get('Officials') or []
            D[g] = [x['OFFICIAL_ID'] for x in o]; break
        except Exception as e:
            print('retry', g, e, flush=True); time.sleep(10 * (tries + 1))
    time.sleep(0.6)
    if i % 200 == 0:
        json.dump(D, open(OUT, 'w')); print(i, len(D), flush=True)
json.dump(D, open(OUT, 'w')); print('done', len(D), flush=True)
