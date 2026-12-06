"""Referee crews from ESPN's public JSON (scoreboard per date + game summary), for the stint-set dates.
Output: results/causal/officials_espn.jsonl {date, home, away, officials}. 4 parallel requests; resumable.  (Mac)"""
import json, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).parent / 'results/causal'
OUT = ROOT / 'officials_espn.jsonl'
UA = {'User-Agent': 'research-script/1.0'}


def get(url):
    for k in range(4):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30))
        except Exception:
            time.sleep(5 * (k + 1))
    return None


done = {json.loads(l)['espn_id'] for l in OUT.open()} if OUT.exists() else set()
f = OUT.open('a')
from concurrent.futures import ThreadPoolExecutor


def one(d, e):
    t = {x['homeAway']: x['team']['abbreviation'] for x in e['competitions'][0]['competitors']}
    s = get(f'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={e["id"]}'); time.sleep(1)
    o = [x.get('displayName') for x in (s or {}).get('gameInfo', {}).get('officials', [])]
    return dict(espn_id=e['id'], date=d, home=t.get('home'), away=t.get('away'), officials=o)


ex = ThreadPoolExecutor(4)
for d in json.load(open(ROOT / 'dates.json')):
    sb = get(f'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d.replace("-", "")}&limit=50')
    evs = [e for e in (sb or {}).get('events', []) if e['id'] not in done]
    for r in ex.map(lambda e: one(d, e), evs):
        f.write(json.dumps(r) + '\n'); f.flush(); done.add(r['espn_id'])
    print(d, len(done), flush=True)
