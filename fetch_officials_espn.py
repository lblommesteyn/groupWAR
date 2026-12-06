"""Referee crews from ESPN's public JSON (scoreboard per date + game summary), for the stint-set dates.
Output: results/causal/officials_espn.jsonl {date, home, away, officials}. 1 request/s; resumable.  (Mac)"""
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
for d in json.load(open(ROOT / 'dates.json')):
    sb = get(f'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d.replace("-", "")}&limit=50'); time.sleep(1)
    for e in (sb or {}).get('events', []):
        if e['id'] in done:
            continue
        t = {x['homeAway']: x['team']['abbreviation'] for x in e['competitions'][0]['competitors']}
        s = get(f'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={e["id"]}'); time.sleep(1)
        o = [x.get('displayName') for x in (s or {}).get('gameInfo', {}).get('officials', [])]
        f.write(json.dumps(dict(espn_id=e['id'], date=d, home=t.get('home'), away=t.get('away'), officials=o)) + '\n'); f.flush()
        done.add(e['id'])
    print(d, len(done), flush=True)
