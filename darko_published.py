"""Rebuild as-published DARKO values from archived darko.app pages (DARKO_HISTORY.md, as-published rescore protocol).
For each ms_bench 2025-26 block start b0 with archive coverage: every snapshot captured in [b0 - 10 days, b0];
per page keep the rows dated in the 2025-26 season (for the stability check) and the latest row before b0.
Polite: one request per 1.5 s, retries with backoff, raw (id_) pages, cached CDX index.
  python darko_published.py   ->  results/benchmarks/darko_published.json   (resumable)
"""
import json, re, time, urllib.request
from datetime import date, timedelta
from masked_paths import ROOT

K = 10
B0 = ['2026-03-20', '2026-04-19', '2026-05-19']
OUTF = ROOT / 'results/benchmarks/darko_published.json'
H = json.load(open(ROOT / 'results/benchmarks/darko_history.json'))
cdx = json.load(open(ROOT / 'results/benchmarks/darko_wayback_cdx.json'))


def rows_from(html):  # same parser as darko_wayback.py
    i = html.find('historyRows:[')
    if i < 0:
        return None
    j = i + len('historyRows:'); depth = 0
    for k in range(j, len(html)):
        depth += html[k] == '['; depth -= html[k] == ']'
        if depth == 0:
            break
    s = html[j:k + 1]
    s = re.sub(r'([{,])([A-Za-z_][A-Za-z_0-9]*):', r'\1"\2":', s)
    s = re.sub(r'([:\[,])(-?)\.(\d)', r'\g<1>\g<2>0.\3', s)
    m = re.search(r',([A-Za-z_]\w*)\]$', s); rows = json.loads(re.sub(r',[A-Za-z_]\w*\]$', ']', s))
    if m:
        v = m.group(1); get = lambda f: re.search(rf'\b{v}\.{f}=("?)([^,;"]*)\1[,;]', html)
        dt, dp, fg = get('date'), get('dpm'), get('future_game')
        if dt and dp:
            rows.append(dict(date=dt.group(2), dpm=float(re.sub(r'^(-?)\.', r'\g<1>0.', dp.group(2))), future_game=int(fg.group(2)) if fg else 0))
    return rows


want = {}
for b0 in B0:
    lo = (date.fromisoformat(b0) - timedelta(days=K)).strftime('%Y%m%d'); hi = b0.replace('-', '')
    for ts, u in cdx:
        pid = u.rstrip('/').split('/')[-1]
        if pid in H and lo <= ts[:8] <= hi:
            want[(ts, pid)] = True
out = json.load(open(OUTF)) if OUTF.exists() else {}
todo = [k for k in sorted(want) if f'{k[0]}_{k[1]}' not in out]
print(len(want), 'snapshots wanted,', len(todo), 'to fetch', flush=True)
for n, (ts, pid) in enumerate(todo):
    url = f'https://web.archive.org/web/{ts}id_/https://www.darko.app/player/{pid}'
    html = None
    for attempt in range(4):
        try:
            html = urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'court-model research (archive comparison)'}), timeout=60).read().decode('utf8', 'replace')
            break
        except Exception as e:
            print(ts, pid, 'fetch failed', type(e).__name__, attempt, flush=True); time.sleep(15 * (attempt + 1))
    time.sleep(1.5)
    rec = dict(ts=ts, pid=pid, status='fetch_failed')
    if html is not None:
        try:
            R = rows_from(html)
            if not R:
                rec['status'] = 'no_rows'
            else:
                R = [r for r in R if r.get('dpm') is not None and not r.get('future_game') and '2025-10-01' <= r['date'] <= f'{ts[:4]}-{ts[4:6]}-{ts[6:8]}']
                rec.update(status='ok', rows=[[r['date'], r['dpm']] for r in sorted(R, key=lambda r: r['date'])])
        except Exception as e:
            rec['status'] = 'parse_failed'
    out[f'{ts}_{pid}'] = rec
    if n % 25 == 0 or n == len(todo) - 1:
        json.dump(out, open(OUTF, 'w')); print(n, ts, pid, rec['status'], flush=True)
json.dump(out, open(OUTF, 'w'))
from collections import Counter
print('done', Counter(r['status'] for r in out.values()))
