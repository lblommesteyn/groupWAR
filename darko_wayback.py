"""Was DARKO's history published at the time, or recomputed later? (AUDIT D10 / I6)

Independent record: Internet Archive snapshots of darko.app player pages (Mar-Nov 2026), each embedding that day's
full history (historyRows). Compared with our copy (results/benchmarks/darko_history.json, downloaded 2026-11-23):
  1. same-date agreement: every past game row present in both (date <= snapshot date, not a future game);
  2. as-published row: the snapshot's latest past row (what DARKO showed that day) vs our copy for that date.
If DARKO recomputes its history, rows before the snapshot will differ between the snapshot and our later copy.
Question and metrics written before fetching any snapshot. Polite fetching: one request per 1.5 s, raw (id_) pages.
  python darko_wayback.py [n_snapshots=80] [months e.g. 202603,202604]  ->  results/benchmarks/darko_wayback.json
"""
import json, re, sys, time, urllib.request
from collections import defaultdict
import numpy as np
from masked_paths import ROOT

N = int(sys.argv[1]) if len(sys.argv) > 1 else 80
H = json.load(open(ROOT / 'results/benchmarks/darko_history.json'))
CDX = ROOT / 'results/benchmarks/darko_wayback_cdx.json'
if CDX.exists():
    cdx = json.load(open(CDX))
else:
    cdx = [r[:2] for r in json.load(urllib.request.urlopen(
        'https://web.archive.org/cdx/search/cdx?url=darko.app/player/*&output=json&fl=timestamp,original&filter=statuscode:200', timeout=60))[1:]]
    json.dump(cdx, open(CDX, 'w'))
snaps = [(ts, u.rstrip('/').split('/')[-1]) for ts, u in cdx if u.rstrip('/').split('/')[-1] in H]
MONTHS = sys.argv[2].split(',') if len(sys.argv) > 2 else None
if MONTHS:
    snaps = [x for x in snaps if x[0][:6] in MONTHS]
by_month = defaultdict(list)
for s in snaps:
    by_month[s[0][:6]].append(s)
rng = np.random.default_rng(0); pick = []
months = sorted(by_month); per = max(1, N // len(months))
for m in months:
    v = by_month[m]; pick += [v[i] for i in rng.choice(len(v), min(per, len(v)), replace=False)]
print(len(snaps), 'usable snapshots;', len(pick), 'sampled over', months, flush=True)


def rows_from(html):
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
    # older pages (Mar-May 2026) end the array with a variable holding today's row (assigned as a.date=..., a.dpm=...)
    m = re.search(r',([A-Za-z_]\w*)\]$', s); rows = json.loads(re.sub(r',[A-Za-z_]\w*\]$', ']', s))
    if m:
        v = m.group(1); get = lambda f: re.search(rf'\b{v}\.{f}=("?)([^,;"]*)\1[,;]', html)
        dt, dp, fg = get('date'), get('dpm'), get('future_game')
        if dt and dp:
            rows.append(dict(date=dt.group(2), dpm=float(re.sub(r'^(-?)\.', r'\g<1>0.', dp.group(2))), future_game=int(fg.group(2)) if fg else 0))
    return rows


out = []
for ts, pid in pick:
    url = f'https://web.archive.org/web/{ts}id_/https://www.darko.app/player/{pid}'
    html = None
    for attempt in range(3):
        try:
            html = urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'court-model research (archive comparison)'}), timeout=60).read().decode('utf8', 'replace')
            break
        except Exception as e:
            print(ts, pid, 'fetch failed', type(e).__name__, 'attempt', attempt, flush=True); time.sleep(10 * (attempt + 1))
    if html is None:
        continue
    try:
        R = rows_from(html)
    except Exception as e:
        print(ts, pid, 'parse failed', type(e).__name__, flush=True); continue
    time.sleep(1.5)
    if not R:
        print(ts, pid, 'no historyRows', flush=True); continue
    snap_date = f'{ts[:4]}-{ts[4:6]}-{ts[6:8]}'
    mine = {d: v for d, v, f in zip(H[pid]['date'], H[pid]['dpm'], H[pid].get('future_game', [0] * len(H[pid]['date']))) if v is not None and not f}
    theirs = {r['date']: r['dpm'] for r in R if r.get('dpm') is not None and not r.get('future_game') and r['date'] <= snap_date}
    common = sorted(set(mine) & set(theirs))
    if not common:
        print(ts, pid, 'no overlap', flush=True); continue
    d = np.array([theirs[c] - mine[c] for c in common]); last = max(theirs)
    rec = dict(ts=ts, pid=pid, snap_date=snap_date, n_common=len(common), max_abs=float(np.abs(d).max()),
               share_equal=float((np.abs(d) < 1e-4).mean()), last_date=last,
               last_snapshot=theirs[last], last_ours=mine.get(last),
               recent_max_abs=float(np.abs(d[[c >= f'{int(snap_date[:4]) - 1}{snap_date[4:]}' for c in common]]).max()) if any(c >= f'{int(snap_date[:4]) - 1}{snap_date[4:]}' for c in common) else None)
    out.append(rec); print(ts, pid, rec['n_common'], round(rec['max_abs'], 5), rec['share_equal'], last, rec['last_snapshot'], rec['last_ours'], flush=True)

eq = [r for r in out if r['last_ours'] is not None]
summ = dict(n_snapshots=len(out), months=sorted({r['ts'][:6] for r in out}),
            rows_compared=int(sum(r['n_common'] for r in out)),
            snapshots_all_rows_equal=int(sum(r['share_equal'] == 1.0 for r in out)),
            median_share_equal=float(np.median([r['share_equal'] for r in out])) if out else None,
            max_abs_diff=float(max((r['max_abs'] for r in out), default=0)),
            as_published_equal=int(sum(abs(r['last_snapshot'] - r['last_ours']) < 1e-4 for r in eq)), as_published_n=len(eq),
            as_published_median_abs=float(np.median([abs(r['last_snapshot'] - r['last_ours']) for r in eq])) if eq else None)
json.dump(dict(summary=summ, snapshots=out), open(ROOT / 'results/benchmarks/darko_wayback.json', 'w'), indent=1)
print(json.dumps(summ, indent=1))
