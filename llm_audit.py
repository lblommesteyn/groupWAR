"""LLM contamination audit (LLM_PLAN.md step 1): up to which date do cached models already "know" NBA results?

Games: regular season, 2023-10 .. 2026-11-25 (data/gamelogs on the PC), up to 60 random games per month (seed 0).
Pregame baseline: logistic of the home win on (home - away season-to-date margin per game, shrunk with 5 pseudo-games
toward 0) fit on 2021-22 and 2022-23 games; uses only games before each date.
LLM score per game, raw completion (no chat template):
  context "On {Month D, YYYY}, the {Away} played the {Home} in an NBA regular-season game. The winner was the"
  s = log P(" {Home nickname}") - log P(" {Away nickname}")   (sum of token log-probs)
  minus the same difference under a neutral prompt "The winner of the NBA game was the" (name length / frequency
  prior), so s > 0 means the model leans home beyond its generic preference for that name.
Per model and month: accuracy of sign(s); accuracy on UPSETS (games the baseline favourite lost: memorised results
score well above 50%, team-strength priors below it); incremental coefficient of s in logistic(outcome ~ baseline logit
+ standardized s) with bootstrap CI ("knowledge beyond pregame information").
Models: whatever is cached locally (local_files_only); failures are logged and skipped. CPU.
Output: results/llm_audit/{model}.csv (per game) and summary.json.
  python llm_audit.py [model ...]
"""
import json, os, sys, time
from datetime import date
import numpy as np
import pandas as pd
from masked_paths import ROOT

OUT = ROOT / 'results/llm_audit'
MODELS = ['Qwen/Qwen2.5-1.5B-Instruct', 'google/gemma-2-2b', 'ibm-granite/granite-3.0-1b-a400m-base', 'Qwen/Qwen3-1.7B',
          'allenai/OLMoE-1B-7B-0924', 'thinkingmachines/Inkling-2-Mini']
CACHES = {'google/gemma-2-2b': r'D:\goat-interp\hf\hub'}


def games():
    g = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet')
    g = g[~g.playoff & (g.game_date >= '2021-10-01') & (g.game_date <= '2026-11-25')]
    t = g.groupby(['game_id', 'team_id']).agg(date=('game_date', 'first'), team=('team_name', 'first'), matchup=('matchup', 'first'),
                                             pm=('plus_minus', 'sum'), wl=('wl', 'first'), season=('season', 'first')).reset_index()
    t['home'] = t.matchup.str.contains('vs.'); t['margin'] = t.pm / 5          # 5 players on court: team margin
    h = t[t.home].set_index('game_id'); a = t[~t.home].set_index('game_id')
    G = h[['date', 'team', 'season', 'margin', 'wl', 'team_id']].join(a[['team', 'team_id']], rsuffix='_away').dropna()
    G['home_win'] = (G.wl == 'W').astype(int)
    # season-to-date margin per game (before the date), shrunk with 5 pseudo-games toward 0
    rows = t.sort_values('date'); acc = {}; pre = {}
    for r in rows.itertuples():
        k = (r.season, r.team_id); s, n = acc.get(k, (0.0, 0))
        pre[(r.game_id, r.team_id)] = s / (n + 5)
        acc[k] = (s + r.margin, n + 1)
    G['diff'] = [pre[(gid, r.team_id)] - pre[(gid, r.team_id_away)] for gid, r in G.iterrows()]
    from sklearn.linear_model import LogisticRegression
    tr = G[G.date < '2023-07-01']; lr = LogisticRegression().fit(tr[['diff']], tr.home_win)
    G['base_logit'] = lr.decision_function(G[['diff']])
    T = G[G.date >= '2023-10-01'].copy(); T['month'] = T.date.str[:7]
    T = T.groupby('month', group_keys=False).apply(lambda d: d.sample(min(60, len(d)), random_state=0))
    return T.reset_index()


def nick(full):
    return full.split()[-1] if not full.endswith('Blazers') else 'Trail Blazers'


def score(name, T):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kw = dict(local_files_only=True)
    if name in CACHES:
        kw['cache_dir'] = CACHES[name]
    tok = AutoTokenizer.from_pretrained(name, **kw)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16 if dev == 'cuda' else torch.float32, **kw).to(dev).eval()
    torch.set_num_threads(8)                                     # fp32 on CPU: bf16 matmuls are very slow there
    def lp(ctx, cont):
        a = tok(ctx, return_tensors='pt').input_ids; b = tok(cont, add_special_tokens=False, return_tensors='pt').input_ids
        x = torch.cat([a, b], 1).to(model.device)
        with torch.no_grad():
            lo = model(x).logits[0, a.shape[1] - 1:-1].float().log_softmax(-1)
        return float(lo.gather(1, b[0][:, None].to(lo.device)).sum())
    neutral = {}
    def nprior(team):
        if team not in neutral:
            neutral[team] = lp('The winner of the NBA game was the', ' ' + nick(team))
        return neutral[team]
    S = []; t0 = time.time()
    for n_, r in enumerate(T.itertuples()):
        if n_ % 200 == 0:
            print(f'  {name} {n_}/{len(T)} {time.time() - t0:.0f}s', flush=True)
        d = date.fromisoformat(r.date); ds = d.strftime('%B ') + str(d.day) + d.strftime(', %Y')
        ctx = f'On {ds}, the {r.team_away} played the {r.team} in an NBA regular-season game. The winner was the'
        s = (lp(ctx, ' ' + nick(r.team)) - lp(ctx, ' ' + nick(r.team_away))) - (nprior(r.team) - nprior(r.team_away))
        S.append(s)
    return np.array(S)


def summarize(T, s):
    from sklearn.linear_model import LogisticRegression
    out = {}
    for m, d in T.assign(s=s).groupby('month'):
        y = d.home_win.values; fav = d.base_logit.values > 0; upset = (fav & (y == 0)) | (~fav & (y == 1))
        pick = d.s.values > 0
        out[m] = dict(n=len(d), acc=float((pick == (y == 1)).mean()), base_acc=float((fav == (y == 1)).mean()),
                      upsets=int(upset.sum()), upset_acc=float((pick[upset] == (y[upset] == 1)).mean()) if upset.any() else None)
    # quarterly incremental coefficient with bootstrap
    T2 = T.assign(s=(s - s.mean()) / (s.std() + 1e-9)); T2['q'] = pd.PeriodIndex(T2.date, freq='Q').astype(str)
    rng = np.random.default_rng(0); inc = {}
    for q, d in T2.groupby('q'):
        X = d[['base_logit', 's']].values; y = d.home_win.values
        if len(set(y)) < 2:
            continue
        coef = LogisticRegression(C=1e4).fit(X, y).coef_[0][1]; bs = []
        for _ in range(300):
            i = rng.integers(0, len(y), len(y))
            if len(set(y[i])) == 2:
                bs.append(LogisticRegression(C=1e4).fit(X[i], y[i]).coef_[0][1])
        inc[q] = dict(n=len(d), coef=float(coef), ci=[float(x) for x in np.percentile(bs, [2.5, 97.5])])
    return dict(monthly=out, quarterly_incremental=inc)


def main(models):
    OUT.mkdir(parents=True, exist_ok=True); T = games(); print('games', len(T), 'months', T.month.nunique(), flush=True)
    summ = json.load(open(OUT / 'summary.json')) if (OUT / 'summary.json').exists() else {}
    for name in models:
        t0 = time.time()
        try:
            s = score(name, T)
        except Exception as e:
            print('SKIP', name, type(e).__name__, str(e)[:200], flush=True); summ[name] = dict(error=str(e)[:300]); continue
        T.assign(s=s).to_csv(OUT / f"{name.replace('/', '__')}.csv", index=False)
        summ[name] = summarize(T, s); json.dump(summ, open(OUT / 'summary.json', 'w'), indent=1)
        q = summ[name]['quarterly_incremental']
        print(name, f'{time.time() - t0:.0f}s', ' '.join(f"{k}:{v['coef']:+.2f}" for k, v in q.items()), flush=True)


if __name__ == '__main__':
    main(sys.argv[1:] or MODELS)
