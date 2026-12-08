"""Thread figures for FLOOR_CEILING.md (matplotlib + seaborn).   python fig_floor_ceiling.py -> results/floor_ceiling/figs/*.png
Colour: blue #257de0 = ceiling (worth more next to good teammates), red #ec4647 = floor, grey = not measurable / neutral.
Filled marker = 95% CI excludes 0; hollow = includes 0 (secondary encoding, never colour alone)."""
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

R = Path(__file__).parent / 'results/floor_ceiling'; OUT = R / 'figs'; OUT.mkdir(parents=True, exist_ok=True)
BLUE, RED, GREY, INK, INK2, GRID, BASE = '#257de0', '#ec4647', '#9c9c9c', '#191919', '#666666', '#e7e7e7', '#c2c2c2'
sns.set_theme(style='whitegrid', rc={'axes.edgecolor': BASE, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.labelcolor': INK2,
                                     'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'font.family': 'DejaVu Sans',
                                     'axes.titleweight': 'bold', 'axes.titlesize': 13, 'axes.labelsize': 10.5})
SRC = 'court-model · pre-registered in FLOOR_CEILING.md · 2020-21 to 2025-26'


def finish(fig, name, title, sub, src=SRC):
    fig.suptitle(title, x=0.02, ha='left', fontsize=14, fontweight='bold', color=INK, y=0.985)
    fig.text(0.02, 0.925, sub, ha='left', va='top', fontsize=10, color=INK2, wrap=True)
    fig.text(0.02, -0.06, src, ha='left', fontsize=8, color=GREY)
    fig.savefig(OUT / name, dpi=200, bbox_inches='tight', facecolor='white'); plt.close(fig); print('wrote', OUT / name)


def forest(ax, labels, est, lo, hi, notes=None):
    y = np.arange(len(labels))[::-1]
    ax.axvline(0, color=BASE, lw=1.2, zorder=1)
    for yi, e, a, b in zip(y, est, lo, hi):
        col = GREY if abs(e) < 0.05 else BLUE if e > 0 else RED; sig = a > 0 or b < 0
        ax.plot([a, b], [yi, yi], color=col, lw=2, solid_capstyle='round', zorder=2)
        ax.scatter([e], [yi], s=70, zorder=3, color=col if sig else 'white', edgecolor=col, linewidth=2)
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.grid(axis='y', visible=False)
    if notes:
        for yi, n in zip(y, notes):
            ax.text(1.01, yi, n, transform=ax.get_yaxis_transform(), va='center', fontsize=8.5, color=INK2)


def fig1():
    rows = [('Shot-vs-pass decision quality', 0.89), ('Cut decision quality', 0.81), ('Off-ball gravity', 0.77),
            ('Pass-target decision quality', 0.65), ('Respect (coverage depth)', 0.57), ('Shot-making (made − expected)', 0.21),
            ('Player floor/ceiling slope', 0.076)]
    fig, ax = plt.subplots(figsize=(8, 4.6)); fig.subplots_adjust(top=0.8, left=0.32)
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v) in zip(y, rows):
        last = lab.startswith('Player')
        ax.barh(yi, v, height=0.62, color=INK if last else GREY, edgecolor='white', linewidth=2)
        ax.text((0.185 if last else v + 0.015), yi, f'{v:.2f}', va='center', fontsize=9.5, color=INK, fontweight='bold' if last else 'normal')
    ax.errorbar([0.076], [y[-1]], xerr=[[0.076 + 0.015], [0.168 - 0.076]], fmt='none', ecolor=INK2, capsize=3, lw=1)
    ax.axvline(0.5, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(0.51, y[-1] - 0.05, 'stable-trait bar (0.5)', fontsize=8.5, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0, 1.0); ax.set_xlabel('Split-half reliability (odd vs even games)')
    ax.grid(axis='y', visible=False)
    finish(fig, '1_measurable.png', 'You can’t label a player a floor or ceiling raiser',
           'How much a player’s impact changes with teammate quality barely repeats across halves of the data\n'
           '(r = 0.08, 490 players). Tracking-measured habits are among the most stable traits we measure.',
           'Slope: 337,619 stint-sides, 44 blocks, 2020-21 to 2025-26. Traits: 2025-26 tracking (DECISIONS.md, RESPECT.md, epv_gravity). Bar = 95% CI.')


def fig2():
    d = json.load(open(R / 'partD.json'))['gamma']
    lab = {'usage': 'Usage (FGA + 0.44 FTA + TOV)', 'ast': 'Assists', 'fg3a': '3PA volume', 'fta': 'Free-throw attempts', 'fg3p': '3P% (shrunk)',
           'dreb': 'Defensive rebounds', 'blk': 'Blocks', 'stl': 'Steals', 'oreb': 'Offensive rebounds', 'tov': 'Turnovers'}
    keys = sorted(d, key=lambda k: d[k]['net'], reverse=True)
    pred = {'usage': 'pred. floor', 'ast': 'pred. ceiling', 'fg3a': 'pred. ceiling', 'fg3p': 'pred. ceiling', 'fta': 'pred. floor'}
    fig, ax = plt.subplots(figsize=(8, 5)); fig.subplots_adjust(top=0.8, left=0.3, right=0.86)
    forest(ax, [lab[k] for k in keys], [d[k]['net'] for k in keys], [d[k]['net_ci'][0] for k in keys], [d[k]['net_ci'][1] for k in keys],
           [pred.get(k, '') for k in keys])
    ax.set_xlabel('Extra points per 100 per SD of skill, per SD of teammate quality')
    ax.text(0.98, 1.02, 'ceiling →', transform=ax.transAxes, ha='right', color=BLUE, fontsize=9.5, fontweight='bold')
    ax.text(0.02, 1.02, '← floor', transform=ax.transAxes, ha='left', color=RED, fontsize=9.5, fontweight='bold')
    finish(fig, '2_skills.png', 'Self-creation is a floor skill; passing and shooting lean ceiling',
           'High-usage players add more on weak teams and less on strong ones: the only effect whose CI clears 0.\n'
           'The pattern repeats between seasons (r = 0.74) but does not improve held-out prediction.',
           'Box skills from the 3 seasons before each block; 337,619 stint-sides. Filled = 95% block-bootstrap CI excludes 0.')


def fig3():
    d = json.load(open(R / 'partE.json'))['tracking_gamma']
    lab = {'gravity': 'Off-ball gravity', 'shot_dq': 'Shot-vs-pass decision quality', 'cut_dq': 'Cut decision quality',
           'pass_dq': 'Pass-target decision quality', 'respect': 'Respect (coverage depth)'}
    pred = {'gravity': 'pred. ceiling', 'shot_dq': 'pred. ceiling', 'cut_dq': 'pred. ceiling', 'pass_dq': 'pred. ceiling', 'respect': 'pred. floor'}
    keys = sorted(d, key=lambda k: d[k]['net'], reverse=True)
    fig, ax = plt.subplots(figsize=(8, 3.9)); fig.subplots_adjust(top=0.74, left=0.32, right=0.86)
    forest(ax, [lab[k] for k in keys], [d[k]['net'] for k in keys], [d[k]['net_ci'][0] for k in keys], [d[k]['net_ci'][1] for k in keys],
           [pred[k] for k in keys])
    ax.set_xlabel('Extra points per 100 per SD of trait, per SD of teammate quality')
    ax.text(0.98, 1.03, 'ceiling →', transform=ax.transAxes, ha='right', color=BLUE, fontsize=9.5, fontweight='bold')
    ax.text(0.02, 1.03, '← floor', transform=ax.transAxes, ha='left', color=RED, fontsize=9.5, fontweight='bold')
    finish(fig, '3_tracking.png', 'Tracking traits don’t separate the two types (yet)',
           'One tracked season (63,284 stint-sides). Gravity shows no lean; decision traits lean floor, against prediction.\n'
           'Pilot only: even box usage is inconclusive on one season, so this waits for 2026-27 tracking.',
           'Pre-registered pilot (FLOOR_CEILING.md Part E). Held-out gain over box skills: −0.5 (CI −1.9 to +0.9). All CIs include 0.')


def fig4():
    b2 = json.load(open(R / 'partB2.json')); oi = b2['opponent_interaction']; pr = b2['protocol']
    z = np.linspace(-2.5, 2.5, 101); ZO, ZD = np.meshgrid(z, z)
    tot = oi['gO'] * ZO ** 2 + oi['gD'] * ZD ** 2 + oi['OxD'] * ZO * ZD
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), gridspec_kw=dict(width_ratios=[1.05, 1]))
    fig.subplots_adjust(top=0.76, wspace=0.55)
    ax = axes[0]; lim = np.abs(tot).max()
    cmap = sns.blend_palette([BLUE, '#efefef', RED], as_cmap=True)
    im = ax.pcolormesh(ZO, ZD, tot, cmap=cmap, vmin=-lim, vmax=lim, shading='auto')
    ax.contour(ZO, ZD, tot, levels=[0], colors=[INK2], linewidths=1)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label('Offense pts/100 vs additive', color=INK2); cb.outline.set_visible(False)
    ax.set_xlabel('Offensive lineup quality (SD)'); ax.set_ylabel('Defending lineup quality (SD)'); ax.grid(False)
    ax.text(2.1, -2.1, 'mismatch:\nboth sides\nscore more', ha='right', va='bottom', fontsize=8.5, color=INK)
    ax.text(2.1, 2.1, 'strong vs strong:\nboth score less', ha='right', va='top', fontsize=8.5, color=INK)
    ax.set_title('Total scoring (cancels in the margin)', loc='left', fontsize=11)
    ax = axes[1]; a = np.linspace(-2.5, 2.5, 101)
    k, (lo, hi) = pr['gO_minus_gD'], pr['ci']
    ax.fill_between(a, lo * a ** 2, hi * a ** 2, color=GREY, alpha=0.25, lw=0)
    ax.plot(a, k * a ** 2, color=INK, lw=2)
    ax.axhline(0, color=BASE, lw=1.2)
    ax.set_xlabel('Lineup quality vs an average opponent (SD)'); ax.set_ylabel('Margin per 100 vs additive')
    ax.set_title('Net margin effect', loc='left', fontsize=11)
    ax.text(0.03, 0.06, f'(γ_O − γ_D) = {k:+.2f}  [{lo:+.2f}, {hi:+.2f}] per SD²', transform=ax.transAxes, fontsize=8.5, color=INK2)
    finish(fig, '4_lineups.png', 'Lineup context: matchups change scoring, not who wins',
           'When strong units meet, both score less than additive; in mismatches both score more. That term is symmetric, so it cancels\n'
           'in the margin. Only the curvature on the right reaches the margin, and its CI (shaded) includes 0.',
           'Block-start duncan-2 lineup quality; 337,619 stint-sides, 44 blocks (FLOOR_CEILING.md Part B + correction).')


def fig5():
    fig = plt.figure(figsize=(9, 4.4)); ax = fig.add_axes([0.02, 0.06, 0.96, 0.74]); ax.axis('off')
    items = [('Individual floor/ceiling labels', 'Not measurable: slopes repeat at r = 0.08.', GREY),
             ('Self-creation (usage)', 'Floor skill: −0.38 per SD² (CI −0.75 to −0.03), six seasons.', RED),
             ('Passing, 3PA, 3P%', 'Lean ceiling, as predicted; CIs include 0.', BLUE),
             ('Tracking traits (gravity, decisions, respect)', 'Stable to measure (0.57–0.89); no floor/ceiling signal in one season.', GREY),
             ('Lineup matchups', 'Change both teams’ scoring, not the margin; margin curvature −0.19 (CI −0.39 to +0.02).', GREY)]
    for i, (h, t, c) in enumerate(items):
        yy = 0.9 - i * 0.19
        ax.add_patch(plt.Rectangle((0.0, yy - 0.055), 0.012, 0.11, color=c, transform=ax.transAxes, clip_on=False))
        ax.text(0.03, yy + 0.02, h, transform=ax.transAxes, fontsize=11.5, fontweight='bold', color=INK, va='center')
        ax.text(0.03, yy - 0.04, t, transform=ax.transAxes, fontsize=10, color=INK2, va='center')
    finish(fig, '5_summary.png', 'Floor vs ceiling raisers: what holds up', 'Five pre-registered tests, one line each.')


if __name__ == '__main__':
    fig1(); fig2(); fig3()
    if (R / 'partB2.json').exists():
        fig4(); fig5()
