"""Helpers and result tables shared by figures_main.py and figures_ed.py."""
import sys, warnings
import numpy as np, pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
from paths import PANEL, PROC, FIG, WORLD, BOUNDARIES, OUT as VAL
from style import (apply, panel_tag, zero as _zero, NAVY, ORANGE, RED, GREY, INK, INK2, MUTED, LIGHT,
                          BAND, DASH, C_URBAN, C_HEIGHT)
apply()
GRID = LIGHT
PERIODS = ['Full', 'Early', 'Late']
P_LABEL = {'Full': '2001–2018', 'Early': '2001–2009', 'Late': '2010–2018'}
P_COL = {'Full': NAVY, 'Early': ORANGE, 'Late': RED}    # periods told apart by colour (Nature style)
PC = 'period'                                           # sentinel: colour the estimate by its period
P_MARK = {'Full': 'o', 'Early': 'o', 'Late': 'o'}
P_OFF_H = {'Full': 0.22, 'Early': 0.0, 'Late': -0.22}   # rows: top→bottom Full, Early, Late
P_OFF_V = {'Full': -0.22, 'Early': 0.0, 'Late': 0.22}   # columns: left→right Full, Early, Late
B_URBAN, B_HEIGHT = r'$\beta_{\rm urban}$', r'$\beta_{\rm height}$'
Z = 1.96


def save(fig, name):
    for ext in ('png',):
        fig.savefig(FIG / f'{name}.{ext}', bbox_inches='tight')
    plt.close(fig)
    print('  saved', FIG / f'{name}.png')


def dot(ax, x, y, se, color, period, horizontal=True, size=3.4, p=None, lim=None):
    """coefficient (b at x if horizontal, at y if vertical) with 95% CI; marker shape = period;
    hollow marker when p >= 0.05. lim=(lo, hi) clips the CI and marks a clipped end with a small arrowhead."""
    if color in (None, PC):
        color = P_COL[period]
    filled = (p is None) or (p < 0.05)
    b, pos = (x, y) if horizontal else (y, x)
    lo_ci, hi_ci = b - Z * se, b + Z * se
    lo, hi = lim if lim else (-np.inf, np.inf)
    a, c = max(lo_ci, lo), min(hi_ci, hi)
    seg = ([a, c], [pos, pos]) if horizontal else ([pos, pos], [a, c])
    ax.plot(*seg, color=color, lw=1.0, solid_capstyle='butt', zorder=2)
    for end, cond, mk in ((lo, lo_ci < lo, '<' if horizontal else 'v'), (hi, hi_ci > hi, '>' if horizontal else '^')):
        if cond:
            xy = (end, pos) if horizontal else (pos, end)
            ax.plot([xy[0]], [xy[1]], marker=mk, ms=2.6, color=color, zorder=3, lw=0)
    if lo <= b <= hi:
        xy = (b, pos) if horizontal else (pos, b)
        ax.plot([xy[0]], [xy[1]], marker=P_MARK[period], ms=size, mec=color, mew=0.7,
                color=color, mfc=color if filled else 'white', lw=0, zorder=3)


def zero(ax, horizontal=True):
    _zero(ax, horizontal)


def period_legend(fig, y=-0.01, color=None, x=0.5, ncol=4, loc='upper center'):
    """one figure-level, frameless legend; marker + whisker handles coloured by period"""
    h = [Line2D([], [], marker='o', ls='-', lw=1.0, ms=3.4, color=P_COL[p], mec=P_COL[p], label=P_LABEL[p])
         for p in PERIODS]
    h.append(Line2D([], [], marker='o', ls='-', lw=1.0, ms=3.4, color=GREY, mec=GREY, mfc='white', mew=0.7,
                    label='Open symbol: P ≥ 0.05'))
    return fig.legend(handles=h, loc=loc, bbox_to_anchor=(x, y), ncol=ncol, frameon=False,
                      handlelength=1.4, columnspacing=1.6)


rob = pd.read_csv(VAL / 'fe_se_robustness_pooled.csv')
hc = pd.read_csv(VAL / 'height_city_results.csv')
cov = pd.read_csv(VAL / 'covariate_analyses.csv')
reg = pd.read_csv(VAL / 'fe_se_robustness_region.csv')
fdr = pd.read_csv(VAL / 'height_city_fdr.csv')


def get(df, analysis, period, var):
    r = df[(df.analysis == analysis) & (df.period == period) & (df['var'] == var)]
    assert len(r) == 1, (analysis, period, var, len(r))
    return r.iloc[0]




def quad_fit():
    from linearmodels.panel import PanelOLS
    p = pd.read_pickle(PANEL)
    p['pid'] = p.groupby(['row', 'col']).ngroup()
    p['lco2'] = np.log1p(p.co2_kt); p['u'] = np.log1p(p.urban_frac); p['h'] = np.log1p(p.height_m)
    p['u2'] = p.u ** 2; p['h2'] = p.h ** 2
    p['cy'] = p.country.astype(str) + '_' + p.year.astype(str); p['city'] = p.city_id.astype(int)
    d = p.dropna(subset=['lco2', 'u', 'h']).set_index(['pid', 'year'])
    r = PanelOLS(d.lco2, d[['u', 'u2', 'h', 'h2']], entity_effects=True, other_effects=d[['cy']],
                 drop_absorbed=True).fit(cov_type='clustered', clusters=d[['city']])
    return r, d



def load_world():
    """geoBoundaries CGAZ country outlines, simplified and cached on first use."""
    import geopandas as gpd
    if not WORLD.exists():
        w = gpd.read_file(BOUNDARIES)
        w['geometry'] = w.geometry.simplify(0.02)
        w.to_file(WORLD, driver='GPKG')
    return gpd.read_file(WORLD)
