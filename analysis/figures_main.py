"""Main-text figures.

  fig/fig1_overview.png   Fig. 1  outward and upward growth and their emission associations
  fig/fig2_density.png    Fig. 2  the height association by initial density
  fig/fig3_sectors.png    Fig. 3  sectors and neighbouring pixels
  fig/fig4_regions.png    Fig. 4  sub-regions and cities

Run the analysis scripts first. Usage: python figures_main.py [fig1 fig2 fig3 fig4]
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch, FancyArrowPatch

warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_common as pv                             # result tables, get(), quad_fit()
from style import (apply, panel_tag, NAVY, ORANGE, RED, GREY, TEAL, GREEN, INK, INK2, MUTED, LIGHT,
                          DASH, C_URBAN, C_HEIGHT)
apply()

from paths import PANEL, EDGAR_SECTORS, FIG
Z = 1.96
P3 = ['Early', 'Late', 'Full']
PL = {'Early': '2001–09', 'Late': '2010–18', 'Full': '2001–18'}
BU, BH = pv.B_URBAN, pv.B_HEIGHT
POS, NEG = RED, NAVY
SEC_COL = {'IND': RED, 'RCO': TEAL, 'TRO': GREEN, 'ENE': NAVY, 'Other': '#d0d0d0'}
SEC_NAME = {'TOTAL': 'Total', 'IND': 'Industry', 'RCO': 'Buildings', 'TRO': 'Road transport', 'ENE': 'Power'}

rob, hc, cov, reg, fdr = pv.rob, pv.hc, pv.cov, pv.reg, pv.fdr
get = pv.get


def save(fig, name):
    for ext in ('png',):
        fig.savefig(FIG / f'{name}.{ext}', bbox_inches='tight')
    plt.close(fig)
    print('  saved', FIG / f'{name}.png')


def est(ax, x, b, se, color, p=None, horizontal=False, ms=4.0, marker='o', lim=None, lw=1.0, z=3, alpha=1):
    """point estimate + 95% CI whisker; open symbol if p ≥ 0.05; arrowheads where the CI is clipped"""
    lo_ci, hi_ci = b - Z * se, b + Z * se
    lo, hi = lim if lim else (-np.inf, np.inf)
    a, c = max(lo_ci, lo), min(hi_ci, hi)
    seg = ([a, c], [x, x]) if horizontal else ([x, x], [a, c])
    ax.plot(*seg, color=color, lw=lw, zorder=z, alpha=alpha)
    for end, cond, mk in ((lo, lo_ci < lo, '<' if horizontal else 'v'), (hi, hi_ci > hi, '>' if horizontal else '^')):
        if cond:
            ax.plot(*((end, x) if horizontal else (x, end)), marker=mk, ms=2.6, color=color, lw=0, zorder=z)
    filled = p is None or p < 0.05
    ax.plot(*((b, x) if horizontal else (x, b)), marker=marker, ms=ms, mec=color, mew=0.8,
            mfc=color if filled else 'white', lw=0, zorder=z + 1, alpha=alpha)


def hline0(ax, horizontal=False):
    (ax.axvline if horizontal else ax.axhline)(0, color=INK, lw=0.5, ls=DASH, zorder=1)


def trim(ax, which='both'):
    """Nature-style axis: spines limited to the tick range"""
    if which in ('both', 'y'):
        t = [v for v in ax.get_yticks() if ax.get_ylim()[0] - 1e-9 <= v <= ax.get_ylim()[1] + 1e-9]
        if t:
            ax.spines['left'].set_bounds(min(t), max(t))
    if which in ('both', 'x'):
        t = [v for v in ax.get_xticks() if ax.get_xlim()[0] - 1e-9 <= v <= ax.get_xlim()[1] + 1e-9]
        if t:
            ax.spines['bottom'].set_bounds(min(t), max(t))


def mix(c, t):
    """tint colour c towards white (t = 0 white, 1 full colour)"""
    c = np.array(mpl.colors.to_rgb(c))
    return tuple(1 - t * (1 - c))


# ── shared data ─────────────────────────────────────────────────────────────
panel = pd.read_pickle(PANEL)
panel['pid'] = panel.groupby(['row', 'col']).ngroup()
base = panel[panel.year <= 2003].groupby('pid')[['height_m', 'urban_frac']].mean()
H_TER = pd.qcut(base.height_m, 3, labels=['Low', 'Mid', 'High'])
H_CUT = pd.qcut(base.height_m, 3, retbins=True)[1]
pix = panel.groupby('pid')[['pixel_lat', 'pixel_lon', 'region', 'country', 'city_id']].first()
pix['ter'] = H_TER

# ── world map (Natural Earth projection, Global South window) ───────────────
NE = '+proj=natearth +lon_0=20 +datum=WGS84 +units=m +no_defs'
NAME_FIX = {'Central African Republic': 'Central African Rep', "Côte d'Ivoire": "Cote d'Ivoire",
            'Democratic Republic of the Congo': 'Congo, Dem Rep of the', 'Republic of Congo': 'Congo, Rep of the',
            'Gambia': 'Gambia, The', 'Myanmar': 'Burma', 'North Korea': 'Korea, North'}
_world = None


def world():
    global _world
    if _world is None:
        w = pv.load_world().to_crs(NE)
        c2r = pix.drop_duplicates('country').set_index('country').region
        c2r = {NAME_FIX.get(k, k): v for k, v in c2r.items()}
        c2r.update({'West Bank': c2r.get('Palestina', 'Western Asia'), 'Gaza Strip': 'Western Asia'})
        w['region'] = w.shapeName.map(c2r)
        _world = w
    return _world


def proj(lon, lat):
    from pyproj import Transformer
    return Transformer.from_crs('EPSG:4326', NE, always_xy=True).transform(lon, lat)


def basemap(ax, face='#ececec', edge='white', lw=0.15):
    w = world()
    w.plot(ax=ax, color=face, edgecolor=edge, linewidth=lw, zorder=1)
    x0, y0 = proj(-118, -42); x1, y1 = proj(152, 52)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_aspect('equal'); ax.axis('off')
    xe, ye = proj(np.linspace(-118, 152, 50), np.zeros(50))
    ax.plot(xe, ye, color=MUTED, lw=0.4, ls=(0, (2, 2)), zorder=0.5)
    return w


# ════════════════════════════════════════════════════════════════════════════
# Fig. 1
# ════════════════════════════════════════════════════════════════════════════
def bivar_palette():
    C00, CU, CH, CUH = (np.array(mpl.colors.to_rgb(c)) for c in ('#e3e3e3', C_URBAN, C_HEIGHT, '#2b1d3a'))
    P = np.zeros((3, 3, 3))
    for i in range(3):
        for j in range(3):
            th, tu = i / 2, j / 2
            P[i, j] = (1 - th) * (1 - tu) * C00 + (1 - th) * tu * CU + th * (1 - tu) * CH + th * tu * CUH
    return P


def coef_table(ax, rows, cols, cell, row_labels, col_groups, xleft, foot=None, tag=None, title=None, gap=0.3,
               bold=()):
    """matrix of cells (Nature-style table panel): rows top→bottom, column groups separated by a gap"""
    n = len(rows)
    xs = [j + gap * (k // 3) for j, k in zip(range(len(cols)), range(len(cols)))]
    for i, rr in enumerate(rows):
        y = n - 1 - i
        for j, cc in enumerate(cols):
            cell(ax, xs[j], y, rr, cc)
        ax.text(-0.6, y, row_labels[i], ha='right', va='center', fontsize=6,
                fontweight='bold' if i in bold else 'normal')
    for j, cc in enumerate(cols):
        ax.text(xs[j], n - 0.45, PL[cc[1]][2:], ha='center', va='bottom', fontsize=5.0)
    for g, (lab, c) in enumerate(col_groups):
        ax.text((xs[3 * g] + xs[3 * g + 2]) / 2, n + 0.25, lab, ha='center', va='bottom', fontsize=6.3, color=c)
    top = n + 1.2
    if title or tag:
        top = n + 2.2
        if tag:
            ax.text(xleft, n + 1.75, tag, fontsize=8, fontweight='bold', va='center', ha='left')
        if title:
            ax.text(xleft + (0.75 if tag else 0), n + 1.75, title, fontsize=6.8, va='center', ha='left')
    ax.set_xlim(xleft - 0.1, xs[-1] + 0.55); ax.set_ylim(-0.6, top)
    ax.axis('off')
    if foot:
        ax.text(xleft, -0.75, foot, fontsize=5.5, color=INK2, ha='left', va='top')
    return xs


def box(ax, x, y, fc, ec='none', hatch=None, lw=0.5, w=0.92, h=0.86):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=fc, edgecolor=ec, lw=lw, hatch=hatch))


def fig1():
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.05], hspace=0.36)
    top = gs[0].subgridspec(1, 2, width_ratios=[2.35, 1], wspace=0.18)
    bot = gs[1].subgridspec(1, 4, width_ratios=[0.8, 0.8, 1.15, 3.2], wspace=0.62)

    # a: map — growth of each pixel, 2001–03 → 2016–18, bivariate terciles
    ax = fig.add_subplot(top[0, 0])
    basemap(ax)
    early = panel[panel.year <= 2003].groupby('pid')[['urban_frac', 'height_m']].mean()
    late = panel[panel.year >= 2016].groupby('pid')[['urban_frac', 'height_m']].mean()
    du = np.log1p(late.urban_frac) - np.log1p(early.urban_frac)
    dh = np.log1p(late.height_m) - np.log1p(early.height_m)
    ub = pd.qcut(du.rank(method='first'), 3, labels=False)
    hb = pd.qcut(dh.rank(method='first'), 3, labels=False)
    P = bivar_palette()
    ok = pix.index[hb.reindex(pix.index).notna() & ub.reindex(pix.index).notna()]
    hbi, ubi = hb.loc[ok].astype(int).values, ub.loc[ok].astype(int).values
    x, y = proj(pix.loc[ok, 'pixel_lon'].values, pix.loc[ok, 'pixel_lat'].values)
    order = np.argsort(hbi + ubi)
    ax.scatter(np.asarray(x)[order], np.asarray(y)[order], s=1.1, c=P[hbi, ubi][order], lw=0, zorder=3,
               rasterized=True)
    lg = ax.inset_axes([0.04, 0.08, 0.085, 0.24])
    for i in range(3):
        for j in range(3):
            lg.add_patch(Rectangle((j, i), 1, 1, facecolor=P[i, j], edgecolor='white', lw=0.6))
    lg.set_xlim(0, 3); lg.set_ylim(0, 3); lg.set_aspect('equal'); lg.axis('off')
    lg.annotate('', xy=(3.2, -0.35), xytext=(0, -0.35), arrowprops=dict(arrowstyle='-|>', color=C_URBAN, lw=0.7),
                annotation_clip=False)
    lg.annotate('', xy=(-0.35, 3.2), xytext=(-0.35, 0), arrowprops=dict(arrowstyle='-|>', color=C_HEIGHT, lw=0.7),
                annotation_clip=False)
    lg.text(1.5, -0.7, 'Outward', ha='center', va='top', fontsize=6, color=C_URBAN)
    lg.text(-0.7, 1.5, 'Upward', ha='right', va='center', fontsize=6, color=C_HEIGHT, rotation=90)
    ax.text(0.03, 1.0, f'{len(pix):,} pixels in {pix.city_id.nunique()} cities: growth from 2001–03 to 2016–18 '
                       '(terciles)', transform=ax.transAxes, fontsize=6.5, va='bottom')
    panel_tag(ax, 'a', x=0.0, y=1.0)

    # b: sample trends
    ax = fig.add_subplot(top[0, 1])
    g = panel.groupby('year').agg(u=('urban_frac', 'mean'), h=('height_m', 'mean'), c=('co2_kt', 'sum'))
    g = g / g.iloc[0] * 100
    for col, c, lab in [('h', C_HEIGHT, 'Building\nheight'), ('c', INK, 'CO$_2$'), ('u', C_URBAN, 'Built-up\nfraction')]:
        ax.plot(g.index, g[col], color=c, lw=1.3)
        ax.text(2018.7, g[col].iloc[-1], lab, color=c, fontsize=6.2, va='center')
    ax.set_xlim(2000.5, 2018.5); ax.set_xticks([2001, 2009, 2018])
    ax.set_ylim(80, 340); ax.set_yticks([100, 200, 300])
    ax.axhline(100, color=LIGHT, lw=0.5, zorder=0)
    ax.set_ylabel('Index (2001 = 100)')
    ax.text(0.0, 1.0, 'Sample mean (form) or total (CO$_2$)', transform=ax.transAxes, fontsize=6.5, va='bottom')
    trim(ax)
    panel_tag(ax, 'b', x=-0.25, y=1.0)

    # c, d: main estimates by period
    main = rob[(rob.fe == 'S2 country×year') & (rob.se_type == 'city cluster')].set_index('period')
    for k, (v, c, lab, ylim, yt) in enumerate([('urban', C_URBAN, BU, (-0.4, 3.4), [0, 1, 2, 3]),
                                               ('height', C_HEIGHT, BH, (-0.42, 0.12), [-0.4, -0.2, 0])]):
        ax = fig.add_subplot(bot[0, k])
        for i, p in enumerate(P3):
            r = main.loc[p]
            est(ax, i + (0.35 if p == 'Full' else 0), r[f'b_{v}'], r[f'se_{v}'], c, p=r[f'p_{v}'], ms=4.4)
        hline0(ax)
        ax.set_xticks([0, 1, 2.35]); ax.set_xticklabels(['2001–09', '2010–18', '2001–18'], fontsize=5.8, rotation=90)
        ax.set_xlim(-0.55, 2.9); ax.set_ylim(*ylim); ax.set_yticks(yt)
        ax.set_ylabel(lab + ' (95% CI)')
        ax.set_title(['Built-up', 'Height'][k], fontsize=6.8, color=c, pad=3)
        trim(ax, 'y')
        panel_tag(ax, 'cd'[k], x=-0.45, y=1.04)

    # e: the apparent reversal of the height association is national co-movement
    ax = fig.add_subplot(bot[0, 2])
    yr = rob[(rob.fe == 'S0 year') & (rob.se_type == 'city cluster')].set_index('period')
    X1 = 1.3
    for p, c in [('Early', C_HEIGHT), ('Late', '#8a4a10'), ('Full', MUTED)]:
        b0, b1 = yr.loc[p, 'b_height'], main.loc[p, 'b_height']
        ax.plot([0, X1], [b0, b1], color=c, lw=0.8, zorder=2)
        est(ax, 0, b0, yr.loc[p, 'se_height'], c, p=yr.loc[p, 'p_height'], ms=3.6)
        est(ax, X1, b1, main.loc[p, 'se_height'], c, p=main.loc[p, 'p_height'], ms=3.6)
        ax.text(-0.16, b0 + (0.04 if p == 'Full' else 0), PL[p], ha='right', va='center', fontsize=5.6, color=c)
    hline0(ax)
    ax.set_xticks([0, X1]); ax.set_xticklabels(['Year', 'Country\n× year'], fontsize=6)
    ax.set_xlim(-1.4, X1 + 0.35); ax.set_ylim(-0.45, 0.72); ax.set_yticks([-0.4, 0, 0.4])
    ax.set_xlabel('Fixed effects', labelpad=2)
    ax.set_ylabel(BH + ' (95% CI)')
    ax.set_title('Height "reversal" is national', fontsize=6.8, pad=3)
    trim(ax, 'y')
    panel_tag(ax, 'e', x=-0.38, y=1.04)

    # f: coefficient table across specifications
    ax = fig.add_subplot(bot[0, 3])
    specs = []
    for fe, lab in [('S0 year', 'Year FE'), ('S1 region×year', 'Region × year FE'),
                    ('S2 country×year', 'Country × year FE (main)'), ('S3 city×year', 'City × year FE')]:
        d = rob[(rob.fe == fe) & (rob.se_type == 'city cluster')].set_index('period')
        specs.append((lab, {(v, p): (d.loc[p, f'b_{v}'], d.loc[p, f'se_{v}'], d.loc[p, f'p_{v}'])
                            for v in ('urban', 'height') for p in P3}))
    for src, an, lab in [(cov, 'V2 +ln_pop+ln_gdp', '+ Population and GDP'), (hc, 'H4 +ntl', '+ Nighttime light'),
                         (cov, 'V3 X', 'Per-capita emissions')]:
        specs.append((lab, {(v, p): tuple(get(src, an, p, f'ln_{v}')[['b', 'se', 'p']])
                            for v in ('urban', 'height') for p in P3}))
    sd = dict(specs)

    def cell(ax, x, y, lab, key):
        b, se, pv_ = sd[lab][key]
        if pv_ < 0.05:
            t = min(abs(b / se) / 8, 1)
            box(ax, x, y, mix(POS if b > 0 else NEG, 0.25 + 0.75 * t))
            tc = 'white' if t > 0.45 else INK
        else:
            box(ax, x, y, 'white', LIGHT)
            tc = MUTED
        ax.text(x, y, f'{b:.2f}', ha='center', va='center', fontsize=5.3, color=tc)

    cols = [(v, p) for v in ('urban', 'height') for p in P3]
    xs = coef_table(ax, [s[0] for s in specs], cols, cell, [s[0] for s in specs],
                    [('Built-up fraction', C_URBAN), ('Building height', C_HEIGHT)], xleft=-4.1,
                    foot='Coloured if P < 0.05 (red, positive; blue, negative; darker, larger |t|)',
                    tag='f', title='Robustness: sign and size of the coefficients', bold=(2,))
    ax.plot([-4.0, xs[-1] + 0.5], [len(specs) - 4.5] * 2, color=INK, lw=0.4)
    save(fig, 'fig1_overview')


# ════════════════════════════════════════════════════════════════════════════
# Fig. 2
# ════════════════════════════════════════════════════════════════════════════
def curve_panel(fig, spec, r, d, v, raw, xlab, color, tag, unit):
    sub = spec.subgridspec(2, 1, height_ratios=[3.2, 1], hspace=0.08)
    ax = fig.add_subplot(sub[0]); axh = fig.add_subplot(sub[1], sharex=ax)
    b, V = r.params, r.cov
    xr = np.linspace(0, np.quantile(d[raw], 0.995), 300)
    x = np.log1p(xr); X = np.column_stack([x, x ** 2]); idx = [v, v + '2']
    y = X @ b[idx].values
    se = np.sqrt(np.einsum('ij,jk,ik->i', X, V.loc[idx, idx].values, X))
    b1, b2 = b[v], b[v + '2']
    tp = -b1 / (2 * b2); g = np.array([-1 / (2 * b2), b1 / (2 * b2 ** 2)])
    tse = np.sqrt(g @ V.loc[idx, idx].values @ g)
    tpr, lo, hi = np.expm1(tp), np.expm1(tp - Z * tse), np.expm1(tp + Z * tse)
    share = (d[raw] > tpr).mean()
    ax.axvspan(lo, hi, color=LIGHT, alpha=0.6, lw=0, zorder=0)
    ax.fill_between(xr, y - Z * se, y + Z * se, color=color, alpha=0.2, lw=0)
    ax.plot(xr, y, color=color, lw=1.4)
    ax.axvline(tpr, color=INK, lw=0.5, ls=DASH)
    ax.text(tpr, 1.0, f' Turning point {tpr:.2f}{unit}\n 95% CI {lo:.2f}–{hi:.2f}{unit}',
            transform=ax.get_xaxis_transform(), fontsize=5.8, va='top', ha='left')
    hline0(ax)
    ax.set_ylabel('Partial effect on\nln(1 + CO$_2$)')
    plt.setp(ax.get_xticklabels(), visible=False); ax.tick_params(axis='x', length=0)
    ax.spines['bottom'].set_visible(False)
    trim(ax, 'y')
    vals = d[raw].clip(upper=xr[-1])
    bins = np.linspace(0, xr[-1], 41)
    cnt, edges = np.histogram(vals, bins=bins)
    ctr = (edges[:-1] + edges[1:]) / 2
    axh.bar(ctr, cnt / cnt.sum() * 100, width=np.diff(edges) * 0.9,
            color=[color if c > tpr else '#cfcfcf' for c in ctr], lw=0)
    axh.set_yscale('log'); axh.set_ylim(0.01, 100); axh.set_yticks([0.1, 10]); axh.set_yticklabels(['0.1', '10'])
    axh.set_ylabel('% of\npixel-years', fontsize=6)
    axh.text(0.98, 0.95, f'{share:.1%} of pixel-years beyond', transform=axh.transAxes, ha='right', va='top',
             fontsize=5.8, color=color)
    axh.set_xlabel(xlab); axh.set_xlim(0, xr[-1])
    panel_tag(ax, tag, x=-0.2, y=1.02)
    return ax


def fig2():
    fig = plt.figure(figsize=(7.2, 4.9))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.55, width_ratios=[1, 1])

    # a: β_height by initial tercile — the sign flips
    ax = fig.add_subplot(gs[0, 0])
    LIGHT_H = mix(C_HEIGHT, 0.5)
    for an, labs, off, c, mk, ls in [
            ('H5a by baseline height tercile (2001–03 pixel mean)', ['h1 low', 'h2 mid', 'h3 high'], -0.09, C_HEIGHT,
             'o', '-'),
            ('H5b by baseline built-up tercile (2001–03 pixel mean)', ['u1 low', 'u2 mid', 'u3 high'], 0.09, LIGHT_H,
             'D', (0, (3, 1.5)))]:
        bs = []
        for j, l in enumerate(labs):
            r = get(hc, an, 'Full', f'ln_height|{l}')
            est(ax, j + off, r.b, r.se, c, p=r.p, ms=4.4 if mk == 'o' else 3.8, marker=mk)
            bs.append(r.b)
        ax.plot(np.arange(3) + off, bs, color=c, lw=0.7, ls=ls, zorder=2)
    hline0(ax)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f'Low\n<{H_CUT[1]:.3f} m', f'Middle\n{H_CUT[1]:.3f}–{H_CUT[2]:.2f} m',
                        f'High\n>{H_CUT[2]:.2f} m'], fontsize=6)
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.5, 1.4); ax.set_yticks([-0.4, 0, 0.4, 0.8, 1.2])
    ax.set_xlabel('Initial (2001–03) tercile (height range)')
    ax.set_ylabel(BH + ' (95% CI), 2001–18')
    ax.text(2.45, 0.08, 'Taller → more CO$_2$', ha='right', va='bottom', fontsize=6, color=POS)
    ax.text(2.45, -0.48, 'Taller → less CO$_2$', ha='right', va='bottom', fontsize=6, color=NEG)
    ax.legend(handles=[Line2D([], [], color=C_HEIGHT, marker='o', ms=4, lw=0.7, label='Terciles of initial height'),
                       Line2D([], [], color=LIGHT_H, marker='D', ms=3.6, lw=0.7, ls=(0, (3, 1.5)),
                              label='Terciles of initial built-up fraction')],
              loc='upper right', fontsize=6)
    trim(ax, 'y')
    panel_tag(ax, 'a', x=-0.2, y=1.02)

    # b, c: quadratic curves with distributions
    print('  fitting quadratic (main spec)...')
    r, d = pv.quad_fit()
    curve_panel(fig, gs[0, 1], r, d, 'h', 'height_m', 'Pixel-mean building height (m)', C_HEIGHT, 'b', ' m')
    curve_panel(fig, gs[1, 0], r, d, 'u', 'urban_frac', 'Built-up fraction', C_URBAN, 'c', '')

    # d: where the dense pixels are
    ax = fig.add_subplot(gs[1, 1])
    comp = pd.crosstab(pix.region, pix.ter, normalize='index')[['Low', 'Mid', 'High']]
    npx = pix.region.value_counts()
    comp = comp.sort_values('High')
    tc = {'Low': '#f6dcc0', 'Mid': '#efa766', 'High': '#a85410'}
    left = np.zeros(len(comp))
    for t in ['High', 'Mid', 'Low']:
        ax.barh(range(len(comp)), comp[t], left=left, color=tc[t], height=0.74, lw=0)
        left += comp[t].values
    for i, s in enumerate(comp.High):
        ax.text(s - 0.015, i, f'{s:.0%}', ha='right', va='center', fontsize=5.4, color='white')
    ax.set_yticks(range(len(comp))); ax.set_yticklabels([f'{r_} ({npx[r_]:,})' for r_ in comp.index], fontsize=6)
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(['0', '50', '100'])
    ax.set_xlabel('Share of pixels (%)')
    ax.legend(handles=[Patch(color=tc[t], label=t) for t in ['High', 'Mid', 'Low']], ncol=3, loc='lower right',
              bbox_to_anchor=(1.0, 1.0), fontsize=6, handlelength=1, columnspacing=1)
    ax.text(0.0, 1.02, 'Initial height tercile', transform=ax.transAxes, fontsize=6, va='bottom')
    ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
    panel_tag(ax, 'd', x=-0.62, y=1.02)
    save(fig, 'fig2_density')


# ════════════════════════════════════════════════════════════════════════════
# Fig. 3
# ════════════════════════════════════════════════════════════════════════════
def fig3():
    fig = plt.figure(figsize=(7.2, 4.7))
    gs = fig.add_gridspec(2, 1, hspace=0.55, height_ratios=[1, 1])
    top = gs[0].subgridspec(1, 2, width_ratios=[1.0, 2.0], wspace=0.42)
    bot = gs[1].subgridspec(1, 3, width_ratios=[0.8, 1.05, 1.3], wspace=0.45)

    # a: sector mix by initial-height tercile (direct labels instead of a legend)
    sec = pd.read_pickle(EDGAR_SECTORS)
    s = panel[['row', 'col', 'year', 'pid', 'co2_kt']].merge(sec, on=['row', 'col', 'year'], how='left')
    s['ter'] = s.pid.map(H_TER)
    t = s.groupby('ter')[['co2_kt', 'co2_ENE_kt', 'co2_IND_kt', 'co2_RCO_kt', 'co2_TRO_kt']].sum()
    sh = pd.DataFrame({k: t[f'co2_{k}_kt'] / t.co2_kt for k in ['IND', 'RCO', 'TRO', 'ENE']})
    sh['Other'] = 1 - sh.sum(axis=1)
    ax = fig.add_subplot(top[0, 0])
    bottom = np.zeros(3)
    T = ['Low', 'Mid', 'High']
    for k in ['IND', 'RCO', 'TRO', 'ENE', 'Other']:
        vals = sh.loc[T, k].values
        ax.bar(range(3), vals, bottom=bottom, color=SEC_COL[k], width=0.68, lw=0)
        for i, val in enumerate(vals):
            if val > 0.07:
                ax.text(i, bottom[i] + val / 2, f'{val:.0%}', ha='center', va='center', fontsize=5.4,
                        color='white' if k in ('IND', 'ENE', 'TRO') else INK)
        ax.text(2.42, bottom[2] + vals[2] / 2, SEC_NAME.get(k, k), ha='left', va='center', fontsize=5.8,
                color=SEC_COL[k] if k not in ('Other', 'RCO') else ('#3c8a8c' if k == 'RCO' else MUTED))
        bottom += vals
    ax.set_xticks(range(3)); ax.set_xticklabels(T)
    ax.set_xlim(-0.5, 3.75)
    ax.set_xlabel('Initial height tercile')
    ax.set_ylim(0, 1); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(['0', '50', '100'])
    ax.set_ylabel('Share of CO$_2$, 2001–18 (%)')
    trim(ax, 'y')
    panel_tag(ax, 'a', x=-0.38, y=1.02)

    # b: β_height by sector, dense vs low-rise pixels
    ax = fig.add_subplot(top[0, 1])
    sectors = ['TOTAL', 'IND', 'RCO', 'TRO', 'ENE']
    lim = (-0.8, 2.0)
    ax.axvspan(-0.8, 0, color='#eef1f6', lw=0, zorder=0)
    for i, sct in enumerate(sectors):
        y = len(sectors) - 1 - i
        c = INK if sct == 'TOTAL' else SEC_COL[sct]
        rh = get(cov, f'V4b {sct}', 'Full', 'ln_height|h3 high')
        rl = get(cov, f'V4b {sct}', 'Full', 'ln_height|h1 low')
        est(ax, y + 0.16, rh.b, rh.se, c, p=rh.p, horizontal=True, ms=4.6, lim=lim)
        est(ax, y - 0.16, rl.b, rl.se, GREY, p=rl.p, horizontal=True, ms=3.4, marker='s', lim=lim, lw=0.8)
        ax.text(rh.b, y + 0.42, f'{rh.b:+.2f}', ha='center', va='bottom', fontsize=5.6, color=c)
    hline0(ax, horizontal=True)
    ax.set_yticks(range(len(sectors))); ax.set_yticklabels([SEC_NAME[k] for k in sectors][::-1])
    for tl, k in zip(ax.get_yticklabels(), sectors[::-1]):
        tl.set_color({'TOTAL': INK, 'RCO': '#3c8a8c'}.get(k, SEC_COL.get(k, INK)))
    ax.set_xlim(*lim); ax.set_ylim(-0.6, len(sectors) - 0.15)
    ax.set_xlabel(BH + ' (95% CI), 2001–18')
    ax.text(-0.78, 0.62, 'Emissions fall\nas height rises', fontsize=5.8, color=NEG, va='center')
    ax.legend(handles=[Line2D([], [], marker='o', ls='-', ms=4, color=INK, label='Initially dense (high tercile)'),
                       Line2D([], [], marker='s', ls='-', ms=3.2, lw=0.8, color=GREY,
                              label='Initially low-rise (low tercile)')],
              loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=6)
    trim(ax, 'x')
    panel_tag(ax, 'b', x=-0.2, y=1.02)

    # c: schematic — own pixel and its eight neighbours
    ax = fig.add_subplot(bot[0, 0])
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.4, 2.4); ax.set_aspect('equal'); ax.axis('off')
    sz = 1.3
    for i in range(3):
        for j in range(3):
            centre = (i, j) == (1, 1)
            ax.add_patch(Rectangle(((j - 1.5) * sz, (i - 1.5) * sz), sz, sz,
                                   facecolor=mix(NEG, 0.85) if centre else mix(POS, 0.45), edgecolor='white', lw=1.2))
    for ang in range(0, 360, 45):
        dx, dy = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        r0, r1 = (0.42, 1.05) if ang % 90 == 0 else (0.55, 1.35)
        ax.add_patch(FancyArrowPatch((dx * r0, dy * r0), (dx * r1, dy * r1), arrowstyle='-|>', mutation_scale=5,
                                     lw=0.6, color='white', zorder=5))
    ax.text(0, 0, 'Own', ha='center', va='center', fontsize=6, color='white', zorder=6)
    ax.text(0, -2.0, 'Industry moves out of\ndense cores to neighbours?', ha='center', va='top', fontsize=5.8,
            color=INK2)
    ax.text(0, 2.05, 'Eight neighbours', ha='center', va='bottom', fontsize=6, color=POS)
    ax.text(-2.2, 2.75, 'c', fontsize=8, fontweight='bold', va='bottom')

    # c (estimates): own vs neighbour coefficients, estimated jointly
    ax = fig.add_subplot(bot[0, 1])
    for k, (var, c) in enumerate([('ln_height', NEG), ('nb_height', POS)]):
        for i, p in enumerate(P3):
            r = get(hc, 'H1 neighbours', p, var)
            est(ax, k * 3.7 + i + (0.3 if p == 'Full' else 0), r.b, r.se, c, p=r.p, ms=3.8 if p != 'Full' else 4.4)
    hline0(ax)
    ax.set_xticks([0, 1, 2.3, 3.7, 4.7, 6.0])
    ax.set_xticklabels(['2001–09', '2010–18', '2001–18'] * 2, fontsize=5.6, rotation=90)
    ax.set_xlim(-0.6, 6.6); ax.set_ylim(-0.6, 0.8); ax.set_yticks([-0.5, 0, 0.5])
    ax.set_ylabel(BH + ' (95% CI)')
    ax.text(1.15, 0.78, 'Own pixel', ha='center', va='top', fontsize=6, color=NEG)
    ax.text(4.85, 0.78, 'Neighbours', ha='center', va='top', fontsize=6, color=POS)
    ax.set_title('Estimated jointly', fontsize=6.5, pad=3)
    trim(ax, 'y')

    # d: pixel vs city scale
    ax = fig.add_subplot(bot[0, 2])
    rows = [('ref', 'Pixels\nEDGAR'), ('H2 city EDGAR country_year', 'Cities\nEDGAR'),
            ('H2 city ODIAC country_year', 'Cities\nODIAC')]
    ax.axvspan(0.5, 2.6, color='#f4f4f4', lw=0, zorder=0)
    for k, (an, lab) in enumerate(rows):
        for i, p in enumerate(P3):
            r = get(hc, an, p, 'ln_height')
            est(ax, k + (i - 1) * 0.24, r.b, r.se, C_HEIGHT if p == 'Full' else mix(C_HEIGHT, 0.5), p=r.p,
                ms=4.4 if p == 'Full' else 3.2, lw=1.0 if p == 'Full' else 0.8)
    hline0(ax)
    ax.set_xticks(range(3)); ax.set_xticklabels([r_[1] for r_ in rows], fontsize=6)
    ax.set_xlim(-0.5, 2.6); ax.set_ylim(-1.05, 0.95); ax.set_yticks([-1, -0.5, 0, 0.5])
    ax.set_ylabel(BH + ' (95% CI)')
    ax.set_title('City scale: taller cities do not emit less', fontsize=6.5, pad=3)
    ax.text(1.55, 0.93, '791 cities', ha='center', va='top', fontsize=5.8, color=INK2)
    ax.legend(handles=[Line2D([], [], marker='o', ls='-', ms=4, color=C_HEIGHT, label='2001–18'),
                       Line2D([], [], marker='o', ls='-', ms=3.2, lw=0.8, color=mix(C_HEIGHT, 0.5),
                              label='2001–09, 2010–18')], loc='lower left', fontsize=5.8)
    trim(ax, 'y')
    panel_tag(ax, 'd', x=-0.28, y=1.02)
    save(fig, 'fig3_sectors')


# ════════════════════════════════════════════════════════════════════════════
# Fig. 4
# ════════════════════════════════════════════════════════════════════════════
def fig4():
    d = reg[(reg.fe == 'S2 country×year') & (reg.se_type == 'city cluster')]
    full = d[d.period == 'Full'].set_index('region')
    fig = plt.figure(figsize=(7.2, 6.1))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.6], hspace=0.08)
    top = gs[0].subgridspec(1, 2, wspace=0.04)
    bot = gs[1].subgridspec(1, 2, width_ratios=[1, 1.08], wspace=0.08)

    cities = pix.groupby('city_id')[['pixel_lon', 'pixel_lat']].mean()
    cx, cy = proj(cities.pixel_lon.values, cities.pixel_lat.values)
    cmap = mpl.colors.LinearSegmentedColormap.from_list('div', [NEG, mix(NEG, 0.35), '#f7f7f7', mix(POS, 0.35), POS])
    for k, (v, title, vmax) in enumerate([('urban', 'Built-up fraction, ' + BU, 6),
                                          ('height', 'Building height, ' + BH, 1.2)]):
        ax = fig.add_subplot(top[0, k])
        w = basemap(ax)
        norm = mpl.colors.TwoSlopeNorm(0, -vmax, vmax)
        for rg, g in w[w.region.notna()].groupby('region'):
            if rg not in full.index:
                continue
            r = full.loc[rg]
            sig = r[f'p_{v}'] < 0.05
            fc = cmap(norm(np.clip(r[f'b_{v}'], -vmax, vmax))) if sig else '#f7f7f7'
            g.plot(ax=ax, color=fc, edgecolor='white', linewidth=0.15, zorder=2, hatch=None if sig else '//////')
        ax.scatter(cx, cy, s=0.25, c=INK, lw=0, zorder=4, alpha=0.6, rasterized=True)
        ax.text(0.06, 1.0, title + ', 2001–18', transform=ax.transAxes, ha='left', va='bottom', fontsize=6.8)
        cax = ax.inset_axes([0.05, 0.1, 0.26, 0.04])
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal')
        cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=5.4, length=1.5, width=0.4, pad=1)
        cb.set_ticks([-vmax, 0, vmax])
        cax.set_title('Coefficient, P < 0.05', fontsize=5.4, pad=2)
        ax.add_patch(Rectangle((0.05, 0.3), 0.035, 0.055, transform=ax.transAxes, facecolor='#f7f7f7',
                               hatch='//////', edgecolor=MUTED, lw=0.3))
        ax.text(0.095, 0.327, 'Not significant', transform=ax.transAxes, fontsize=5.4, va='center')
        panel_tag(ax, 'ab'[k], x=0.04, y=1.0)

    cols = [(v, p) for v in ('urban', 'height') for p in P3]
    groups = [('Built-up fraction', C_URBAN), ('Building height', C_HEIGHT)]

    # c: sub-region × period
    order = full.sort_values('n_city', ascending=False).index.tolist()

    def rcell(ax, x, y, rg, key):
        v, p = key
        r = d[(d.region == rg) & (d.period == p)].iloc[0]
        b, pv_ = r[f'b_{v}'], r[f'p_{v}']
        if pv_ < 0.05:
            box(ax, x, y, POS if b > 0 else NEG)
            ax.text(x, y, f'{b:.1f}' if abs(b) >= 1 else f'{b:.2f}', ha='center', va='center', fontsize=5.2,
                    color='white')
        else:
            box(ax, x, y, 'white', LIGHT)

    nsig = {(v, sgn): int(((d[f'p_{v}'] < 0.05) & (np.sign(d[f'b_{v}']) == sgn)).sum())
            for v in ('urban', 'height') for sgn in (1, -1)}
    ax = fig.add_subplot(bot[0, 0])
    coef_table(ax, order, cols, rcell, [f'{r_} ({int(full.n_city[r_])})' for r_ in order], groups, xleft=-5.0,
               tag='c', title='Sub-regions (number of cities)',
               foot=f'Coloured, P < 0.05 (red, positive; blue, negative). Of 36 estimates each,\n'
                    f'built-up: {nsig["urban", 1]} positive, {nsig["urban", -1]} negative; '
                    f'height: {nsig["height", 1]} positive, {nsig["height", -1]} negative.')

    # d: cities passing the dual-source screen
    f = fdr.copy()
    keep = f.groupby('city_name')[['robust_p_urban', 'robust_p_height']].any().any(axis=1)
    cl = f.drop_duplicates('city_name').sort_values(['region', 'n_pix'], ascending=[True, False])
    cl = cl[cl.city_name.map(keep) & (cl.city_name != 'Comilla')]   # EDGAR/ODIAC coefficients differ >20-fold

    def ccell(ax, x, y, c, key):
        v, p = key
        r = f[(f.city_name == c) & (f.period == p)].iloc[0]
        col = POS if r[f'edgar_b_{v}'] > 0 else NEG
        if r[f'robust_q_{v}']:
            box(ax, x, y, col)
        elif r[f'robust_p_{v}']:
            box(ax, x, y, 'white', col, hatch='/////', lw=0.8)
        else:
            box(ax, x, y, 'white', LIGHT)

    ax = fig.add_subplot(bot[0, 1])
    coef_table(ax, cl.city_name.tolist(), cols, ccell, [f'{c} ({rg})' for c, rg in zip(cl.city_name, cl.region)],
               groups, xleft=-6.0, tag='d', title='Cities with ≥ 30 pixels, EDGAR and ODIAC agreeing',
               foot='Filled, significant after FDR correction (q < 0.05); hatched,\n'
                    'P < 0.05 only. Red, positive; blue, negative.')
    save(fig, 'fig4_regions')


if __name__ == '__main__':
    which = sys.argv[1:] or ['fig1', 'fig2', 'fig3', 'fig4']
    for w_ in which:
        print(w_)
        globals()[w_]()
