"""Extended Data figures.

  fig/ed1_workflow.png          ED Fig. 1  data and analysis workflow
  fig/ed2_se.png                ED Fig. 2  main estimates under alternative standard errors
  fig/ed3_trajectories.png      ED Fig. 3  emission trajectory types
  fig/ed4_height_validation.png ED Fig. 4  Yu et al. height vs GHS-BUILT-V/S height, 2018
  fig/ed5_city_maps.png         ED Fig. 5  outward and upward contributions in the cities passing the screen

Run the analysis scripts first. Usage: python figures_ed.py [ed1 ed2 ed3 ed4 ed5]
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon, Rectangle, Circle, FancyArrowPatch, PathPatch
from matplotlib.path import Path as MPath
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_common import *                  # noqa: F401,F403  style, tables, dot(), zero(), save(), load_world()
from paths import PANEL, PIXELS, PROC, FIG
from style import panel_tag, INK, INK2, MUTED, LIGHT, NAVY, RED, TEAL, C_URBAN, C_HEIGHT, BAND, GREY
import style

warnings.filterwarnings('ignore')


# ════════════════════════════════════════════════════════════════════════════
# ED Fig. 1  workflow
# ════════════════════════════════════════════════════════════════════════════
def ed1():
    W, H = 180, 104
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect('equal'); ax.axis('off')

    FS, LW = 6.5, 0.5
    GREY = '#8c8c8c'
    rng = np.random.default_rng(7)


    def text(x, y, s, fs=FS, ha='left', va='center', color=INK, weight='normal', z=10, **kw):
        return ax.text(x, y, s, fontsize=fs, ha=ha, va=va, color=color, fontweight=weight, linespacing=1.3,
                       zorder=z, **kw)


    def line(xs, ys, c=INK, lw=LW, z=5, **kw):
        ax.plot(xs, ys, color=c, lw=lw, zorder=z, solid_capstyle='butt', **kw)


    def arrow(p0, p1, c=INK, lw=LW, ms=5.5):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=ms, lw=lw, color=c, shrinkA=0,
                                     shrinkB=0, zorder=6))


    def field(n, k=4, smooth=2.2):
        """Smooth random surface in [0, 1] on an n x n grid (sum of Gaussian bumps)."""
        yy, xx = np.mgrid[0:n, 0:n]
        z = np.zeros((n, n))
        for _ in range(k):
            cx, cy = rng.uniform(1, n - 2, 2)
            z += rng.uniform(0.5, 1) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * smooth ** 2))
        return (z - z.min()) / (z.max() - z.min())


    def ramp(c):
        return LinearSegmentedColormap.from_list('r', ['#ffffff', c])


    # ═══════════════════════════ top row ═════════════════════════════════════
    YT = 99.5                                   # stage titles
    text(3, YT, 'Gridded inputs', weight='bold', fs=7)
    text(99.0, YT, 'Pixel panel', weight='bold', fs=7)
    text(129, YT, 'Main specification', weight='bold', fs=7)

    # ── stacked layers (oblique projection) ──────────────────────────────────
    N, LWID, DEP, SK = 9, 24.0, 8.0, 9.0      # cells, layer width, depth, skew
    X0 = 4.0


    def layer(y, kind):
        def P(i, j):
            return (X0 + i * LWID / N + j * SK / N, y + j * DEP / N)
        if kind == 'cities':
            ax.add_patch(Polygon([P(0, 0), P(N, 0), P(N, N), P(0, N)], facecolor='white', edgecolor=INK, lw=LW,
                                 zorder=3))
            for cx, cy, r in [(2.6, 5.6, 1.5), (6.2, 3.0, 2.0), (6.8, 7.0, 1.0)]:
                th = np.linspace(0, 2 * np.pi, 40)
                rr = r * (1 + 0.18 * np.sin(3 * th + cx))
                ax.add_patch(Polygon([P(cx + a * np.cos(t), cy + a * np.sin(t)) for a, t in zip(rr, th)],
                                     facecolor='#e6e6e6', edgecolor=INK2, lw=0.4, zorder=4))
            return
        z = field(N, k=3 if kind != 'cov' else 5)
        cmap = {'co2': ramp('#4d4d4d'), 'urban': ramp(C_URBAN), 'height': ramp(C_HEIGHT), 'cov': ramp('#a6a6a6')}[kind]
        if kind == 'height':
            z = z ** 2.2                          # tall buildings are rare
        for i in range(N):
            for j in range(N):
                ax.add_patch(Polygon([P(i, j), P(i + 1, j), P(i + 1, j + 1), P(i, j + 1)],
                                     facecolor=cmap(0.08 + 0.85 * z[j, i]), edgecolor='white', lw=0.15, zorder=3))
        ax.add_patch(Polygon([P(0, 0), P(N, 0), P(N, N), P(0, N)], facecolor='none', edgecolor=INK, lw=LW,
                             zorder=4))


    layers = [('cities', 'Urban centres', 'GHS-UCDB · 791 cities, 12 sub-regions', INK),
              ('cov', 'Population · GDP · night light', 'GPW v4.11 · Kummu et al. · 30″', INK),
              ('height', 'Building height', 'Yu et al. · 0.05°', C_HEIGHT),
              ('urban', 'Built-up fraction', 'MODIS MCD12Q1 · 500 m', C_URBAN),
              ('co2', 'CO$_2$ emissions', 'EDGAR v2025 · 0.1° · ODIAC v2022 · 1 km', INK)]
    GAP = 8.2
    YB = 55.5
    LX = X0 + LWID + SK + 3.5                   # label column
    for k, (kind, name, src, c) in enumerate(layers):
        y = YB + k * GAP
        layer(y, kind)
        ym = y + DEP / 2
        xr = X0 + LWID + SK / 2
        line([xr + 0.6, LX - 0.8], [ym, ym], c=GREY, lw=0.35, z=2)
        text(LX, ym + 1.25, name, fs=6.4, color=c, weight='bold')
        text(LX, ym - 1.6, src, fs=5.6, color=MUTED)

    # ── pixel x year panel ───────────────────────────────────────────────────
    PX, PY, PW, PH = 101.0, 60.0, 20.0, 31.0
    nr, nc = 16, 9
    zz = np.cumsum(rng.normal(0.05, 0.25, (nr, nc)), axis=1) + rng.normal(0, 1, (nr, 1))
    zz = (zz - zz.min()) / (zz.max() - zz.min())
    cm = ramp('#4d4d4d')
    for i in range(nr):
        for j in range(nc):
            ax.add_patch(Rectangle((PX + j * PW / nc, PY + PH - (i + 1) * PH / nr), PW / nc, PH / nr,
                                   facecolor=cm(0.1 + 0.75 * zz[i, j]), edgecolor='white', lw=0.2, zorder=3))
    ax.add_patch(Rectangle((PX, PY), PW, PH, facecolor='none', edgecolor=INK, lw=LW, zorder=4))
    text(PX + PW / 2, PY - 2.0, '2001 → 2018', fs=5.8, ha='center', color=INK2)
    text(PX - 1.6, PY + PH / 2, '6,523 pixels', fs=5.8, ha='center', color=INK2, rotation=90)
    text(PX + PW / 2, PY - 6.0, '111,139 pixel-years', fs=5.6, ha='center', color=MUTED)

    # inputs -> panel
    xin = 81.5
    arrow((xin, PY + PH / 2), (PX - 5.0, PY + PH / 2))
    text((xin + PX - 5) / 2, PY + PH / 2 + 4.4, 'area-weighted\nto 0.1°', fs=5.6, ha='center', color=MUTED)
    text((xin + PX - 5) / 2, PY + PH / 2 - 4.6, '5-yearly →\nannual', fs=5.6, ha='center', color=MUTED)

    # panel -> model
    arrow((PX + PW + 2.0, PY + PH / 2), (127.0, PY + PH / 2))

    # ── main specification ───────────────────────────────────────────────────
    MX = 129.0
    R = fig.canvas.get_renderer()


    def rich(x, y, parts, fs=7.0):
        inv = ax.transData.inverted()
        for s, c in parts:
            t = text(x, y, s, fs=fs, color=c)
            x = inv.transform((t.get_window_extent(R).x1, 0))[0]


    rich(MX, 87.5, [(r'$\ln(1+\mathrm{CO_2})_{it}\ =\ $', INK), (r'$\beta_\mathrm{urban}$', C_URBAN),
                    (r'$\,\ln(1+\mathrm{urban})_{it}$', INK)])
    rich(MX + 4.0, 81.5, [(r'$+\ $', INK), (r'$\beta_\mathrm{height}$', C_HEIGHT),
                          (r'$\,\ln(1+\mathrm{height})_{it}$', INK)])
    rich(MX + 4.0, 75.5, [(r'$+\ \alpha_i\ +\ \delta_{c(i)t}\ +\ \varepsilon_{it}$', INK)])
    line([MX, 178], [70.6, 70.6], c=LIGHT, lw=0.5)
    defs = [(r'$\alpha_i$', 'pixel fixed effects'), (r'$\delta_{c(i)t}$', 'country × year fixed effects'),
            ('SE', 'clustered by city (791)'), ('T', '2001–2018, 2001–09, 2010–18')]
    for k, (sym, d) in enumerate(defs):
        yy = 67.4 - k * 3.4
        text(MX, yy, sym, fs=6.0, color=INK2)
        text(MX + 8.0, yy, d, fs=6.0, color=INK2)

    # ═══════════════════════════ bottom row ══════════════════════════════════
    YS = 48.0                                   # separator / bus
    CW = 174 / 4
    cols = [3 + k * CW for k in range(4)]
    xm = 152.0
    line([xm, xm], [53.4, YS + 2.2], c=INK, lw=LW)
    ax.add_patch(Circle((xm, YS + 2.2), 0.55, facecolor=INK, edgecolor='none', zorder=6))

    titles = ['Robustness', 'Initial density', 'Sectors and neighbours', 'Regions and cities']
    desc = ['Alternative fixed effects and standard\nerrors; population, GDP and night-\nlight controls; per-capita emissions',
            'Interactions with terciles of 2001–03\nheight and built-up fraction;\nquadratic terms and turning points',
            'Four EDGAR sectors; height and\nbuilt-up fraction of eight neighbours;\ncity-year panel, EDGAR and ODIAC',
            '12 sub-regional models; 22 city\nmodels screened for EDGAR–ODIAC\nagreement (Benjamini–Hochberg)']
    refs = ['Fig. 1 · Extended Data Fig. 2', 'Fig. 2', 'Fig. 3', 'Fig. 4 · Extended Data Fig. 5']

    SY0, SW, SH = 25.5, 22.0, 13.0             # miniature y, w, h

    for k in range(4):
        x0 = cols[k] + 1.0
        if k:
            line([cols[k] - 0.5, cols[k] - 0.5], [3, 44], c=LIGHT, lw=0.5, z=1)
        ax.add_patch(Circle((x0 + 2.0, 44.0), 1.9, facecolor='white', edgecolor=INK, lw=LW, zorder=6))
        text(x0 + 2.0, 43.95, str(k + 1), fs=6.2, ha='center', weight='bold')
        text(x0 + 5.0, 44.0, titles[k], fs=7, weight='bold')
        text(x0 + 0.5, 19.0, desc[k], fs=5.9, va='top', color=INK2)
        text(x0 + 0.5, 5.0, refs[k], fs=5.8, color=MUTED)
        bx, by = x0 + 4.0, SY0

        if k == 0:   # forest plot: estimates stay on one side of zero
            zx = bx + 4.0
            line([zx, zx], [by, by + SH], c=INK, lw=0.4, ls=(0, (2, 1.5)))
            est = [(11.0, 3.0), (9.8, 3.4), (11.8, 2.6), (10.6, 3.8), (9.0, 3.2), (11.2, 3.4)]
            for i, (m, e) in enumerate(est):
                yy = by + SH - 1.4 - i * 2.05
                line([bx + m - e, bx + m + e], [yy, yy], c=C_URBAN, lw=0.6)
                ax.add_patch(Circle((bx + m, yy), 0.55, facecolor=C_URBAN, edgecolor='none', zorder=6))
            line([bx, bx + SW], [by, by], c=INK, lw=0.4)
            text(zx, by - 1.5, '0', fs=5.2, ha='center', color=MUTED)

        elif k == 1:  # quadratic with turning point, over initial-height terciles
            for t, sh in enumerate(['#f4f4f4', '#e9e9e9', '#dddddd']):
                ax.add_patch(Rectangle((bx + t * SW / 3, by), SW / 3, SH, facecolor=sh, edgecolor='none', zorder=2))
            xs = np.linspace(0, 1, 60)
            ys = 4.2 * xs - 3.6 * xs ** 2
            line(bx + xs * SW, by + 2.0 + ys * SH / 1.45, c=C_HEIGHT, lw=0.9, z=6)
            tp = 4.2 / 7.2
            line([bx + tp * SW] * 2, [by, by + SH], c=INK, lw=0.4, ls=(0, (2, 1.5)))
            line([bx, bx + SW], [by, by], c=INK, lw=0.4)
            line([bx, bx], [by, by + SH], c=INK, lw=0.4)
            for t, s in enumerate(['low', 'mid', 'high']):
                text(bx + (t + 0.5) * SW / 3, by - 1.5, s, fs=5.0, ha='center', color=MUTED)

        elif k == 2:  # own pixel and its eight neighbours
            cs = 4.2
            gx, gy = bx + (SW - 3 * cs) / 2, by + (SH - 3 * cs) / 2
            for i in range(3):
                for j in range(3):
                    own = i == 1 and j == 1
                    ax.add_patch(Rectangle((gx + i * cs, gy + j * cs), cs, cs,
                                           facecolor=C_HEIGHT if own else '#ededed', alpha=0.9 if own else 1,
                                           edgecolor='white', lw=0.8, zorder=3))
            ax.add_patch(Rectangle((gx, gy), 3 * cs, 3 * cs, facecolor='none', edgecolor=INK, lw=0.4, zorder=4))
            c = (gx + 1.5 * cs, gy + 1.5 * cs)
            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)]:
                n = np.hypot(dx, dy)
                arrow((c[0] + dx / n * 1.2, c[1] + dy / n * 1.2), (c[0] + dx * cs * 0.95, c[1] + dy * cs * 0.95),
                      c=INK2, lw=0.4, ms=3.5)

        else:         # EDGAR vs ODIAC sign agreement
            cx, cy = bx + SW / 2, by + SH / 2
            ax.add_patch(Rectangle((cx, cy), SW / 2, SH / 2, facecolor='#f1f1f1', edgecolor='none', zorder=2))
            ax.add_patch(Rectangle((bx, by), SW / 2, SH / 2, facecolor='#f1f1f1', edgecolor='none', zorder=2))
            line([bx, bx + SW], [cy, cy], c=INK, lw=0.4)
            line([cx, cx], [by, by + SH], c=INK, lw=0.4)
            pts = rng.normal(0, 1, (22, 2)) * [SW / 6, SH / 6]
            pts[:, 1] = 0.7 * pts[:, 0] * SH / SW + 0.6 * pts[:, 1]
            for px, py in pts:
                px, py = np.clip(px, -SW / 2 + 0.8, SW / 2 - 0.8), np.clip(py, -SH / 2 + 0.8, SH / 2 - 0.8)
                agree = px * py > 0 and abs(px) > 2.0
                col = INK2 if agree else 'white'
                ax.add_patch(Circle((cx + px, cy + py), 0.55, facecolor=col, edgecolor=INK2 if agree else GREY,
                                    lw=0.35, zorder=6))
            text(cx, by - 1.5, 'EDGAR', fs=5.0, ha='center', color=MUTED)
            text(bx - 1.6, cy, 'ODIAC', fs=5.0, ha='center', color=MUTED, rotation=90)

        arrow((x0 + 2.0, YS + 2.2), (x0 + 2.0, 46.4), lw=LW, ms=4.5)
    line([cols[0] + 3.0, xm], [YS + 2.2, YS + 2.2], c=INK, lw=LW)

    fig.savefig(FIG / 'ed1_workflow.png', facecolor='white', dpi=450)
    plt.close(fig)
    print('  saved', FIG / 'ed1_workflow.png')


def ed2():
    d = rob[rob.fe == 'S2 country×year']
    se_types = ['pixel cluster', 'city cluster', 'city+year cluster', 'Conley 50 km', 'Conley 100 km',
                'Conley 250 km', 'Driscoll–Kraay']
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, v, color, title in [(axes[0], 'urban', C_URBAN, B_URBAN), (axes[1], 'height', C_HEIGHT, B_HEIGHT)]:
        for i, s in enumerate(se_types):
            y = len(se_types) - 1 - i
            if s == 'city cluster':
                ax.axhspan(y - 0.45, y + 0.45, color=BAND, lw=0, zorder=0)
            for p in PERIODS:
                r = d[(d.se_type == s) & (d.period == p)].iloc[0]
                dot(ax, r[f'b_{v}'], y + P_OFF_H[p], r[f'se_{v}'], PC, p, p=r[f'p_{v}'])
        zero(ax)
        ax.set_title(f'{title}, pixel FE + country × year FE', loc='left', color=INK)
        ax.set_xlabel('Coefficient (95% CI)')
    axes[0].set_yticks(range(len(se_types)))
    axes[0].set_yticklabels([s + (' (main)' if s == 'city cluster' else '') +
                             (' †' if s == 'Driscoll–Kraay' else '') for s in se_types][::-1])
    axes[0].text(0, -0.28, '† unreliable with T = 9–18; shown for completeness', transform=axes[0].transAxes,
                 fontsize=5.8, color=INK2)
    period_legend(fig, y=-0.12)
    panel_tag(axes[0], 'a', x=-0.30); panel_tag(axes[1], 'b')
    save(fig, 'ed2_se')



# ════════════════════════════════════════════════════════════════════════════
# ED Fig. 3  emission trajectory types
# ════════════════════════════════════════════════════════════════════════════
def ed3():
    zero = style.zero
    GROUPS = ['High-decel', 'Mid-decel', 'Mid-accel', 'Low-accel']
    SHORT = ['High-\ndecel', 'Mid-\ndecel', 'Mid-\naccel', 'Low-\naccel']
    CC = dict(zip(GROUPS, [RED, '#ef9a8f', '#8fb3d9', NAVY]))
    NE = '+proj=natearth +lon_0=0 +datum=WGS84 +units=m +no_defs'

    types = pd.read_pickle(PROC / 'cluster_types.pkl')
    pix = pd.read_pickle(PIXELS)[['row', 'col', 'pixel_lat', 'pixel_lon', 'region']].drop_duplicates(['row', 'col'])
    df = types.merge(pix, on=['row', 'col'], how='left')
    n = df.cluster.value_counts()

    world = load_world().to_crs(NE)
    tr = Transformer.from_crs('EPSG:4326', NE, always_xy=True)
    df['x'], df['y'] = tr.transform(df.pixel_lon.values, df.pixel_lat.values)   # pixel centres

    fig = plt.figure(figsize=(7.2, 5.9))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 2.0], hspace=0.2)
    top = gs[0].subgridspec(1, 3, wspace=0.42)

    for k, (col, ylab) in enumerate([('mean_lco2', 'Mean ln(1 + CO$_2$), 2001–2018'),
                                     ('dmean_lco2', 'Δ mean ln(1 + CO$_2$)\n(2010–18 minus 2001–09)'),
                                     ('dslope_lco2', 'Δ trend slope\n(ln CO$_2$ yr$^{-1}$, late minus early)')]):
        ax = fig.add_subplot(top[0, k])
        bp = ax.boxplot([df.loc[df.cluster == g, col] for g in GROUPS], widths=0.55, patch_artist=True,
                        flierprops=dict(marker='o', ms=1.0, alpha=0.35, mew=0, ls='none'),
                        medianprops=dict(color='white', lw=0.9), whiskerprops=dict(lw=0.5, color=INK),
                        capprops=dict(lw=0), boxprops=dict(lw=0))
        for patch, fl, g in zip(bp['boxes'], bp['fliers'], GROUPS):
            patch.set_facecolor(CC[g]); fl.set(markerfacecolor=CC[g])
        zero(ax, horizontal=False)
        ax.set_xticks(range(1, 5)); ax.set_xticklabels(SHORT, fontsize=6)
        ax.set_ylabel(ylab)
        ax.text(-0.32, 1.06, 'abc'[k], transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom')

    bot = gs[1].subgridspec(1, 2, width_ratios=[2.35, 1], wspace=0.05)

    # d: map
    ax = fig.add_subplot(bot[0, 0])
    LAT_MIN = -58
    lons = np.linspace(-180, 180, 361); lats = np.linspace(LAT_MIN, 90, 200)
    bx = np.concatenate([tr.transform([-180] * 200, lats)[0], tr.transform(lons, [90] * 361)[0],
                         tr.transform([180] * 200, lats[::-1])[0], tr.transform(lons[::-1], [LAT_MIN] * 361)[0]])
    by = np.concatenate([tr.transform([-180] * 200, lats)[1], tr.transform(lons, [90] * 361)[1],
                         tr.transform([180] * 200, lats[::-1])[1], tr.transform(lons[::-1], [LAT_MIN] * 361)[1]])
    clip = PathPatch(MPath(np.column_stack([bx, by])), transform=ax.transData, facecolor='none', edgecolor='none')
    ax.add_patch(clip)
    world.plot(ax=ax, color='#ececec', edgecolor='#bdbdbd', linewidth=0.2, zorder=1)
    for coll in ax.collections:
        coll.set_clip_path(clip)
    for lon in range(-150, 181, 30):
        ax.plot(*tr.transform([lon] * 200, lats), color=GRID, lw=0.3, zorder=0)
    for lat in (-30, 0, 30, 60):
        ax.plot(*tr.transform(lons, [lat] * 361), color=GRID if lat else '#9a9a9a', lw=0.3 if lat else 0.5,
                ls='-' if lat else (0, (2, 2)), zorder=0)
    for g in GROUPS[::-1]:
        s = df[df.cluster == g]
        ax.scatter(s.x, s.y, s=0.9, c=CC[g], lw=0, alpha=0.85, rasterized=True, zorder=3)
    ax.plot(bx, by, color=INK, lw=0.5, zorder=4)
    ax.set_xlim(bx.min() * 1.01, bx.max() * 1.01); ax.set_ylim(by.min() * 1.02, by.max() * 1.01)
    ax.set_aspect('equal'); ax.axis('off')
    ax.legend(handles=[mpatches.Patch(color=CC[g], label=f'{g} ({n[g]:,} pixels)') for g in GROUPS],
              loc='upper center', bbox_to_anchor=(0.5, 0.04), ncol=2, frameon=False, fontsize=6.3,
              handlelength=1.0, columnspacing=1.2)
    ax.text(0.0, 1.0, 'd', transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom')

    # e: composition by sub-region
    ax = fig.add_subplot(bot[0, 1])
    comp = pd.crosstab(df.region, df.cluster, normalize='index')[GROUPS]
    npx = df.region.value_counts()
    comp = comp.loc[npx.index[::-1]]   # largest region at top
    left = np.zeros(len(comp))
    for g in GROUPS:
        ax.barh(range(len(comp)), comp[g], left=left, color=CC[g], height=0.72, edgecolor='white', lw=0.6)
        left += comp[g].values
    ax.set_yticks(range(len(comp)))
    ax.set_yticklabels([f'{r} ({npx[r]:,})' for r in comp.index], fontsize=6)
    ax.yaxis.tick_right(); ax.spines['left'].set_visible(False); ax.spines['right'].set_visible(True)
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(['0', '50%', '100%'])
    ax.set_xlabel('Share of pixels')
    ax.text(0.0, 1.0, 'e', transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom')
    ax.text(1.0, 1.0, 'Sub-region (pixels)', transform=ax.transAxes, fontsize=6, color=INK2, ha='left', va='bottom')

    fig.savefig(FIG / 'ed3_trajectories.png', bbox_inches='tight', dpi=450)
    plt.close(fig)
    print('  saved', FIG / 'ed3_trajectories.png')


def ed4():
    from scipy import stats
    p = pd.read_pickle(PANEL)
    CONT = {'Eastern Asia': 'Asia', 'South-Central Asia': 'Asia', 'South-Eastern Asia': 'Asia', 'Western Asia': 'Asia',
            'Northern Africa': 'Africa', 'Western Africa': 'Africa', 'Eastern Africa': 'Africa',
            'Middle Africa': 'Africa', 'Southern Africa': 'Africa', 'South America': 'Latin America',
            'Central America': 'Latin America', 'Caribbean': 'Latin America'}
    c = p[(p.year == 2018) & (p.height_m > 0) & (p.ghs_height_m > 0)].copy()
    c['cont'] = c.region.map(CONT)
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.1))
    for ax, (lab, g) in zip(axes, [('All', c)] + [(k, c[c.cont == k]) for k in ('Asia', 'Africa', 'Latin America')]):
        # values below −3.5 (near-zero pixel-mean height) are drawn at the edge rather than dropped
        ax.hexbin(np.log10(g.height_m).clip(-3.5, 1), np.log10(g.ghs_height_m).clip(0.3, 1.5), gridsize=32,
                  cmap=mpl.colors.LinearSegmentedColormap.from_list('wn', ['#e8eaf0', NAVY]), mincnt=1, bins='log', linewidths=0.1, extent=(-3.5, 1, 0.3, 1.5))
        rho = stats.spearmanr(g.height_m, g.ghs_height_m).correlation
        ax.text(0.04, 0.96, f'{lab}\nn = {len(g):,}\nSpearman ρ = {rho:.2f}', transform=ax.transAxes,
                va='top', fontsize=6, color=INK)
        ax.set_xlabel('Yu et al. pixel-mean height\n($\\log_{10}$ m)')
    axes[0].set_ylabel('GHS-BUILT V/S height\n($\\log_{10}$ m)')
    fig.text(0.13, -0.2, 'Values below −3.5 are drawn at −3.5. Pixels with both heights > 0 in 2018.',
             fontsize=5.8, color=INK2)
    save(fig, 'ed4_height_validation')



# ════════════════════════════════════════════════════════════════════════════
# ED Fig. 5  city maps
# ════════════════════════════════════════════════════════════════════════════
def ed5():
    BG = '#f2f2f2'
    PIX = 0.1

    # cities passing the FDR screen in any period; Comilla is excluded because its EDGAR and ODIAC
    # coefficients differ more than 20-fold
    fdr = pd.read_csv(VAL / 'height_city_fdr.csv')
    robust = fdr.groupby(['city_id', 'city_name'])[['robust_q_urban', 'robust_q_height']].any().any(axis=1)
    cities = robust[robust].reset_index()[['city_id', 'city_name']]
    cities = cities[cities.city_name != 'Comilla']
    npix = fdr.drop_duplicates('city_id').set_index('city_id').n_pix
    cities['n_pix'] = cities.city_id.map(npix)
    cities = cities.sort_values('n_pix', ascending=False).reset_index(drop=True)
    print('cities:', ', '.join(cities.city_name))

    # ── pixel slopes per period ───────────────────────────────────────────────
    panel = pd.read_pickle(PANEL)
    panel = panel[panel.city_id.isin(cities.city_id)].copy()
    panel['lu'] = np.log1p(panel.urban_frac); panel['lh'] = np.log1p(panel.height_m)


    def slopes(d):
        out = []
        for (r, c, cid, lat, lon), g in d.groupby(['row', 'col', 'city_id', 'pixel_lat', 'pixel_lon']):
            g = g.dropna(subset=['lu', 'lh'])
            if len(g) < 3:
                continue
            t = g.year - g.year.mean()
            out.append((r, c, cid, lat, lon, (t * g.lu).sum() / (t * t).sum(), (t * g.lh).sum() / (t * t).sum()))
        return pd.DataFrame(out, columns=['row', 'col', 'city_id', 'lat', 'lon', 'su', 'sh'])


    PERIODS = [('Early', '2001–2009', range(2001, 2010)), ('Late', '2010–2018', range(2010, 2019))]
    att = {}
    for p, _, yrs in PERIODS:
        s = slopes(panel[panel.year.isin(yrs)])
        b = fdr[fdr.period == p].set_index('city_id')
        s['au'] = s.su * s.city_id.map(b.edgar_b_urban)
        s['ah'] = s.sh * s.city_id.map(b.edgar_b_height)
        att[p] = s
    allv = pd.concat(att.values())
    UB, HB = np.percentile(allv.au, [100 / 3, 200 / 3]), np.percentile(allv.ah, [100 / 3, 200 / 3])

    # ── bivariate palette: light → blue (outward) / orange (upward) → dark (both) ─
    C00, CU, CH, CUH = (np.array(mpl.colors.to_rgb(c)) for c in ('#ebebeb', C_URBAN, C_HEIGHT, '#2b1d3a'))
    PAL = np.zeros((3, 3, 3))
    for i in range(3):          # height class
        for j in range(3):      # built-up class
            th, tu = i / 2, j / 2
            PAL[i, j] = (1 - th) * (1 - tu) * C00 + (1 - th) * tu * CU + th * (1 - tu) * CH + th * tu * CUH
    for p in att:
        a = att[p]
        a['ub'] = np.clip(np.digitize(a.au, UB), 0, 2)
        a['hb'] = np.clip(np.digitize(a.ah, HB), 0, 2)

    # ── figure ────────────────────────────────────────────────────────────────
    ncol = 4
    nrow = int(np.ceil(len(cities) / ncol))
    fig = plt.figure(figsize=(7.2, 1.62 * nrow + 0.75))
    gs = fig.add_gridspec(nrow, ncol, hspace=0.30, wspace=0.10, left=0.01, right=0.99, top=0.92, bottom=0.2)
    for k, cty in cities.iterrows():
        sub = gs[k // ncol, k % ncol].subgridspec(1, 2, wspace=0.04)
        pts = att['Early'][att['Early'].city_id == cty.city_id]
        cx, cy = (pts.lon.min() + pts.lon.max()) / 2, (pts.lat.min() + pts.lat.max()) / 2
        half = max(pts.lon.max() - pts.lon.min(), pts.lat.max() - pts.lat.min()) / 2 + 0.12
        for m, (p, lab, _) in enumerate(PERIODS):
            ax = fig.add_subplot(sub[0, m])
            ax.set_facecolor(BG)
            a = att[p][att[p].city_id == cty.city_id]
            for r in a.itertuples():
                ax.add_patch(Rectangle((r.lon - PIX / 2, r.lat - PIX / 2), PIX, PIX, facecolor=PAL[r.hb, r.ub],
                                       edgecolor='white', lw=0.25))
            ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half)
            ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.text(0.5, 1.02, lab, transform=ax.transAxes, ha='center', va='bottom', fontsize=6, color=INK)
            if m == 0:   # 20 km scale bar
                km = 20 / (111.32 * np.cos(np.radians(cy)))
                x0, y0 = cx - half + 0.04, cy - half + 0.05
                ax.plot([x0, x0 + km], [y0, y0], color=INK, lw=0.9, solid_capstyle='butt')
                ax.text(x0 + km / 2, y0 + 0.02, '20 km', ha='center', va='bottom', fontsize=5, color=INK)
        fig.canvas.draw_idle()
        bb = ax.get_position()                       # right (late) map; title centred over the pair
        left = fig.axes[-2].get_position().x0
        fig.text((left + bb.x1) / 2, bb.y1 + 0.045, cty.city_name, ha='center', va='bottom', fontsize=7,
                 color=INK, fontweight='bold')

    # bivariate legend
    lg = fig.add_axes([0.40, 0.03, 0.06, 0.105])
    for i in range(3):
        for j in range(3):
            lg.add_patch(Rectangle((j, i), 1, 1, facecolor=PAL[i, j], edgecolor='white', lw=0.8))
    lg.set_xlim(0, 3); lg.set_ylim(0, 3); lg.set_aspect('equal')
    lg.set_xticks([]); lg.set_yticks([])
    for s in lg.spines.values():
        s.set_visible(False)
    lg.annotate('', xy=(3.3, -0.35), xytext=(0, -0.35), arrowprops=dict(arrowstyle='-|>', color=C_URBAN, lw=0.8),
                annotation_clip=False)
    lg.annotate('', xy=(-0.35, 3.3), xytext=(-0.35, 0), arrowprops=dict(arrowstyle='-|>', color=C_HEIGHT, lw=0.8),
                annotation_clip=False)
    lg.text(1.5, -0.75, 'outward (built-up)', ha='center', va='top', fontsize=5.6, color=INK)
    lg.text(-0.75, 1.5, 'upward (height)', ha='right', va='center', fontsize=5.6, color=INK, rotation=0)
    fig.text(0.50, 0.085, 'Pixel colour: annual contribution to ln CO$_2$ = city β × within-period trend,\n'
                          'in terciles over all mapped pixels (low → high).', fontsize=6, color=INK, va='center')

    fig.savefig(FIG / 'ed5_city_maps.png', facecolor='white', bbox_inches='tight', dpi=450)
    plt.close(fig)
    print('  saved', FIG / 'ed5_city_maps.png')


if __name__ == '__main__':
    for w in sys.argv[1:] or ['ed1', 'ed2', 'ed3', 'ed4', 'ed5']:
        print(w)
        globals()[w]()
