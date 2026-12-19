"""Height and city-scale analyses (pixel FE + country x year FE, SE clustered by city, unless stated).

  H1  spatial reallocation: own height and mean height of the 8 neighbouring pixels
  H2  city aggregation: city-year panel with EDGAR and ODIAC, city FE + country x year FE
  H3  timing: leads and lags of the regressors
  H4  nighttime-light control
  H5  slopes by initial (2001-2003) height and built-up tercile
  H6  quadratic specification and turning points
  C1  slopes by city size tercile and continent
  C2  Benjamini-Hochberg FDR screen of the city estimates, requiring EDGAR and ODIAC to agree
Outputs: output/height_city_results.csv, output/height_city_fdr.csv, output/height_city_cityyear_panel.csv,
         output/04_height_city.txt
"""
import sys, warnings
import numpy as np, pandas as pd
from scipy import stats
from linearmodels.panel import PanelOLS

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
from paths import PANEL, PIXELS, ODIAC, OUT as VAL
OUT = VAL / '04_height_city.txt'
LOG = open(OUT, 'w', encoding='utf-8')
def log(*a): print(*a); print(*a, file=LOG)

# ── data ─────────────────────────────────────────────────────────────────────
panel  = pd.read_pickle(PANEL)
pixels = pd.read_pickle(PIXELS)
pix_idx = pixels[['row', 'col']].drop_duplicates().reset_index(drop=True)
pix_idx['pixel_id'] = np.arange(len(pix_idx))
panel = panel.merge(pix_idx, on=['row', 'col'], how='left')
odiac = pd.read_csv(ODIAC)
panel = panel.merge(odiac[['row', 'col', 'year', 'mean_tC_km2_month']], on=['row', 'col', 'year'], how='left')
panel = panel.sort_values(['pixel_id', 'year']).reset_index(drop=True)
panel['lco2']      = np.log1p(panel['co2_kt'])
panel['ln_urban']  = np.log1p(panel['urban_frac'])
panel['ln_height'] = np.log1p(panel['height_m'])
panel['ln_ntl']    = np.log1p(panel['ntl'])
panel['city']      = panel['city_id'].astype(int)
panel['country_year'] = panel['country'].astype(str) + '_' + panel['year'].astype(str)
CONT = {'Eastern Asia': 'Asia', 'South-Central Asia': 'Asia', 'South-Eastern Asia': 'Asia',
        'Western Asia': 'Asia', 'Northern Africa': 'Africa', 'Western Africa': 'Africa',
        'Eastern Africa': 'Africa', 'Middle Africa': 'Africa', 'Southern Africa': 'Africa',
        'South America': 'Latin America', 'Central America': 'Latin America',
        'Caribbean': 'Latin America'}
panel['continent'] = panel['region'].map(CONT)

PERIODS = [('Full', 2001, 2018), ('Early', 2001, 2009), ('Late', 2010, 2018)]
X = ['ln_urban', 'ln_height']


def stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else '†' if p < 0.1 else ''


def fit(df, y, xs, entity='pixel_id', fe='country_year', cluster='city'):
    d = df.dropna(subset=[y] + xs)
    d = d.set_index([entity, 'year'])
    kw = dict(entity_effects=True, drop_absorbed=True)
    if fe == 'year':
        kw['time_effects'] = True
    else:
        kw['other_effects'] = d[[fe]]
    mod = PanelOLS(d[y], d[xs], **kw)
    if cluster == entity:
        return mod.fit(cov_type='clustered', cluster_entity=True)
    return mod.fit(cov_type='clustered', clusters=d[[cluster]])


def fmt(r, v):
    if v not in r.params:
        return f'{"—":>18}'
    return f'{r.params[v]:>8.3f}{stars(r.pvalues[v]):<3}({r.std_errors[v]:.3f})'


def periods(df):
    for pname, y0, y1 in PERIODS:
        yield pname, df[(df.year >= y0) & (df.year <= y1)]


rows = []
def keep(analysis, period, r, vars_):
    for v in vars_:
        if v in r.params:
            rows.append(dict(analysis=analysis, period=period, var=v, b=r.params[v],
                             se=r.std_errors[v], p=r.pvalues[v], nobs=r.nobs))


log('=' * 100)
log('Height- and city-level analyses.  Spec: pixel FE + country×year FE, SE clustered by city')
log('=' * 100)

# ── reference ────────────────────────────────────────────────────────────────
log('\n[Reference] main spec')
for pname, d in periods(panel):
    r = fit(d, 'lco2', X); keep('ref', pname, r, X)
    log(f'  {pname:<5} β_urban {fmt(r, "ln_urban")}   β_height {fmt(r, "ln_height")}   N={r.nobs:,}')

# ── H1 spatial neighbours ────────────────────────────────────────────────────
key = panel.set_index(['row', 'col', 'year'])
nb = []
for dr in (-1, 0, 1):
    for dc in (-1, 0, 1):
        if dr == 0 and dc == 0:
            continue
        idx = pd.MultiIndex.from_arrays([panel.row + dr, panel.col + dc, panel.year])
        nb.append(pd.DataFrame({'h': key['ln_height'].reindex(idx).values,
                                'u': key['ln_urban'].reindex(idx).values}))
panel['nb_height'] = pd.concat([n['h'] for n in nb], axis=1).mean(axis=1)
panel['nb_urban']  = pd.concat([n['u'] for n in nb], axis=1).mean(axis=1)
log('\n[H1] Own + 8-neighbour mean (pixels with ≥1 neighbour in panel)')
log('     reallocation would show as own height < 0 with neighbour height > 0')
for pname, d in periods(panel):
    r = fit(d, 'lco2', X + ['nb_urban', 'nb_height']); keep('H1 neighbours', pname, r, X + ['nb_urban', 'nb_height'])
    log(f'  {pname:<5} own u {fmt(r, "ln_urban")}  own h {fmt(r, "ln_height")}  '
        f'nb u {fmt(r, "nb_urban")}  nb h {fmt(r, "nb_height")}')

# ── H2 city aggregation ──────────────────────────────────────────────────────
cy = panel.groupby(['city', 'year']).agg(
    co2=('co2_kt', 'sum'), odiac=('mean_tC_km2_month', 'mean'),
    urban=('urban_frac', 'mean'), height=('height_m', 'mean'),
    country=('country', 'first'), region=('region', 'first'), p20=('p20', 'first')).reset_index()
cy['lco2'] = np.log(cy['co2'])
cy['lodiac'] = np.log1p(cy['odiac'])
cy['ln_urban'] = np.log1p(cy['urban']); cy['ln_height'] = np.log1p(cy['height'])
cy['country_year'] = cy['country'] + '_' + cy['year'].astype(str)
log(f'\n[H2] City-year panel: {cy.city.nunique()} cities; y = ln(total CO2) / ln(1+mean ODIAC)')
log('     SE clustered by city.  If pixel-level height < 0 is only within-city reallocation, it disappears here')
for fe in ('year', 'country_year'):
    for y, lab in (('lco2', 'EDGAR'), ('lodiac', 'ODIAC')):
        for pname, d in periods(cy):
            r = fit(d, y, X, entity='city', fe=fe, cluster='city')
            keep(f'H2 city {lab} {fe}', pname, r, X)
            log(f'  {fe:<12} {lab:<5} {pname:<5} β_urban {fmt(r, "ln_urban")}  β_height {fmt(r, "ln_height")}  N={r.nobs:,}')

# ── H3 timing ────────────────────────────────────────────────────────────────
g = panel.groupby('pixel_id')
for v in X:
    panel[f'{v}_lead2'] = g[v].shift(-2)
    panel[f'{v}_lag2']  = g[v].shift(2)
log('\n[H3] Timing (Full period).  A significant lead (future x) signals reverse causality / anticipation')
for lab, extra in (('lead t+2', ['ln_urban_lead2', 'ln_height_lead2']),
                   ('lag t−2', ['ln_urban_lag2', 'ln_height_lag2'])):
    r = fit(panel, 'lco2', X + extra); keep(f'H3 {lab}', 'Full', r, X + extra)
    log(f'  {lab:<9} u_t {fmt(r, "ln_urban")}  h_t {fmt(r, "ln_height")}  '
        f'u_{lab[-3:]} {fmt(r, extra[0])}  h_{lab[-3:]} {fmt(r, extra[1])}')

# ── H4 nightlight control ────────────────────────────────────────────────────
log('\n[H4] + ln(1+NTL) control (NTL is also an emission-downscaling proxy)')
for pname, d in periods(panel):
    r = fit(d, 'lco2', X + ['ln_ntl']); keep('H4 +ntl', pname, r, X + ['ln_ntl'])
    log(f'  {pname:<5} β_urban {fmt(r, "ln_urban")}  β_height {fmt(r, "ln_height")}  β_ntl {fmt(r, "ln_ntl")}')


# ── group-slope helper (H5, C1) ──────────────────────────────────────────────
def group_slopes(df, gcol, label):
    levels = [l for l in df[gcol].dropna().unique()]
    levels = sorted(levels, key=str)
    d = df.dropna(subset=[gcol]).copy()
    cols = []
    for v in X:
        for l in levels:
            c = f'{v}|{l}'; d[c] = d[v] * (d[gcol] == l); cols.append(c)
    log(f'\n[{label}]')
    for pname, dd in periods(d):
        r = fit(dd, 'lco2', cols); keep(label, pname, r, cols)
        for v in X:
            parts = '  '.join(f'{l}: {fmt(r, f"{v}|{l}")}' for l in levels)
            # equality of first vs last group
            a, b = f'{v}|{levels[0]}', f'{v}|{levels[-1]}'
            diff = r.params[a] - r.params[b]
            var = r.cov.loc[a, a] + r.cov.loc[b, b] - 2 * r.cov.loc[a, b]
            pdiff = 2 * stats.norm.sf(abs(diff / np.sqrt(var)))
            log(f'  {pname:<5} {v[3:]:<6} {parts}   [{levels[0]} vs {levels[-1]} p={pdiff:.3f}]')


base = panel[panel.year <= 2003].groupby('pixel_id')[['height_m', 'urban_frac']].mean()
panel['h_tercile'] = panel.pixel_id.map(pd.qcut(base['height_m'], 3, labels=['h1 low', 'h2 mid', 'h3 high']).astype(str))
panel['u_tercile'] = panel.pixel_id.map(pd.qcut(base['urban_frac'].rank(method='first'), 3,
                                                labels=['u1 low', 'u2 mid', 'u3 high']).astype(str))
panel.loc[panel.h_tercile == 'nan', 'h_tercile'] = np.nan
group_slopes(panel, 'h_tercile', 'H5a by baseline height tercile (2001–03 pixel mean)')
group_slopes(panel, 'u_tercile', 'H5b by baseline built-up tercile (2001–03 pixel mean)')

# ── H6 quadratic under country×year ──────────────────────────────────────────
log('\n[H6] Quadratic, pixel FE + year FE and pixel FE + country×year FE')
panel['ln_u2'] = panel['ln_urban'] ** 2; panel['ln_h2'] = panel['ln_height'] ** 2
Q = ['ln_urban', 'ln_u2', 'ln_height', 'ln_h2']
for fe in ('year', 'country_year'):
    for y, lab in (('lco2', 'EDGAR'), ):
        r = fit(panel, y, Q, fe=fe); keep(f'H6 quad {fe}', 'Full', r, Q)
        tp = {}
        for a, b, nm in (('ln_urban', 'ln_u2', 'urban'), ('ln_height', 'ln_h2', 'height')):
            b1, b2 = r.params[a], r.params[b]
            if b1 > 0 and b2 < 0:
                t = -b1 / (2 * b2); tp[nm] = f'TP={np.expm1(t):.2f}'
            else:
                tp[nm] = 'no inverted-U'
        log(f'  {fe:<12} u {fmt(r, "ln_urban")} u² {fmt(r, "ln_u2")} [{tp["urban"]}]   '
            f'h {fmt(r, "ln_height")} h² {fmt(r, "ln_h2")} [{tp["height"]}]')

# ── C1 city heterogeneity ────────────────────────────────────────────────────
csize = panel.groupby('city')['p20'].first()
panel['size_tercile'] = panel.city.map(pd.qcut(csize, 3, labels=['s1 small', 's2 mid', 's3 large']).astype(str))
group_slopes(panel, 'size_tercile', 'C1a by city population tercile (p20)')
group_slopes(panel, 'continent', 'C1b by continent')

# ── C2 FDR on 66 city-period estimates ───────────────────────────────────────
def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


rc = pd.read_csv(VAL / 'reg_by_city.csv')
log('\n[C2] Dual-source city screen with Benjamini–Hochberg FDR (q < 0.05), 66 estimates per variable × source')
for v in ('urban', 'height'):
    for s in ('edgar', 'odiac'):
        rc[f'{s}_q_{v}'] = bh(rc[f'{s}_p_{v}'])
    same = np.sign(rc[f'edgar_b_{v}']) == np.sign(rc[f'odiac_b_{v}'])
    rc[f'robust_p_{v}'] = same & (rc[f'edgar_p_{v}'] < .05) & (rc[f'odiac_p_{v}'] < .05)
    rc[f'robust_q_{v}'] = same & (rc[f'edgar_q_{v}'] < .05) & (rc[f'odiac_q_{v}'] < .05)
    for crit in ('p', 'q'):
        sel = rc[rc[f'robust_{crit}_{v}']]
        desc = ', '.join(f'{r.city_name} {r.period}({"+" if r[f"edgar_b_{v}"] > 0 else "−"})'
                         for _, r in sel.iterrows())
        log(f'  {v:<6} {"p<0.05" if crit == "p" else "FDR q<0.05":<11} {len(sel):>2} estimates, '
            f'{sel.city_name.nunique():>2} cities: {desc}')
cities_p = rc[rc.robust_p_urban | rc.robust_p_height].city_name.nunique()
cities_q = rc[rc.robust_q_urban | rc.robust_q_height].city_name.nunique()
log(f'  cities with ≥1 robust estimate: p-screen {cities_p}, FDR screen {cities_q}')
rc.to_csv(f'{VAL}/height_city_fdr.csv', index=False)

pd.DataFrame(rows).to_csv(f'{VAL}/height_city_results.csv', index=False)
cy.to_csv(f'{VAL}/height_city_cityyear_panel.csv', index=False)
log(f'\nSaved: {VAL}/height_city_results.csv, height_city_fdr.csv, height_city_cityyear_panel.csv')
