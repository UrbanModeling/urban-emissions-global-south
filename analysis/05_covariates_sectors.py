"""Analyses using the covariates and EDGAR sectors (pixel FE + country x year FE, SE clustered by city).

  V1  height check: Yu et al. height vs GHS-BUILT-V/S height, 2018 cross-section
  V2  population and GDP controls
  V3  per-capita emissions
  V4  EDGAR sectors (ENE power, IND industry, RCO buildings, TRO road transport), pooled and by
      initial height tercile
  V5  dropping pixels with near-zero Yu height in 2018
Outputs: output/covariate_analyses.csv, output/05_covariates_sectors.txt
"""
import os, sys, warnings
import numpy as np, pandas as pd
from scipy import stats
from linearmodels.panel import PanelOLS

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
from paths import PANEL, EDGAR_SECTORS, OUT as VAL
SECTORS = {'ENE': 'power', 'IND': 'industry', 'RCO': 'buildings', 'TRO': 'road transport'}
OUT = VAL / '05_covariates_sectors.txt'
LOG = open(OUT, 'w', encoding='utf-8')
def log(*a): print(*a); print(*a, file=LOG, flush=True)

# ── data ─────────────────────────────────────────────────────────────────────
panel = pd.read_pickle(PANEL)
pix = panel[['row', 'col', 'pixel_lat', 'pixel_lon']].drop_duplicates(['row', 'col']).reset_index(drop=True)
pix['pixel_id'] = np.arange(len(pix))
panel = panel.merge(pix[['row', 'col', 'pixel_id']], on=['row', 'col'])

sec = pd.read_pickle(EDGAR_SECTORS)
panel = panel.merge(sec, on=['row', 'col', 'year'], how='left')

panel = panel.sort_values(['pixel_id', 'year']).reset_index(drop=True)
panel['lco2']      = np.log1p(panel['co2_kt'])
panel['ln_urban']  = np.log1p(panel['urban_frac'])
panel['ln_height'] = np.log1p(panel['height_m'])
panel['ln_pop']    = np.log1p(panel['pop'])
panel['ln_gdp']    = np.log(panel['gdp_usd'])
panel['lco2_pc']   = np.log1p(panel['co2_kt'] * 1e3 / panel['pop'].where(panel['pop'] > 0))
for s in SECTORS:
    panel[f'lco2_{s}'] = np.log1p(panel[f'co2_{s}_kt'])
panel['city'] = panel['city_id'].astype(int)
panel['country_year'] = panel['country'].astype(str) + '_' + panel['year'].astype(str)
CONT = {'Eastern Asia': 'Asia', 'South-Central Asia': 'Asia', 'South-Eastern Asia': 'Asia',
        'Western Asia': 'Asia', 'Northern Africa': 'Africa', 'Western Africa': 'Africa',
        'Eastern Africa': 'Africa', 'Middle Africa': 'Africa', 'Southern Africa': 'Africa',
        'South America': 'Latin America', 'Central America': 'Latin America', 'Caribbean': 'Latin America'}
panel['continent'] = panel['region'].map(CONT)

PERIODS = [('Full', 2001, 2018), ('Early', 2001, 2009), ('Late', 2010, 2018)]
X = ['ln_urban', 'ln_height']


def stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else '†' if p < 0.1 else ''


def fit(df, y, xs):
    d = df.dropna(subset=[y] + xs).set_index(['pixel_id', 'year'])
    mod = PanelOLS(d[y], d[xs], entity_effects=True, other_effects=d[['country_year']], drop_absorbed=True)
    return mod.fit(cov_type='clustered', clusters=d[['city']])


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
log('Covariate analyses.  Spec: pixel FE + country×year FE, SE clustered by city')
log('=' * 100)
log(f'panel {panel.shape}, {panel.pixel_id.nunique()} pixels, {panel.city.nunique()} cities')

# ── V1 height validation ────────────────────────────────────────────────────
log('\n[V1] Height validation, 2018 cross-section: Yu et al. height_m vs GHS ghs_height_m (= BUILT_V / BUILT_S)')
c = panel[(panel.year == 2018) & (panel.height_m > 0) & (panel.ghs_height_m > 0)]
def corr_line(d, label):
    if len(d) < 10:
        return
    pr = np.corrcoef(np.log(d.height_m), np.log(d.ghs_height_m))[0, 1]
    sr = stats.spearmanr(d.height_m, d.ghs_height_m).correlation
    log(f'  {label:<15} n={len(d):>5}  Pearson(log)={pr:.3f}  Spearman={sr:.3f}  '
        f'median Yu={d.height_m.median():.2f} m  GHS={d.ghs_height_m.median():.2f} m')
    rows.append(dict(analysis='V1 height validation', period='2018', var=label, b=pr, se=np.nan, p=sr, nobs=len(d)))
corr_line(c, 'all')
for k, d in c.groupby('continent'):
    corr_line(d, k)
# within-city: demean by city → does Yu rank pixels the same way as GHS inside a city?
w = c.assign(a=np.log(c.height_m) - np.log(c.height_m).groupby(c.city).transform('mean'),
             b=np.log(c.ghs_height_m) - np.log(c.ghs_height_m).groupby(c.city).transform('mean'))
log(f'  within-city (city-demeaned logs) Pearson={np.corrcoef(w.a, w.b)[0, 1]:.3f}')
# tercile agreement
ta = pd.qcut(c.height_m, 3, labels=False); tb = pd.qcut(c.ghs_height_m, 3, labels=False)
log(f'  same height tercile: {(ta == tb).mean():.1%}  (chance 33%)')

# ── V2 controls ─────────────────────────────────────────────────────────────
log('\n[V2] Adding population / GDP controls (GPW pop, Kummu GDP; 5-yearly, interpolated)')
log(f'  NaN: ln_gdp {panel.ln_gdp.isna().mean():.2%}')
for label, xs in [('baseline', X), ('+ln_pop', X + ['ln_pop']), ('+ln_gdp', X + ['ln_gdp']),
                  ('+ln_pop+ln_gdp', X + ['ln_pop', 'ln_gdp'])]:
    log(f'  {label}')
    for pname, d in periods(panel.dropna(subset=['ln_gdp'])):   # same sample across specs
        r = fit(d, 'lco2', xs); keep(f'V2 {label}', pname, r, xs)
        extra = '  '.join(f'{v} {fmt(r, v)}' for v in xs[2:])
        log(f'    {pname:<5} β_urban {fmt(r, "ln_urban")}  β_height {fmt(r, "ln_height")}  {extra}  N={r.nobs:,}')

# ── V3 per capita ───────────────────────────────────────────────────────────
log('\n[V3] Per-capita emissions  y = ln(1 + t CO2 / person)')
for label, xs in [('X', X), ('X+ln_gdp', X + ['ln_gdp'])]:
    log(f'  {label}')
    for pname, d in periods(panel):
        r = fit(d, 'lco2_pc', xs); keep(f'V3 {label}', pname, r, xs)
        extra = '  '.join(f'{v} {fmt(r, v)}' for v in xs[2:])
        log(f'    {pname:<5} β_urban {fmt(r, "ln_urban")}  β_height {fmt(r, "ln_height")}  {extra}  N={r.nobs:,}')

# ── V4 sectors ──────────────────────────────────────────────────────────────
log('\n[V4] EDGAR sectors (share of total CO2 at these pixels, 2001–2018 mean): ' + ', '.join(
    f'{s} {panel[f"co2_{s}_kt"].sum() / panel["co2_kt"].sum():.0%}' for s in SECTORS))
for s, name in SECTORS.items():
    log(f'  {s} ({name})')
    for pname, d in periods(panel):
        r = fit(d, f'lco2_{s}', X); keep(f'V4 {s}', pname, r, X)
        log(f'    {pname:<5} β_urban {fmt(r, "ln_urban")}  β_height {fmt(r, "ln_height")}  N={r.nobs:,}')

log('\n[V4b] Sector slopes of ln_height by baseline (2001–03) height tercile')
base = panel[panel.year <= 2003].groupby('pixel_id')['height_m'].mean()
panel['h_tercile'] = panel.pixel_id.map(pd.qcut(base, 3, labels=['h1 low', 'h2 mid', 'h3 high']).astype(str))
panel.loc[panel.h_tercile == 'nan', 'h_tercile'] = np.nan
levels = ['h1 low', 'h2 mid', 'h3 high']
d0 = panel.dropna(subset=['h_tercile']).copy()
cols = []
for v in X:
    for l in levels:
        cn = f'{v}|{l}'; d0[cn] = d0[v] * (d0.h_tercile == l); cols.append(cn)
for y, label in [('lco2', 'TOTAL')] + [(f'lco2_{s}', s) for s in SECTORS]:
    for pname, d in periods(d0):
        r = fit(d, y, cols); keep(f'V4b {label}', pname, r, cols)
        a, b = 'ln_height|h1 low', 'ln_height|h3 high'
        diff = r.params[a] - r.params[b]
        var = r.cov.loc[a, a] + r.cov.loc[b, b] - 2 * r.cov.loc[a, b]
        pdiff = 2 * stats.norm.sf(abs(diff / np.sqrt(var)))
        parts = '  '.join(f'{l}: {fmt(r, f"ln_height|{l}")}' for l in levels)
        log(f'  {label:<5} {pname:<5} height  {parts}   [low vs high p={pdiff:.3f}]')

# ── V5 near-zero Yu height ──────────────────────────────────────────────────
# 13.5% of pixels with GHS height > 0 in 2018 have Yu pixel-mean height < 0.001 m (GHS: 2.5–10 m). Drop pixels
# whose 2018 Yu height is below a threshold (whole pixel, all years) and re-run the main spec and the
# baseline-height tercile spec (terciles recomputed on the retained sample).
log('\n[V5] Dropping pixels with near-zero Yu height in 2018 (GHS height > 0)')
h18 = panel[(panel.year == 2018) & panel.height_m.notna() & (panel.ghs_height_m > 0)].set_index('pixel_id').height_m
for thr in (1e-3, 1e-2):
    drop = set(h18.index[h18 < thr])
    d5 = panel[~panel.pixel_id.isin(drop)].copy()
    tag = f'drop<{thr:g}'
    log(f'  {tag}: drop {len(drop)} pixels ({len(drop) / len(h18):.1%} of 2018 pixels with GHS>0), '
        f'{1 - d5.co2_kt.sum() / panel.co2_kt.sum():.1%} of CO2; {d5.pixel_id.nunique()} pixels left')
    for pname, d in periods(d5):
        r = fit(d, 'lco2', X); keep(f'V5 {tag}', pname, r, X)
        log(f'    {pname:<5} β_urban {fmt(r, "ln_urban")}  β_height {fmt(r, "ln_height")}  N={r.nobs:,}')
    b5 = d5[d5.year <= 2003].groupby('pixel_id')['height_m'].mean()
    q = pd.qcut(b5, 3, labels=levels)
    log(f'    tercile cut-offs (m): {b5.quantile(1 / 3):.4f}, {b5.quantile(2 / 3):.4f}')
    d5['h_tercile'] = d5.pixel_id.map(q).astype(object)
    d5 = d5.dropna(subset=['h_tercile'])
    cols5 = []
    for v in X:
        for l in levels:
            cn = f'{v}|{l}'; d5[cn] = d5[v] * (d5.h_tercile == l); cols5.append(cn)
    for pname, d in periods(d5):
        r = fit(d, 'lco2', cols5); keep(f'V5b {tag}', pname, r, cols5)
        a, b = 'ln_height|h1 low', 'ln_height|h3 high'
        diff = r.params[a] - r.params[b]
        var = r.cov.loc[a, a] + r.cov.loc[b, b] - 2 * r.cov.loc[a, b]
        pdiff = 2 * stats.norm.sf(abs(diff / np.sqrt(var)))
        parts = '  '.join(f'{l}: {fmt(r, f"ln_height|{l}")}' for l in levels)
        log(f'    tercile {pname:<5} height  {parts}   [low vs high p={pdiff:.3f}]')

pd.DataFrame(rows).to_csv(VAL / 'covariate_analyses.csv', index=False)
log(f"\nSaved {OUT}\n      {VAL / 'covariate_analyses.csv'}")
