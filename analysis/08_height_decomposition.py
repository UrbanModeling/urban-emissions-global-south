"""Is the height association building height or built-up area?

Yu et al. built-up height = building height (BH) x impervious fraction (ISA, from GAIA), so
ln(height) = ln(BH) + ln(ISA). ISA is the annual GAIA fraction of each pixel (default, 'gaia') or the
GHS-BUILT-S built-up share ('ghs').
Pixel FE + country x year FE, SE clustered by city:
  [1] main specification on the full and the decomposition sample
  [2] adding ln(1 + ISA)
  [3] decomposition sample (ISA >= 5%, height > 0), logs: ln H | ln BH | ln BH + ln ISA
  [4] ln BH by initial (2001-2003) height tercile, controlling ln ISA
Run: python 08_height_decomposition.py [gaia|ghs]
Outputs: output/height_decomposition_<src>.csv, output/08_height_decomposition_<src>.txt
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from linearmodels.panel import PanelOLS

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
from paths import PANEL, GAIA_ISA, OUT as OUT_DIR
SRC = sys.argv[1] if len(sys.argv) > 1 else 'gaia'
OUT = OUT_DIR / f'08_height_decomposition_{SRC}.txt'
LOG = open(OUT, 'w', encoding='utf-8')
def log(*a): print(*a); print(*a, file=LOG, flush=True)

p = pd.read_pickle(PANEL)
p['pixel_id'] = p.groupby(['row', 'col']).ngroup()
area = (0.1 * 111320) ** 2 * np.cos(np.deg2rad(p.pixel_lat))
if SRC == 'gaia':
    # GAIA ISA on the 0.1 deg cell (gaia_isa.csv). Yu height at 0.1 deg is the mean of BH x ISA over the
    # 0.05 deg sub-cells, so height / ISA(0.1 deg) is exactly the ISA-weighted mean building height.
    g = pd.read_csv(GAIA_ISA)
    g = g[g['sub'] == -1][['row', 'col', 'year', 'isa']]
    p = p.merge(g, on=['row', 'col', 'year'], how='left')
else:
    p['isa'] = (p.built_s_m2 / area).clip(0, 1)
p['lco2'] = np.log1p(p.co2_kt)
p['ln_urban'] = np.log1p(p.urban_frac)
p['ln_height'] = np.log1p(p.height_m)
p['ln_isa'] = np.log1p(p.isa)
p['country_year'] = p.country.astype(str) + '_' + p.year.astype(str)
p['city'] = p.city_id.astype(int)

PERIODS = [('Full', 2001, 2018), ('Early', 2001, 2009), ('Late', 2010, 2018)]
LEVELS = ['low', 'mid', 'high']


def fit(df, xs):
    d = df.dropna(subset=['lco2'] + xs).set_index(['pixel_id', 'year'])
    return PanelOLS(d.lco2, d[xs], entity_effects=True, other_effects=d[['country_year']],
                    drop_absorbed=True).fit(cov_type='clustered', clusters=d[['city']])


def stars(x):
    return '***' if x < .001 else '**' if x < .01 else '*' if x < .05 else '†' if x < .1 else ''


ROWS = []


def keep(an, pn, r, vs):
    for v in vs:
        ROWS.append(dict(analysis=an, period=pn, var=v, b=r.params[v], se=r.std_errors[v], p=r.pvalues[v], nobs=r.nobs))


def fmt(r, v):
    return f'{r.params[v]:+.3f}{stars(r.pvalues[v]):<3}({r.std_errors[v]:.3f})'


def run(label, df, xs):
    parts = []
    for pn, a, b in PERIODS:
        r = fit(df[(df.year >= a) & (df.year <= b)], xs); keep(label, pn, r, xs)
        parts.append(f'{pn} ' + ' '.join(f'{v} {fmt(r, v)}' for v in xs) + f' N={r.nobs:,}')
    log(f'  {label}\n    ' + '\n    '.join(parts))


def tercile(label, df, hv, extra):
    base = df[df.year <= 2003].groupby('pixel_id').height_m.mean()
    d0 = df.assign(ht=df.pixel_id.map(pd.qcut(base, 3, labels=LEVELS)).astype(object)).dropna(subset=['ht', hv])
    cols = []
    for v in ['ln_urban', hv]:
        for l in LEVELS:
            c = f'{v}|{l}'; d0[c] = d0[v] * (d0.ht == l); cols.append(c)
    for pn, a, b in PERIODS:
        r = fit(d0[(d0.year >= a) & (d0.year <= b)], cols + extra); keep(label, pn, r, cols + extra)
        log(f'  {label} {pn:<5} ' + '  '.join(f'{l} {fmt(r, f"{hv}|{l}")}' for l in LEVELS)
            + ''.join(f'  {e} {fmt(r, e)}' for e in extra))


q = p[(p.isa >= 0.05) & (p.height_m > 0)].copy()
q['lnH'] = np.log(q.height_m)
q['lnISA'] = np.log(q.isa)
q['lnBH'] = q.lnH - q.lnISA

log(f'Height decomposition, ISA source = {SRC}' + (' (GHS-BUILT-S share, proxy)' if SRC == 'ghs' else ' (GAIA, as used by Yu et al.)'))
log(f'ISA median {p.isa.median():.3f}; decomposition sample (ISA>=5%, height>0): '
    f'{q.pixel_id.nunique()} pixels, {len(q):,} pixel-years')

log('\n[1] Main spec, log1p(height)')
run('full sample', p, ['ln_urban', 'ln_height'])
run('decomposition sample', q, ['ln_urban', 'ln_height'])
log('\n[2] + ln(1+ISA), full sample')
run('+ ISA', p, ['ln_urban', 'ln_height', 'ln_isa'])
tercile('tercile +ISA', p, 'ln_height', ['ln_isa'])
log('\n[3] Decomposition sample, pure logs: ln H = ln BH + ln ISA')
run('ln H', q, ['ln_urban', 'lnH'])
run('ln BH', q, ['ln_urban', 'lnBH'])
run('ln BH + ln ISA', q, ['ln_urban', 'lnBH', 'lnISA'])
log('\n[4] ln BH by baseline height tercile, + ln ISA')
tercile('tercile BH', q, 'lnBH', ['lnISA'])
CSV = OUT_DIR / f'height_decomposition_{SRC}.csv'
pd.DataFrame(ROWS).to_csv(CSV, index=False)
log(f'\nSaved {OUT}\n      {CSV}')
