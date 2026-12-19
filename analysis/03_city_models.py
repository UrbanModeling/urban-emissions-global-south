"""City-level two-way fixed-effects models (pixel FE + year FE, SE clustered by pixel) for every city with
at least 30 pixels, using EDGAR and ODIAC emissions.
Outputs: output/reg_by_city.csv, output/03_city_models.txt
"""

import sys, warnings
import numpy as np, pandas as pd
from linearmodels.panel import PanelOLS

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
from paths import PANEL, PIXELS, PROC, ODIAC, OUT as OUT_DIR
OUT = OUT_DIR / '03_city_models.txt'
MIN_PIX = 30

LOG = open(OUT, 'w', encoding='utf-8')
def log(*a): print(*a); print(*a, file=LOG)

panel  = pd.read_pickle(PANEL)
pixels = pd.read_pickle(PIXELS)
types  = pd.read_pickle(PROC / 'cluster_types.pkl')
odiac  = pd.read_csv(ODIAC)

pix_idx = pixels[['row','col']].drop_duplicates().reset_index(drop=True)
pix_idx['pixel_id'] = np.arange(len(pix_idx))
panel = panel.merge(pix_idx[['row','col','pixel_id']], on=['row','col'], how='left')
panel = panel.merge(odiac[['row','col','year','mean_tC_km2_month']], on=['row','col','year'], how='left')
panel['lco2']      = np.log1p(panel['co2_kt'])
panel['ln_odiac']  = np.log1p(panel['mean_tC_km2_month'])
panel['ln_urban']  = np.log1p(panel['urban_frac'])
panel['ln_height'] = np.log1p(panel['height_m'])
panel = panel.merge(types[['row','col','cluster']], on=['row','col'], how='left')

PERIODS = [('Full',2001,2018), ('Early',2001,2009), ('Late',2010,2018)]
VARS    = ['ln_urban','ln_height']

def sig(p):
    return '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else '†' if p<0.1 else ''

def run(df, ycol):
    if df['pixel_id'].nunique() < 10: return None
    fe = df.dropna(subset=[ycol]+VARS).set_index(['pixel_id','year'])
    if len(fe) == 0: return None
    try:
        return PanelOLS(fe[ycol], fe[VARS],
                        entity_effects=True, time_effects=True,
                        drop_absorbed=True).fit(cov_type='clustered', cluster_entity=True)
    except: return None

# ── City selection (≥30 pixels, 2018) ──────────────────────────────────────────
p2018 = panel[panel.year == 2018]
snap  = p2018[['row','col','cluster','city_id']].drop_duplicates(['row','col'])
city_pix = p2018.groupby('city_id')['pixel_id'].nunique()
CITIES = city_pix[city_pix >= MIN_PIX].sort_values(ascending=False).index.tolist()
city_info = pixels[['city_id','city_name','country','region']].drop_duplicates('city_id').set_index('city_id')

log('='*80)
log(f'By-city panel FE regression  (min_pix={MIN_PIX}, {len(CITIES)} cities)')
log('='*80)

reg_rows = []
for cid in CITIES:
    name   = city_info.loc[cid, 'city_name']
    region = city_info.loc[cid, 'region']
    n_pix  = city_pix[cid]
    sub_c  = panel[panel['city_id'] == cid]

    snap_c = snap[snap['city_id'] == cid]
    dom_cl  = snap_c['cluster'].value_counts().idxmax() if len(snap_c) else 'n/a'
    dom_pct = snap_c['cluster'].value_counts(normalize=True).max() * 100 if len(snap_c) else 0

    log(f'\n{name}  ({region}, {n_pix} pixels)')
    log(f'  Dominant cluster: {dom_cl} ({dom_pct:.0f}%)')
    log(f"  {'Period':<8} {'src':<6} {'N_obs':>7}  {'R2w':>6}  "
        f"{'β_urban':>8} {'t':>6} {'p':>6}    {'β_height':>8} {'t':>6} {'p':>6}")
    log('  ' + '-'*76)

    for pname, y0, y1 in PERIODS:
        sub = sub_c[(sub_c.year >= y0) & (sub_c.year <= y1)]
        row = dict(city_name=name, city_id=cid, region=region, n_pix=n_pix,
                   dom_cluster=dom_cl, dom_pct=round(dom_pct,1), period=pname)
        for src, ycol in [('EDGAR','lco2'), ('ODIAC','ln_odiac')]:
            res = run(sub, ycol)
            if res is None:
                log(f'  {pname:<8} {src:<6}  n/a')
                row[f'{src.lower()}_b_urban']=np.nan; row[f'{src.lower()}_p_urban']=np.nan
                row[f'{src.lower()}_b_height']=np.nan; row[f'{src.lower()}_p_height']=np.nan
                continue
            bu=res.params['ln_urban'];  tu=res.tstats['ln_urban'];  pu=res.pvalues['ln_urban']
            bh=res.params['ln_height']; th=res.tstats['ln_height']; ph=res.pvalues['ln_height']
            log(f'  {pname:<8} {src:<6} {res.nobs:>7,}  {res.rsquared_within:>6.4f}  '
                f'{bu:>8.3f} {tu:>6.2f} {pu:>6.4f}{sig(pu):<3}  '
                f'{bh:>8.3f} {th:>6.2f} {ph:>6.4f}{sig(ph):<3}')
            row[f'{src.lower()}_nobs']=res.nobs; row[f'{src.lower()}_r2w']=res.rsquared_within
            row[f'{src.lower()}_b_urban']=bu; row[f'{src.lower()}_t_urban']=tu; row[f'{src.lower()}_p_urban']=pu
            row[f'{src.lower()}_b_height']=bh; row[f'{src.lower()}_t_height']=th; row[f'{src.lower()}_p_height']=ph
        reg_rows.append(row)

df = pd.DataFrame(reg_rows)
df.to_csv(OUT_DIR / 'reg_by_city.csv', index=False)
log(f"\nSaved: {OUT_DIR / 'reg_by_city.csv'}")

# ── Cross-source agreement: EDGAR & ODIAC both significant, same sign ─────────
log('\n' + '='*80)
log('Cities where EDGAR and ODIAC agree (both p<0.05, same sign)')
log('='*80)

def agree(row, var):
    be, pe = row.get(f'edgar_b_{var}'), row.get(f'edgar_p_{var}')
    bo, po = row.get(f'odiac_b_{var}'), row.get(f'odiac_p_{var}')
    if pd.isna(be) or pd.isna(bo) or pd.isna(pe) or pd.isna(po):
        return False
    return (pe < 0.05) and (po < 0.05) and (np.sign(be) == np.sign(bo))

for var in ('urban', 'height'):
    log(f'\n{var}:')
    log(f"  {'city':<20} {'region':<20} {'period':<7} {'EDGAR b':>9} {'p':>8}   {'ODIAC b':>9} {'p':>8}")
    n_hit = 0
    for _, row in df.iterrows():
        if agree(row, var):
            n_hit += 1
            log(f"  {row.city_name:<20} {row.region:<20} {row.period:<7} "
                f"{row[f'edgar_b_{var}']:>9.3f} {row[f'edgar_p_{var}']:>7.4f}{sig(row[f'edgar_p_{var}'])}  "
                f"{row[f'odiac_b_{var}']:>9.3f} {row[f'odiac_p_{var}']:>7.4f}{sig(row[f'odiac_p_{var}'])}")
    log(f'  ({n_hit} city-period rows agree on {var})')

LOG.close()
print(f'Results: {OUT}')
