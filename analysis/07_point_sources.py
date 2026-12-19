"""Sensitivity to pixels likely dominated by large point sources. Pixels are flagged once for 2001-2018:
  V1 intensity  top 5% of mean CO2 / max(built-up fraction, 0.01)
  V2 jump       any year-on-year change in ln(1 + CO2) above ln 2
  V3 top-emit   top 5% of mean CO2
  V4            V1 or V2
Flagged pixels are dropped and the pixel FE + year FE model (SE clustered by pixel) is re-estimated,
pooled and by sub-region.
Outputs: output/drop_pointsource_summary.csv, output/07_point_sources.txt
"""
import sys, warnings
import numpy as np, pandas as pd
from linearmodels.panel import PanelOLS

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
from paths import PANEL, PIXELS, OUT as OUT_DIR
OUT = OUT_DIR / '07_point_sources.txt'
CSV = OUT_DIR / 'drop_pointsource_summary.csv'

LOG = open(OUT, 'w', encoding='utf-8')
def log(*a): print(*a); print(*a, file=LOG)

panel  = pd.read_pickle(PANEL)
pixels = pd.read_pickle(PIXELS)
pix_idx = pixels[['row', 'col']].drop_duplicates().reset_index(drop=True)
pix_idx['pixel_id'] = np.arange(len(pix_idx))
panel = panel.merge(pix_idx, on=['row', 'col'], how='left').sort_values(['pixel_id', 'year'])
panel['lco2']      = np.log1p(panel['co2_kt'])
panel['ln_urban']  = np.log1p(panel['urban_frac'])
panel['ln_height'] = np.log1p(panel['height_m'])

PERIODS = [('Full', 2001, 2018), ('Early', 2001, 2009), ('Late', 2010, 2018)]
VARS = ['ln_urban', 'ln_height']

# ── point-source flags (computed on the full panel, before dropping missing height) ──
g = panel.groupby('pixel_id')
mean_co2 = g['co2_kt'].mean()
mean_u   = g['urban_frac'].mean()
intensity = mean_co2 / mean_u.clip(lower=0.01)
jump = g['lco2'].apply(lambda s: s.diff().abs().max())

flags = {
    'V1 intensity': set(intensity[intensity >= intensity.quantile(0.95)].index),
    'V2 jump':      set(jump[jump > np.log(2)].index),
    'V3 top-emit':  set(mean_co2[mean_co2 >= mean_co2.quantile(0.95)].index),
}
flags['V4 V1∪V2'] = flags['V1 intensity'] | flags['V2 jump']
VARIANTS = [('Baseline', set())] + list(flags.items())

tot_co2 = panel['co2_kt'].sum()
log('=' * 96)
log('Point-source sensitivity: drop flagged pixels and re-estimate')
log('=' * 96)
for name, s in VARIANTS[1:]:
    share = panel.loc[panel.pixel_id.isin(s), 'co2_kt'].sum() / tot_co2
    log(f'  {name:<13} drops {len(s):>4} pixels ({len(s)/panel.pixel_id.nunique():.1%}), '
        f'{share:.1%} of total CO2')

reg = panel.dropna(subset=['lco2', 'ln_urban', 'ln_height'])


def sig(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else '†' if p < 0.1 else ''


def run(df):
    if df['pixel_id'].nunique() < 20:
        return None
    fe = df.set_index(['pixel_id', 'year'])
    try:
        return PanelOLS(fe['lco2'], fe[VARS], entity_effects=True, time_effects=True,
                        drop_absorbed=True).fit(cov_type='clustered', cluster_entity=True)
    except Exception:
        return None


rows = []
for vname, drop in VARIANTS:
    d = reg[~reg.pixel_id.isin(drop)]
    for group, dg in [('Pooled', d)] + [(r, d[d.region == r]) for r in sorted(d.region.dropna().unique())]:
        for pname, y0, y1 in PERIODS:
            res = run(dg[(dg.year >= y0) & (dg.year <= y1)])
            if res is None:
                continue
            rows.append(dict(variant=vname, group=group, period=pname,
                             n_pix=dg.pixel_id.nunique(), nobs=res.nobs,
                             b_urban=res.params['ln_urban'], se_urban=res.std_errors['ln_urban'],
                             p_urban=res.pvalues['ln_urban'],
                             b_height=res.params['ln_height'], se_height=res.std_errors['ln_height'],
                             p_height=res.pvalues['ln_height']))

out = pd.DataFrame(rows)
out.to_csv(CSV, index=False)

log('\n[Pooled]   β (SE)')
log(f"  {'Variant':<13} {'Period':<6} {'n_pix':>5}  {'β_urban':>16}  {'β_height':>16}")
for _, r in out[out.group == 'Pooled'].iterrows():
    log(f"  {r.variant:<13} {r.period:<6} {r.n_pix:>5}  "
        f"{r.b_urban:>7.3f}{sig(r.p_urban):<3}({r.se_urban:.3f})  "
        f"{r.b_height:>7.3f}{sig(r.p_height):<3}({r.se_height:.3f})")

log('\n[Regions × periods]  counts of p < 0.05 estimates (out of region-period cells)')
log(f"  {'Variant':<13} {'cells':>5}  {'urban +':>7} {'urban −':>7}  {'height +':>8} {'height −':>8}  "
    f"{'sign agrees w/ baseline (sig. baseline cells)':>44}")
base = out[(out.variant == 'Baseline') & (out.group != 'Pooled')].set_index(['group', 'period'])
for vname, _ in VARIANTS:
    o = out[(out.variant == vname) & (out.group != 'Pooled')].set_index(['group', 'period'])
    up = ((o.p_urban < .05) & (o.b_urban > 0)).sum(); un = ((o.p_urban < .05) & (o.b_urban < 0)).sum()
    hp = ((o.p_height < .05) & (o.b_height > 0)).sum(); hn = ((o.p_height < .05) & (o.b_height < 0)).sum()
    j = base.join(o, rsuffix='_v', how='inner')
    ku = j[j.p_urban < .05]; kh = j[j.p_height < .05]
    keep_u = ((np.sign(ku.b_urban) == np.sign(ku.b_urban_v)) & (ku.p_urban_v < .05)).sum()
    keep_h = ((np.sign(kh.b_height) == np.sign(kh.b_height_v)) & (kh.p_height_v < .05)).sum()
    log(f"  {vname:<13} {len(o):>5}  {up:>7} {un:>7}  {hp:>8} {hn:>8}  "
        f"   urban {keep_u}/{len(ku)} stay sig. same sign; height {keep_h}/{len(kh)}")

log(f'\nSaved: {CSV}')
