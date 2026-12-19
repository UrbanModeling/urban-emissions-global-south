"""Add five-yearly covariates to the panel, summed to 0.1 degree and interpolated linearly to annual values.

  built_s_m2    GHS-BUILT-S R2023A built-up surface (m2)
  built_v_m3    GHS-BUILT-V R2023A built-up volume (m3)
  ghs_height_m  built_v_m3 / built_s_m2; R2023A volume derives from a single 2018 height layer,
                so it is used only for the cross-sectional height check
  pop           GPW v4.11 population count
  gdp_usd       Kummu et al. gridded GDP (PPP, 30 arcsec)

Output: data/processed/panel.pkl
"""
import time

import numpy as np
import pandas as pd
import rasterio

from paths import GHSL, GPW, GDP, PANEL_BASE, PANEL
from raster_agg import grid

EPOCHS = [2000, 2005, 2010, 2015, 2020]


def ghs(v, ep):
    name = f'GHS_{v}_E{ep}_GLOBE_R2023A_54009_1000_V1_0'
    return GHSL / name / f'{name}.tif'


with rasterio.open(GDP) as src:   # bands gdp_1990, gdp_1995, ..., gdp_2020, gdp_2024
    GDP_BAND = {int(d.split('_')[-1]): k + 1 for k, d in enumerate(src.descriptions)}

SOURCES = {
    'built_s_m2': {ep: (ghs('BUILT_S', ep), 1) for ep in EPOCHS},
    'built_v_m3': {ep: (ghs('BUILT_V', ep), 1) for ep in EPOCHS},
    'pop': {ep: (GPW / f'gpw_v4_population_count_rev11_{ep}_30_sec.tif', 1) for ep in EPOCHS},
    'gdp_usd': {ep: (GDP, GDP_BAND[ep]) for ep in EPOCHS},
}


def interp(vals, yr):
    if yr <= EPOCHS[0]:
        return vals[EPOCHS[0]]
    if yr >= EPOCHS[-1]:
        return vals[EPOCHS[-1]]
    e0 = max(e for e in EPOCHS if e <= yr)
    e1 = min(e for e in EPOCHS if e > yr)
    w = (yr - e0) / (e1 - e0)
    return (1 - w) * vals[e0] + w * vals[e1]


t0 = time.time()
panel = pd.read_pickle(PANEL_BASE)
pixels = panel[['row', 'col']].drop_duplicates().reset_index(drop=True)

epoch_vals = {}
for var, eps in SOURCES.items():
    epoch_vals[var] = {}
    for ep, (path, band) in eps.items():
        epoch_vals[var][ep] = grid(path, band)[pixels['row'].values, pixels['col'].values]
        print(f'  {var} {ep}', flush=True)

recs = []
for yr in sorted(panel.year.unique()):
    r = pixels.copy()
    r['year'] = yr
    for var in SOURCES:
        r[var] = interp(epoch_vals[var], yr)
    recs.append(r)
cov = pd.concat(recs, ignore_index=True)
cov.loc[cov['gdp_usd'] <= 0, 'gdp_usd'] = np.nan
cov['ghs_height_m'] = cov['built_v_m3'] / cov['built_s_m2'].where(cov['built_s_m2'] > 0)

out = panel.merge(cov, on=['row', 'col', 'year'], how='left', validate='many_to_one')
assert len(out) == len(panel) and out['built_s_m2'].notna().all()
out.to_pickle(PANEL)
print(f'panel {out.shape} -> {PANEL}  ({time.time() - t0:.0f}s)')
