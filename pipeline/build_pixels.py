"""Assign 0.1 degree grid cells (pixels) to the 791 study cities.

Every cell touched by a GHS-UCDB city polygon is assigned to that city; a cell touching several
cities goes to the one with the larger 2020 population. The grid is aligned with EDGAR.
Output: data/processed/pixels.pkl
"""
import numpy as np
import pandas as pd
import geopandas as gpd
from rasterio.features import rasterize

from paths import CITIES, PIXELS
from raster_agg import TARGET_HEIGHT, TARGET_WIDTH, TARGET_TRANSFORM

gdf = gpd.read_file(CITIES).to_crs('EPSG:4326').sort_values('P20_ghspop', ascending=False).reset_index(drop=True)

# rasterize draws later shapes on top, so pass the cities from smallest to largest population
order = np.arange(len(gdf))
grid = rasterize([(geom, k + 1) for k, geom in zip(order[::-1], gdf.geometry[::-1])],
                 out_shape=(TARGET_HEIGHT, TARGET_WIDTH), transform=TARGET_TRANSFORM,
                 fill=0, all_touched=True, dtype=np.int32)

r, c = np.nonzero(grid)
k = grid[r, c] - 1
attr = gdf[['ID_HDC_G0', 'UC_NM_MN', 'CTR_MN_NM', 'GRGN_L2', 'P20_ghspop']].to_numpy()[k]
pixels = pd.DataFrame({
    'city_id': attr[:, 0].astype(float), 'city_name': attr[:, 1], 'country': attr[:, 2],
    'region': attr[:, 3], 'p20': attr[:, 4].astype(float),
    'pixel_lat': np.round(90.0 - (r + 0.5) * 0.1, 2), 'pixel_lon': np.round(-180.0 + (c + 0.5) * 0.1, 2),
    'row': r.astype(np.int64), 'col': c.astype(np.int64), '_k': k,
}).sort_values(['_k', 'pixel_lat', 'pixel_lon']).drop(columns='_k').reset_index(drop=True)
for c in ('city_name', 'country', 'region'):
    pixels[c] = pixels[c].astype(object)

assert pixels.city_id.nunique() == len(gdf), 'every city must keep at least one pixel'
pixels.to_pickle(PIXELS)
print(f'{len(pixels)} pixels in {pixels.city_id.nunique()} cities -> {PIXELS}')
