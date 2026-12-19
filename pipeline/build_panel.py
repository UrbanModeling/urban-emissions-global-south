"""Extract annual pixel values for 2001-2018 and assemble the analysis panel.

  co2_kt      EDGAR v2025 total fossil CO2 (kt), read at the pixel's own 0.1 degree cell
  urban_m2    MODIS MCD12Q1 built-up 500 m cells summed within the pixel, x 250,000 m2
  height_m    Yu et al. built-up height (0.05 degree), averaged to 0.1 degree
  ntl         NPP-VIIRS-like nighttime light, averaged to 0.1 degree
  urban_frac  urban_m2 / pixel area

EDGAR sector emissions (ENE, IND, RCO, TRO) are written to edgar_sectors.pkl.
Per-year extractions are cached in data/processed/cache/.
Outputs: data/processed/panel_base.pkl, data/processed/edgar_sectors.pkl
"""
import pickle
import time

import netCDF4 as nc
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.windows import Window

from paths import EDGAR, MODIS_URBAN, HEIGHT, NTL, PIXELS, PANEL_BASE, EDGAR_SECTORS, PROC, YEARS
from raster_agg import TARGET_CRS, TARGET_HEIGHT, TARGET_WIDTH, TARGET_TRANSFORM

CACHE = PROC / 'cache'
CACHE.mkdir(parents=True, exist_ok=True)
SECTORS = ['ENE', 'IND', 'RCO', 'TRO']
SINU_R = 6371007.181          # MODIS sinusoidal sphere radius

pixels = pd.read_pickle(PIXELS)
rows, cols = pixels['row'].values, pixels['col'].values
n_pix = len(pixels)


def edgar_path(sector, year):
    return EDGAR / f'{sector}_emi_nc' / f'EDGAR_2025_GHG_CO2_{year}_{sector}_emi.nc'


def edgar_total(year):
    """Total CO2 (kt) at the pixel centres."""
    ds = nc.Dataset(edgar_path('TOTALS', year))
    emi = np.array(ds.variables['emissions'][:])
    lats, lons = np.array(ds.variables['lat'][:]), np.array(ds.variables['lon'][:])
    ds.close()
    r = np.round((pixels['pixel_lat'].values - lats[0]) / (lats[1] - lats[0])).astype(int).clip(0, len(lats) - 1)
    c = np.round((pixels['pixel_lon'].values - lons[0]) / (lons[1] - lons[0])).astype(int).clip(0, len(lons) - 1)
    return emi[r, c] / 1e3


def edgar_sector(sector, year):
    """Sector CO2 (kt) at the pixel centres, missing values set to 0."""
    ds = nc.Dataset(edgar_path(sector, year))
    lat, lon = np.array(ds['lat'][:]), np.array(ds['lon'][:])
    r = np.round((pixels.pixel_lat.values - lat[0]) / (lat[1] - lat[0])).astype(int)
    c = np.round((pixels.pixel_lon.values - lon[0]) / (lon[1] - lon[0])).astype(int)
    assert np.allclose(lat[r], pixels.pixel_lat, atol=1e-3) and np.allclose(lon[c], pixels.pixel_lon, atol=1e-3)
    e = np.array(ds['emissions'][:])
    ds.close()
    return np.nan_to_num(e[r, c]) / 1e3


def _sinu_to_wgs84(x, y):
    lat = y / SINU_R
    cos_lat = np.cos(lat)
    lon = np.where(np.abs(cos_lat) > 1e-10, x / (SINU_R * cos_lat), 0.0)
    return np.degrees(lon), np.degrees(lat)


def _wgs84_to_sinu(lon, lat):
    lat, lon = np.radians(lat), np.radians(lon)
    return lon * SINU_R * np.cos(lat), lat * SINU_R


def modis_tiles(year):
    return [MODIS_URBAN / f'Global_Urban_{year}-0000000000-0000000000.tif',
            MODIS_URBAN / f'Global_Urban_{year}-0000000000-0000065536.tif']


def urban_mapping():
    """Flat indices of the MODIS 500 m cells whose centres fall in each study pixel (computed once)."""
    path = CACHE / 'urban_mapping.pkl'
    if path.exists():
        with open(path, 'rb') as f:
            return pickle.load(f)
    lookup = np.full((TARGET_HEIGHT, TARGET_WIDTH), -1, dtype=np.int32)
    lookup[rows, cols] = np.arange(n_pix)

    # bounding box of the study pixels plus 0.2 degree, traced in sinusoidal coordinates
    lat_max = 90.0 - rows.min() * 0.1 + 0.2
    lat_min = 90.0 - (rows.max() + 1) * 0.1 - 0.2
    lon_min = cols.min() * 0.1 - 180.0 - 0.2
    lon_max = (cols.max() + 1) * 0.1 - 180.0 + 0.2
    n = 200
    lons_b = np.concatenate([np.linspace(lon_min, lon_max, n), np.full(n, lon_max),
                             np.linspace(lon_max, lon_min, n), np.full(n, lon_min)])
    lats_b = np.concatenate([np.full(n, lat_max), np.linspace(lat_max, lat_min, n),
                             np.full(n, lat_min), np.linspace(lat_min, lat_max, n)])
    xs_b, ys_b = _wgs84_to_sinu(lons_b, lats_b)

    tiles = []
    for tile in modis_tiles(YEARS[0]):
        with rasterio.open(tile) as src:
            tf, b = src.transform, src.bounds
            x0, x1 = max(xs_b.min() - 500, b.left), min(xs_b.max() + 500, b.right)
            y0, y1 = max(ys_b.min() - 500, b.bottom), min(ys_b.max() + 500, b.top)
            if x0 >= x1 or y0 >= y1:
                tiles.append(None)
                continue
            col_off = max(0, int((x0 - b.left) / tf.a))
            col_end = min(src.width, int((x1 - b.left) / tf.a) + 2)
            row_off = max(0, int((b.top - y1) / (-tf.e)))
            row_end = min(src.height, int((b.top - y0) / (-tf.e)) + 2)
            win_w, win_h = col_end - col_off, row_end - row_off
            sx = tf.c + (np.arange(col_off, col_end) + 0.5) * tf.a
            all_src, all_tgt = [], []
            for r0 in range(0, win_h, 200):
                r1 = min(r0 + 200, win_h)
                h = r1 - r0
                sy = tf.f + (np.arange(row_off + r0, row_off + r1) + 0.5) * tf.e
                lons, lats = _sinu_to_wgs84(np.tile(sx, h), np.repeat(sy, win_w))
                tr = np.floor((90.0 - lats) / 0.1).astype(np.int32)
                tc = np.floor((lons + 180.0) / 0.1).astype(np.int32)
                ok = (tr >= 0) & (tr < TARGET_HEIGHT) & (tc >= 0) & (tc < TARGET_WIDTH)
                if not ok.any():
                    continue
                tgt = np.full(len(tr), -1, dtype=np.int32)
                tgt[ok] = lookup[tr[ok], tc[ok]]
                valid = tgt >= 0
                if not valid.any():
                    continue
                flat = np.repeat(np.arange(r0, r1), win_w) * win_w + np.tile(np.arange(win_w), h)
                all_src.append(flat[valid].astype(np.int32))
                all_tgt.append(tgt[valid])
            tiles.append({'window': Window(col_off, row_off, win_w, win_h),
                          'src_idx': np.concatenate(all_src) if all_src else np.array([], dtype=np.int32),
                          'tgt_idx': np.concatenate(all_tgt) if all_tgt else np.array([], dtype=np.int32)})
    mapping = {'tiles': tiles, 'n_pix': n_pix}
    with open(path, 'wb') as f:
        pickle.dump(mapping, f)
    return mapping


def urban(year, mapping):
    out = np.zeros(n_pix, dtype=np.float64)
    for tile, info in zip(modis_tiles(year), mapping['tiles']):
        if info is None:
            continue
        with rasterio.open(tile) as src:
            data = src.read(1, window=info['window']).ravel()
        if len(info['src_idx']):
            out += np.bincount(info['tgt_idx'], weights=data[info['src_idx']].astype(np.float64), minlength=n_pix)
    return out * 250000


def height(year):
    """Mean of the valid 0.05 degree cells; NaN where none is valid."""
    with rasterio.open(HEIGHT / f'{year}_esti_mean_height.tif') as src:
        data = src.read(1).astype(np.float64)
        valid = (~np.isnan(data)).astype(np.float64)
        data = np.where(np.isnan(data), 0.0, data)
        val = np.zeros((TARGET_HEIGHT, TARGET_WIDTH))
        cnt = np.zeros((TARGET_HEIGHT, TARGET_WIDTH))
        kw = dict(src_transform=src.transform, src_crs=src.crs, dst_transform=TARGET_TRANSFORM,
                  dst_crs=TARGET_CRS, dst_nodata=0.0)
        reproject(source=data, destination=val, resampling=Resampling.average, **kw)
        reproject(source=valid, destination=cnt, resampling=Resampling.sum, **kw)
    v = val[rows, cols]
    v[cnt[rows, cols] == 0] = np.nan
    return v


def ntl(year):
    with rasterio.open(NTL / f'nppviirs_like_V2_{year}.tif') as src:
        dst = np.zeros((TARGET_HEIGHT, TARGET_WIDTH), dtype=np.float32)
        reproject(source=rasterio.band(src, 1), destination=dst, dst_transform=TARGET_TRANSFORM,
                  dst_crs=TARGET_CRS, dst_nodata=0.0, resampling=Resampling.average)
    return np.where(dst < 0, 0.0, dst)[rows, cols]


def cached(name, year, fn):
    f = CACHE / f'{name}_{year}.pkl'
    if not f.exists():
        t = time.time()
        pd.Series(fn()).to_pickle(f)
        print(f'  {name} {year}: {time.time() - t:.1f}s', flush=True)
    return pd.read_pickle(f).values


if __name__ == '__main__':
    t0 = time.time()
    mapping = None
    records = []
    for yr in YEARS:
        r = pixels[['city_id', 'city_name', 'country', 'region', 'p20', 'pixel_lat', 'pixel_lon', 'row', 'col']].copy()
        r['year'] = yr
        r['co2_kt'] = cached('edgar', yr, lambda: edgar_total(yr))
        if not (CACHE / f'urban_{yr}.pkl').exists() and mapping is None:
            mapping = urban_mapping()
        r['urban_m2'] = cached('urban', yr, lambda: urban(yr, mapping))
        r['height_m'] = cached('height', yr, lambda: height(yr))
        r['ntl'] = cached('ntl', yr, lambda: ntl(yr))
        records.append(r)
    panel = pd.concat(records, ignore_index=True)
    panel = panel.sort_values(['pixel_lat', 'pixel_lon', 'year']).reset_index(drop=True)
    panel['urban_frac'] = panel['urban_m2'] / (0.1 * 111320) ** 2
    panel.to_pickle(PANEL_BASE)
    print(f'panel {panel.shape} -> {PANEL_BASE}')

    recs = []
    for s in SECTORS:
        for yr in YEARS:
            recs.append(pd.DataFrame({'row': rows, 'col': cols, 'year': yr, 'sector': s, 'kt': edgar_sector(s, yr)}))
    sec = pd.concat(recs).pivot_table(index=['row', 'col', 'year'], columns='sector', values='kt').reset_index()
    sec.columns = ['row', 'col', 'year'] + [f'co2_{s}_kt' for s in sec.columns[3:]]
    sec.to_pickle(EDGAR_SECTORS)
    print(f'sectors {sec.shape} -> {EDGAR_SECTORS}  ({(time.time() - t0) / 60:.1f} min)')
