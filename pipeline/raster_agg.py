"""Sum total-count rasters (built-up surface and volume, population, GDP) to the global 0.1 degree grid.

Rasters that nest exactly in the grid (EPSG:4326, k x k cells per pixel) are block-summed; others
(GHS Mollweide 1 km, GDP 30 arcsec offset by about one cell) are split between target pixels in
proportion to their overlap. grid() caches each result in data/processed/grid/.
"""
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.windows import Window

from paths import PROC

TARGET_CRS = CRS.from_epsg(4326)
TARGET_WIDTH = 3600
TARGET_HEIGHT = 1800
TARGET_TRANSFORM = rasterio.transform.from_bounds(-180, -90, 180, 90, TARGET_WIDTH, TARGET_HEIGHT)
GRID_DIR = PROC / 'grid'


def grid(src_path, band=1, cache=True):
    """(1800, 3600) array of band `band` of src_path summed to the 0.1 degree grid."""
    f = GRID_DIR / f'{Path(src_path).stem}_b{band}.npy'
    if cache and f.exists():
        return np.load(f).astype(np.float64)
    out = sum_to_grid(src_path, band)
    if cache:
        GRID_DIR.mkdir(parents=True, exist_ok=True)
        np.save(f, out)
    return out


def sum_to_grid(src_path, band=1):
    with rasterio.open(src_path) as src:
        k = _nested_factor(src)
        if k is not None:
            dst = np.zeros((TARGET_HEIGHT, TARGET_WIDTH), dtype=np.float64)
            step = 100
            for r0 in range(0, TARGET_HEIGHT, step):
                n = min(step, TARGET_HEIGHT - r0)
                a = _read_zeroed(src, band, window=Window(0, r0 * k, src.width, n * k))
                dst[r0:r0 + n] = a.reshape(n, k, TARGET_WIDTH, k).sum(axis=(1, 3), dtype=np.float64)
            return dst
        return _bin_sum(src, band).reshape(TARGET_HEIGHT, TARGET_WIDTH)


def _nested_factor(src):
    """k if the raster is EPSG:4326 and k x k cells make up one target pixel, else None."""
    if src.crs != TARGET_CRS:
        return None
    t = src.transform
    k = round(TARGET_TRANSFORM.a / t.a)
    if (k < 1 or abs(t.a * k - TARGET_TRANSFORM.a) > 1e-9 or abs(-t.e * k - TARGET_TRANSFORM.a) > 1e-9
            or abs(t.c - TARGET_TRANSFORM.c) > 1e-6 or abs(t.f - TARGET_TRANSFORM.f) > 1e-6
            or src.width != TARGET_WIDTH * k or src.height != TARGET_HEIGHT * k):
        return None
    return k


def _read_zeroed(src, band, window=None):
    """Read as float32 with nodata, NaN and negative values set to 0."""
    a = src.read(band, window=window).astype(np.float32, copy=False)
    if src.nodata is not None and not np.isnan(src.nodata):
        a[a == src.nodata] = 0
    a[~np.isfinite(a) | (a < 0)] = 0
    return a


def _row_geo(src, ys):
    """Latitude of each row, longitude at x = 0 and dlon/dx (rows of constant latitude, lon linear in x)."""
    if src.crs == TARGET_CRS:
        return ys, np.zeros_like(ys), np.ones_like(ys)
    tr = _transformer(src.crs)
    x1 = 1.0e6
    lon0, lat = tr.transform(np.zeros_like(ys), ys)
    lon1, _ = tr.transform(np.full_like(ys, x1), ys)
    lon0, lon1 = np.asarray(lon0), np.asarray(lon1)
    return np.asarray(lat), lon0, (lon1 - lon0) / x1


_TRANSFORMERS = {}


def _transformer(crs):
    from pyproj import Transformer
    key = crs.to_string()
    if key not in _TRANSFORMERS:
        tr = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
        x = np.array([-1.5e7, -3e6, 0, 4e6, 1.2e7]); y = np.full(5, 3.3e6)
        lon, lat = tr.transform(x, y)
        assert np.ptp(lat) < 1e-9 and np.allclose(np.diff(lon) / np.diff(x), (lon[-1] - lon[0]) / (x[-1] - x[0]), rtol=1e-9), \
            f'{key}: rows are not of constant latitude with longitude linear in x'
        _TRANSFORMERS[key] = tr
    return _TRANSFORMERS[key]


def _split(lo, hi, origin, res, n_max):
    """Target index i0 of interval [lo, hi] and the fraction f falling in i0 (1 - f falls in i0 + 1)."""
    i0 = np.floor((lo - origin) / res)
    edge = origin + (i0 + 1) * res
    f = np.clip((edge - lo) / (hi - lo), 0.0, 1.0)
    return i0, f


def _bin_sum(src, band, strip=1024):
    """Split each source cell between at most 2 x 2 target pixels in proportion to its overlap."""
    t = src.transform
    res = TARGET_TRANSFORM.a
    n_bins = TARGET_HEIGHT * TARGET_WIDTH
    out = np.zeros(n_bins, dtype=np.float64)
    x_lo = t.c + np.arange(src.width) * t.a          # projected x of each column edge
    x_hi = x_lo + t.a
    for r0 in range(0, src.height, strip):
        n = min(strip, src.height - r0)
        a = _read_zeroed(src, band, window=Window(0, r0, src.width, n))
        if not (a > 0).any():
            continue
        r = np.arange(r0, r0 + n)
        y_top, y_bot = t.f + r * t.e, t.f + (r + 1) * t.e
        lat_top, _, _ = _row_geo(src, y_top)
        lat_bot, _, _ = _row_geo(src, y_bot)
        _, lon0, slope = _row_geo(src, (y_top + y_bot) / 2)
        # rows: degrees south of the northern edge
        ri, rf = _split(TARGET_TRANSFORM.f - lat_top, TARGET_TRANSFORM.f - lat_bot, 0.0, res, TARGET_HEIGHT)
        # columns
        lon_lo = lon0[:, None] + slope[:, None] * x_lo[None, :]
        lon_hi = lon0[:, None] + slope[:, None] * x_hi[None, :]
        ci, cf = _split(lon_lo, lon_hi, TARGET_TRANSFORM.c, res, TARGET_WIDTH)
        valid = (a > 0) & np.isfinite(ci)
        for dr, wr in ((0, rf), (1, 1.0 - rf)):
            rr = ri + dr                                                   # (n,)
            for dc, wc in ((0, cf), (1, 1.0 - cf)):
                cc = ci + dc                                               # (n, W)
                w = a * wr[:, None] * wc
                ok = valid & (w > 0) & (cc >= 0) & (cc < TARGET_WIDTH) & ((rr >= 0) & (rr < TARGET_HEIGHT))[:, None]
                if ok.any():
                    idx = (rr[:, None] * TARGET_WIDTH + np.where(ok, cc, 0)).astype(np.int64)[ok]
                    out += np.bincount(idx, weights=w[ok], minlength=n_bins)
    return out
