"""Paths shared by all scripts. Raw data are read from DATA_DIR (default: data/raw)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get('DATA_DIR', ROOT / 'data' / 'raw'))
PROC = ROOT / 'data' / 'processed'
OUT = ROOT / 'output'
FIG = ROOT / 'fig'
for _d in (PROC, OUT, FIG):
    _d.mkdir(parents=True, exist_ok=True)

YEARS = list(range(2001, 2019))

# raw inputs (layout described in README)
CITIES = RAW / 'cities_selected_791.gpkg'                  # GHS-UCDB R2019A polygons of the 791 cities
EDGAR = RAW / 'EDGAR'                                       # {SECTOR}_emi_nc/EDGAR_2025_GHG_CO2_{year}_{SECTOR}_emi.nc
MODIS_URBAN = RAW / 'MODIS_urban'                           # Global_Urban_{year}-*.tif (MCD12Q1 LC_Type1 == 13)
HEIGHT = RAW / 'height'                                     # {year}_esti_mean_height.tif (Yu et al.)
NTL = RAW / 'NTL'                                           # nppviirs_like_V2_{year}.tif
GHSL = RAW / 'GHSL'                                         # GHS_BUILT_{S,V}_E{epoch}_GLOBE_R2023A_54009_1000_V1_0/*.tif
GPW = RAW / 'GPW'                                           # gpw_v4_population_count_rev11_{epoch}_30_sec.tif
GDP = RAW / 'GDP' / 'rast_gdpTot_1990_2024_30arcsec.tif'   # Kummu et al.
BOUNDARIES = RAW / 'geoBoundaries' / 'geoBoundariesCGAZ_ADM0.shp'

# intermediate files
PIXELS = PROC / 'pixels.pkl'                                # build_pixels.py
PANEL_BASE = PROC / 'panel_base.pkl'                        # build_panel.py
EDGAR_SECTORS = PROC / 'edgar_sectors.pkl'                  # build_panel.py
PANEL = PROC / 'panel.pkl'                                  # add_covariates.py
ODIAC = RAW / 'odiac.csv'                                    # per-pixel ODIAC, from figshare
GAIA_ISA = RAW / 'gaia_isa.csv'                             # per-pixel GAIA ISA, from figshare
WORLD = PROC / 'world_adm0.gpkg'                            # simplified country outlines for maps
