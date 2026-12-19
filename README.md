# Outward expansion rather than upward growth tracks rising emissions in Global South cities

Code for the paper *Outward expansion rather than upward growth tracks rising emissions in Global South cities* (in preparation). It links annual built-up fraction from MODIS, building height retrieved from satellite scatterometer backscatter and sector-resolved CO₂ emissions from EDGAR for 791 Global South cities over 2001–2018 at 0.1°. It produces all results and figures in the paper.

```
pipeline/   city pixels, data extraction and panel
analysis/   analyses (01–08, in run order) and figures
```

## Installation

Python 3 (tested with 3.14 on Windows 11).

```
git clone https://github.com/UrbanModeling/urban-emissions-global-south.git
cd urban-emissions-global-south
pip install -r requirements.txt
```

## Data

Raw data are read from `data/raw/` (or from the folder given by the `DATA_DIR` environment variable):

```
data/raw/
  cities_selected_791.gpkg                    GHS-UCDB R2019A polygons of the 791 study cities
  EDGAR/{TOTALS,ENE,IND,RCO,TRO}_emi_nc/      EDGAR v2025 CO2, 0.1°, annual
  MODIS_urban/Global_Urban_{year}-*.tif       MCD12Q1 v061 built-up masks (LC_Type1 = 13), 500 m
  height/{year}_esti_mean_height.tif          Yu et al. built-up height, 0.05°
  NTL/nppviirs_like_V2_{year}.tif             NPP-VIIRS-like nighttime light
  GHSL/GHS_BUILT_{S,V}_E{epoch}_..._1000_V1_0/  GHS-BUILT-S and -V R2023A, 1 km
  GPW/gpw_v4_population_count_rev11_{epoch}_30_sec.tif
  GDP/rast_gdpTot_1990_2024_30arcsec.tif
  geoBoundaries/geoBoundariesCGAZ_ADM0.shp
  odiac.csv                                   ODIAC v2022 for each study pixel (figshare)
  gaia_isa.csv                                GAIA impervious fraction for each study pixel (figshare)
```

`cities_selected_791.gpkg`, `odiac.csv` and `gaia_isa.csv` (unzip `gaia_isa.csv.zip`) are available at figshare (https://doi.org/10.6084/m9.figshare.32605185). The other datasets are available from the sources listed below. The figshare ODIAC and GAIA values are rounded to six significant digits, so the city estimates that use them can differ from the paper in the third decimal place.

## Reproducing the paper

```
python -X utf8 pipeline/run_all.py            # all 13 steps
python -X utf8 pipeline/run_all.py --from 4   # from step 4
```

Steps 1–3 assign 0.1° pixels to the cities, extract the annual pixel values and add the covariates (`pipeline/`). Steps 4–11 run `analysis/01`–`08`. Steps 12–13 draw the figures: `figures_main.py` (Figs 1–4) and `figures_ed.py` (Extended Data Figs 1–5). Tables go to `output/`, figures to `fig/` and logs to `logs/`.

## Data sources

- **Emissions**: [EDGAR v2025](https://edgar.jrc.ec.europa.eu/dataset_ghg2025) total and sector CO₂; [ODIAC v2022](https://earth.gov/ghgcenter/data-catalog/odiac-ffco2-monthgrid-v2022) via the US GHG Center.
- **Urban form**: [MODIS MCD12Q1 v061](https://doi.org/10.5067/MODIS/MCD12Q1.061) land cover; [Yu et al. (2026)](https://doi.org/10.34133/remotesensing.1033) built-up height; [GAIA](https://doi.org/10.1016/j.rse.2019.111510) impervious area; [GHS-BUILT-S and -V R2023A](https://human-settlement.emergency.copernicus.eu/download.php).
- **Covariates**: [GPWv4.11](https://doi.org/10.7927/H4JW8BX5) population; [Kummu et al.](https://doi.org/10.5281/zenodo.18429133) gridded GDP; [NPP-VIIRS-like nighttime light](https://doi.org/10.34133/remotesensing.0874).
- **Boundaries**: [GHS-UCDB R2019A](https://doi.org/10.2760/037310) urban centres; [geoBoundaries CGAZ](https://www.geoboundaries.org) countries.

## Citation

Please cite the paper (reference to be added on publication).
