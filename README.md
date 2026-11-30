# Climatic limits to the introduction of hops, pistachio, hazelnut and almond in Brazil

Code and result tables for the article:

> Bronzeri, J.V., Nassif, D.S.P., Gazzola, J. Can low-chill cultivars bring temperate nut crops and hops to Brazil? Climatic limits under current and future climates. Submitted to *Regional Environmental Change*.

Version 1.1.0 adds the winter chill analysis in chill portions (Dynamic Model), its validation at INMET stations, the low-chill cultivar scenarios (Levels 2 and 3 of the article), their sensitivity analyses and the figures in the journal format (scripts 14 to 18). Scripts 01 to 13 are unchanged from version 1.0.1.

The pipeline calibrates climate envelopes for four crops from the climate of their global harvested area (CROPGRIDS v1.08), validates them outside Brazil, calibrates the estimate of annual chilling hours against 231 INMET automatic weather stations, and applies the envelopes to Brazil under the reference climate (1991-2020) and under a six-model CMIP6 ensemble (SSP2-4.5, SSP3-7.0 and SSP5-8.5; 2041-2060 and 2071-2090).

## Repository structure

```
scripts/    18 scripts, run in numerical order
results/    result tables (CSV/JSON) used in the article tables and text
results/figures/   exploratory figures (PNG, scripts 13 and 16)
results/figures_journal/   article figures (Fig1.png to Fig6.png, 200 dpi previews; script 18 also writes the 600 dpi TIFF files submitted to the journal)
```

Code comments and printed messages are in Portuguese; variable names follow the article (tmean, tmin, tmax, precip, frio = chilling hours).

## How to run

The scripts were written and run as Google Colab cells, reading and writing to a Google Drive folder (`/content/drive/MyDrive/era5_brasil`). To reproduce:

1. Open a Colab notebook, mount Google Drive (`from google.colab import drive; drive.mount("/content/drive")`) and install the dependencies (`pip install -r requirements.txt`). Mount the Drive at the start of every session, before running any script; otherwise the outputs are written to the temporary disk of the session. After installing `cftime`, restart the session once (required to read the 360-day and no-leap calendars of some CMIP6 models).
2. Create an account at the Copernicus Climate Data Store (CDS), accept the ERA5-Land and CMIP6 licences, and replace `SEU-TOKEN-AQUI` with your personal token in scripts 01, 05 and 11.
3. Download the MapBiomas Collection 9 land cover map for 2023 (GeoTIFF, 30 m) from https://brasil.mapbiomas.org and set its path in script 04.
4. Paste and run each script, in order, as a Colab cell.

| Step | Script | What it does | Main outputs |
|---|---|---|---|
| 1 | `01_era5_land_download.py` | ERA5-Land monthly means 1991-2020 (2 m temperature, precipitation, potential evaporation) | `brasil_*_1991_2020.nc` |
| 2 | `02_worldclim_brazil.py` | WorldClim v2.1 (10 arc-min) monthly Tmin and Tmax, clipped to Brazil | `worldclim_*_brasil.nc` |
| 3 | `03_baseline_climatology.py` | Reference climatology on the 0.1° ERA5-Land grid | `climatologia_completa_brasil.nc` |
| 4 | `04_mapbiomas_mask.py` | Majority MapBiomas class per 0.1° cell and agricultural-use mask | `mapbiomas_mask_era5.nc` |
| 5 | `05_miroc6_download.py` | MIROC6 tas and pr (historical, SSP2-4.5, SSP5-8.5) for the single-model analysis | `cmip6/*.nc` |
| 6 | `06_inmet_chill_validation.py` | Observed chilling hours at INMET stations (2008-2020) and comparison with monthly-data methods | `frio_inmet_anual_v4.csv`, `validacao_frio_inmet_v4.csv`, `validacao_frio_resumo_v4.csv` |
| 7 | `07_chill_sigma_calibration.py` | Calibration of day-to-day variability (σ) in the sinusoidal chill model, with 5-fold cross-validation | `frio_sigma_v4.json`, `frio_sigma_curva_v4.csv`, `frio_sigma_resumo_v4.csv`, Figure 1 |
| 8 | `08_global_data.py` | Global WorldClim variables (with calibrated chilling hours), CROPGRIDS maps, municipality coordinates | `worldclim_vars.npz`, `cropgrids/` |
| 9 | `09_calibration_global_validation.py` | Envelope calibration (area-weighted percentiles), global validation, leave-one-region-out, independent producing regions, sensitivity | `parametros_v4.csv/json`, `percentis_v4.json`, `validacao_global_v4.csv`, `validacao_pontos_v4.csv`, `sensibilidade_global_v4.csv` |
| 10 | `10_brazil_suitability.py` | Application to Brazil, limiting factors, MIROC6 scenarios, sensitivity, hop-producing municipalities | `brasil_v4.csv`, `fatores_limitantes_v4.nc`, `sensibilidade_brasil_v4.csv`, `lupulo_municipios_v4.csv` |
| 11 | `11_cmip6_ensemble_download.py` | CMIP6 ensemble (MIROC6, GFDL-ESM4, IPSL-CM6A-LR, MPI-ESM1-2-LR, MRI-ESM2-0, UKESM1-0-LL; tas, tasmin, tasmax, pr). The download queue resumes if the session drops. | `cmip6/ensemble/{model}/{var}_{experiment}.nc` |
| 12 | `12_cmip6_ensemble.py` | Monthly delta method per variable, model bias, warming, thermal suitability by model, scenario and period, model agreement | `ensemble_modelos_v4.csv`, `ensemble_resumo_v4.csv`, `ensemble_vies_v4.csv`, `ensemble_concordancia_v4.nc` |
| 13 | `13_figures.py` | Exploratory figures of version 1.0 (`IDIOMA = "en"`) | `figuras/fig*.png` |
| 14 | `14_inmet_chill_portions.py` | Observed chill portions (Dynamic Model) and chilling hours at INMET stations (2008-2020), with stricter filters: at least 90% valid hours and no gap longer than 6 h between April and October; lag-1 autocorrelation and standard deviation of daily temperature anomalies (May-September). Downloads resume after connection errors. | `frio_porcoes_inmet_anual_v4.csv`, `inmet_autocorrelacao_v4.json` |
| 15 | `15_chill_portions_validation.py` | Synthetic hourly temperatures (cosine cycle plus AR(1) daily anomaly, σ from step 7, φ from step 14), 30 simulated years, validation at stations with at least 5 valid years | `validacao_porcoes_inmet_v4.csv`, `validacao_porcoes_resumo_v4.csv`, `figuras/fig7_validacao_porcoes.png` |
| 16 | `16_cultivar_scenarios.py` | Safe winter chill (10th percentile of 30 years), lowest documented cultivar requirements, Levels 2 (`frio`) and 3 (`frio+chuva`) and the ramp sensitivity (`frio+chuva_rampa`), current climate and six-model ensemble, hop-producing municipalities | `cenario_cultivares_v4.csv`, `cenario_cultivares_resumo_v4.csv`, `frio_curva_exigencia_v4.csv`, `porcoes_frio_v4.nc`, `lupulo_municipios_cenario_v4.csv`, `figuras/fig8_frio_cultivares.png` |
| 17 | `17_cultivar_diagnostics.py` | Level 3 area by state and rainfall seasonality; hazelnut requirement converted to chill portions; Level 3 area by model; medians without the two models with equilibrium climate sensitivity above the AR6 very likely range | `cenario_frio_chuva_uf_v4.csv`, `avela_horas_porcoes_v4.csv`, `cenario_frio_chuva_modelos_v4.csv`, `sensibilidade_modelos_quentes_v4.csv` |
| 18 | `18_journal_figures.py` | Figures in the *Regional Environmental Change* format (TIFF, RGB, 600 dpi, 174 mm wide) | `figuras_revista/Fig1.tif` to `Fig6.tif` |

Steps 6 and 7 must run before steps 8, 10 and 12, which read the calibrated σ from `frio_sigma_v4.json`. Steps 14 to 17 run after step 12, in order; step 18 runs last.

Why the station counts differ: the chilling-hour validation and the σ calibration (steps 6 and 7) use 231 stations with at least 5 years of 90% valid hours. The chill-portion validation (steps 14 and 15) also discards years with any gap longer than 6 h between April and October, because the Dynamic Model accumulates chill in a path-dependent way and a long gap cannot be corrected by rescaling; 162 stations keep at least 5 valid years.

## Result files (`results/`)

| File | Content | Used in |
|---|---|---|
| `parametros_v4.csv`, `parametros_v4.json` | Envelope parameters [a, b, c, d] by crop and variable | Table 1 |
| `percentis_v4.json` | Area-weighted percentiles used for calibration and sensitivity | Section 2.3 |
| `validacao_global_v4.csv` | Harvested area suitable, global land suitable, AUC, leave-one-region-out | Section 3.2, Online Resource 1 |
| `validacao_pontos_v4.csv` | Climate and suitability at 55 independent producing regions | Sections 2.5 and 3.2, Online Resource 1 |
| `sensibilidade_global_v4.csv`, `sensibilidade_brasil_v4.csv` | Sensitivity to percentiles, threshold and aggregation rule | Online Resource 1 |
| `brasil_v4.csv` | Suitable and thermally suitable area in Brazil, share of territory excluded by each criterion | Table 2, Section 3.2 |
| `fatores_limitantes_v4.nc` | Maps of criteria met and limiting factors in Brazil | Fig. 3 |
| `lupulo_municipios_v4.csv` | Climate and criteria met at 90 hop-producing municipalities | Section 3.4 |
| `ensemble_modelos_v4.csv`, `ensemble_resumo_v4.csv`, `ensemble_vies_v4.csv` | Results by CMIP6 model, ensemble summary, model bias | Table 2, Fig. 4, Online Resource 1 |
| `ensemble_concordancia_v4.nc` | Number of models placing each cell within the thermal envelope | Online Resource 1 |
| `frio_inmet_anual_v4.csv` | Observed annual chilling hours by INMET station and year | Section 2.2 |
| `validacao_frio_inmet_v4.csv`, `validacao_frio_resumo_v4.csv` | Observed and estimated chilling hours by station; error statistics | Online Resource 1 |
| `frio_sigma_v4.json`, `frio_sigma_curva_v4.csv`, `frio_sigma_resumo_v4.csv` | Calibrated σ, error curve and cross-validation | Section 2.2, Online Resource 1 |
| `frio_porcoes_inmet_anual_v4.csv`, `inmet_autocorrelacao_v4.json` | Observed chill portions and chilling hours by station and year; φ and daily standard deviation | Section 2.2 |
| `validacao_porcoes_inmet_v4.csv`, `validacao_porcoes_resumo_v4.csv` | Observed and simulated chill by station; error statistics | Fig. 1, Section 3.1 |
| `cenario_cultivares_v4.csv`, `cenario_cultivares_resumo_v4.csv` | Areas by level, crop, scenario, period and model; ensemble summary | Table 2, Section 3.3 |
| `frio_curva_exigencia_v4.csv`, `porcoes_frio_v4.nc` | Farmland meeting each chilling requirement; maps of safe winter chill and of Level 3 suitable cells | Figs. 5 and 6 |
| `lupulo_municipios_cenario_v4.csv` | Hop-producing municipalities under supplemental lighting | Section 3.4 |
| `cenario_frio_chuva_uf_v4.csv`, `avela_horas_porcoes_v4.csv`, `cenario_frio_chuva_modelos_v4.csv`, `sensibilidade_modelos_quentes_v4.csv` | Sensitivity and diagnostic tables of the cultivar scenarios | Section 3.3, Online Resource 1 |

The two NetCDF files of version 1.0 (`fatores_limitantes_v4.nc`, `ensemble_concordancia_v4.nc`) were saved with zlib compression after the analysis; their values are identical to the files written by the scripts. `porcoes_frio_v4.nc` is the file written by script 16.

## Correspondence between figures and files

The article figures are `results/figures_journal/Fig1.png` to `Fig6.png` (script 18, which also writes the 600 dpi TIFF versions submitted to the journal): Fig. 1, chill validation; Fig. 2, global suitability index; Fig. 3, limiting factors; Fig. 4, thermally suitable farmland by scenario; Fig. 5, safe winter chill and farmland meeting each chilling requirement; Fig. 6, Level 3 suitable farmland. The PNG files in `results/figures/` are the exploratory versions.

## Notes

- Scripts 01 to 05 consolidate the preprocessing cells of the original exploratory notebook into single scripts; the data requests and processing steps are the same. Script 03 was checked against the original `climatologia_completa_brasil.nc` (identical temperature and precipitation fields).
- Monthly precipitation totals were obtained from ERA5-Land mean daily rates multiplied by 30 days, as in the original processing.
- Tmin and Tmax come from WorldClim v2.1 (1970-2000), whereas mean temperature and precipitation come from ERA5-Land (1991-2020). This mismatch is discussed in the article.
- The INMET hourly data (steps 6 and 14) are downloaded from https://portal.inmet.gov.br/dadoshistoricos.
- Scripts 01 to 13 open NetCDF files with `engine="netcdf4"`, as when they were run. In recent Colab images the netCDF4 library may be missing; in that case install it (`pip install netCDF4`) or replace the engine with `"h5netcdf"`, which gives the same values. Scripts 14 to 18 already use `h5netcdf`.
- The random daily anomaly series uses a fixed seed (2026), so scripts 15 and 16 give identical results when re-run.

## Data sources

All input data are public:

- ERA5-Land monthly means (Muñoz-Sabater et al., 2021) and CMIP6 projections, Copernicus Climate Data Store
- WorldClim v2.1 (Fick and Hijmans, 2017)
- CROPGRIDS v1.08 (Tang et al., 2024), https://doi.org/10.6084/m9.figshare.22491997
- MapBiomas Collection 9 (Souza et al., 2020)
- INMET automatic weather stations
- Dynamic Model parameters as implemented in the chillR package (Luedeling)
- Natural Earth admin-1 boundaries
- Municipality coordinates: https://github.com/kelvins/municipios-brasileiros

## Licence

Code: MIT (see `LICENSE`). Input datasets keep their original licences.

## How to cite

See `CITATION.cff` or the Zenodo record of this repository.
