# 56_geostat_prediction: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `stations.csv` | The 1366 monitors in the contiguous United States: their number (`station`), longitude and latitude (`long`, `lat`), coordinates in kilometres in the Albers equal-area projection of the contiguous states, EPSG:5070 (`x`, `y`), the annual mean PM2.5 in 2022 in µg/m³ (`pm25`), the annual means of WorldClim's monthly temperature in °C (`temp`) and precipitation in mm (`prec`), and the cross-validation folds, random (`fold`) and by 500 km blocks (`block_fold`) | `PM25USA2022.csv` of Moraga (2023), from the US EPA's AirData (public domain); WorldClim 2.1 at 10 minutes (Fick and Hijmans 2017), downloaded by `geodata::worldclim_global()` |
| `grid.csv` | The prediction grid: the centres of the 3175 cells, 50 km wide, that lie in the contiguous states (`x`, `y`, km, EPSG:5070), with the covariates there (`temp`, `prec`) | WorldClim, as above |
| `outline.csv` | The outline of the contiguous states, simplified to 5 km (`x`, `y`, km, EPSG:5070; `part`, the polygon) | Natural Earth's 1:50m countries (public domain), through rnaturalearth |
| `climate/` | The downloaded WorldClim grids | WorldClim, as above |

WorldClim's terms of use have not been checked to allow the
redistribution of its values, so none of these files is checked in:
`R/56_geostat_prediction.qmd` downloads the data and writes them when
rendered (see `.gitignore`).

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads, with
`R/results_cv.json`, the official build's cross-validation scores.

The analysis follows Moraga (2023, chs 15 and 16); no text or code is
copied from it.
