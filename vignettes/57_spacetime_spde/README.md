# 57_spacetime_spde: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `parana_stations.csv` | The 616 rain gauges of R-INLA's `PRprec`: `longitude` and `latitude` | Brazil's National Water Agency (Agência Nacional de Águas), as distributed with R-INLA (Krainski et al., 2019, *Advanced Spatial Modeling with Stochastic Partial Differential Equations Using R and INLA*, section 2.8) under the MIT licence; exported by `../export_data.R`. |
| `parana_border.csv` | R-INLA's `PRborder`: the border of the state of Paraná, Brazil (`longitude`, `latitude`) | Distributed with R-INLA under the MIT licence; exported by `../export_data.R`. |
| `spacetime.csv` | A space-time field simulated at the gauges on 12 days, as in Krainski et al. (2019, section 7.1): `station` (the row of `parana_stations.csv`), `time`, a covariate `w` (A, B or C), the response `y` and whether it is `observed` (half the rows, at random) or held out | Simulated by `../export_data.R` (seed 1): a Matérn field with variance 1 and range √8 on each day, autoregressive with coefficient 0.7, plus the effect −1, 0 or 1 of `w` and noise with standard deviation 0.1. |
| `Piemonte_data_byday.csv`, `Piemonte_data_byday_validation.csv`, `coordinates.csv`, `coordinates_validation.csv`, `Piemonte_borders.csv` | Daily PM10 concentrations and covariates at 24 monitoring stations in Piemonte, Italy, from October 2005 to March 2006, with 10 validation stations, the stations' UTM coordinates (km) and the region's border | Cameletti, M., Lindgren, F., Simpson, D. and Rue, H. (2013), Spatio-temporal modeling of particulate matter concentration through the SPDE approach, *AStA Advances in Statistical Analysis* 97, 109–131, from the R-INLA case study of the paper (<https://inla.r-inla-download.org/r-inla.org/case-studies/Cameletti2012/>), which states no licence. Not redistributed: written at render time by the R vignette, which downloads them, and ignored by git (`.gitignore`). |

The analyses follow the cited book and paper; no text or code is copied
from them.
