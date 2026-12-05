# 74_extremes: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `maxima.csv` | 1,000 block maxima `y` from a GEV with median 1 + 0.4 `x1`, spread (the difference between the 0.875 and 0.125 quantiles) 0.3 exp(0.2 `x2`) and tail parameter 0.1, with covariates `x1` ~ N(0, 0.5²) and `x2` ~ N(0, 1), as in Castro-Camilo's tutorial "Blended GEV: a tutorial using R-INLA" | Simulated by `../generate_data.jl` (`julia --project=. generate_data.jl 74_extremes`, seed 20261212). MIT, as the repository. |
| `exceedances.csv` | 1,000 threshold exceedances `y` from a generalised Pareto distribution with median exp(1 + 2`x`), `x` ~ N(0, 1), and tail parameter 0.3, as in Krainski et al. (2019), *Advanced Spatial Modeling with Stochastic Partial Differential Equations Using R and INLA*, section 6.2.2, without the spatial field | As above. |
| `calder.csv` | The annual maximum flows of the River Calder at Calder Hall, Cumbria, in the 41 water years from October 1973 to September 2014: the day of the year's largest flow (`Date`), the water year, numbered by the year in which it starts (`WaterYear`), and the flow in cubic metres per second (`Flow`) | UK National River Flow Archive, station 74006 (<https://nrfa.ceh.ac.uk/data/station/info/74006>). Taken from brinla (Faraway, Yue and Wang), the R package of *Bayesian Regression Modeling with INLA* (Wang, Yue and Faraway, 2018), at commit `80c4ea33c4319f194d9212e8b9dfde34396be662` of <https://github.com/julianfaraway/brinla>. brinla is GPL-2 (`DESCRIPTION`) or GPL-3.0 (repository), so the file is not checked in: `R/74_extremes.qmd` writes it when rendered (see `.gitignore`). |

The analyses follow the cited tutorials and books; no text or code is
copied from them.
