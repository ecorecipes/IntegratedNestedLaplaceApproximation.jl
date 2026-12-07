# 53_meshes: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `spdetoy.csv` | R-INLA's `SPDEtoy`: 200 observations `y` at random locations `(s1, s2)` in the unit square, simulated from a Gaussian field with Matérn covariance (variance 5, κ = 7) plus Gaussian noise (variance 0.3) around 10 | Simulated for R-INLA's SPDE tutorial (Krainski et al., 2019, *Advanced Spatial Modeling with Stochastic Partial Differential Equations Using R and INLA*, section 2.3). Distributed with R-INLA under the MIT licence; exported by `../export_data.R`. |
| `parana_stations.csv` | The 616 rain gauges of R-INLA's `PRprec`: `longitude`, `latitude` and `altitude` (m; missing for some gauges) | Brazil's National Water Agency (Agência Nacional de Águas), as distributed with R-INLA (Krainski et al., 2019, section 2.8) under the MIT licence; exported by `../export_data.R`. |
| `parana_border.csv` | R-INLA's `PRborder`: the border of the state of Paraná, Brazil, as a closed ring of 2055 points (`longitude`, `latitude`) | Distributed with R-INLA (Krainski et al., 2019) under the MIT licence; exported by `../export_data.R`. |

The analyses follow the cited book and fmesher's documentation; no text or
code is copied from them. The lake with an island is made up for the
vignette, after the book's section 2.6.6.
