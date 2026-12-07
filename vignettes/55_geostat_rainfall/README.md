# 55_geostat_rainfall: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `parana_rain.csv` | The 616 rain gauges of R-INLA's `PRprec`: `longitude`, `latitude`, `altitude` (m; missing at seven gauges); `january`, the mean daily rainfall (mm) in January 2011 over the days with records (missing at the six gauges without records that month); `ocean_distance`, the great-circle distance (km) from the gauge to the coast, the segment `PRborder[1034:1078, ]` of the state's border (computed with sf); and `jan3`, the rainfall (mm) on 3 January 2011 (missing at seven gauges) | Brazil's National Water Agency (Agência Nacional de Águas), as distributed with R-INLA (Krainski et al., 2019, *Advanced Spatial Modeling with Stochastic Partial Differential Equations Using R and INLA*, section 2.8) under the MIT licence; exported by `../export_data.R`. |
| `parana_border.csv` | R-INLA's `PRborder`: the border of the state of Paraná, Brazil, as a closed ring of 2055 points (`longitude`, `latitude`), with `coast` marking the points on the Atlantic coast | Distributed with R-INLA (Krainski et al., 2019) under the MIT licence; exported by `../export_data.R`. |
| `parana_grid.csv` | The centres of the 1777 pixels, 0.1° apart, that the state covers (`longitude`, `latitude`), with their distances to the coast (`ocean_distance`, km), for prediction | Computed from `PRborder` by `../export_data.R`. |

The analyses follow the cited book; no text or code is copied from it.
