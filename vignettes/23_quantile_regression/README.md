# 23_quantile_regression: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `scotland.csv` | R-INLA's `Scotland`: lip cancer cases among males (`Counts`) in the 56 districts (`Region`) of Scotland in 1975–1980, the expected counts (`E`), and the percentage of the workforce in agriculture, fishing and forestry (`X`) | Clayton and Kaldor (1987), *Biometrics* 43, 671–681; Breslow and Clayton (1993), *Journal of the American Statistical Association* 88, 9–25; R-INLA, which cites the OpenBUGS (GeoBUGS) examples. Distributed with R-INLA under the MIT licence; exported by `../export_data.R`. |
| `scotland_graph.csv` | R-INLA's `demodata/scotland.graph`, the districts' neighbours, as its edges `i < j` | the same |

R-INLA's licence covers its distribution of these data. The analyses
follow the INLA-quantreg tutorial of Padellini
(<https://github.com/tulliapadellini/INLA-quantreg>, commit `92188a1`),
which uses the same data from the SpatialEpi package, for Padellini and
Rue (2018); the tutorial states no licence, and no text or code is copied
from it.
