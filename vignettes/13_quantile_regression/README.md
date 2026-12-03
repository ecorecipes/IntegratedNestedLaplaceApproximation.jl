# Data of `13_quantile_regression`

`scotland.csv` and `scotland_graph.csv` are written by `data.R` from R-INLA's
dataset `Scotland` and its graph `demodata/scotland.graph`: lip cancer cases
(`Counts`) among males in the 56 districts of Scotland in 1975–1980, the
expected counts (`E`), the percentage of the population engaged in
agriculture, fishing or forestry (`X`) and the district (`Region`, the node
of the graph). The graph is stored as its edges `i < j`.

R-INLA is distributed under the MIT licence (copyright Håvard Rue and the
R-INLA authors). R-INLA cites the OpenBUGS (GeoBUGS) example manual as its
source, and Clayton, D. and Kaldor, J. (1987), Empirical Bayes estimates of
age-standardized relative risks for use in disease mapping, *Biometrics*
43, 671–681; and Breslow, N. E. and Clayton, D. G. (1993), Approximate
inference in generalized linear mixed models, *Journal of the American
Statistical Association* 88, 9–25.

The analysis follows the INLA-quantreg tutorial of Tullia Padellini
(<https://github.com/tulliapadellini/INLA-quantreg>, commit `92188a1`),
which uses the same data from the SpatialEpi package, for Padellini, T. and
Rue, H., *Model-aware quantile regression for discrete data*,
[arXiv:1804.03714](https://arxiv.org/abs/1804.03714). No code is copied
from the tutorial, which states no licence.
