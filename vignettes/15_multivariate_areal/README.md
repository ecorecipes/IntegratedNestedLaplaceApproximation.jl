# Data of `15_multivariate_areal`

`sids.csv` and `sids_graph.csv` are written by `data.R` from the North
Carolina SIDS data of the spData package (`shapes/sids.gpkg`), distributed
under the CC0 licence: for each of the 100 counties, its name and FIPS code,
the numbers of births (`BIR74`, `BIR79`), sudden infant deaths (`SID74`,
`SID79`) and non-white births (`NWBIR74`, `NWBIR79`) in 1974–78 and
1979–84. Two counties are neighbours if their polygons share a boundary
point (spdep's `poly2nb`); the graph is stored as its edges `i < j`.

The data were collected by the North Carolina State Bureau of Vital
Statistics and published by Symons, M. J., Grimson, R. C. and Yuan, Y. C.
(1983), Clustering of rare events, *Biometrics* 39, 193–205, and Cressie,
N. and Chan, N. H. (1989), Spatial modelling of regional variables,
*Journal of the American Statistical Association* 84, 393–401.

The models are those of Palmí-Perales, F., Gómez-Rubio, V. and
Martinez-Beneito, M. A. (2021), Bayesian multivariate spatial models for
lattice data with INLA, *Journal of Statistical Software* 98(2), 1–29
([doi:10.18637/jss.v098.i02](https://doi.org/10.18637/jss.v098.i02)), as
implemented in INLAMSM (<https://github.com/becarioprecario/INLAMSM>,
commit `905e95e`, GPL-3). The `rgeneric` function of the R companion is
written from the models' definitions, not copied from INLAMSM.
