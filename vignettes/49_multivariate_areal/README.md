# 49_multivariate_areal: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `sids.csv` | For each of the 100 counties of North Carolina, its `NAME` and `FIPS` code, and the numbers of births (`BIR74`, `BIR79`), sudden infant deaths (`SID74`, `SID79`) and non-white births (`NWBIR74`, `NWBIR79`) in 1974–78 and 1979–84 | Collected by the North Carolina State Bureau of Vital Statistics and published by Symons, M. J., Grimson, R. C. and Yuan, Y. C. (1983), Clustering of rare events, *Biometrics* 39, 193–205, and Cressie, N. and Chan, N. H. (1989), Spatial modelling of regional variables, *Journal of the American Statistical Association* 84, 393–401; as distributed with spData (`shapes/sids.gpkg`) under the CC0 licence. Exported by `../export_data.R`. |
| `sids_graph.csv` | The pairs of neighbouring counties, whose polygons share a boundary point, as the edges `i < j` of a graph | Derived from spData's `sids.gpkg` (CC0) with spdep's `poly2nb`; exported by `../export_data.R`. |
| `nc_map.csv` | The counties' boundaries (longitude and latitude, NAD27), one row per vertex (`county`, `part`, `ring`, `x`, `y`) | spData's `sids.gpkg` (CC0); exported by `../export_data.R`. |

The models are those of Palmí-Perales, F., Gómez-Rubio, V. and
Martinez-Beneito, M. A. (2021), Bayesian multivariate spatial models for
lattice data with INLA, *Journal of Statistical Software* 98(2), 1–29,
as implemented in INLAMSM (<https://github.com/becarioprecario/INLAMSM>,
commit 905e95e), and the shared component model of Knorr-Held, L. and
Best, N. G. (2001), *Journal of the Royal Statistical Society A* 164,
73–85. The user-defined models are written from the models' definitions;
no text or code is copied from INLAMSM or the papers.
