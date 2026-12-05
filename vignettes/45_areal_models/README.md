# 45_areal_models: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `boston.csv` | The corrected Boston housing data on 506 census tracts (`tract`, 1–506): the town, the corrected median value of owner-occupied houses in thousands of dollars of 1970 (`CMEDV`, censored at 50) and the 13 variables of Harrison and Rubinfeld's hedonic model (`CRIM` to `LSTAT`) | spData's `boston_tracts.gpkg` (Harrison and Rubinfeld, 1978, *Journal of Environmental Economics and Management* 5, 81–102; Gilley and Pace, 1996, *Journal of Environmental Economics and Management* 31, 403–405; Bivand, 2017), written by `../export_data.R`. CC0 (spData). |
| `boston_graph.csv` | The tracts' neighbours, two tracts being neighbours if their boundaries share a point (spdep's `poly2nb`, queen contiguity), as the edges `i < j` | As above. |
| `boston_map.csv` | The tracts' boundaries in longitude and latitude (NAD27), one row per vertex: `tract`, `ring`, `x`, `y` | As above. |
| `wheat.csv` | The grain yields of wheat (`yield`) on 500 plots of a field trial at Rothamsted in 1910, on a lattice of 20 rows and 25 columns: each plot's `row` and `column`, and its `node` in R-INLA's ordering of a lattice, by columns (`inla.lattice2node`) | spData's `wheat.gpkg` (Mercer and Hall, 1911, *Journal of Agricultural Science* 4, 107–132; Cressie, 1993, *Statistics for Spatial Data*), written by `../export_data.R`. CC0 (spData). |

The analyses follow the cited books; no text or code is copied from
them.
