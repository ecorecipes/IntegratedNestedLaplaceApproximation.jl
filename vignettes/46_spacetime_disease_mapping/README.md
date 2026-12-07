# 46_spacetime_disease_mapping: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `dataohiocomplete.csv` | Lung cancer cases (`y`) and population (`n`) in the 88 counties of Ohio, by sex (`gender`) and race, in each year from 1968 to 1988, with the county's number and `NAME` | Waller, L. A., Carlin, B. P., Xia, H. and Gelfand, A. E. (1997), Hierarchical spatio-temporal mapping of disease rates, *Journal of the American Statistical Association* 92, 607–617, as distributed with SpatialEpiApp (Moraga, 2017) under the GPL-3, from the package's sources (CRAN's mirror, `cran/SpatialEpiApp` at commit c27345e, version 0.3). Not redistributed: written at render time by the R vignette, which downloads it, and ignored by git (`.gitignore`). |
| `fe_2007_39_county/` | The shapefile of the counties of Ohio (2007, NAD83) | SpatialEpiApp (GPL-3), as above. Written at render time and ignored by git. |
| `ohio_map.csv` | The counties' boundaries, simplified to 500 m, one row per vertex (`county`, `part`, `ring`, `x`, `y`), the counties numbered alphabetically as in the data | Derived from the shapefile by the R vignette at render time; ignored by git. |
| `ohio_graph.csv` | The pairs of neighbouring counties, which share a border, as the edges `i < j` of a graph | Derived from the shapefile by the R vignette at render time (spdep's `poly2nb`); ignored by git. |

The analyses follow the cited book and papers; no text or code is copied
from them.
