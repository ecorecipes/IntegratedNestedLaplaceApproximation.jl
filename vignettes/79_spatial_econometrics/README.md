# 79_spatial_econometrics: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `columbus.csv` | The 49 neighbourhoods of Columbus, Ohio, in 1980 (Anselin, 1988): residential burglaries and vehicle thefts per thousand households (`CRIME`), household income and housing value in thousands of dollars (`INC`, `HOVAL`), the neighbourhoods' centroids (`X`, `Y`), and the neighbours' averages of income and housing value under row-standardised weights (`lag_INC`, `lag_HOVAL`) | spData's `columbus`, written by `../export_data.R` (`Rscript export_data.R 79_spatial_econometrics`). CC0 (spData). |
| `columbus_graph.csv` | The neighbours, Anselin's original contiguities (spData's `col.gal.nb`), as pairs `i < j` | As above. |
| `columbus_map.csv` | The neighbourhoods' boundaries, one row per vertex (`id`, `ring`, `x`, `y`), from spData's `columbus.gpkg` | As above. |

The analyses follow the cited papers; no text or code is copied from
them.
