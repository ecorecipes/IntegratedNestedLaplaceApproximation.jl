# 41_spatial_survival: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `leuk.csv` | The survival of 1043 adults with acute myeloid leukaemia in north-west England, diagnosed in 1982–1998: the time in days to death or censoring (`time`), the death indicator (`cens`), the residence scaled to the unit square (`xcoord`, `ycoord`), `age`, `sex` (coded −1 and 1), the white blood cell count at diagnosis (`wbc`, truncated at 500), the Townsend deprivation index of the enumeration district (`tpi`) and the `district` | Henderson, Shimakura and Gorst (2002), *Journal of the American Statistical Association* 97, 965–972. R-INLA's `Leuk` (MIT licence), written by `../export_data.R` (`Rscript export_data.R 41_spatial_survival`). The same file as old 17's. |
| `nwengland.csv` | The outline of north-west England: the union of the 24 districts of R-INLA's `nwEngland`, simplified to within 0.002 with sf, one row per vertex, with its polygon and ring (1: outer) | R-INLA's `nwEngland` (MIT licence), written by `../export_data.R` as above. The same file as old 17's. |

The analyses follow the cited book and vignette; no text or code is copied
from them.
