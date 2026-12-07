# 54_geostat_binomial: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `villages.csv` | The 65 villages of The Gambia's malaria survey: their number (`village`), coordinates in kilometres in UTM zone 28 (`easting`, `northing`), longitude and latitude (`long`, `lat`), the children tested (`total`) and those with malaria parasites in their blood (`positive`), and the elevation in metres (`elevation`) | geoR's `gambia` (Thomson et al. 1999; Diggle et al. 2002), counted by village; the elevation from the grid below |
| `grid.csv` | The prediction grid: the 411 cells of 1/24 degree that lie wholly within The Gambia, with their centres' longitude and latitude (`long`, `lat`) and coordinates in kilometres in UTM zone 28 (`easting`, `northing`), and their mean elevation in metres (`elevation`) | the 30 arc-second elevation grid of the Shuttle Radar Topography Mission, downloaded by `geodata::elevation_30s(country = "GMB")` (Hijmans, geodata; CGIAR-CSI SRTM), aggregated five-fold |
| `elevation/` | The downloaded elevation grid, `GMB_elv_msk.tif` | geodata, as above |

geoR is licensed under the GPL (>= 2), which does not suit this
MIT-licensed repository, so none of these files is checked in:
`R/54_geostat_binomial.qmd` downloads the elevation and writes them when
rendered (see `.gitignore`).

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads, with
`R/results_excursions.json`, the official build's marginal exceedance
probabilities and the excursions package's excursion function and set.

The analysis follows Moraga (2019, ch. 9); no text or code is copied
from it.
