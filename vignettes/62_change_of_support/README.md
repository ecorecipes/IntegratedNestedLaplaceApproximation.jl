# 62_change_of_support: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `counties.csv` | The boundaries of the 100 counties of North Carolina, one row per vertex: the county's number and name (`county`, `name`), its polygon and ring (`polygon`, `ring`, 1 for an outer ring), and the coordinates in kilometres in the state's plane coordinates, NAD83 / North Carolina, EPSG:32119 (`x`, `y`, rounded to metres) | `sids.gpkg` of the R package spData (Bivand, Nowosad and Lovelace), CC0; projected and reshaped by `../export_data.R` |
| `stations.csv` | 100 monitoring stations (`station`, `x`, `y`, km) and the exposure they measure (`exposure`) | simulated by `../generate_data.jl` (MIT), after the design of Cameletti, Gómez-Rubio and Blangiardo (2019) |
| `cases.csv` | The counts in the counties (`county`, `y`), their expected counts (`E`), and the simulated exposure of each county (`true_exposure`), the mean of its `grid_points` points of the simulation's 6 km grid | as above |

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads, with
`R/results_counties.json`, the official build's estimates of the
counties' exposures.

The analysis follows Cameletti, Gómez-Rubio and Blangiardo (2019) and the
design of their simulation study (github.com/michelacameletti/INLA_COSP,
no licence stated); no text or code is copied from them.
