# 07_scaling_igmrf: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `smooth.csv` | The function $f(x) = x/101 + \sin(2\pi x/101) - 0.5$ (`f`) at $x = 0, 1, \ldots, 100$ (`x`), and observations of it with Gaussian noise of standard deviation 0.5 (`y`) | Simulated by `../generate_data.jl` (fixed seed), after Sørbye's R-INLA vignette "Scaling IGMRF-models in R-INLA". MIT (this repository). |
| `munich.csv` | The rents per square metre (`rent`) of 2035 flats in Munich in 1999, with their floor space (`floor_size`), year of construction (`year`), district (`location`) and indicators of the residential area, the flat's equipment and its number of rooms; R-INLA's names, with underscores for dots | Rue and Held (2005), *Gaussian Markov Random Fields*, §4.2.2; Fahrmeir et al. (2013), *Regression*. R-INLA's `Munich`, exported by `../export_data.R`. MIT (R-INLA). |
| `munich_graph.csv` | The neighbouring districts of Munich, as the pairs `i < j` of R-INLA's `demodata/munich.graph` | R-INLA, exported by `../export_data.R`. MIT (R-INLA). |

R-INLA is MIT-licensed; the rents come from Rue and Held and Fahrmeir et
al., who state no terms of their own, so the risk in redistributing them
under R-INLA's licence is low.

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.

The analyses follow the cited vignette and books; no text or code is
copied from them.
