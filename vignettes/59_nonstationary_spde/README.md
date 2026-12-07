# 59_nonstationary_spde: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `nodes.csv` | A non-stationary Matérn field (ν = 1) on the rectangle (0, 10) × (0, 5), with log standard deviation θ₁ = −1 and log range θ₂ + θ₃ (x − 5)/10 = (x − 5)/10, at the 2162 nodes of fmesher's mesh of the rectangle (`x`, `y`, `field`) | simulated by `../generate_data.jl` (MIT), after Krainski et al. (2019, section 5.1) |
| `points.csv` | The same field at 200 locations drawn uniformly in the rectangle (`x`, `y`, `field`) | as above |

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.

The analysis follows Krainski et al. (2019, section 5.1); no text or code
is copied from it.
