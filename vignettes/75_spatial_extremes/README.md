# 75_spatial_extremes: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `exceedances.csv` | 2000 threshold exceedances, 10 at each of 200 sites of the unit square: generalised Pareto with tail ξ = 0.3 and median exp(1 + 2x + u(s)), for a standard normal covariate x and a Matérn field u (ν = 1) of range 0.7 and standard deviation 2, the same for all the exceedances of a site (`site`, its coordinates `s1`, `s2`, `x`, `y`) | simulated by `../generate_data.jl` (MIT), after Krainski et al. (2019, section 6.2.2) |
| `lattice.csv` | The field u, drawn jointly with the sites', on a 41 × 41 lattice of the square (`s1`, `s2`, `field`) | as above |

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.

The analysis follows Krainski et al. (2019, section 6.2) and Opitz et
al. (2018); no text or code is copied from them.
