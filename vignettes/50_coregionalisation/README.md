# 50_coregionalisation: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `coregional.csv` | 300 observations of three variables (`outcome` 1, 2 or 3; 99, 100 and 101 of them) at locations (`sx`, `sy`) uniform on [0, 10] × [0, 5], with the simulated values of the three Matérn fields there (`z1`, `z2`, `z3`) and the observation (`value`) | simulated by `../generate_data.jl` (MIT), after the design of Krainski et al. (2019, sec. 3.1) |

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.

The analysis follows Krainski et al. (2019, sec. 3.1, and sec. 8.1 in
outline); no text or code is copied from them.
