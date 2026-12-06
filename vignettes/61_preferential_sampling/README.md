# 61_preferential_sampling: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `points.csv` | The 228 points of a log-Gaussian Cox process on the square (0, 3)², with log intensity 3 + S(s), where S is a Matérn field (ν = 1) of variance 0.2 and range 1.2, simulated by thinning; at each point, the mark 10 + S(s)/(−2) plus noise of precision 16 (`x`, `y`, `value`) | simulated by `../generate_data.jl` (MIT), after Krainski et al. (2019, sections 4.1 and 4.3) |
| `field.csv` | The field S, drawn jointly with the points, on a 31 × 31 lattice of the square (`x`, `y`, `field`) | as above |

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.

The analysis follows Krainski et al. (2019, sections 4.1 and 4.3), with
fmesher's integration points in place of the book's dual mesh; no text
or code is copied from it.
