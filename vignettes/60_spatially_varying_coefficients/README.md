# 60_spatially_varying_coefficients: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `robins.csv` | The Christmas Bird Counts of American robins at the 174 sites in Arkansas, Kansas, Louisiana, Missouri, Oklahoma and Texas counted in at least 20 of the years 1987–2016: the site (`site`, `circle`, `state`), the year (`year`, and `std_yr`, the year minus 2016), the count (`count`), the log of the hours of effort (`log_hrs`), and the site's coordinates in kilometres in the Albers equal-area projection of the contiguous states (`easting`, `northing`) | inlabru's `robins_subset` (GPL ≥ 2), a subset of the data of Meehan, Michel and Rue (2019) from the National Audubon Society's Christmas Bird Count (Audubon's terms of use) |
| `states.csv` | The outlines of the six states in the same projection, one row per vertex (`state`, `part`, the ring, and `x`, `y`) | spData's `us_states` (CC0), from the US Census Bureau |
| `grid.csv` | The centres of the 25 km cells of a grid over the six states that lie in them (`x`, `y`) | derived from `states.csv` |
| `svc.csv` | A simulated response with a spatially varying slope at 400 sites on the square (0, 10)²: the sites (`sx`, `sy`), the covariate (`x`) and the response (`y`), 2 + w0(s) + (1 + w1(s)) x plus noise of standard deviation 0.3, with w0 and w1 Matérn fields (ν = 1) of standard deviations 1 and 0.5 and ranges 4 and 6 | simulated by `../generate_data.jl` (MIT), after Gelfand et al. (2003) |
| `svc_truth.csv` | The simulated fields `w0` and `w1` on a 41 × 41 lattice of the square (`sx`, `sy`) | as above |

inlabru's licence and Audubon's terms do not suit this MIT-licensed
repository, so `robins.csv` is not checked in, nor, as they are written
with it, `states.csv` and `grid.csv`: `R/60_spatially_varying_coefficients.qmd`
writes them when rendered (see `.gitignore`).

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.

The analysis follows the R-INLA vignette and the inlabru article
"Spatially varying coefficient models" (Meehan, Krainski, Lindgren and
Rue); no text or code is copied from them.
