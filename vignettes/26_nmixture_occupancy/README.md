# 26_nmixture_occupancy: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `simulated.csv` | Three counts (`y1`, `y2`, `y3`) in each of 9 years (`year`) at 72 sites (`site`), with the true abundance `N` ~ NegBin(mean λ, size 3), log λ = 2 + 2`x1` − 3`x2` + `x3`, and counts Binomial(`N`, p), logit p = 1 − 2`x1` + `x4`; `x1` and `x2` are site covariates, `x3` a year covariate and `x4` a covariate of the site and year | Simulated by `../generate_data.jl` (`julia --project=. generate_data.jl 26_nmixture_occupancy`, seed 20261206), after the design of Meehan, Michel and Rue (2020), *Journal of Statistical Software* 95(2). MIT, as the repository. |
| `mallard.csv` | Counts of mallards on three surveys (`y1`–`y3`) of 239 1-km² quadrats of the Swiss breeding bird survey, with the standardised route length, elevation and forest cover (`length`, `elev`, `forest`), the standardised effort (time per unit of route) and date of each survey (`ivel1`–`ivel3`, `date1`–`date3`), and their means over the surveys (`ivel`, `date`; a quadrat without any takes the mean of the others), with doubles to 17 significant digits | Kéry, Royle and Schmid (2005), *Ecological Applications* 15, 1450–1461. Taken from the R package unmarked (Fiske and Chandler, 2011), version 1.5.2, commit `fc0c7119d86c53c9e48a4db10ff2170819cd245f` of <https://github.com/cran/unmarked>. GPL (≥ 3): not checked in, written by `R/26_nmixture_occupancy.qmd` when rendered (see `.gitignore`). |

The analyses follow the cited paper; no text or code is copied from it
or from its replication code.
