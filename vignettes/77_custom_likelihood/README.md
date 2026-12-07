# 77_custom_likelihood: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `counts.csv` | 300 counts `y` in 30 groups `g`, with a continuous covariate `x` and a binary one `z`, from the Conway–Maxwell–Poisson with dispersion 2.5 and log mean parameter 1.2 + 0.4`x` − 0.5`z` + `u_g`, the group effects of standard deviation 0.3 | Simulated by `../generate_data.jl` (`julia --project=. generate_data.jl 77_custom_likelihood`, seed 20261277), with the design of the earlier vignette 21. MIT, as the repository. |
| `overdispersed.csv` | Counts for the same units and groups from the negative binomial with size 3 and the same mean parameter | As above. |
| `compoisson.c`, `nbinomial.c` | The COM-Poisson likelihood and R-INLA's negative binomial in C for R-INLA's `cloglike`, compiled when the R vignette is rendered (into `R/build/`, git-ignored) | Written for these vignettes. MIT, as the repository. |

The analyses follow Shmueli et al. (2005) and the package's guide "Adding a
likelihood"; no text or code is copied from other sources.
