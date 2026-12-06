# 81_compact_mode_vb: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `seeds.csv` | R-INLA's `Seeds`: the seeds that germinated (`r`) of those sown (`n`) on 21 plates (`plate`), by variety (`x1`) and root extract (`x2`) (Crowder 1978, the BUGS example "Seeds") | MIT (R-INLA); written by `../export_data.R` |
| `epil.csv` | R-INLA's `Epil`: the seizure counts (`y`) of 59 patients (`Ind`) in four visits (`rand`, one per count), with treatment, baseline count, age and visit, and their centred versions (Thall and Vail 1990, the BUGS example "Epil") | MIT (R-INLA); written by `../export_data.R` |
| `sparse.csv` | 60 groups (`group`) of 3 binary outcomes (`y`) with a standard normal covariate (`x`): logit P(y = 1) = −1 + x + u, with the groups' effects u normal with standard deviation 1.5 | simulated by `../generate_data.jl` (MIT) |

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads. It also writes
`R/results_classic.json`, the summaries of its fits in R-INLA's classic
mode, which the package does not implement, and `R/results_mcmc.json`, the
summaries of its MCMC runs with JAGS and the densities of the sparse data's
fixed effects.

The analysis follows van Niekerk et al. (2023), van Niekerk and Rue (2024)
and Rustand et al. (2026, section 1.3); no text or code is copied from
them.
