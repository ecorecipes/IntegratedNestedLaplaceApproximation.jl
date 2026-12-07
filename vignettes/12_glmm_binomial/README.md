# 12 A binomial GLMM with overdispersion

The vignette follows the "Seeds" example of the WinBUGS/OpenBUGS
examples (volume I), which Breslow and Clayton (1993) analysed by
penalised quasi-likelihood and Fong, Rue and Wakefield (2010) revisited
with INLA. No text, figures or code are copied from these sources.

## Data

| File | Source | Licence |
|:--|:--|:--|
| `seeds.csv` | R-INLA's `Seeds`: the numbers of seeds (`n`) and of seeds germinating (`r`) on each of 21 plates, by seed variety (`x1`: *Orobanche aegyptiaca* 75 = 0, 73 = 1) and root extract (`x2`: bean = 0, cucumber = 1), from Crowder (1978, *Applied Statistics* 27, 34–37, table 3) through the BUGS examples | MIT (R-INLA) |

`seeds.csv` is written by `Rscript export_data.R 12_glmm_binomial`.
R-INLA is MIT-licensed; the data themselves come from Crowder through the
BUGS examples, which state no terms of their own, so the risk in
redistributing them under R-INLA's licence is low.

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.
