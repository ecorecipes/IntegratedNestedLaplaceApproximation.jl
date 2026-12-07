# 18_conditional_logit: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `fisher.csv` | 1800 steps of six fishers (*Pekania pennanti*; `id`, `sex`), 100 used steps per fisher (`y = 1`) each matched with two available ones (`y = 0`) in a stratum numbered within the fisher (`stratum`): the land-use class at the end of the step (`landuse`), the distance to the centre of the fisher's range (`dist_cent`) and that distance standardised (`dist`) | LaPoint et al. (2013), *Landscape Ecology* 28, 1615–1630, as reduced for the R-INLA vignette of Muff, Signer and Fieberg; R-INLA's `demodata/data_fisher2.rds`, exported by `../export_data.R`. MIT (R-INLA). |

`export_data.R` standardises the distance as R's `scale()` does, so that
both languages read the same values. R-INLA is MIT-licensed; the steps
come from LaPoint et al.'s tracking study, through the example that the
R-INLA vignette adapted from Signer, Fieberg and Avgar (2019, the amt
package), so the risk in redistributing them under R-INLA's licence is
low.

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads. `R/results_clogit.json`
holds survival's conditional logistic regression estimates.

The analysis follows the R-INLA vignette of Muff, Signer and Fieberg and
their paper (2020); no text or code is copied from them.
