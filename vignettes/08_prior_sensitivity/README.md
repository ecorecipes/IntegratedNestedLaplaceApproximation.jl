# 08_prior_sensitivity: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `salm.csv` | The revertant colonies of TA98 salmonella (`y`) on three plates (`rand`, 1 to 18) at each of six doses of quinoline (`dose`, µg per plate), with the covariate log(dose + 10) of the dose–response curve (`ldose`) | Breslow (1984), *Applied Statistics* 33, 38–44; the "Salm" example of the WinBUGS/OpenBUGS examples, volume I. R-INLA's `Salm`, exported by `../export_data.R`. MIT (R-INLA). |

R-INLA is MIT-licensed; the data come from Breslow through the BUGS
examples, which state no terms of their own, so the risk in
redistributing them under R-INLA's licence is low.

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.

The analyses follow the cited books, papers and examples; no text or code
is copied from them.
