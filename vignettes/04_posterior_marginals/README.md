# 04 Posterior marginals, transformations and posterior sampling

The vignette follows the sections on marginals and sampling of
Gómez-Rubio's *Bayesian Inference with INLA* (2020, §2.6–2.7) and of
Krainski et al.'s *Advanced Spatial Modeling with Stochastic Partial
Differential Equations Using R and INLA* (2019, §1.5), and R-INLA's
vignettes "The inla.posterior.sample.eval-function" and "Approximating
joint marginals". No text, figures or code are copied from the books,
whose online texts are CC BY-NC-ND 4.0.

## Data

| File | Source | Licence |
|:--|:--|:--|
| `epil.csv` | R-INLA's `Epil`: seizure counts of 59 patients at four visits in a randomised trial of progabide (Thall and Vail, 1990, *Biometrics* 46, 657–671), the "Epil" example of the WinBUGS/OpenBUGS examples, volume I; with the centred covariates of R-INLA's version of the example | MIT (R-INLA) |

`epil.csv` is written by `Rscript export_data.R 04_posterior_marginals`.
R-INLA is MIT-licensed; the data themselves come from Thall and Vail
through the BUGS examples, which state no terms of their own, so the risk
in redistributing them under R-INLA's licence is low.

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fit with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.
