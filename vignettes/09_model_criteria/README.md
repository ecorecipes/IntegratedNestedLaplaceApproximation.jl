# 09 Marginal likelihood, DIC, WAIC, CPO and PIT

The vignette follows the section on model assessment and model choice of
Gómez-Rubio's *Bayesian Inference with INLA* (2020, §2.4), on the North
Carolina SIDS data, and the "Epil" example of the WinBUGS/OpenBUGS
examples, with the checks of Held, Schrödle and Rue (2010). No text,
figures or code are copied from the book, whose online text is
CC BY-NC-ND 4.0.

## Data

| File | Source | Licence |
|:--|:--|:--|
| `epil.csv` | R-INLA's `Epil`: seizure counts of 59 patients at four visits in a randomised trial of progabide (Thall and Vail, 1990, *Biometrics* 46, 657–671), the "Epil" example of the WinBUGS/OpenBUGS examples, volume I; with the centred covariates of R-INLA's version of the example | MIT (R-INLA) |
| `sids.csv` | spData's `nc.sids`: births, sudden infant deaths and non-white births in the 100 counties of North Carolina, 1974–78 (Symons, Grimson and Yuan, 1983, *Biometrics* 39, 193–205; Cressie and Chan, 1989, *JASA* 84, 393–401), with the proportion of non-white births and the expected deaths (births times the state's rate) | CC0 (spData) |

Both files are written by `Rscript export_data.R 09_model_criteria`.
R-INLA is MIT-licensed; the Epil data come from Thall and Vail through
the BUGS examples, which state no terms of their own, so the risk in
redistributing them under R-INLA's licence is low.

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.
