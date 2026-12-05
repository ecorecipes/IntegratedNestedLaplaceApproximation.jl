# 03_glm: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `lowbwt.csv` | Whether each of 189 babies born at the Baystate Medical Center, Springfield, Massachusetts, in 1986 weighed less than 2500 g (`LOW`), with the mother's age (`AGE`), weight at the last menstrual period (`LWT`, pounds), race (`RACE`: 1 white, 2 black, 3 other), smoking (`SMOKE`), history of hypertension (`HT`), uterine irritability (`UI`) and visits to a physician in the first trimester (`FTV`) | Hosmer, Lemeshow and Sturdivant (2013), *Applied Logistic Regression*, 3rd edition, Wiley. Taken from brinla (Faraway, Yue and Wang), the R package of *Bayesian Regression Modeling with INLA* (Wang, Yue and Faraway, 2018), at commit `80c4ea33c4319f194d9212e8b9dfde34396be662` of <https://github.com/julianfaraway/brinla>. brinla is GPL-2 (`DESCRIPTION`) or GPL-3.0 (repository), so the file is not checked in: `R/03_glm.qmd` writes it when rendered (see `.gitignore`). |
| `sids.csv` | Births (`births`), sudden infant deaths (`deaths`) and births to non-white mothers (`nonwhite`) in the 100 counties of North Carolina (`county`, `id`) in 1974–78 and 1979–84 (`period`), one row per county and period, with the proportion of non-white births (`nonwhite_prop`) and the expected deaths (`expected`: the births times the rate of the state over both periods) | Symons, Grimson and Yuan (1983), *Biometrics* 39, 193–205; Cressie and Chan (1989), *JASA* 84, 393–401. spData's `nc.sids` (CC0), exported by `../export_data.R`. |

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads. `R/results_glm.json`
holds the estimates and standard errors of R's `glm` for the same models.

The analyses follow the cited books; no text or code is copied from
them.
