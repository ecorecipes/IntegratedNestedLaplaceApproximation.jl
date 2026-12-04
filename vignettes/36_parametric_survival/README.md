# 36_parametric_survival: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `larynx.csv` | The survival of 90 men diagnosed with cancer of the larynx at a Dutch hospital in 1970–1978: the stage of the cancer (`stage`, 1 to 4), the time from first treatment to death or the end of the study (`time`, in years, although the packages' documentation says months), the age and year of diagnosis (`age`, `diagyr`) and the death indicator (`delta`) | Kardaun (1983), *Statistica Neerlandica* 37, 103–125; Klein and Moeschberger (2003), *Survival Analysis*, 2nd edition, section 1.8. Taken from brinla (Faraway, Yue and Wang), the R package of *Bayesian Regression Modeling with INLA* (Wang, Yue and Faraway, 2018), at commit `80c4ea33c4319f194d9212e8b9dfde34396be662` of <https://github.com/julianfaraway/brinla>; also KMsurv's `larynx`. brinla is GPL-2 (`DESCRIPTION`) or GPL-3.0 (repository), so the file is not checked in: `R/36_parametric_survival.qmd` writes it when rendered (see `.gitignore`). |

The analyses follow the cited tutorials and books; no text or code is
copied from them.
