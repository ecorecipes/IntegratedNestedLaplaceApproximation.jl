# 29_gp_regression: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `fossil.csv` | The strontium isotope ratios (`sr`) of 106 mid-Cretaceous fossil shells against their age (`age`, million years), with doubles to 17 significant digits | Bralower et al. (1997), *Geological Society of America Bulletin* 109, 1421–1442; Chaudhuri and Marron (1999). Taken from brinla (Faraway, Yue and Wang), the R package of *Bayesian Regression Modeling with INLA* (Wang, Yue and Faraway, 2018), at commit `80c4ea33c4319f194d9212e8b9dfde34396be662` of <https://github.com/julianfaraway/brinla>. GPL-2 (`DESCRIPTION`) or GPL-3.0 (repository): not checked in, written by `R/29_gp_regression.qmd` when rendered (see `.gitignore`). |
| `larynx.csv` | The survival of 90 men with cancer of the larynx (`time`, years; `delta`, death), their `stage`, `age` and year of diagnosis (`diagyr`), with doubles to 17 significant digits | Kardaun (1983), *Statistica Neerlandica* 37, 103–125. brinla, as above: not checked in. |
| `nonstationary.csv` | The function `f` = sin³(2π x³) at 100 points `x` of [0, 1], and `y`, `f` plus N(0, 0.2²) noise | Simulated by `../generate_data.jl` (`julia --project=. generate_data.jl 29_gp_regression`, seed 20261204), after the example of non-stationary smoothing of Faraway (2020). MIT, as the repository. |

The analyses follow the cited book and examples; no text or code is
copied from them.
