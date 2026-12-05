# 22_continuous_families: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `wafer.csv` | The resistivity (`resist`) of 16 silicon wafers from a 2⁴ factorial experiment in four factors (`x1` to `x4`, coded 0 for `-` and 1 for `+`) | Myers and Montgomery (1997), *Journal of Quality Technology* 29, 274–291; brinla's `wafer` (Wang, Yue and Faraway 2018), read at commit 80c4ea33 |
| `gasoline.csv` | The proportion of crude oil converted to gasoline (`yield`) in 32 runs of ten crude oils (`batch`, 1 to 10), with the crude's gravity, vapour pressure and 10% point (`gravity`, `pressure`, `temp10`) and the end point (`temp`) | Prater (1956), *Petroleum Refiner* 35, 236–238; betareg's `GasolineYield` (Cribari-Neto and Zeileis 2010) |
| `cover.csv` | 300 proportions `y` with a covariate `z`, from a beta distribution with logit mean −0.5 + 2.5z and precision 3, recorded to two decimals | simulated by `../generate_data.jl` (MIT) |
| `rain.csv` | 400 daily rainfall amounts `y` (mm) with a covariate `x`, from a Tweedie distribution with log mean 1 + 2x, power 1.6 and dispersion 5, recorded to 0.1 mm | simulated by `../generate_data.jl` (MIT) |

brinla is GPL-2 and betareg GPL-2 or GPL-3, so `wafer.csv` and
`gasoline.csv` are not checked in: `R/22_continuous_families.qmd`
writes them when rendered (see `.gitignore`).

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.

The analyses follow Wang, Yue and Faraway (2018, ch. 4) and Ferrari and
Cribari-Neto (2004); no text or code is copied from them.
