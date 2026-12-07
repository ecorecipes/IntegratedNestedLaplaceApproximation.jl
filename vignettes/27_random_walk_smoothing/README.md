# 27_random_walk_smoothing: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `simulated.csv` | The function `f` = sin³(2π x³) at 100 equally spaced points `x` of [0, 1], and `y`, `f` plus N(0, 0.2²) noise | Simulated by `../generate_data.jl` (`julia --project=. generate_data.jl 27_random_walk_smoothing`, seed 20261207), after the smoothing examples of Wang, Yue and Faraway (2018), *Bayesian Regression Modeling with INLA*, ch. 7. MIT, as the repository. |
| `lidar.csv` | 221 measurements of a LIDAR experiment: the distance travelled by the light before it is reflected back (`range`) and the log of the ratio of the light received from two lasers (`logratio`), with doubles to 17 significant digits | Holst et al. (1996), *Environmetrics* 7, 401–416; Ruppert, Wand and Carroll (2003), *Semiparametric Regression*. Taken from the R package HRW (Harezlak, Ruppert and Wand, 2018), version 1.0-6, commit `7523baf30b74f8a95143c54377b5a5dfa208d4db` of <https://github.com/cran/HRW>. GPL (≥ 2): not checked in, written by `R/27_random_walk_smoothing.qmd` when rendered (see `.gitignore`). |

The analyses follow the cited books; no text or code is copied from them.
