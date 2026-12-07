# 31_dynamic_linear_models: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `local_level.csv` | A random walk plus noise: the state `x` (variance of the increments 0.25) and its observation `y` (noise variance 0.5) at times `t` = 1, …, 200 | Simulated by `../generate_data.jl` (`julia --project=. generate_data.jl 31_dynamic_linear_models`, seed 20261208), after Ravishanker, Raman and Soyer (2022), *Dynamic Time Series Models using R-INLA*, ch. 3. MIT, as the repository. |
| `ar2.csv` | An AR(2) state `x` with φ = (1.5, −0.75) and innovation variance 0.05, and its observation `y` = 10 + `x` + noise of variance 1.25, at `t` = 1, …, 300 | As above. |
| `irregular.csv` | An Ornstein–Uhlenbeck process `x` (mean reversion 0.1, marginal variance 1) at 100 irregular times `time` in [0, 200], and `y` = 5 + `x` + noise of sd 0.3 | As above. |
| `musa.csv` | The times between the 101 failures of Musa's software system 40 in its test (`tbf`), in the order of the failures | Musa (1979), *Software Reliability Data*; the file `MusaSystem40Data.xlsx` of the repository of Ravishanker, Raman and Soyer (2022), <https://github.com/ramanbala/dynamic-time-series-models-R-INLA>, at commit `c66f7458e62951426e75ed19b77b7f84813d3f43`, which states no licence: not checked in, downloaded and written by `R/31_dynamic_linear_models.qmd` when rendered (see `.gitignore`). |

The analyses follow the cited book; no text or code is copied from it.
