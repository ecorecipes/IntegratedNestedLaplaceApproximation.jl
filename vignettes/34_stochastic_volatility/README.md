# 34_stochastic_volatility: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `simulated.csv` | 1,000 days `t` of returns from a stochastic volatility model: the log variance `h`, an AR(1) process with mean −2, coefficient 0.9 and innovation variance 0.25, started from its stationary distribution; and the returns `exp(h/2)` times standard normal errors (`normal`) or times Student-t errors with 5 degrees of freedom, scaled to variance 1 (`student`) | Simulated by `../generate_data.jl` (`julia --project=. generate_data.jl 34_stochastic_volatility`, seed 20261209), after Ravishanker, Raman and Soyer (2022), *Dynamic Time Series Models using R-INLA*, sec. 10.2. MIT, as the repository. |
| `nyse.csv` | The 2,000 daily returns of the New York Stock Exchange from 2 February 1984 to 31 December 1991 (`return`, as fractions) | astsa's `nyse` (Shumway and Stoffer, 2017, *Time Series Analysis and Its Applications*), from astsa 2.5 at <https://github.com/cran/astsa>, commit `403cf3625969b84393368bc1629567b26f0dcc2e`, licensed under the GPL (>= 2): not checked in, downloaded (`nyse.rda`) and written by `R/34_stochastic_volatility.qmd` when rendered (see `.gitignore`). |

The analyses follow the cited book; no text or code is copied from it.
