# 32_dynamic_regression: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `hotel.csv` | The monthly average cost (Australian dollars) of a night's accommodation at hotels, motels and guest houses in Victoria, Australia, January 1980 to June 1995 (`month`, `cost`) | `NightlyHotel.csv` of Ravishanker, Raman and Soyer (2022), in their repository at commit c66f7458; no licence stated |
| `traffic.csv` | Hourly westbound traffic on I-94 at ATR station 301, between Minneapolis and St Paul, for the 90 days from 3 October 2012: the hour's index (`time`), `date`, `hour`, `weekday` (1 for Monday), `holiday` (1 on the whole day of a holiday), the temperature (`temp`, °C), the cloud cover (`clouds`, %), the main weather (`weather`) and the volume in thousands of vehicles (`volume`, `NA` for the 72 hours without a record) | Hogue, J. (2019), *Metro Interstate Traffic Volume*, UCI Machine Learning Repository, doi:10.24432/C5X60B, licensed under CC BY 4.0; subset and reshaped by `../export_data.R` |
| `ar1c.csv` | 500 times of an AR(1) process with two covariates in its state equation, observed with noise (`t`, `y`, `z1`, `z2`) | simulated by `../generate_data.jl` (MIT) |
| `dynamic.csv` | 200 times of a regression whose coefficient follows a random walk (`t`, `x`, `y`, and the simulated coefficient `beta`) | simulated by `../generate_data.jl` (MIT) |

`traffic.csv` remains under CC BY 4.0
(<https://creativecommons.org/licenses/by/4.0/>), not the repository's MIT
licence. It changes the original: one row per hour (the first of the
records of an hour that has several, one per weather condition), the
hours without a record added with the weather of the last hour recorded,
the volume in thousands and the temperature in °C (from kelvin), and the
holiday marked on every hour of its day rather than at midnight only.

`hotel.csv` states no licence, so it is not checked in:
`R/32_dynamic_regression.qmd` writes it when rendered (see `.gitignore`).

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.

The analyses follow Ravishanker, Raman and Soyer (2022, ch. 5); no text
or code is copied from them.
