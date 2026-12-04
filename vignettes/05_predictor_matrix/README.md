# 05 The predictor matrix, linear combinations, constraints and stacks

The vignette follows the chapter on advanced features of Gómez-Rubio's
*Bayesian Inference with INLA* (2020, §6.2, §6.3 and §6.6), the section
on linear combinations of Krainski et al.'s *Advanced Spatial Modeling
with Stochastic Partial Differential Equations Using R and INLA* (2019,
§1.6.4), and R-INLA's vignettes "The A-local feature", "A note about
values" and "Avoiding trouble with factors in inla.stack". No text,
figures or code are copied from these sources: the books' online texts
are CC BY-NC-ND 4.0, and R-INLA's vignettes are part of a GPL package.

## Data

| File | Source | Licence |
|:--|:--|:--|
| `tokyo.csv` | R-INLA's `Tokyo`: for each day of the year (`time`), the number of the years 1983 and 1984 (`y`, out of `n`) in which more than 1 mm of rain fell in Tokyo (Kitagawa, 1987, *JASA* 82, 1032–1041; Rue and Held, 2005, *Gaussian Markov Random Fields*) | MIT (R-INLA) |
| `lagged.csv` | simulated: $y_i = 1 + x_i + x_{i-1} + \epsilon_i$, after "The A-local feature" | MIT (this repository) |
| `years.csv` | simulated: an AR(1) series over 2000–2025 with noise, without 2021 and 2022, after "A note about values" | MIT (this repository) |
| `factors.csv` | simulated: $y = 3a - b + 2(d - 1) + x + \epsilon$, after "Avoiding trouble with factors in inla.stack" | MIT (this repository) |

`tokyo.csv` is written by `Rscript export_data.R 05_predictor_matrix`.
R-INLA is MIT-licensed; the data come from Kitagawa, who states no terms
of their own, so the risk in redistributing them under R-INLA's licence
is low. The simulated files are written, with fixed seeds, by
`julia --project=. generate_data.jl 05_predictor_matrix`.

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.
