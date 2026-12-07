# 48_multiple_likelihoods: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `joint.csv` | Two responses at each of 100 times `t`: a Gaussian measurement `y1` with mean `1 + 0.5 x + u` and standard deviation 0.3, and a Poisson count `y2` with log mean `0.5 + 0.8 (1 + 0.5 x + u)`, with a covariate `x` and the smooth effect of time `u` they were simulated with | Simulated by `../generate_data.jl` (`julia --project=. generate_data.jl 48_multiple_likelihoods`, seed 20261204), after the designs of Gómez-Rubio (2020), *Bayesian Inference with INLA*, sections 6.4–6.5, and Krainski et al. (2019), *Advanced Spatial Modeling with Stochastic Partial Differential Equations Using R and INLA*, section 3.3. MIT, as the repository. |

The analyses follow the cited books; no text or code is copied from them.
