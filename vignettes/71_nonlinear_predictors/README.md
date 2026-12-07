# 71_nonlinear_predictors: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `counts.csv` | Five Poisson counts `y` with mean 5, the toy problem of inlabru's article "Nonlinear model approximation" | Simulated by `../generate_data.jl` (`julia --project=. generate_data.jl 71_nonlinear_predictors`, seed 20261211). MIT, as the repository. |
| `dose.csv` | 50 Poisson counts `y` whose log mean is 1 + 2`x`, for doses `x` uniform on [0, 1] | As above. |

The analyses follow inlabru's articles "Iterative linearised INLA method"
and "Nonlinear model approximation"; no text or code is copied from
them.
