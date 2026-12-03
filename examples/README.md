# Examples

Runnable scripts on simulated data. From the package directory:

```sh
julia --project=examples -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
julia --project=examples examples/poisson_glmm.jl
```

* `poisson_glmm.jl`: a covariate, an iid effect and a random walk;
  DIC, WAIC, CPO and posterior samples.
* `disease_mapping.jl`: BYM2 on a lattice of areas with expected counts.
* `geostatistics.jl`: an SPDE (Matérn) field and predictions at new
  locations.
* `nonlinear_bru.jl`: an inlabru non-linear predictor (iterated INLA) and
  Monte Carlo predictions.
* `lgcp.jl`: simulating and fitting a log-Gaussian Cox process.
