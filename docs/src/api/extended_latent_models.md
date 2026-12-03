```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# Extended latent models

Further R-INLA latent models: the Ornstein–Uhlenbeck process, the
continuous-time and lattice random walks, the shared Besag model, generic2/generic3, the
multivariate iid models with Wishart priors, the dense Matérn field, the
smooth copy and user-defined models.

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["latent/ou.jl", "latent/crw2.jl", "latent/rw2d.jl", "latent/generic3.jl", "latent/multivariate_iid.jl", "latent/dmatern.jl", "latent/user_defined.jl", "latent/scopy.jl", "latent/besag2.jl", "latent/intslope.jl"]
```

<!-- M18: the remaining R-INLA latent models. -->
## Further latent models

Fractional Gaussian noise, the lattice Matérn field, the spatial lag model,
the measurement-error models, the proper second-order random walk, and the
parametric effects of a covariate. Models with a prior mean enter the latent
prior through [`prior_mean`](@ref IntegratedNestedLaplaceApproximation.prior_mean).

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["latent/fgn.jl", "latent/matern2d.jl", "latent/slm.jl", "latent/measurement_error.jl", "latent/parametric_effects.jl", "latent/prw2.jl"]
```
