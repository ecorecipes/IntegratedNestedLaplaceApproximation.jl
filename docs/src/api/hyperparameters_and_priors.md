```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# Hyperparameters and priors

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["hyper/hyperparameter.jl", "hyper/transforms.jl", "hyper/priors.jl", "hyper/pc_matern.jl", "hyper/likelihood_priors.jl", "hyper/extended_priors.jl", "hyper/wishart.jl"]
```

## Priors of link hyperparameters

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["hyper/link_priors.jl"]
```

## R-INLA's `mvnorm` prior

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["hyper/mvnorm_prior.jl"]
```

## PC priors as distributions on their user scales

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["hyper/pc_distributions.jl"]
```

## Joint priors and PC prior helpers

Joint priors on the user scale (`pc.ar`, `ref.ar`), and R-INLA's other PC
prior helpers.

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["hyper/joint_user_priors.jl", "hyper/pc_helper_distributions.jl"]
```
