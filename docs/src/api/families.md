```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# Likelihood families

The interface for adding likelihoods (see [Adding a likelihood](@ref)):
[`Family`](@ref) for users, and the type-based interface of
[`AbstractFamily`](@ref) for package code, with the likelihood that derives
the rest from them.

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["likelihoods/family.jl", "likelihoods/user_family.jl"]
```
