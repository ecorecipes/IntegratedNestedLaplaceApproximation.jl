```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# Meshes and SPDE models

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["spde/meshes.jl", "spde/mesh_generation.jl", "spde/delaunay.jl", "spde/fem.jl", "spde/fmesher_locator.jl",
         "spde/basis.jl", "spde/spde_basis.jl", "spde/split_lines.jl", "spde/spde2.jl", "spde/spde_result.jl",
         "spde/matern_cov.jl"]
```

## Barrier models

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["spde/barrier.jl"]
```

## SPDE helpers

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["spde/spde_helpers.jl"]
```

## Mesh helpers

R-INLA's `inla.mesh.query`, `inla.mesh.assessment` (with fmesher's
`fm_assess`) and `inla.diameter`.

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["spde/mesh_helpers.jl"]
```

<!-- M19: meshes on the sphere, degree-2 1-D meshes, spde3. -->
```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["spde/sphere.jl", "spde/bspline.jl", "spde/spde3.jl", "spde/fem_extras.jl", "spde/basis_extras.jl"]
```

<!-- fmesher's tensor product function spaces. -->
```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["spde/tensor.jl"]
```

<!-- fmesher's 2-D mesh generator (fmesher_rcdt), ported as a submodule. -->
```@docs
IntegratedNestedLaplaceApproximation.FmesherRCDT
IntegratedNestedLaplaceApproximation.FmesherRCDT.fmesher_rcdt
IntegratedNestedLaplaceApproximation.FmesherRCDT.RefinementError
```
