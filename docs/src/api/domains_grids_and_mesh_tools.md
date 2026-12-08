```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# Domains, grids and mesh tools

fmesher's tools around meshes (see [Spatial models](@ref guide-spatial-models)).

## Domain boundaries

Segments, from and to polygons and lines; their simplification; contour
lines; non-convex hulls; and mesh domains.

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["spde/segments.jl", "spde/segment_polygons.jl", "spde/simplify.jl", "spde/contour_lines.jl",
         "spde/nonconvex_hull.jl", "spde/mesh_domain.jl"]
```

## Lattices and prediction grids

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["spde/lattice.jl", "spde/lattice_basis.jl", "spde/evaluator.jl"]
```

## Mesh tools

Raw bases, Matérn tools, mesh utilities, barycentric coordinates and
manifolds.

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["spde/raw_basis.jl", "spde/matern.jl", "spde/mesh_utilities.jl", "spde/mesh_intersection.jl",
         "spde/barycentric.jl", "spde/manifold.jl"]
```
