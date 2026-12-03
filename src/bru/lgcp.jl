# inlabru's Poisson-process observation model (family "cp") and lgcp().
# Docs: docs/src/guide/bru.md.

# `observation(columns, predictor; family = :cp, ...)` (src/frontend/api_names.jl), inlabru's
# Poisson-process observation model (family "cp").
function cp_observation(predictor::Union{Nothing, Function} = nothing; data, domain = nothing, samplers = nothing,
                        ips = nothing, E = 1.0, weights = 1.0, method::Symbol = :stable, nsub = nothing,
                        nsub1 = nothing, nsub2 = nothing, used = nothing, additive::Bool = predictor === nothing,
                        tag::AbstractString = "", compress::Bool = false, control_gcpo = nothing,
                        numerics::Numerics = ExactNumerics())
    computed = ips === nothing
    if computed
        domain === nothing && throw(ArgumentError("a Poisson-process model needs a `domain` or integration points `ips`"))
        ips = integration_points(domain; samplers, method, nsub, nsub1, nsub2, numerics)
    end
    points = Tables.columntable(data)
    n = Tables.rowcount(points)
    integration = Tables.columntable(ips)
    m = Tables.rowcount(integration)
    hasproperty(integration, :weight) || throw(ArgumentError("integration points need a `weight` column"))
    extra = setdiff(propertynames(integration), (:weight, :block))
    coordinates = domain === nothing ? extra : domain_names(domain)
    for name in coordinates
        hasproperty(points, name) || throw(ArgumentError("the points have no column `$name` of the domain"))
    end
    exposure = unique(Float64.(evaluate_input(E, points, max(n, 1))))
    length(exposure) == 1 || throw(ArgumentError("the exposure E of a Poisson-process model must be a scalar"))
    w = Float64.(evaluate_input(weights, points, n))
    rows = (; (name => stack_column(column_or_nothing(points, name), n, column_or_nothing(integration, name), m)
               for name in union(propertynames(points), extra))...)
    integral = only(exposure) .* Float64.(integration.weight)
    block = hasproperty(points, :block) ? Int.(collect(points.block)) : ones(Int, n)
    ips_block = hasproperty(integration, :block) ? Int.(collect(integration.block)) : ones(Int, m)
    obs = if compress
        counts = zeros(Int, maximum(block; init = 0))
        foreach(k -> counts[k] += 1, block)
        nonempty = findall(>(0), counts)
        position = zeros(Int, length(counts))
        position[nonempty] = eachindex(nonempty)
        nb = length(nonempty)
        compressed = bru_observation(vcat(Float64.(counts[nonempty]), zeros(m)), predictor;
                                     family = Likelihood(XPoisson), data = rows, E = vcat(zeros(nb), integral),
                                     used, additive, rowwise = true, tag, response_data = (row = 1:(nb + m),),
                                     aggregate = :sum, aggregate_block = vcat(position[block], nb .+ (1:m)),
                                     aggregate_weights = vcat(w ./ counts[block], ones(m)), control_gcpo)
        # The point weights as given, for inlabru's arithmetic under INLACompat (inlabru_aggregate).
        a = compressed.aggregation
        with_blocks(with_aggregation(compressed, Aggregation(:sum, a.block, a.weights, a.nblock;
                                                             raw_weights = vcat(w, ones(m)), cp_points = n)),
                    vcat(nonempty, ips_block))
    else
        with_blocks(bru_observation(vcat(w, zeros(m)), predictor; family = Likelihood(XPoisson), data = rows,
                                    E = vcat(zeros(n), integral), used, additive, rowwise = true, tag, control_gcpo),
                    vcat(block, ips_block))
    end
    computed || return obs
    # Integration points computed here follow the numerics of the fit (see for_numerics).
    return with_remake(obs, numerics,
                       other -> cp_observation(predictor; data, domain, samplers, E, weights, method, nsub, nsub1,
                                               nsub2, used, additive, tag, compress, control_gcpo, numerics = other))
end

column_or_nothing(table, name) = hasproperty(table, name) ? getproperty(table, name) : nothing

# The coordinate columns of an integration domain (see integration_points).
domain_names(::IntervalMesh) = [:x]
domain_names(::TriangleMesh) = [:x, :y]
domain_names(d::Pair) = first(d) isa Symbol ? [first(d)] : collect(Symbol, first(d))
domain_names(ds::Union{AbstractVector, Tuple}) = reduce(vcat, [domain_names(d) for d in ds])

# A data column over the points followed by the integration points, with
# `missing` where one side lacks it.
stack_column(a, n, b, m) = vcat(a === nothing ? fill(missing, n) : collect(a), b === nothing ? fill(missing, m) : collect(b))

"""
    lgcp(effects, data; domain = nothing, samplers = nothing, ips = nothing, predictor = nothing,
         E = 1.0, weights = 1.0, method = :stable, nsub = nothing, nsub1 = nothing, nsub2 = nothing,
         compress = false, control_gcpo = nothing, options...)

Fit a log-Gaussian Cox process to the points in `data` (inlabru's `lgcp`):
[`bru`](@ref) with one Poisson-process observation model ([`observation`](@ref)),
whose log-intensity is `predictor` (a function of the effects and data; by
default the sum of the effects); `compress` compresses its likelihood, and
`control_gcpo` asks for its group-CPO by block.
`effects` is a one-sided formula of [`@inlaformula`](@ref) or a vector of
[`Component`](@ref)s. `options` are passed to [`bru`](@ref), and its
`numerics` also to [`observation`](@ref).

```julia
effects = @inlaformula(~ Intercept(1) + field((x, y), spde2_pcmatern(mesh; prior_range, prior_sigma)))
fit = lgcp(effects, points; domain = (:x, :y) => mesh, samplers = boundary)
```
"""
function lgcp(components, data; domain = nothing, samplers = nothing, ips = nothing, predictor = nothing, E = 1.0,
              weights = 1.0, method::Symbol = :stable, nsub = nothing, nsub1 = nothing, nsub2 = nothing,
              used = nothing, additive::Bool = predictor === nothing, compress::Bool = false, control_gcpo = nothing,
              options...)
    numerics = get(options, :numerics, ExactNumerics())
    obs = cp_observation(predictor; data, domain, samplers, ips, E, weights, method, nsub, nsub1, nsub2, used, additive,
                         compress, control_gcpo, numerics)
    return bru(components, obs; options...)
end

lgcp(effects::INLAFormula, data; kwargs...) = lgcp(effect_components(effects), data; kwargs...)

"""
    lgcp_sample([rng], mesh, loglambda; samplers = nothing, names)
    lgcp_sample([rng], mesh::SphereMesh, loglambda; R = nothing, strategy = :triangulated, samplers = nothing,
                names = (:x, :y, :z))

Points of a Poisson process with intensity `exp(ℓ(s))` on `mesh`, where
`ℓ = basis(mesh, s) * loglambda` interpolates the log-intensity `loglambda`
given at the mesh nodes (inlabru's `sample.lgcp`). Simulation is by
thinning, valid because the interpolant is bounded by its node values:

* an [`IntervalMesh`](@ref): `Poisson(|I| e^{max ℓ})` uniform points on the
  interval, each kept with probability `e^{ℓ(x) - max ℓ}`;
* a [`TriangleMesh`](@ref): in each triangle `T`, `Poisson(|T| e^{max_T ℓ})`
  uniform points, kept with probability `e^{ℓ(s) - max_T ℓ}` (inlabru's
  `"triangulated"` strategy);
* a [`SphereMesh`](@ref): the intensity is per unit area of a sphere of
  radius `R`, by default the mesh's (inlabru's raw units), and the points
  are on the mesh's sphere. With `strategy = :triangulated` (inlabru's
  default on the sphere), each flat triangle `T`, at distance `h` from the
  centre, takes `Poisson(|T| e^{max_T ℓ} R²/h²)` uniform points `q`,
  projected radially onto the sphere and kept with probability
  `e^{ℓ(s) - max_T ℓ} (h/|q|)³`, the projection's area factor relative to
  its largest: a Poisson process on the sphere itself (inlabru keeps the
  projected points as they are, which are not uniform on the sphere).
  With `:spherical`, `Poisson(4πR² e^{max ℓ})` uniform points on the whole
  sphere are kept with probability `e^{ℓ(s) - max ℓ}` where the mesh covers
  them.

With `samplers` (as for [`integration_points`](@ref): an interval or
intervals, or [`Polygon`](@ref)s; on the sphere polygons in longitude and
latitude or in a coordinate reference system, as [`polygon_members`](@ref)
decides), only points inside them are kept. Returns a `DataFrame` with the
coordinate columns `names` (`:x`, `(:x, :y)` or `(:x, :y, :z)`). Draws come
from `rng`, so they do not reproduce R's.
"""
function lgcp_sample(rng::AbstractRNG, mesh::IntervalMesh, loglambda::AbstractVector{<:Real}; samplers = nothing,
                     names = :x)
    length(loglambda) == nbasis(mesh) || throw(DimensionMismatch("loglambda needs one value per mesh node"))
    lo, hi = mesh.interval
    top = maximum(loglambda)
    x = lo .+ (hi - lo) .* rand(rng, rand(rng, Poisson((hi - lo) * exp(top))))
    keep = rand(rng, length(x)) .< exp.(basis(mesh, x) * loglambda .- top)
    x = sort(x[keep])
    if samplers !== nothing
        intervals = sampler_intervals(samplers, mesh)
        filter!(t -> any(((a, b),) -> a <= t <= b, intervals), x)
    end
    return DataFrame(names => x)
end

function lgcp_sample(rng::AbstractRNG, mesh::TriangleMesh, loglambda::AbstractVector{<:Real}; samplers = nothing,
                     names = (:x, :y))
    length(loglambda) == nbasis(mesh) || throw(DimensionMismatch("loglambda needs one value per mesh node"))
    V, T = mesh.vertices, mesh.triangles
    xs, ys = Float64[], Float64[]
    for t in axes(T, 1)
        v = (T[t, 1], T[t, 2], T[t, 3])
        top = maximum(loglambda[k] for k in v)
        n = rand(rng, Poisson(signed_area(V, v...) * exp(top)))
        for _ in 1:n
            u1, u2 = rand(rng), rand(rng)
            u1 + u2 > 1 && ((u1, u2) = (1 - u1, 1 - u2))      # uniform in the triangle
            b = (1 - u1 - u2, u1, u2)
            ℓ = sum(b[k] * loglambda[v[k]] for k in 1:3)
            rand(rng) < exp(ℓ - top) || continue
            push!(xs, sum(b[k] * V[v[k], 1] for k in 1:3))
            push!(ys, sum(b[k] * V[v[k], 2] for k in 1:3))
        end
    end
    if samplers !== nothing
        polygons = first(sampler_features(samplers))
        all(p -> p isa Polygon, polygons) || throw(ArgumentError("lgcp_sample keeps the points inside polygon samplers"))
        keep = [any(p -> (x, y) in p, polygons) for (x, y) in zip(xs, ys)]
        xs, ys = xs[keep], ys[keep]
    end
    return DataFrame(first(names) => xs, last(names) => ys)
end

function lgcp_sample(rng::AbstractRNG, mesh::SphereMesh, loglambda::AbstractVector{<:Real}; samplers = nothing,
                     names = (:x, :y, :z), R::Union{Nothing, Real} = nothing, strategy::Symbol = :triangulated)
    length(loglambda) == nbasis(mesh) || throw(DimensionMismatch("loglambda needs one value per mesh node"))
    strategy in (:triangulated, :spherical) ||
        throw(ArgumentError("the strategies on a sphere are :triangulated and :spherical, not :$strategy"))
    ρ = mesh.radius
    radius = R === nothing ? ρ : Float64(R)
    V, T = mesh.vertices, mesh.triangles
    P, top, factor = NTuple{3, Float64}[], Float64[], Float64[]
    if strategy === :triangulated
        for t in axes(T, 1)
            a, b, c = vertex3(V, T[t, 1]), vertex3(V, T[t, 2]), vertex3(V, T[t, 3])
            ab, ac = b .- a, c .- a
            normal = cross3(ab, ac)
            twice_area = norm3(normal)
            h = abs(dot3(normal, a)) / twice_area             # the triangle's plane from the centre
            m = maximum(loglambda[T[t, k]] for k in 1:3)
            for _ in 1:rand(rng, Poisson(twice_area / 2 * exp(m) * radius^2 / h^2))
                u1, u2 = rand(rng), rand(rng)
                u1 + u2 > 1 && ((u1, u2) = (1 - u1, 1 - u2))  # uniform in the flat triangle
                q = a .+ u1 .* ab .+ u2 .* ac
                r = norm3(q)
                push!(P, q .* (ρ / r)); push!(top, m); push!(factor, (h / r)^3)
            end
        end
    else
        m = maximum(loglambda)
        for _ in 1:rand(rng, Poisson(4π * radius^2 * exp(m)))
            z, θ = 2 * rand(rng) - 1, 2π * rand(rng)
            s = sqrt(1 - z^2)
            push!(P, (ρ * s * cos(θ), ρ * s * sin(θ), ρ * z)); push!(top, m); push!(factor, 1.0)
        end
    end
    points = [p[k] for p in P, k in 1:3]
    A = basis(mesh, points)
    ℓ = A * loglambda
    covered = vec(sum(A; dims = 2)) .> 0
    keep = findall(covered .& (rand(rng, length(P)) .< exp.(ℓ .- top) .* factor))
    if samplers !== nothing
        polygons = first(sampler_features(samplers))
        all(p -> p isa Polygon, polygons) || throw(ArgumentError("lgcp_sample keeps the points inside polygon samplers"))
        keep = sort(unique(reduce(vcat, [polygon_members(p, points, keep, mesh.crs, ExactNumerics()) for p in polygons];
                                  init = Int[])))
    end
    return DataFrame((n => points[keep, k] for (k, n) in enumerate(names))...)
end

lgcp_sample(mesh::AbstractMesh, loglambda::AbstractVector{<:Real}; kwargs...) =
    lgcp_sample(Random.default_rng(), mesh, loglambda; kwargs...)
