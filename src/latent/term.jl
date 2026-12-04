"""
    LatentTerm(name, model; constr, extraconstr, diagonal, rankdef, group = nothing, nrep = 1, vb_correct = nothing)

One `f()` term of the latent field: a bound [`AbstractLatentModel`](@ref)
together with its linear constraints, the `diagonal` ridge added to its
precision, the rank deficiency used in its normalising constant, and
R-INLA's group and replicate expansions. Defaults follow R-INLA:

* `constr`: the model's default (`true` for intrinsic models) adds its
  sum-to-zero constraints (see [`sum_to_zero_constraints`](@ref));
* `extraconstr`: further constraints `(A, e)` on the model's nodes, as a
  [`LinearConstraints`](@ref) or a named tuple `(A = …, e = …)`;
* `diagonal`: `1e-4` if there is any constraint, otherwise 0 (unless the
  model says otherwise, see [`default_diagonal`](@ref));
* `rankdef`: if not given, the model's intrinsic rank deficiency, raised to 1
  for a proper model with `constr = true`, plus the number of extra
  constraints;
* `group`: an [`AbstractGroupModel`](@ref) with `ngroup` groups, giving the
  precision `G ⊗ Q` on `ngroup` copies of the model's nodes (value fastest,
  then group);
* `nrep`: independent replicates sharing the hyperparameters (slowest);
* `vb_correct`: which nodes take part in the VB correction (R-INLA's
  `vb.correct`): `nothing` for the default (see [`vb_correct`](@ref
  IntegratedNestedLaplaceApproximation.vb_correct)), `true` (R-INLA's
  default choice of nodes), `false` (none) or the indices of the model's
  nodes, in every group and replicate.

Constraints, `rankdef` and the normalising constant apply per group and
replicate, as in R-INLA: `constr = true` means sum to zero within every
group and replicate. `sumzero` records whether the first constraint is
R-INLA's plain `f_sumzero` (a sum to zero over all nodes of an ungrouped,
unreplicated term), which R-INLA places before all other constraints of the
model (see [`rinla_constraint_order`](@ref)).
"""
struct LatentTerm{M <: AbstractLatentModel, G}
    name::String
    model::M
    group::G
    nrep::Int
    constraints::LinearConstraints
    diagonal::Float64
    rankdef::Int
    sumzero::Bool
    vb_correct::Union{Nothing, Bool, Vector{Int}}
end

function LatentTerm(name::AbstractString, model::AbstractLatentModel;
                    constr::Bool = default_constr(model),
                    extraconstr::Union{Nothing, LinearConstraints, NamedTuple} = nothing,
                    diagonal::Union{Nothing, Real} = nothing,
                    rankdef::Union{Nothing, Integer} = nothing,
                    group::Union{Nothing, AbstractGroupModel} = nothing,
                    nrep::Integer = 1, vb_correct::Union{Nothing, Bool, AbstractVector{<:Integer}} = nothing)
    N = nlatent(model)
    extra = extraconstr isa NamedTuple ? LinearConstraints(extraconstr.A, extraconstr.e) : extraconstr
    extra === nothing || size(extra.C, 2) == N ||
        throw(DimensionMismatch("extraconstr must have one column per node of the model ($N)"))
    nextra = extra === nothing ? 0 : nconstraints(extra)
    blocks = LinearConstraints[]
    sumzero = constr ? sum_to_zero_constraints(model) : nothing
    constr && push!(blocks, sumzero)
    extra === nothing || push!(blocks, extra)
    base = isempty(blocks) ? LinearConstraints(N) :
        LinearConstraints(reduce(vcat, (b.C for b in blocks)), reduce(vcat, (b.e for b in blocks)))
    ng = group === nothing ? 1 : ngroup(group)
    # R-INLA's f_sumzero: constr = TRUE on a model whose constraint is the sum
    # of all its nodes; augmented models and graphs with several components
    # turn it into extra constraints, and so do groups and replicates.
    plain = sumzero !== nothing && ng == 1 && nrep == 1 && nconstraints(sumzero) == 1 &&
            nnz(sumzero.C) == N && all(isone, nonzeros(sumzero.C))
    constraints = replicate_constraints(replicate_constraints(base, ng), nrep)
    ridge = diagonal !== nothing ? Float64(diagonal) :
        something(default_diagonal(model), isempty(blocks) ? 0.0 : 1e-4)
    if rankdef === nothing
        r = intrinsic_rank_deficiency(model)
        r == 0 && constr && (r = 1)
        rankdef = r + nextra
    end
    nodes = vb_correct isa AbstractVector ? Vector{Int}(vb_correct) : vb_correct
    nodes isa Vector{Int} && !all(i -> 1 <= i <= N, nodes) &&
        throw(ArgumentError("vb_correct's nodes must be between 1 and the model's $N"))
    return LatentTerm(String(name), model, group, Int(nrep), constraints, ridge, Int(rankdef), plain, nodes)
end

"""
    default_diagonal(m)

The `diagonal` of a term of model `m` when none is given: `nothing` for
R-INLA's rule (`1e-4` if the term has constraints, otherwise 0), or a value.
[`Besag2`](@ref) adds its own ridge to half of its nodes and has 0.
"""
default_diagonal(::AbstractLatentModel) = nothing

"""
    replicate_constraints(c, m)

The constraints `c` on an `N`-dimensional block repeated on `m` consecutive
blocks: each row is repeated for blocks `1, …, m` before the next row (R-INLA's
`inla_make_constraint2`).
"""
function replicate_constraints(c::LinearConstraints, m::Integer)
    m == 1 && return c
    nc, N = size(c.C)
    I, J, V = findnz(c.C)
    rows = [(k - 1) * m + j for k in I for j in 1:m]
    cols = [(j - 1) * N + i for i in J for j in 1:m]
    vals = [v for v in V for _ in 1:m]
    return LinearConstraints(sparse(rows, cols, vals, nc * m, N * m), repeat(c.e; inner = m))
end

ngroup(t::LatentTerm) = t.group === nothing ? 1 : ngroup(t.group)
nlatent(t::LatentTerm) = nlatent(t.model) * ngroup(t) * t.nrep
hyperparameters(t::LatentTerm) =
    t.group === nothing ? hyperparameters(t.model) : [hyperparameters(t.model); hyperparameters(t.group)]

"""
    vb_correct(t::LatentTerm, numerics = ExactNumerics())

Whether the term's nodes take part in the VB mean correction: as its
`vb_correct` says, or by default not for copies ([`AbstractCopy`](@ref)), as
R-INLA intends, except under [`INLACompat`](@ref), which corrects every term
as R-INLA does (`f()`'s default `vb.correct = TRUE` leaves its copy default
unused).
"""
vb_correct(t::LatentTerm, numerics::Numerics = ExactNumerics()) =
    t.vb_correct === nothing ? default_vb_correct(t, numerics) : t.vb_correct !== false
default_vb_correct(t::LatentTerm, ::Numerics) = !(t.model isa AbstractCopy)
default_vb_correct(::LatentTerm, ::INLACompat) = true

# The model's and the group's hyperparameters.
function split_theta(t::LatentTerm, θ)
    t.group === nothing && return θ, θ[1:0]
    nm = nhyper(t.model)
    return θ[1:nm], θ[(nm + 1):end]
end

"""
    precision(t::LatentTerm, θ, numerics = ExactNumerics())

Prior precision of the term, `I_nrep ⊗ (G ⊗ Q(θ)) + diagonal·I`, with the
ridge stored as explicit diagonal entries so the sparsity pattern does not
depend on `θ`. For a [`Copy`](@ref) it is the coupling block on the copied
term's nodes and its own. Under [`INLACompat`](@ref), models whose
precision R-INLA computes from `exp(θ)` take libamath's `exp`, in R-INLA's
order of operations, where this is implemented (`precision(model, θ,
numerics)`).
"""
function precision(t::LatentTerm, θ, numerics::Numerics = ExactNumerics(); ridge::Bool = true)
    θm, θg = split_theta(t, θ)
    Q = precision(t.model, θm, numerics)
    t.group === nothing || (Q = kron(group_precision(t.group, θg, numerics), Q))
    t.nrep > 1 && (Q = kron(sparse(1.0I, t.nrep, t.nrep), Q))
    return t.diagonal == 0 || !ridge ? Q : add_ridge(Q, t.diagonal)
end

# Q + d I keeping Q's stored entries, explicit zeros included (`Q + d * I`
# drops them), so that the term's pattern does not depend on θ: a model's
# entries may be zero at some θ only (a UserLatent graph).
function add_ridge(Q::SparseMatrixCSC, d::Real)
    n = size(Q, 1)
    i, j, v = findnz(Q)
    return sparse([i; 1:n], [j; 1:n], [v; fill(d, n)], n, n)
end
add_ridge(Q::AbstractMatrix, d::Real) = Q + d * I

"""
    log_normalizing_constant(t::LatentTerm, θ; with_mean = true)

R-INLA's normalising constant of the term: with `c(θ, r)` the model's
constant for one group and replicate (rank deficiency `r`), `N` its size and
`G` the group factor of rank deficiency `r_g`,

    nrep [(N - r) ½ log|G|⁺ + (ngroup - r_g) c(θ, r)],

the log normalising constant of `G ⊗ Q` up to the structure determinants.
For a model with a prior mean it includes `-½ μᵀb` ([`prior_linear_term`](@ref))
unless `with_mean = false`: [`INLACompat`](@ref) adds that part separately,
as R-INLA does ([`compat_mean_constant`](@ref)).
"""
function log_normalizing_constant(t::LatentTerm, θ; with_mean::Bool = true)
    θm, θg = split_theta(t, θ)
    base = block_log_normalizing_constant(t, θm)
    value = if t.group === nothing
        t.nrep * base
    else
        g = t.group
        N = nlatent(t.model)
        t.nrep * ((N - t.rankdef) * group_log_determinant(g, θg) + (ngroup(g) - group_rank_deficiency(g)) * base)
    end
    with_mean && has_prior_mean(t.model) || return value
    b, μ = prior_linear_term(t, θ)
    return value - dot(μ, b) / 2
end

"""
    prior_linear_term(t::LatentTerm, θ, numerics = ExactNumerics())

For a term whose model has a prior mean `μ(θ)` ([`prior_mean`](@ref)),
`(b, μ)` with `μ` repeated over the groups and replicates and `b = Q̄μ`,
`Q̄` the term's precision including its `diagonal` (R-INLA's
`GMRFLib_bfunc_eval`). The log normalising constant of the term then
includes `-½ μᵀb`. Under [`INLACompat`](@ref), `bᵢ` is summed as
`GMRFLib_bfunc_eval` does: `Q̄ᵢᵢμᵢ`, then each neighbour's `Q̄ᵢⱼμⱼ` fused
in the graph's order, skipping zero means.
"""
function prior_linear_term(t::LatentTerm, θ, numerics::Numerics = ExactNumerics())
    θm, _ = split_theta(t, θ)
    μ = repeat(prior_mean(t.model, θm, numerics), ngroup(t) * t.nrep)
    return precision(t, θ) * μ, μ
end

function prior_linear_term(t::LatentTerm, θ, numerics::INLACompat)
    θm, _ = split_theta(t, θ)
    μ = repeat(prior_mean(t.model, θm, numerics), ngroup(t) * t.nrep)
    Q = precision(t, θ, numerics)
    rows, values = rowvals(Q), nonzeros(Q)
    b = zeros(length(μ))
    for i in eachindex(μ)
        bi = iszero(μ[i]) ? 0.0 : Q[i, i] * μ[i]
        for p in nzrange(Q, i)
            j = rows[p]
            j == i || iszero(μ[j]) || (bi = fma(values[p], μ[j], bi))
        end
        b[i] = bi
    end
    return b, μ
end

"""
    block_log_normalizing_constant(t::LatentTerm, θ)

The model's log normalising constant for one group and replicate of the
term, `log_normalizing_constant(t.model, θ, t.rankdef)`. Models whose
constant R-INLA computes numerically override it, so that it includes the
term's `diagonal` and the constraints of one block
([`block_constraints`](@ref)).
"""
block_log_normalizing_constant(t::LatentTerm, θ) = log_normalizing_constant(t.model, θ, t.rankdef)

"""
    block_constraints(t::LatentTerm)

The term's constraints on the nodes of its model for one group and
replicate, before R-INLA's group and replicate expansion.
"""
function block_constraints(t::LatentTerm)
    ngroup(t) == 1 && t.nrep == 1 && return t.constraints
    N = nlatent(t.model)
    Ct = sparse(t.constraints.C')                     # one column per constraint
    rows = [r for r in axes(Ct, 2) if all(<=(N), view(rowvals(Ct), nzrange(Ct, r)))]
    return LinearConstraints(t.constraints.C[rows, 1:N], t.constraints.e[rows])
end
