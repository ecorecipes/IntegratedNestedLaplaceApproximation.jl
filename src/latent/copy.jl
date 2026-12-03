"""
    AbstractCopy

A latent model that copies the nodes of another term (R-INLA's `copy` and
`scopy`, [`Copy`](@ref) and [`SCopy`](@ref)): it has as many nodes as the
term it names, its precision couples those nodes to its own, and it is
placed after the other terms and left out of the VB correction.
"""
abstract type AbstractCopy <: AbstractLatentModel end

"""
    Copy(of; fixed = true, beta = nothing, range = (0, 0), kappa = 1e8, same_as = nothing)

A scaled copy of the latent term named `of` (R-INLA's `f(..., copy = "of")`):
`x = β x_of + ε`, `ε ~ N(0, I/κ)` with a large fixed `κ`. The copy has as
many nodes as the term it copies (including its groups and replicates), so
the same latent field can enter several linear predictors, scaled by `β`.

`β` (`Beta_intern`/`Beta`, `GaussianPrior(1, 10)`) is fixed at 1 by default;
with `fixed = false` it is estimated, starting from 0.1 as in R-INLA. `range`
restricts it to an interval (see [`RangeTransform`](@ref)). The joint
precision of `(x_of, x)` adds

    [κβ² I  -κβ I; -κβ I  κ I]

to the prior precision, and the normalising constant is
`n (log(1/√(2π)) + ½ log κ)`.

`same_as` names another copy term whose `β` (value, range and prior) this
copy shares (R-INLA's `same.as`); the copy then has no hyperparameter of its
own. As in R-INLA, that copy must come earlier in the formula.
"""
struct Copy <: AbstractCopy
    of::String
    n::Int
    kappa::Float64
    beta::Hyperparameter
    same_as::Union{Nothing, String}
end

function Copy(of::Union{AbstractString, Symbol}; fixed::Bool = true, beta = nothing, range = (0.0, 0.0),
              kappa::Real = 1e8, same_as::Union{Nothing, AbstractString, Symbol} = nothing)
    h = Hyperparameter("Beta_intern", RangeTransform(range...), GaussianPrior(1.0, 10.0), fixed ? 1.0 : 0.1;
                       fixed = fixed, user_name = "Beta")
    h = override(h, beta)
    if same_as !== nothing           # the shared β is resolved in the model (see share_copy_hyperparameters)
        h = Hyperparameter(h.name, h.transform, h.prior, h.initial; fixed = true, user_name = h.user_name)
    end
    return Copy(String(of), 0, Float64(kappa), h, same_as === nothing ? nothing : String(same_as))
end

Copy(of::AbstractString, n::Integer, kappa::Real, beta::Hyperparameter) = Copy(of, n, kappa, beta, nothing)

bind(m::Copy, n::Integer) = Copy(m.of, n, m.kappa, m.beta, m.same_as)
nlatent(m::Copy) = m.n
hyperparameters(m::Copy) = [m.beta]
log_normalizing_constant(m::Copy, θ, r) = m.n * (LOG_NORMC_GAUSSIAN + log(m.kappa) / 2)

"""
    precision(m::Copy, θ)

The copy's contribution to the prior precision of `(x_of, x)`, a
`2n × 2n` matrix.
"""
function precision(m::Copy, θ)
    β = to_user(m.beta.transform, θ[1])
    κ = m.kappa
    E = sparse(1.0I, m.n, m.n)
    return [(κ * β^2) * E (-κ * β) * E; (-κ * β) * E κ * E]
end

"""
    copied_term(m)

The name of the term whose nodes the model's precision couples to (a
[`Copy`](@ref)'s `of`), or `nothing`.
"""
copied_term(::AbstractLatentModel) = nothing
copied_term(m::AbstractCopy) = m.of

"""
    share_copy_hyperparameters(terms)

The terms with each [`Copy`](@ref) that has `same_as` given the `β`
hyperparameter (transform, prior and initial value) of the copy it names,
fixed: its value is that copy's (see [`component_theta`](@ref)).
"""
share_copy_hyperparameters(terms::AbstractVector) =
    LatentTerm[shared_copy_term(terms, k) for k in eachindex(terms)]

function shared_copy_term(terms, k)
    t = terms[k]
    (t.model isa Copy && t.model.same_as !== nothing) || return t
    h = terms[shared_copy_index(terms, k)].model.beta
    shared = Hyperparameter(h.name, h.transform, h.prior, h.initial; fixed = true, user_name = h.user_name)
    m = t.model
    return LatentTerm(t.name, Copy(m.of, m.n, m.kappa, shared, m.same_as), t.group, t.nrep, t.constraints,
                      t.diagonal, t.rankdef, t.sumzero, t.vb_correct)
end

# The index of the copy term whose β term k shares.
function shared_copy_index(terms, k)
    name = terms[k].model.same_as
    j = findfirst(t -> t.name == name, terms)
    j === nothing && throw(ArgumentError("copy `$(terms[k].name)` has same_as = `$name`, which is not a term"))
    terms[j].model isa Copy && terms[j].model.same_as === nothing ||
        throw(ArgumentError("copy `$(terms[k].name)`: same_as must name a copy with its own β, not `$name`"))
    j < k || throw(ArgumentError("copy `$(terms[k].name)`: the copy `$name` it shares β with must come first"))
    return j
end
