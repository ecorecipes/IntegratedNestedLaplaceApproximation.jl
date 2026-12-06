# control.expert's globalconstr: linear constraints A x = e on the whole
# latent field, across the f() terms and the fixed effects, which R-INLA
# appends to the terms' own constraints (GMRFLib_preopt_init, pre-opt.c).

"""
    global_constraints(control_expert, random, latent_terms, nfixed)

The global constraints of `control_expert = (globalconstr = (A = A, e = e),)`
(R-INLA's `control.expert = list(globalconstr = list(A = A, e = e))`) as
[`LinearConstraints`](@ref) on the package's latent field, or `nothing`.
`A` has one row per constraint (a vector for one) and one column per node of
R-INLA's latent field: the `f()` terms in the formula's order, except that
copies come after the other terms and copies sharing another copy's `β`
(`same_as`) after the other copies (inla.R), each term's nodes in order,
then the fixed effects. `random` are the `f()` terms in the formula's order,
`latent_terms` their [`LatentTerm`](@ref)s in the model's order and
`nfixed` the number of fixed effects.

As in R-INLA, the terms' normalising constants are not corrected for the
global constraints (only for their own constraints).
"""
function global_constraints(control_expert::NamedTuple, random::AbstractVector, latent_terms::AbstractVector,
                            nfixed::Integer)
    unknown = setdiff(keys(control_expert), (:globalconstr, :disable_gaussian_check, :jp))
    isempty(unknown) || throw(ArgumentError("unsupported control_expert options $(Tuple(unknown)); " *
                                            "the package's are `globalconstr`, `disable_gaussian_check` and `jp`"))
    gc = get(control_expert, :globalconstr, nothing)
    (gc === nothing || get(gc, :A, nothing) === nothing) && return nothing
    haskey(gc, :e) || throw(ArgumentError("control_expert's globalconstr needs the right-hand sides `e` of `A x = e`"))
    A = gc.A isa AbstractVector ? reshape(collect(gc.A), 1, :) : gc.A
    e = gc.e isa Number ? [Float64(gc.e)] : Float64.(vec(collect(gc.e)))
    size(A, 1) == length(e) ||
        throw(DimensionMismatch("globalconstr's A has $(size(A, 1)) rows and e $(length(e)) entries"))
    terms = collect(RandomTerm, random)
    model_order = sortperm(terms; by = r -> r.model isa AbstractCopy)       # compile's
    sizes = zeros(Int, length(terms))
    sizes[model_order] .= nlatent.(latent_terms)
    first_node = zeros(Int, length(terms))
    nterms = 0
    for i in sortperm(terms; by = rinla_term_rank)
        first_node[i] = nterms
        nterms += sizes[i]
    end
    N = nterms + nfixed
    size(A, 2) == N ||
        throw(DimensionMismatch("globalconstr's A has $(size(A, 2)) columns for a latent field of $N nodes"))
    columns = [reduce(vcat, (first_node[i] .+ (1:sizes[i]) for i in model_order); init = Int[]); (nterms + 1):N]
    return LinearConstraints(Float64.(A[:, columns]), e)
end

# R-INLA's order of the f() terms (inla.R sorts them so): copies after the
# other terms (smooth copies, scopy, stay in place), and copies with same.as
# after the other copies.
rinla_term_rank(r::RandomTerm) = r.model isa Copy ? (r.model.same_as === nothing ? 1 : 2) : 0
