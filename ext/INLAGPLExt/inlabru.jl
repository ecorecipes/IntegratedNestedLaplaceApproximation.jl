# inlabru's operations (the hooks `inlabru_*` of src/bru: r_arithmetic.jl,
# r_aggregation.jl, model.jl, line_search.jl, iinla.jl, predict.jl,
# spde_posterior.jl):
# INLACompatGPL's Inlabru kernels, on the core's data.

const Inlabru = INLACompatGPL.Inlabru

INLA.inlabru_predictor_ops(::GPLBackend) = Inlabru.R_OPS
INLA.inlabru_marginal_transform(::GPLBackend, family::Symbol, θ::Tuple, z::Float64) =
    Inlabru.marginal_transform(family, θ, z)
INLA.inlabru_marginal_derivative(::GPLBackend, family::Symbol, θ::Tuple, z::Float64, v::Float64) =
    Inlabru.marginal_derivative(family, θ, z, v)

INLA.inlabru_aggregate(::GPLBackend, a::INLA.Aggregation, η::AbstractVector) =
    Inlabru.aggregate(a.type, a.block, a.weights, a.raw_weights, a.nblock, a.cp_points, η)
function INLA.inlabru_aggregation_jacobian(::GPLBackend, a::INLA.Aggregation, η::AbstractVector{<:Real})
    I, J, V = Inlabru.aggregation_jacobian(a.type, a.block, a.weights, a.raw_weights, a.nblock, η)
    return INLA.sparse(I, J, V, a.nblock, length(a.block))
end

INLA.inlabru_taylor_predictor(::GPLBackend, offset::AbstractVector, A::AbstractMatrix, u::AbstractVector, blocks) =
    Inlabru.taylor_predictor(offset, A, u, blocks)
INLA.inlabru_taylor_offset(::GPLBackend, η0::AbstractVector, A::AbstractMatrix, u::AbstractVector, blocks) =
    Inlabru.taylor_offset(η0, A, u, blocks)
INLA.inlabru_effect_derivative(::GPLBackend, f, η0::AbstractVector) = Inlabru.effect_derivative(f, η0)
INLA.inlabru_latent_jacobian(::GPLBackend, f, base::AbstractVector, J::AbstractMatrix, η0::AbstractVector) =
    Inlabru.latent_jacobian(f, base, J, η0)
INLA.inlabru_state_jacobian(::GPLBackend, f, base::AbstractVector, J::AbstractMatrix, state::AbstractVector,
                            η0::AbstractVector) = Inlabru.state_jacobian(f, base, J, state, η0)
INLA.inlabru_stack_nodes(::GPLBackend, used, order::AbstractVector{<:Integer}, blocks, visible) =
    Inlabru.stack_nodes(used, order, blocks, visible)
INLA.inlabru_state_order(::GPLBackend, scaled::Bool, previous::AbstractVector{<:Integer}, fixed::AbstractVector{Bool}) =
    Inlabru.state_order(scaled, previous, fixed)

INLA.inlabru_line_search(::GPLBackend, nonlinear, linear, u0::AbstractVector, u1::AbstractVector,
                         weights::AbstractVector, s::INLA.LineSearch) =
    Inlabru.line_search(nonlinear, linear, u0, u1, weights; finite = s.finite, contract = s.contract,
                        expand = s.expand, optimise = s.optimise, factor = s.factor, max_step = s.max_step,
                        full = s.full)
INLA.inlabru_control_inla(::GPLBackend, k::Integer) = Inlabru.control_inla(k)
INLA.inlabru_rules(::GPLBackend) = Inlabru.RULES
INLA.inlabru_line_weights(::GPLBackend, sd::AbstractVector) = Inlabru.line_weights(sd)

INLA.inlabru_summary_moments(::GPLBackend, X::AbstractMatrix, m::AbstractVector, s::AbstractVector) =
    Inlabru.summary_moments(X, m, s)

INLA.inlabru_matern_ellipse(::GPLBackend, ν::Float64, rm::Float64, rs::Float64, vm::Float64, vs::Float64, q::Float64,
                            n::Int) = Inlabru.matern_ellipse(ν, rm, rs, vm, vs, q, n)
INLA.inlabru_matern_s1(::GPLBackend, covariance, correlation, x::Vector{Float64}, L::Float64) =
    Inlabru.matern_s1(covariance, correlation, x, L)
