# The former names of renamed functions, deprecated until 1.0 (written by
# dev/api_rename/rename.jl from its renames.jl).

Base.@deprecate deltaIC(args...; kwargs...) delta_ic(args...; kwargs...)
Base.@deprecate delta_IC(args...; kwargs...) delta_ic(args...; kwargs...)
Base.@deprecate lgcp_IC(args...; kwargs...) lgcp_ic(args...; kwargs...)
Base.@deprecate hpd(args...; kwargs...) hpd_interval(args...; kwargs...)
Base.@deprecate reproject(args...; kwargs...) transform_crs(args...; kwargs...)
Base.@deprecate materncov_bands(args...; kwargs...) matern_cov_bands(args...; kwargs...)
Base.@deprecate marginal_summary(args...; kwargs...) summarise(args...; kwargs...)
Base.@deprecate joint_marginal_summary(j::JointMarginal; kwargs...) summarise(j; kwargs...)
Base.@deprecate joint_marginal_summary(r::INLAResult; kwargs...) summarise(selection_of(r); kwargs...)
Base.@deprecate bru_summarise(args...; kwargs...) summarise(args...; kwargs...)
Base.@deprecate bru_rerun(args...; kwargs...) refit(args...; kwargs...)
Base.@deprecate inla_rerun(args...; kwargs...) refit(args...; kwargs...)
Base.@deprecate cp_obs(args...; kwargs...) observation(nothing, args...; family = :cp, kwargs...)
Base.@deprecate stack_A(s::INLAStack) getfield(s, :A)
Base.@deprecate make_lincombs(args...; kwargs...) LinearCombinations(args...; kwargs...)
Base.@deprecate inla_merge(args...; kwargs...) MergedFits(args...; kwargs...)
Base.@deprecate inla_stack(stack::INLAStack, stacks::INLAStack...; kwargs...) vcat(stack, stacks...; kwargs...)
Base.@deprecate inla_stack(; kwargs...) INLAStack(; kwargs...)
Base.@deprecate inla_group(args...; kwargs...) bin_covariate(args...; kwargs...)
Base.@deprecate inla_idx(args...; kwargs...) node_index(args...; kwargs...)
Base.@deprecate inla_cpo(args...; kwargs...) refit_cpo(args...; kwargs...)
Base.@deprecate inla_cut(args...; kwargs...) conflict_pvalues(args...; kwargs...)
Base.@deprecate bru_timings(args...; kwargs...) iteration_timings(args...; kwargs...)
Base.@deprecate bru_log(args...; kwargs...) iteration_log(args...; kwargs...)
Base.@deprecate bru_index(args...; kwargs...) observation_rows(args...; kwargs...)
Base.@deprecate bru_state(args...; kwargs...) fit_state(args...; kwargs...)
Base.@deprecate bru_set_missing(args...; kwargs...) set_missing(args...; kwargs...)
Base.@deprecate bru_fill_missing(args...; kwargs...) fill_missing(args...; kwargs...)
Base.@deprecate bru_block_gcpo(args...; kwargs...) block_gcpo(args...; kwargs...)
Base.@deprecate bru_gcpo_table(args...; kwargs...) gcpo_table(args...; kwargs...)
Base.@deprecate bru_forward_transformation(args...; kwargs...) normal_to_marginal(args...; kwargs...)
Base.@deprecate bru_inverse_transformation(args...; kwargs...) marginal_to_normal(args...; kwargs...)
Base.@deprecate sample_lgcp(args...; kwargs...) lgcp_sample(args...; kwargs...)
Base.@deprecate bru_obs(args...; kwargs...) observation(args...; kwargs...)
Base.@deprecate(joint_marginal_sample(rng::AbstractRNG, j::JointMarginal, n::Integer; kwargs...),
                rand(rng, j, Int(n); kwargs...))
Base.@deprecate joint_marginal_sample(j::JointMarginal, n::Integer; kwargs...) rand(j, Int(n); kwargs...)
Base.@deprecate(joint_marginal_sample(rng::AbstractRNG, r::INLAResult, n::Integer; kwargs...),
                rand(rng, selection_of(r), Int(n); kwargs...))
Base.@deprecate joint_marginal_sample(r::INLAResult, n::Integer; kwargs...) rand(selection_of(r), Int(n); kwargs...)
Base.@deprecate(transform_joint_marginal(j::JointMarginal, A::AbstractMatrix{<:Real}; kwargs...),
                transform_marginal(A, j; kwargs...))
Base.@deprecate(transform_joint_marginal(r::INLAResult, A::AbstractMatrix{<:Real}; kwargs...),
                transform_marginal(A, selection_of(r); kwargs...))
Base.@deprecate(transform_marginal(j::JointMarginal, A::AbstractMatrix{<:Real}; kwargs...),
                transform_marginal(A, j; kwargs...), false)
Base.@deprecate smooth_marginal(args...; kwargs...) smoothed_density(args...; kwargs...)
Base.@deprecate subdivide(args...; kwargs...) subdivide_mesh(args...; kwargs...)
Base.@deprecate split_groups(s::Segments; numerics = nothing, kwargs...) split_segments(s; kwargs...)
Base.@deprecate extensions(args...; kwargs...) nonconvex_hulls(args...; kwargs...)
Base.@deprecate block_eval(args...; kwargs...) block_sum(args...; kwargs...)
Base.@deprecate block_logsumexp_eval(args...; kwargs...) block_logsumexp(args...; kwargs...)
Base.@deprecate eval_spatial(args...; kwargs...) evaluate_spatial(args...; kwargs...)
Base.@deprecate spde_make_A(mesh::AbstractMesh; kwargs...) basis(mesh; kwargs...)
Base.@deprecate spde_make_A(mesh::AbstractMesh, points; kwargs...) basis(mesh, points; kwargs...)
# spde_make_index takes the number of nodes, basis(mesh, name) the mesh: a message rather than a call.
function spde_make_index(name, n_spde::Integer; kwargs...)
    Base.depwarn("spde_make_index(name, n) is deprecated, use basis(mesh, name; ngroup, nrep)",
                 :spde_make_index)
    return spde_index(name, n_spde; kwargs...)
end
Base.@deprecate(spde_make_block_A(A::AbstractMatrix, block; rescale::Symbol = :none, kwargs...),
                basis(A; block, block_rescale = rescale, kwargs...))
Base.@deprecate bru_convergence_plot(args...; kwargs...) convergence_plot(args...; kwargs...)
Base.@deprecate bru_timings_plot(args...; kwargs...) timings_plot(args...; kwargs...)
Base.@deprecate inla_summary(args...; kwargs...) tabulated_summary(args...; kwargs...) false
public inla_summary

export spde_make_index
