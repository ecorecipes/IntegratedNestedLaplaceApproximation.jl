# The public names' renames (docs/src/design.md, "Public names"), for phase
# (b): each former public name, its new name and how rename.jl moves it.
#
# form = :name      the same call under the new name. The implementation takes
#                   the new name (the forwarder `new(...) = old(...)` of phase
#                   (a) goes), and so do the uses.
#        :internal  the new name is another call shape or several functions'
#                   name (refit, delta_ic, summarise, ...), whose methods
#                   (src/frontend/api_names.jl) call the implementation: in the
#                   package's code the implementation and its calls take the
#                   name `internal`; elsewhere (tests, docs, vignettes) the uses
#                   take `new`, as `user` says. Mentions of it in the
#                   package's docstrings and notes (in backticks) take `new`,
#                   or `mention`.
# user = :name      uses become calls of `new`, the same arguments;
#        :patterns  uses that `patterns` (regex => replacement) match are
#                   rewritten, the others listed;
#        :manual    uses are listed, to edit by hand as `how` says.
# alias             the lines of src/frontend/deprecated_names.jl; `nothing` for
#                   `Base.@deprecate old(args...; kwargs...) new(args...; kwargs...)`.

const RENAMES = [
    # Option A: clashes, case and duplicates.
    (old = "deltaIC", new = "delta_ic", form = :internal, internal = "delta_ic_fits", user = :name, alias = nothing),
    (old = "delta_IC", new = "delta_ic", form = :internal, internal = "delta_ic_tables", user = :name, alias = nothing),
    (old = "lgcp_IC", new = "lgcp_ic", form = :name, alias = nothing),
    (old = "hpd", new = "hpd_interval", form = :name, alias = nothing),
    (old = "reproject", new = "transform_crs", form = :name, alias = nothing),
    (old = "materncov_bands", new = "matern_cov_bands", form = :name, alias = nothing),
    (old = "marginal_summary", new = "summarise", form = :name, alias = nothing),
    (old = "joint_marginal_summary", new = "summarise", form = :internal, internal = "joint_summary", user = :manual,
     how = "summarise(joint); a fit's: summarise(fit.selection)",
     alias = ["Base.@deprecate joint_marginal_summary(j::JointMarginal; kwargs...) summarise(j; kwargs...)",
              "Base.@deprecate joint_marginal_summary(r::INLAResult; kwargs...) " *
              "summarise(selection_of(r); kwargs...)"]),
    (old = "bru_summarise", new = "summarise", form = :name, alias = nothing),
    (old = "bru_rerun", new = "refit", form = :internal, internal = "bru_refit", user = :name, alias = nothing),
    (old = "inla_rerun", new = "refit", form = :internal, internal = "inla_refit", user = :name, alias = nothing),
    (old = "cp_obs", new = "observation", form = :internal, internal = "cp_observation", user = :patterns,
     how = "cp_obs(predictor; data, domain, ...) -> observation(nothing, predictor; family = :cp, data, domain, ...)",
     patterns = [r"(?<![A-Za-z0-9_@!.:])cp_obs\(\s*;\s*" => "observation(nothing; family = :cp, ",
                 Regex("(?<![A-Za-z0-9_@!.:])cp_obs\\((?=\\s*(?:data|domain|samplers|ips|E|weights|method|nsub|" *
                       "nsub1|nsub2|used|additive|tag|compress|control_gcpo|numerics)\\s*=)") =>
                     "observation(nothing; family = :cp, ",
                 r"(?<![A-Za-z0-9_@!.:])cp_obs\(([^;()]+?)\s*;\s*" => s"observation(nothing, \1; family = :cp, "],
     alias = ["Base.@deprecate cp_obs(args...; kwargs...) observation(nothing, args...; family = :cp, kwargs...)"]),
    (old = "stack_A", new = "A", form = :internal, internal = "stack_matrix", mention = "INLAStack", user = :patterns,
     how = "stack_A(s) -> s.A",
     patterns = [r"(?<![A-Za-z0-9_@!.:])stack_A\(([A-Za-z_][A-Za-z0-9_.]*(?:\([^()]*\))?)\)" => s"\1.A"],
     alias = ["Base.@deprecate stack_A(s::INLAStack) getfield(s, :A)"]),
    (old = "make_lincombs", new = "LinearCombinations", form = :name, alias = nothing),
    (old = "inla_merge", new = "MergedFits", form = :name, alias = nothing),
    # Option B: prefixes and verbs.
    (old = "inla_stack", new = "INLAStack", form = :internal, internal = "build_stack", user = :patterns,
     how = "inla_stack(; data, A, effects, ...) -> INLAStack(; ...); inla_stack(stacks...) -> vcat(stacks...)",
     patterns = [r"(?<![A-Za-z0-9_@!.:])inla_stack\((?=\s*;|\s*(?:data|A|effects|tag|compress|remove_unused)\s*=)" =>
                     "INLAStack(",
                 r"(?<![A-Za-z0-9_@!.:])inla_stack\((?=\s*[A-Za-z_])" => "vcat("],
     alias = ["Base.@deprecate inla_stack(stack::INLAStack, stacks::INLAStack...; kwargs...) " *
              "vcat(stack, stacks...; kwargs...)",
              "Base.@deprecate inla_stack(; kwargs...) INLAStack(; kwargs...)"]),
    (old = "inla_group", new = "bin_covariate", form = :name, alias = nothing),
    (old = "inla_idx", new = "node_index", form = :name, alias = nothing),
    (old = "inla_cpo", new = "refit_cpo", form = :name, alias = nothing),
    (old = "inla_cut", new = "conflict_pvalues", form = :name, alias = nothing),
    # inlabru's (the bru agent's phase (a) renamed the implementations; src/bru/inlabru_names.jl goes).
    (old = "bru_timings", new = "iteration_timings", form = :name, alias = nothing),
    (old = "bru_log", new = "iteration_log", form = :name, alias = nothing),
    (old = "bru_index", new = "observation_rows", form = :name, alias = nothing),
    (old = "bru_state", new = "fit_state", form = :name, alias = nothing),
    (old = "bru_set_missing", new = "set_missing", form = :name, alias = nothing),
    (old = "bru_fill_missing", new = "fill_missing", form = :name, alias = nothing),
    (old = "bru_block_gcpo", new = "block_gcpo", form = :name, alias = nothing),
    (old = "bru_gcpo_table", new = "gcpo_table", form = :name, alias = nothing),
    (old = "bru_forward_transformation", new = "normal_to_marginal", form = :name, alias = nothing),
    (old = "bru_inverse_transformation", new = "marginal_to_normal", form = :name, alias = nothing),
    (old = "sample_lgcp", new = "lgcp_sample", form = :name, alias = nothing),
    (old = "bru_obs", new = "observation", form = :internal, internal = "bru_observation", user = :name,
     alias = nothing),
    (old = "joint_marginal_sample", new = "rand", form = :internal, internal = "joint_sample", user = :manual,
     how = "joint_marginal_sample([rng,] joint, n) -> rand([rng,] joint, n); a fit's: rand([rng,] fit.selection, n)",
     alias = ["Base.@deprecate joint_marginal_sample(rng::AbstractRNG, j::JointMarginal, n::Integer; kwargs...) " *
              "rand(rng, j, Int(n); kwargs...)",
              "Base.@deprecate joint_marginal_sample(j::JointMarginal, n::Integer; kwargs...) " *
              "rand(j, Int(n); kwargs...)",
              "Base.@deprecate joint_marginal_sample(rng::AbstractRNG, r::INLAResult, n::Integer; kwargs...) " *
              "rand(rng, selection_of(r), Int(n); kwargs...)",
              "Base.@deprecate joint_marginal_sample(r::INLAResult, n::Integer; kwargs...) " *
              "rand(selection_of(r), Int(n); kwargs...)"]),
    (old = "transform_joint_marginal", new = "transform_marginal", form = :internal, internal = "transform_joint",
     user = :manual,
     how = "transform_joint_marginal(joint, A) -> transform_marginal(A, joint); " *
           "a fit's: transform_marginal(A, fit.selection)",
     alias = ["Base.@deprecate transform_joint_marginal(j::JointMarginal, A::AbstractMatrix{<:Real}; kwargs...) " *
              "transform_marginal(A, j; kwargs...)",
              "Base.@deprecate transform_joint_marginal(r::INLAResult, A::AbstractMatrix{<:Real}; kwargs...) " *
              "transform_marginal(A, selection_of(r); kwargs...)",
              # The former argument order under the new name, as a hand-ported call might keep it.
              "Base.@deprecate transform_marginal(j::JointMarginal, A::AbstractMatrix{<:Real}; kwargs...) " *
              "transform_marginal(A, j; kwargs...) false"]),
    (old = "smooth_marginal", new = "smoothed_density", form = :name, alias = nothing),
    (old = "subdivide", new = "subdivide_mesh", form = :name, alias = nothing),
    # fmesher's fixed split no longer depends on the numerics, so its keyword goes.
    (old = "split_groups", new = "split_segments", form = :name,
     alias = ["Base.@deprecate split_groups(s::Segments; numerics = nothing, kwargs...) split_segments(s; kwargs...)"]),
    (old = "extensions", new = "nonconvex_hulls", form = :name, alias = nothing),
    (old = "block_eval", new = "block_sum", form = :name, alias = nothing),
    (old = "block_logsumexp_eval", new = "block_logsumexp", form = :name, alias = nothing),
    (old = "eval_spatial", new = "evaluate_spatial", form = :name, alias = nothing),
    # basis takes R-INLA's n_group and n_repl too, so spde_make_A's calls keep their keywords.
    (old = "spde_make_A", new = "basis", form = :internal, internal = "spde_projector", user = :name,
     alias = ["Base.@deprecate spde_make_A(mesh::AbstractMesh; kwargs...) basis(mesh; kwargs...)",
              "Base.@deprecate spde_make_A(mesh::AbstractMesh, points; kwargs...) basis(mesh, points; kwargs...)"]),
    (old = "spde_make_index", new = "basis", form = :internal, internal = "spde_index", user = :patterns,
     how = "spde_make_index(name, nbasis(mesh); n_group, n_repl) -> basis(mesh, name; ngroup, nrep)",
     patterns = [r"(?<![A-Za-z0-9_@!.:])spde_make_index\(\s*([^,()]+?)\s*,\s*nbasis\(([^()]+)\)" => s"basis(\2, \1"],
     alias = ["# spde_make_index takes the number of nodes, basis(mesh, name) the mesh: a message rather than a call.",
              "function spde_make_index(name, n_spde::Integer; kwargs...)",
              "    Base.depwarn(\"spde_make_index(name, n) is deprecated, use basis(mesh, name; ngroup, nrep)\",",
              "                 :spde_make_index)",
              "    return spde_index(name, n_spde; kwargs...)",
              "end"]),
    (old = "spde_make_block_A", new = "basis", form = :internal, internal = "spde_block_A", user = :patterns,
     how = "spde_make_block_A(A, block; n_block, weights, rescale) -> " *
           "basis(A; block, n_block, weights, block_rescale = rescale)",
     patterns = [r"(?<![A-Za-z0-9_@!.:])spde_make_block_A\(\s*([^,;()]+?)\s*,\s*([^,;()]+?)\s*\)" =>
                     s"basis(\1; block = \2)"],
     alias = ["Base.@deprecate spde_make_block_A(A::AbstractMatrix, block; rescale::Symbol = :none, kwargs...) " *
              "basis(A; block, block_rescale = rescale, kwargs...)"]),
    # The last prefixed names (lead, after phase (b)): the Makie extension's
    # figures, and the engine's R-INLA summary of a marginal, beside
    # `exact_summary` (public, so its alias is public, not exported).
    (old = "bru_convergence_plot", new = "convergence_plot", form = :name, alias = nothing),
    (old = "bru_timings_plot", new = "timings_plot", form = :name, alias = nothing),
    (old = "inla_summary", new = "tabulated_summary", form = :name,
     alias = ["Base.@deprecate inla_summary(args...; kwargs...) tabulated_summary(args...; kwargs...) false",
              "public inla_summary"]),
]

# Not renamed here: the fmesher agent's `crs`, a method of GeoInterface.crs, and
# Polygon, Polyline and MultiPoint, which implement GeoInterface's traits and
# become public; `qsample(n, Q; rng)`, which keeps R's order beside
# `qsample([rng,] Q, n)` (no alias).

# Option C: exported now, `public` (and no longer exported) from phase (b), as
# Julia refuses `public` for an exported name. Vignettes 09 and 20 (laplace),
# 14 (model_gcpo) and 15 (wishart_logdensity) then import them.
const ENGINE_NAMES = ["laplace", "LaplaceResult", "ThetaMode", "find_theta_mode", "LogPosterior",
    "FiniteDifferenceGradient", "ImplicitGradient", "INLAOptimizer", "ThetaPosterior", "theta_posterior",
    "LatentPosterior", "latent_posterior", "GaussianMixtureMarginal", "ObservationBlock", "LatentGaussianModel",
    "LatentTerm", "FixedEffects", "ntheta", "initial_theta", "theta_names", "compile", "CompiledModel",
    "model_criteria", "model_gcpo", "GCPOGroup", "INLADensity", "tabulated_summary", "exact_summary", "loglik",
    "logdensity", "stored_sum", "scale_model_internal", "wishart_logdensity", "Generic2Prior", "PREDEFINED_CRS",
    "to_user", "to_internal", "override", "AnalyticDerivatives", "AutomaticDerivatives",
    "FiniteDifferenceDerivatives", "MarginalVector", "JointMarginalSamples", "IterationHistory", "BruObservation",
    "BruModel", "AbstractCopy", "SpatialCovariate", "WKTItem", "wkt_tree", "wkt_text", "wkt_item", "set_wkt_item"]

# The first front end's deprecated macros (still defined until 1.0) and the geometry types
# (which GeometryBasics and LibGEOS define too): public where they were
# exported.
const UNEXPORTED_MACROS = ["@inla", "@bru", "@bru_components", "@bru_obs", "@bru_predict", "@bru_generate"]
const GEOMETRY_TYPES = ["Polygon", "Polyline", "MultiPoint"]

# Phrases of the documentation that name R's functions by a former name (the
# names in them are left alone).
const R_PHRASES = ["Deprecated (`bru_obs`, `bru_index`)", "`bm_marginal`/`bru_forward_transformation`"]
