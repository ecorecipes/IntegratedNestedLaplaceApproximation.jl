# R-INLA's control.inla: the settings of its θ optimiser, Laplace
# approximations, hyperparameter marginals and CPO, and GMRFLib's
# program-wide settings, as inla() takes them (`control_inla`). Docs:
# docs/src/guide/numerics.md.

"""
    ControlINLA

The settings of a fit from R-INLA's `control.inla`, as R-INLA's program reads
them: `ControlINLA()` holds R-INLA's defaults, and [`inla`](@ref)'s
`control_inla` keyword gives others (a `NamedTuple` of R-INLA's names with
`_` for `.`, read by `ControlINLA(control_inla, numerics)`). Under
[`INLACompat`](@ref) numbers are rounded to the 7 significant digits in which
R writes them to the program.

The θ optimiser ([`INLAOptimizer`](@ref), under `INLACompat`):

* `h` (0.005): the step of the gradient's finite differences; the Hessian's
  is `√h`.
* `tolerance` (0.005), and `tolerance_f`, `tolerance_g`, `tolerance_x`,
  which default to `0.4`, `1` and `0.2` times it: an optimiser run stops when
  the best value improves by less than `tolerance_f`, the gradient's norm is
  below `tolerance_g`, or the best point moves less than `tolerance_x` (RMS).
* `restart` (0): further optimiser runs from where the last one ended.
* `optimise_strategy` (`"smart"` or `"plain"`): the smart strategy's first
  run uses forward differences and 5 times looser tolerances, then
  `max(1, restart)` runs central differences; the plain strategy uses
  `num_gradient` throughout (its first run also 5 times looser).
* `use_directions` (`true`): differentiate along R-INLA's smart basis of
  recent steps rather than the coordinate axes; a matrix (as a fit's
  `opt_directions`) starts the basis.
* `num_gradient`, `num_hessian` (`"central"` or `"forward"`): forward
  differences for the gradient, or for the Hessian's off-diagonal terms,
  under the plain strategy (the smart strategy sets them itself).
* `force_diagonal` (`false`): no off-diagonal terms in the Hessian (in the
  optimiser's basis).
* `stupid_search` (`true`), `stupid_search_max_iter` (1000),
  `stupid_search_factor` (1.05): when a point of the Hessian's stencil beats
  the mode, the mode moves there and the Hessian is taken again with its
  step multiplied by the factor, at most `stupid_search_max_iter` times, then
  once at the best point without the search. R-INLA multiplies the step by
  the factor only once and never gives up (unless `stupid_search_max_iter ≤ 1`),
  because its count of attempts stops at one; a bug.
* `parallel_linesearch` (`false`): R-INLA's parallel line search
  (gmrflib/bfgs4.c). Where the bracketing phase of a line search ends
  without an acceptable step, the step is the minimum of a robust quadratic
  fit to `f` at 8 points spread over the bracket (and the slopes known
  there) instead of the sectioning phase; after the last run, one more run
  without it. R-INLA spreads 8 to 16 points, as many as its threads; the
  package takes 8, its number with one thread, as R-INLA's reference fits
  run. R-INLA pairs the values after a non-finite one with the wrong
  steps, a bug the package does not have (fix/121-parallel-linesearch-misaligned-steps). Without
  INLACompatGPL the package's own line search takes its place.

The Newton iterations of the Laplace approximations (under `INLACompat`):

* `tolerance_step` (`tolerance/2000`): convergence when the RMS step is
  smaller.
* `step_factor` (-0.1): the damping of the steps; negative values damp the
  first Laplace approximation of a fit by `|step_factor|` and take full steps
  in the others.
* `stencil` (5 or 7; other values are 5, as R writes them) and `step_len`
  (0: R-INLA's default for the stencil, `10⁻³` or `5·10⁻⁴`; 1 for Gaussian
  data): the likelihoods' finite differences, also those of the GCPO.
* `b_strategy` (`"keep"` or `"skip"`, or R's 1 and 0): with `cmin`, `"skip"`
  drops the linear term of the clamped expansions.
* `compute_initial_values` (`true`): start the first iterations from
  R-INLA's initial values of the latent field rather than zeros.

Also under [`ExactNumerics`](@ref):

* `diagonal` (0): a constant added to the diagonal of the latent field's
  posterior precision in every Gaussian approximation (R-INLA's "emergency"
  diagonal, against nearly singular precisions). It stays there: in the
  Newton iterations, `log π̃(θ | y)` (the Laplace approximation of the joint
  density times `exp(-diagonal·|x|²/2)`, unnormalised), the latent
  marginals and the variational-Bayes corrections' Gaussian approximation,
  whose objectives (the posterior's) do not include it, as in R-INLA. R-INLA
  drops it from the precision of its trust region's restart and of
  `config = TRUE`'s `Q`, bugs the package and R-INLA with the fixes do not
  have (fix/119-expert-diagonal-dropped).
* `dz` (0.75): the grid step in the marginal likelihood's integration
  estimate.
* `interpolator` (`"auto"`, `"ccd"`, `"gridsum"`, `"gaussian"`,
  `"ccdintegrate"`, `"nearest"`, `"linear"`, `"quadratic"` or
  `"weighted.distance"`): the hyperparameters' marginals; `"auto"` is
  `"gridsum"` with the grid design and one hyperparameter or
  `force_diagonal`, `"ccd"` otherwise, and `"gridsum"` requires
  `force_diagonal`, as in R-INLA. `"gaussian"` is `N(θ*ₖ, Σₖₖ)`; the last five
  integrate an interpolated density over the other hyperparameters
  ([`theta_marginal`](@ref)).
* `numint_maxfeval` (100000), `numint_relerr` (`10⁻⁵`) and `numint_abserr`
  (`10⁻⁶`): the most evaluations of those integrals and their tolerances
  ([`NumInt`](@ref)), the absolute one scaled at each point by `exp(-t²/2)`,
  `t` its distance from the mode in sds (as R-INLA with the fixes); 0
  evaluations is no limit.
* `hessian_correct_skewness_only` (`true`): divide the skewness scales `σ±`
  by their geometric mean, correcting the asymmetry only.
* `force_diagonal` (see above).
* `cpo_diff` (3): a leave-one-out density whose maximum does not exceed its
  ends by `cpo_diff` (in log density) fails.

GMRFLib's program-wide settings, for every factorisation of an
`INLACompat` fit (see [`GMRFLibSettings`](@ref)):

* `constr_marginal_diagonal` (`√ε`): the diagonal added to `A Q⁻¹ Aᵀ` when
  conditioning on constraints (`0` keeps R-INLA's program default, `√ε`).
* `reordering` (`"auto"`, which is R-INLA's `"metis"` with TAUCS, `"default"`,
  `"metis"`, `"identity"`, `"reverseidentity"`; a name, R-INLA's code, or a
  [`qreordering`](@ref) result).
* `global_node_factor` (2) and `global_node_degree`: nodes with at least
  `min(⌊(n-1)·global_node_factor⌋, global_node_degree)` neighbours are
  ordered last (see [`inla_reordering`](@ref)).

`adjust_weights`, and the options of R-INLA's classic mode (`strategy`,
`fast`, `linear_correction`, `npoints`, `cutoff`, `adaptive_max`,
`improved_simplified_laplace`, `diff_logdens`, `skip_configurations`,
`adapt_hessian_mode`, `adapt_hessian_max_trials`, `adapt_hessian_scale`,
`huge`) are accepted and, as in R-INLA's compact mode, have no effect; so
have `optimiser` (R-INLA has one), `verbose`, `print_joint_hyper` and
`lincomb_derived_correlation_matrix` (the fit has those). `cmin` can be
[`inla`](@ref)'s keyword (`cmin = Inf` is R-INLA's adaptive step of the
finite differences, see [`adaptive_expansion`](@ref), under `INLACompat`
only); `int_strategy` and `int_design` are its `design`, and `control_vb` its
`vb`. Under `ExactNumerics` the options of R-INLA's
optimiser, Newton iterations and GMRFLib settings do not apply, with a
warning: the package's own algorithm is exact there.
"""
Base.@kwdef struct ControlINLA
    h::Float64 = 0.005
    tolerance::Float64 = 0.005
    tolerance_f::Float64 = 0.002
    tolerance_g::Float64 = 0.005
    tolerance_x::Float64 = 0.001
    tolerance_step::Float64 = 2.5e-6
    restart::Int = 0
    smart::Bool = true
    use_directions::Bool = true
    directions::Union{Nothing, Matrix{Float64}} = nothing
    forward_gradient::Bool = false
    forward_hessian::Bool = false
    force_diagonal::Bool = false
    stupid_search::Bool = true
    stupid_search_max_iter::Int = 1000
    stupid_search_factor::Float64 = 1.05
    parallel_linesearch::Bool = false
    step_factor::Float64 = -0.1
    stencil::Int = 5
    step_len::Float64 = 0.0
    b_strategy::Symbol = :keep
    compute_initial_values::Bool = true
    diagonal::Float64 = 0.0
    dz::Float64 = 0.75
    interpolator::Symbol = :auto
    numint_maxfeval::Int = 100000
    numint_relerr::Float64 = 1e-5
    numint_abserr::Float64 = 1e-6
    hessian_correct_skewness_only::Bool = true
    cpo_diff::Float64 = 3.0
    constr_marginal_diagonal::Float64 = 1.490116e-8
    reordering::Symbol = :auto
    global_node_factor::Float64 = 2.0
    global_node_degree::Int = typemax(Int32)
end

# The options that only R-INLA's algorithm has: not used under ExactNumerics.
const RINLA_ALGORITHM_OPTIONS = (:h, :tolerance, :tolerance_f, :tolerance_g, :tolerance_x, :tolerance_step, :restart,
                                 :optimise_strategy, :use_directions, :num_gradient, :num_hessian, :stupid_search,
                                 :stupid_search_max_iter, :stupid_search_factor, :parallel_linesearch, :step_factor,
                                 :stencil, :step_len, :b_strategy, :compute_initial_values, :constr_marginal_diagonal,
                                 :reordering, :global_node_factor, :global_node_degree)

# The options that also apply under ExactNumerics.
const CONTROL_INLA_OPTIONS = (RINLA_ALGORITHM_OPTIONS..., :force_diagonal, :diagonal, :dz, :interpolator,
                              :numint_maxfeval, :numint_relerr, :numint_abserr, :hessian_correct_skewness_only, :cpo_diff)

# Options that R-INLA's compact mode accepts and does not read.
const CONTROL_INLA_NO_EFFECT = (:adjust_weights, :strategy, :fast, :linear_correction, :npoints, :cutoff, :adaptive_max,
                                :improved_simplified_laplace, :diff_logdens, :skip_configurations, :adapt_hessian_mode,
                                :adapt_hessian_max_trials, :adapt_hessian_scale, :huge, :optimiser, :optimizer,
                                :verbose, :print_joint_hyper, :lincomb_derived_correlation_matrix)

# Options that are inla()'s own keywords.
const CONTROL_INLA_ELSEWHERE = (int_strategy = "inla's `design`", int_design = "inla's `design` (UserDesign)",
                                control_vb = "inla's `vb`", cmin = "inla's `cmin`")

"""
    ControlINLA(options::NamedTuple, numerics)

The [`ControlINLA`](@ref) of `inla(...; control_inla = options)`, with
R-INLA's names (`_` for `.`) and values; under [`INLACompat`](@ref) the
numbers are those R writes to its program, 7 significant digits.
"""
function ControlINLA(options::NamedTuple, numerics::Numerics)
    for name in keys(options)
        haskey(CONTROL_INLA_ELSEWHERE, name) &&
            throw(ArgumentError("control_inla's `$name` is $(CONTROL_INLA_ELSEWHERE[name])"))
        name in CONTROL_INLA_OPTIONS || name in CONTROL_INLA_NO_EFFECT ||
            throw(ArgumentError("control_inla has no option `$name`"))
    end
    ignored = numerics isa INLACompat ? () : Tuple(n for n in keys(options) if n in RINLA_ALGORITHM_OPTIONS)
    isempty(ignored) ||
        @warn "control_inla: $(join(ignored, ", ")) only set R-INLA's algorithm (numerics = INLACompat()); ignored"
    compat = numerics isa INLACompat
    # R writes these numbers with cat(), 7 significant digits.
    written(x) = compat ? ini_digits(Float64(x), 7) : Float64(x)
    option(name, default) = get(options, name, default)
    tolerance = Float64(option(:tolerance, 0.005))
    # R computes the tolerances it does not have from `tolerance`.
    tolerance_f = written(option(:tolerance_f, tolerance * 0.4))
    tolerance_g = written(option(:tolerance_g, tolerance))
    tolerance_x = written(option(:tolerance_x, tolerance * 0.2))
    tolerance_step = written(option(:tolerance_step, tolerance / 2000.0))
    smart = choice(:optimise_strategy, option(:optimise_strategy, :smart), (:smart, :plain)) === :smart
    directions = option(:use_directions, true)
    directions === nothing && (directions = false)
    if directions isa AbstractMatrix
        size(directions, 1) == size(directions, 2) ||
            throw(ArgumentError("control_inla's `use_directions` matrix must be square"))
    elseif !(directions isa Bool)
        throw(ArgumentError("control_inla's `use_directions` is `true`, `false` or a matrix"))
    end
    stupid_search_factor = written(option(:stupid_search_factor, 1.05))
    stupid_search_factor >= 1 || throw(ArgumentError("control_inla's `stupid_search_factor` must be at least 1"))
    step_len = written(option(:step_len, 0.0))
    step_len >= 0 || throw(ArgumentError("control_inla's `step_len` must not be negative"))
    stencil = Int(option(:stencil, 5))
    interpolator = choice(:interpolator, option(:interpolator, :auto),
                          (:auto, :ccd, :gridsum, :gaussian, :ccdintegrate, :nearest, :linear, :quadratic,
                           Symbol("weighted.distance"), :weighted_distance))
    interpolator === Symbol("weighted.distance") && (interpolator = :weighted_distance)
    # R writes numint.maxfeval as.integer(), the tolerances to 7 digits
    maxfeval = option(:numint_maxfeval, 100000)
    maxfeval >= 0 || throw(ArgumentError("control_inla's `numint_maxfeval` must not be negative"))
    relerr, abserr = written(option(:numint_relerr, 1e-5)), written(option(:numint_abserr, 1e-6))
    relerr >= 0 && abserr >= 0 ||
        throw(ArgumentError("control_inla's `numint_relerr` and `numint_abserr` must not be negative"))
    force_diagonal = Bool(option(:force_diagonal, false))
    interpolator === :gridsum && !force_diagonal &&
        throw(ArgumentError("control_inla's interpolator `gridsum` requires `force_diagonal = true`, as in R-INLA"))
    b = option(:b_strategy, :keep)
    b isa Integer && !(b in (0, 1)) && throw(ArgumentError("control_inla's `b_strategy` is 0 or 1"))
    b_strategy = b isa Integer ? (b == 0 ? :skip : :keep) : choice(:b_strategy, b, (:keep, :skip))
    forward(name) = choice(name, option(name, :central), (:central, :forward)) === :forward
    δ = written(option(:constr_marginal_diagonal, sqrt(eps())))
    dz = written(option(:dz, 0.75))
    dz > 0 || throw(ArgumentError("control_inla's `dz` must be positive"))
    # R writes no negative diagonal (its program keeps 0); here that is an error.
    diagonal = option(:diagonal, 0.0)
    diagonal isa Real && diagonal >= 0 ||
        throw(ArgumentError("control_inla's `diagonal` must be a number, not negative"))
    return ControlINLA(; h = abs(written(option(:h, 0.005))), tolerance = tolerance, tolerance_f = tolerance_f,
                       tolerance_g = tolerance_g, tolerance_x = tolerance_x, tolerance_step = tolerance_step,
                       restart = max(0, Int(option(:restart, 0))), smart = smart,
                       use_directions = directions !== false,
                       directions = directions isa AbstractMatrix ? Matrix{Float64}(directions) : nothing,
                       forward_gradient = forward(:num_gradient), forward_hessian = forward(:num_hessian),
                       force_diagonal = force_diagonal, stupid_search = Bool(option(:stupid_search, true)),
                       stupid_search_max_iter = Int(option(:stupid_search_max_iter, 1000)),
                       stupid_search_factor = stupid_search_factor,
                       parallel_linesearch = Bool(option(:parallel_linesearch, false)),
                       step_factor = written(option(:step_factor, -0.1)),
                       stencil = stencil in (5, 7) ? stencil : 5, step_len = step_len, b_strategy = b_strategy,
                       compute_initial_values = Bool(option(:compute_initial_values, true)),
                       diagonal = written(diagonal), dz = dz,
                       interpolator = interpolator, numint_maxfeval = trunc(Int, maxfeval), numint_relerr = relerr,
                       numint_abserr = abserr,
                       hessian_correct_skewness_only = Bool(option(:hessian_correct_skewness_only, true)),
                       cpo_diff = max(0.0, written(option(:cpo_diff, 3.0))),
                       # R does not write a diagonal of zero: the program keeps √ε.
                       constr_marginal_diagonal = δ > 0 ? δ : GSL_SQRT_DBL_EPSILON,
                       reordering = control_reordering(option(:reordering, :auto)),
                       global_node_factor = written(option(:global_node_factor, 2.0)),
                       global_node_degree = Int(option(:global_node_degree, typemax(Int32))))
end

ControlINLA(::Nothing, ::Numerics) = ControlINLA()
ControlINLA(control::ControlINLA, ::Numerics) = control

"""
    fit_control(control_inla, cmin, numerics)

The [`ControlINLA`](@ref) of an [`inla`](@ref) fit and its `cmin`, which
`control_inla` may give instead of the keyword; under [`INLACompat`](@ref)
`cmin` as R writes it, to 7 significant digits.
"""
function fit_control(options::Union{Nothing, NamedTuple}, cmin::Real, numerics::Numerics)
    if options !== nothing && haskey(options, :cmin)
        (cmin == -Inf || cmin == options.cmin) ||
            throw(ArgumentError("cmin is given twice, as inla's keyword ($cmin) and in control_inla ($(options.cmin))"))
        cmin = options.cmin
        options = Base.structdiff(options, NamedTuple{(:cmin,)})
    end
    return (ControlINLA(options, numerics), numerics isa INLACompat ? ini_digits(Float64(cmin), 7) : Float64(cmin))
end

"""
    derivative_method(numerics, control)

The likelihoods' derivatives of the Newton iterations and the GCPO: under
[`INLACompat`](@ref) R-INLA's finite differences with `control`'s `stencil`
and `step_len` (or the stencil's default step, [`INLA_DEFAULT_STEP`](@ref),
`10⁻³`, for 5 points and `5·10⁻⁴` for 7, both times R-INLA's
[`INLA_STEP_SCALE`](@ref)); otherwise the numerics' own.
"""
derivative_method(numerics::Numerics, ::ControlINLA) = derivative_method(numerics)
function derivative_method(numerics::INLACompat, c::ControlINLA)
    step = c.step_len > 0 ? c.step_len : (c.stencil == 5 ? INLA_DEFAULT_STEP : INLA_STEP_SCALE * 5.0e-4)
    return FiniteDifferenceDerivatives(step, numerics, c.stencil)
end

# One of `choices` (case-insensitive), or an error; `unavailable` are R-INLA's
# choices that the package does not have.
function choice(name::Symbol, value, choices, unavailable = ())
    v = Symbol(lowercase(string(value)))
    names = join(choices, ", ")
    v in unavailable && throw(ArgumentError("control_inla's $name `$v` is not available; use one of $names"))
    v in choices || throw(ArgumentError("control_inla's $name must be one of $names, not $(repr(value))"))
    return v
end

# A reordering by name, R-INLA's code or qreordering's result.
function control_reordering(r)
    if r isa Integer
        k = findfirst(==(r), values(RINLA_REORDERINGS))
        k === nothing && throw(ArgumentError("control_inla's reordering has no code $r"))
        r = keys(RINLA_REORDERINGS)[k]
    end
    return reordering_name(r)
end

"""
    GMRFLibSettings(constr_marginal_diagonal, reordering, global_node_factor, global_node_degree)

GMRFLib's program-wide settings that R-INLA's `control.inla` sets for the
whole of a fit: the diagonal added to `A Q⁻¹ Aᵀ` under constraints, and the
reordering of the sparse factorisations (with its global nodes). The
[`INLACompat`](@ref) computations of a fit read them from the scoped value
`GMRFLIB_SETTINGS`, which [`inla`](@ref) sets from its `control_inla`
([`with_gmrflib_settings`](@ref)); the computations R-INLA's program makes
as it reads the model (`scale.model`'s, for example) keep the defaults, as
there.
"""
struct GMRFLibSettings
    constr_marginal_diagonal::Float64
    reordering::Symbol
    global_node_factor::Float64
    global_node_degree::Int
end

GMRFLibSettings(c::ControlINLA) =
    GMRFLibSettings(c.constr_marginal_diagonal, c.reordering, c.global_node_factor, c.global_node_degree)

const GMRFLIB_SETTINGS = Base.ScopedValues.ScopedValue(GMRFLibSettings(ControlINLA()))

"""
    with_gmrflib_settings(f, control, numerics)

`f()` with GMRFLib's settings from `control` ([`GMRFLibSettings`](@ref))
under [`INLACompat`](@ref).
"""
with_gmrflib_settings(f, control::ControlINLA, ::INLACompat) =
    Base.ScopedValues.with(f, GMRFLIB_SETTINGS => GMRFLibSettings(control))
with_gmrflib_settings(f, ::ControlINLA, ::Numerics) = f()

"""
    compat_reordering(U)

The elimination order of a factorisation of the graph of `U` in an
[`INLACompat`](@ref) fit: R-INLA's reordering under the current
[`GMRFLibSettings`](@ref) (METIS's with the global nodes last, or the
identity or its reverse).
"""
function compat_reordering(U::SparseMatrixCSC)
    s = GMRFLIB_SETTINGS[]
    n = size(U, 1)
    s.reordering === :identity && return collect(1:n)
    s.reordering === :reverseidentity && return collect(n:-1:1)
    return inla_reordering(U; global_node_factor = s.global_node_factor, global_node_degree = s.global_node_degree)
end
