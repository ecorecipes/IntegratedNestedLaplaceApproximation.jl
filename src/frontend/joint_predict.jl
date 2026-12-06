# Predictions of joint models for new subjects: INLAjoint's predict()
# (Rustand et al. 2024; RVKR sections 1.5.5, 2.3, 2.8 and 4.3), written from
# its documentation and compared with INLAjoint run as a black box
# (test/reference/R/joint_predict.R).

"""
    predict([rng,] model::JointModel, fit, newdata; horizon = nothing, times = nothing, ntimes = 50,
            from = 0, landmark = nothing, id = model.id, n = 400, n_random = 50, cif = false,
            scale = :predictor, residual = false, samples = false, probs = (0.025, 0.5, 0.975),
            rule = :trapezoid)

INLAjoint's `predict`: the markers' trajectories and the events' hazard,
survival and cumulative incidence functions of new subjects, given each
one's data in `newdata`, from a [`JointModel`](@ref) and its fit by
[`inla`](@ref). `newdata` has the columns of the model's data: each
subject's measurements (the markers' responses, `missing` where not
measured), its measurement times and its covariates, one row per
measurement; a subject without measurements (or with all responses
`missing`) is a scenario, whose predictions average over the random
effects' distribution. Rows are grouped by the column `id`, or each row is
a subject if `id` is `nothing` or not a column.

The predictions are summaries of draws:

1. `n` joint draws of the hyperparameters and the latent field from the
   fit's posterior ([`posterior_sample`](@ref)): the fixed effects, the
   random-walk baselines, the association scales, the random effects'
   covariance and the families' parameters;
2. for each, the posterior of each subject's random effects (the markers',
   and a frailty's, of a new group) given its measurements and its survival
   up to its landmark, approximated by the Gaussian at its mode (as INLA
   approximates the latent field), and `n_random` draws from it.

They stand for INLAjoint's `NsampleHY × NsampleFE` draws of the
population's parameters and its `NsampleRE` draws of the random effects
(20 × 20 and 50 by default): `n × n_random` draws in all, `n` for a model
without random effects. Unlike INLAjoint's, the random effects are drawn
given each draw of the fixed effects too, as the model's posterior has them
(see the guide's Predictions).

The times are `ntimes` equally spaced from `from` to `horizon`, or `times`
(without `horizon`), with each subject's `landmark` added: the time from
which it is at risk (INLAjoint's `Csurv`). By default the landmark is the
subject's last measurement time (`from` without measurements); the hazards
are 0 before it and the survival 1 up to it. A random-walk baseline's log
hazard is interpolated linearly between its cut-points, and constant beyond
the last; a parametric baseline's hazard is its family's. The survival of
each event is `S(t) = exp(-∫ h)`, from the landmark to `t`, and with
`cif = true` (competing risks) its cumulative incidence is `∫ h S̄`, with
`S̄` the survival from all events. Both integrals are sums over the times:
with `rule = :trapezoid`, the default, by the trapezoid rule,
`Σ (f(tⱼ₋₁) + f(tⱼ)) (tⱼ - tⱼ₋₁) / 2`, whose error falls as the square of
the spacing; with `rule = :right`, at the intervals' right ends,
`Σ f(tⱼ) (tⱼ - tⱼ₋₁)`, as INLAjoint sums them, whose error falls only as the
spacing (with 50 times, the two rules can differ by several percent). A fit
under [`INLACompat`](@ref) takes `rule = :right` by default.

The markers' predictions are their linear predictors (the true values, free
of measurement error), or with `scale = :response` their means (INLAjoint's
`inv.link`). With `residual = true` a Gaussian or log-normal marker's
measurement error is added (INLAjoint's `resErrLong`).

Returns a `NamedTuple` of `DataFrame`s with columns `id`, `time`, `outcome`
(the marker's response name, or the event's `S_1`, `S_2`, …) and the
summaries `mean`, `sd` and the quantiles `probs` (`q0.025`, …):
`longitudinal`, `hazard`, `survival` and, with `cif = true`, `cif`. With
`samples = true` each has a column `samples`, the draws, instead of the
summaries (e.g. to compute a multi-state model's transition probabilities
from its hazards).

```julia
fit = inla(model)
new = DataFrame(id = [1, 1, 1], time = [0.0, 1, 2], trt = 0, y = [1.2, 0.4, -0.3])
p = predict(model, fit, new; horizon = 6)
p.survival        # the survival from time 2, given the measurements
```

Not ported: INLAjoint's `newDataSurv` (the landmark serves), `FEonly`,
`set.samples`, `return.RE` and the experimental spline baselines.
"""
function StatsAPI.predict(rng::AbstractRNG, model::JointModel, fit::INLAResult, newdata;
                          horizon::Union{Nothing, Real} = nothing, times = nothing, ntimes::Integer = 50,
                          from::Real = 0, landmark = nothing, id = model.id, n::Integer = 400,
                          n_random::Integer = 50, cif::Bool = false, scale::Symbol = :predictor,
                          residual::Bool = false, samples::Bool = false, probs = (0.025, 0.5, 0.975),
                          rule::Symbol = default_rule(fit))
    scale in (:predictor, :response) || throw(ArgumentError("`scale` is :predictor or :response, not :$scale"))
    rule in (:trapezoid, :right) || throw(ArgumentError("`rule` is :trapezoid or :right, not :$rule"))
    horizon === nothing && times === nothing && throw(ArgumentError("give the `horizon` or the `times`"))
    times === nothing || isempty(times) && throw(ArgumentError("no `times`"))
    horizon = something(horizon, times === nothing ? nothing : maximum(times))
    horizon > from || throw(ArgumentError("the horizon $horizon is not after `from` = $from"))
    n >= 1 && n_random >= 1 || throw(ArgumentError("`n` and `n_random` must be positive"))
    grid = times === nothing ? collect(range(Float64(from), Float64(horizon); length = ntimes)) :
        sort!(unique(Float64.(collect(times))))
    table = Tables.columntable(newdata)
    layout = random_effect_layout(model)
    subjects = prediction_subjects(model, table, id === nothing ? nothing : Symbol(id), landmark, Float64(from),
                                   grid, layout)
    draws = posterior_sample(rng, fit, n)
    population = population_parameters(model, fit.compiled.model, draws, layout)
    nr = layout.q == 0 ? 1 : n_random
    results = [subject_draws(rng, model, s, population, layout, nr, cif, scale, residual, rule) for s in subjects]
    return prediction_tables(model, subjects, results, cif, samples, probs)
end

StatsAPI.predict(model::JointModel, fit::INLAResult, newdata; kwargs...) =
    StatsAPI.predict(Random.default_rng(), model, fit, newdata; kwargs...)

# The sums of predict's integrals over time: INLAjoint's under INLACompat
# (docs/src/design.md, "Two numerics"), the trapezoid rule otherwise.
default_rule(fit::INLAResult) = fit.theta.numerics isa INLACompat ? :right : :trapezoid

# ---------------------------------------------------------------------------
# A subject's random effects: the markers' effects, then the frailty.

function random_effect_layout(model::JointModel)
    parts = model.parts
    index = Dict{Tuple{Int, Int}, Int}()
    q = 0
    for (k, part) in enumerate(parts.markers), j in eachindex(part.effects)
        index[(k, j)] = (q += 1)
    end
    frailty = parts.frailty === nothing ? 0 : (q += 1)
    # Each group's term and the positions of its effects in the subject's vector.
    groups = Dict{String, Vector{Pair{Int, Int}}}()
    for ((k, j), (term, e)) in parts.effect_term
        push!(get!(groups, term, Pair{Int, Int}[]), e => index[(k, j)])
    end
    return (; q, index, frailty, groups)
end

# ---------------------------------------------------------------------------
# The subjects of `newdata`: their designs on the prediction times and in
# the likelihood of their random effects.

function prediction_subjects(model::JointModel, table, id, landmark, from, grid, layout)
    nrows = length(first(values(table)))
    groups = if id !== nothing && hasproperty(table, id)
        ids = getproperty(table, id)
        [v => findall(isequal(v), ids) for v in sort(unique(ids))]
    else
        [i => [i] for i in 1:nrows]
    end
    landmark isa AbstractVector && length(landmark) != length(groups) &&
        throw(DimensionMismatch("give one landmark per subject ($(length(groups)))"))
    return map(enumerate(groups)) do (i, (value, rows))
        sub = map(v -> collect(v)[rows], table)
        c = landmark === nothing ? last_measurement(model, sub, from) :
            Float64(landmark isa AbstractVector ? landmark[i] : landmark)
        t = from <= c <= grid[end] ? sort!(unique([grid; c])) : copy(grid)
        markers = [marker_design(model, k, sub, t) for k in eachindex(model.longitudinal)]
        events = [event_covariates(model, m, sub) for m in eachindex(model.survival)]
        subject = (; id = value, landmark = c, times = t, markers, events)
        conditioning = [survival_pieces(model, m, subject) for m in eachindex(model.survival)]
        return merge(subject, (; conditioning))
    end
end

# The last time a marker was measured, or `from`.
function last_measurement(model::JointModel, sub, from)
    time = model.time
    (time === nothing || !hasproperty(sub, time)) && return from
    measured = [any(L -> (y = response_column(L, sub); y !== nothing && !ismissing(y[r])), model.longitudinal)
                for r in eachindex(getproperty(sub, time))]
    any(measured) || return from
    return Float64(maximum(getproperty(sub, time)[measured]))
end

response_column(L::Longitudinal, sub) =
    hasproperty(sub, L.formula.lhs.sym) ? getproperty(sub, L.formula.lhs.sym) : nothing

# The covariates of `vars` (but time), constant within the subject.
function subject_covariates(sub, vars, time, what)
    pairs = Pair{Symbol, Any}[]
    for v in vars
        v === time && continue
        hasproperty(sub, v) || throw(ArgumentError("`$v`, a covariate of $what, is not in the new data"))
        x = getproperty(sub, v)
        all(isequal(x[1]), x) ||
            throw(ArgumentError("`$v`, a covariate of $what, varies within a subject; give one value per subject"))
        push!(pairs, v => x[1])
    end
    return pairs
end

# A marker's designs on the times `t` and its measurements (design,
# responses, auxiliary data).
function marker_design(model::JointModel, k::Int, sub, t)
    part = model.parts.markers[k]
    time = something(model.time, Symbol("(time)"))
    covariates = subject_covariates(sub, marker_variables(part), time, "marker $k")
    y = response_column(model.longitudinal[k], sub)
    observed = y === nothing ? Int[] : findall(!ismissing, y)
    rows = map(v -> v[observed], sub)
    no = length(observed)
    Xo = no == 0 ? zeros(0, length(part.names)) : joint_design(part.applied, rows)
    Zo = no == 0 ? zeros(0, length(part.effects)) : random_design(part, rows, no)
    response = no == 0 ? Float64[] : collect(y[observed])
    return merge(marker_on_times(part, time, t, covariates),
                 (; Xo, Zo, response, aux = marker_aux(part.likelihood, part, rows, no), covariates))
end

marker_variables(part) = unique([StatsModels.termvars(part.applied); [v for e in part.effects for v in e.vars]])

# A marker's fixed and random designs at the times `t`, with the subject's
# covariates, and their derivatives in time.
function marker_on_times(part, time::Symbol, t, covariates)
    nt = length(t)
    table = covariate_table(time, t, covariates)
    X = joint_design(part.applied, table)
    dX = time in marker_variables(part) ? time_derivative(part.applied, table, time) : zeros(nt, size(X, 2))
    dZ = isempty(part.effects) ? zeros(nt, 0) :
        reduce(hcat, [time in e.vars ? effect_derivative(e, table, time) : zeros(nt) for e in part.effects])
    return (; X, Z = random_design(part, table, nt), dX, dZ)
end

random_design(part, table, n) =
    isempty(part.effects) ? zeros(n, 0) : reduce(hcat, [effect_weights(e, table, n) for e in part.effects])

function marker_aux(ℓ, part, rows, n)
    N = part.Ntrials
    (n == 0 || N === nothing || !haskey(aux_defaults(ℓ), :Ntrials)) && return likelihood_aux(ℓ, n)
    return likelihood_aux(ℓ, n; Ntrials = N isa Real ? fill(Float64(N), n) : Float64.(getproperty(rows, Symbol(N))))
end

# The auxiliary data of `n` observations of a likelihood: `given`, and the
# likelihood's defaults for the others (E = 1, ...).
likelihood_aux(ℓ, n::Integer; given...) =
    (; (k => (haskey(given, k) ? given[k] : fill(v, n)) for (k, v) in pairs(aux_defaults(ℓ)))...)

# The columns of `time` at the times `t` and of the subject's covariates.
covariate_table(time::Symbol, t, covariates) =
    (; Pair{Symbol, Any}[time => t; [v => fill(x, length(t)) for (v, x) in covariates]]...)

# An event's fixed design for the subject (its covariates constant within it).
function event_covariates(model::JointModel, m::Int, sub)
    e = model.parts.events[m]
    covariates = subject_covariates(sub, StatsModels.termvars(e.applied), nothing, "event $m")
    return vec(event_design(e, covariate_table(Symbol("(one)"), [1.0], covariates)))
end

# ---------------------------------------------------------------------------
# The population's parameters in each posterior draw.

function population_parameters(model::JointModel, lgm, draws::PosteriorSamples, layout)
    parts = model.parts
    block = Dict(name => r for (name, r) in draws.blocks)
    term = Dict(t.name => i for (i, t) in enumerate(lgm.terms))
    nobs = length(lgm.observations)
    value(name, j) = draws.latent[only(block[name]), j]
    return map(1:length(draws)) do j
        full = component_theta(lgm, draws.theta[:, j])
        term_theta(name) = full[nobs + term[name]]
        function scale_of(name)
            t = lgm.terms[term[name]]
            return Float64(to_user(t.model.beta.transform, term_theta(name)[1]))
        end
        β_markers = [[value(joint_name(nm, "_L$k"), j) for nm in part.names] for (k, part) in enumerate(parts.markers)]
        β_events = [[value(joint_name(nm, "_S$m"), j) for nm in e.names] for (m, e) in enumerate(parts.events)]
        baselines = [model.survival[m].baseline in (:rw1, :rw2) ? draws.latent[block["baseline$m.hazard"], j] : nothing
                     for m in eachindex(model.survival)]
        # The association scales: (marker, event, kind) for the shared terms,
        # (marker, event, effect) for each shared random effect.
        scales = Dict{Tuple{Int, Int, Any}, Float64}()
        for k in axes(model.association, 1), m in axes(model.association, 2)
            a = model.association[k, m]
            for kind in association_kinds(a)
                scales[(k, m, kind)] = scale_of("$(kind)_L$(k)_S$m")
            end
            if a === :SRE_ind
                for (jj, e) in enumerate(parts.markers[k].effects)
                    scales[(k, m, jj)] = scale_of("SRE_$(e.name)_L$(k)_S$m")
                end
            end
        end
        # The prior precision of a subject's random effects.
        P = zeros(layout.q, layout.q)
        for (name, members) in layout.groups
            t = lgm.terms[term[name]]
            d = t.model isa IIDKD ? t.model.d : 1
            nsub = nlatent(t.model) ÷ d
            Q = precision(t.model, term_theta(name))
            for (e1, i1) in members, (e2, i2) in members
                P[i1, i2] = Q[(e1 - 1) * nsub + 1, (e2 - 1) * nsub + 1]
            end
        end
        frailty = zeros(length(model.survival))
        if parts.frailty !== nothing
            f = parts.frailty
            P[layout.frailty, layout.frailty] = precision(lgm.terms[term[f.term]].model, term_theta(f.term))[1, 1]
            frailty[f.event] = 1.0
            for (m, name) in f.shared
                frailty[m] = scale_of(name)
            end
        end
        θ_markers = [full[b] for b in parts.marker_likelihood]
        θ_events = [full[b] for b in parts.event_likelihood]
        (; β_markers, β_events, baselines, scales, P, frailty, θ_markers, θ_events)
    end
end

# ---------------------------------------------------------------------------
# A subject's draws.

# The linear predictor of event m's log hazard, `λ + G b`, at the times of
# the rows of `X`, `Z`, `dX`, `dZ` of each marker (`designs[k]`), with the
# baseline's log hazard `base` (a vector over those times).
function hazard_predictor(model::JointModel, m::Int, p, designs, xs, base, layout)
    nt = length(base)
    λ = base .+ dot(xs, p.β_events[m])
    G = zeros(nt, layout.q)
    for (k, d) in enumerate(designs)
        a = model.association[k, m]
        a === :none && continue
        β = p.β_markers[k]
        idx = [layout.index[(k, j)] for j in 1:size(d.Z, 2)]
        for kind in association_kinds(a)
            φ = p.scales[(k, m, kind)]
            if kind === :CV
                λ .+= φ .* (d.X * β)
                G[:, idx] .+= φ .* d.Z
            elseif kind === :CS
                λ .+= φ .* (d.dX * β)
                G[:, idx] .+= φ .* d.dZ
            else                            # :SRE, the random part
                G[:, idx] .+= φ .* d.Z
            end
        end
        if a === :SRE_ind
            for (j, i) in enumerate(idx)
                G[:, i] .+= p.scales[(k, m, j)]
            end
        end
    end
    layout.frailty > 0 && (G[:, layout.frailty] .+= p.frailty[m])
    return λ, G
end

# A random-walk baseline's log hazard at `t`: its values at the cut-points
# interpolated linearly, constant beyond them (INLAjoint's interpolation).
function interpolated_baseline(cutpoints, values, t)
    return map(t) do s
        s <= cutpoints[1] && return values[1]
        s >= cutpoints[end] && return values[end]
        k = searchsortedlast(cutpoints, s)
        w = (s - cutpoints[k]) / (cutpoints[k + 1] - cutpoints[k])
        return (1 - w) * values[k] + w * values[k + 1]
    end
end

# A parametric baseline's log hazard at `t` (the family's, at predictor 0:
# the families are proportional hazards).
function parametric_log_hazard(ℓ, θ, t)
    d = distribution(ℓ, 0.0, θ, aux_defaults(ℓ))
    return [logpdf(d, s) - logccdf(d, s) for s in t]
end

# The survival from 0 to the landmark c of event m, in the intervals of the
# event's expansion (as in the model's likelihood): their starts, ends and
# middles, the markers' designs at the middles, and their likelihood.
function survival_pieces(model::JointModel, m::Int, s)
    c = s.landmark
    c > 0 || return nothing
    cuts = model.cutpoints[m]
    pieces = if cuts === nothing          # a parametric baseline, without time-dependent associations
        [(0.0, c, c / 2)]
    else
        [[(cuts[i], min(c, cuts[i + 1]), (cuts[i] + cuts[i + 1]) / 2) for i in 1:(length(cuts) - 1) if c > cuts[i]];
         c > cuts[end] ? [(cuts[end], c, (cuts[end] + c) / 2)] : Tuple{Float64, Float64, Float64}[]]
    end
    middles = [mid for (_, _, mid) in pieces]
    time = something(model.time, Symbol("(time)"))
    designs = [marker_on_times(part, time, middles, s.markers[k].covariates)
               for (k, part) in enumerate(model.parts.markers)]
    exposure = [b - a for (a, b, _) in pieces]
    if model.survival[m].baseline in (:rw1, :rw2)
        ℓ = Likelihood(Poisson())
        return (; designs, rw = true, ℓ, y = zeros(length(pieces)), aux = likelihood_aux(ℓ, length(pieces); E = exposure))
    end
    ℓ = model.family[model.parts.event_likelihood[m]]
    y = [SurvivalTime(b, 0; truncation = a) for (a, b, _) in pieces]
    return (; designs, rw = false, ℓ, y, aux = likelihood_aux(ℓ, length(y)))
end

# The rows of the subject's random-effect likelihood in draw p: its
# measurements, and its survival up to the landmark.
function subject_rows(model::JointModel, s, p, layout)
    rows = Any[]
    for (k, d) in enumerate(s.markers)
        isempty(d.response) && continue
        A = zeros(length(d.response), layout.q)
        for j in 1:size(d.Zo, 2)
            A[:, layout.index[(k, j)]] .= d.Zo[:, j]
        end
        y = all(v -> v isa Real, d.response) ? Float64.(d.response) : d.response
        push!(rows, (; ℓ = model.parts.markers[k].likelihood, y, offset = d.Xo * p.β_markers[k], A,
                     θ = p.θ_markers[k], aux = d.aux))
    end
    for (m, piece) in enumerate(s.conditioning)
        piece === nothing && continue
        n = length(piece.y)
        base = piece.rw ? p.baselines[m][1:n] : zeros(n)
        λ, G = hazard_predictor(model, m, p, piece.designs, s.events[m], base, layout)
        push!(rows, (; piece.ℓ, piece.y, offset = λ, A = G, θ = piece.rw ? Float64[] : p.θ_events[m], piece.aux))
    end
    return rows
end

# The mode of the subject's random effects' posterior, and the precision of
# its Gaussian approximation there (Newton's method, with halved steps). It
# has converged when the gradient g is negligible in the metric of the
# precision Λ, √(gᵀΛ⁻¹g) ≤ 10⁻¹⁰ (the distance to the mode in posterior sds);
# a log density that is not finite, or no convergence in 100 iterations, is
# an error that names the subject.
function subject_posterior(rows, P::AbstractMatrix; subject = nothing)
    q = size(P, 1)
    function expand(b)
        value, g, H = -dot(b, P * b) / 2, -(P * b), -Matrix{Float64}(P)
        for r in rows
            f, d1, d2 = loglik_derivatives(r.ℓ, r.y, r.offset .+ r.A * b, r.θ, r.aux, ExactNumerics())
            value += sum(f)
            g .+= r.A' * d1
            H .+= r.A' * (d2 .* r.A)
        end
        return value, g, H
    end
    finite(value, g, H) = isfinite(value) && all(isfinite, g) && all(isfinite, H)
    failure(why) = error("the posterior of the random effects of subject $subject: $why")
    b = zeros(q)
    value, g, H = expand(b)
    finite(value, g, H) || failure("its log density or derivatives are not finite at b = 0")
    for _ in 1:100
        Λ = positive_definite(Symmetric(-H))
        δ = cholesky(Λ) \ g
        sqrt(max(dot(g, δ), 0.0)) <= 1e-10 && return b, Λ
        step = 1.0
        local trial
        while true
            trial = expand(b .+ step .* δ)
            (finite(trial...) && trial[1] >= value || step < 1e-10) && break
            step /= 2
        end
        finite(trial...) || failure("its log density or derivatives are not finite along the Newton step from b = $b")
        b .+= step .* δ
        value, g, H = trial
    end
    failure("Newton's method for its mode did not converge in 100 iterations (b = $b)")
end

# A precision made positive definite by the smallest ridge that does (none
# at the mode of a log-concave posterior).
function positive_definite(Λ::Symmetric)
    issuccess(cholesky(Λ; check = false)) && return Λ
    ridge = 1e-8 * max(1.0, maximum(abs, Λ))
    while !issuccess(cholesky(Symmetric(Λ + ridge * I); check = false))
        ridge *= 2
    end
    return Symmetric(Λ + ridge * I)
end

# The draws of one subject: its markers' predictors and its events'
# hazards on its times, `n × nr` columns.
function subject_draws(rng, model::JointModel, s, population, layout, nr, cif, scale, residual, rule)
    nt = length(s.times)
    K, M = length(model.longitudinal), length(model.survival)
    N = length(population) * nr
    markers = [Matrix{Float64}(undef, nt, N) for _ in 1:K]
    hazards = [Matrix{Float64}(undef, nt, N) for _ in 1:M]
    before = s.times .< s.landmark
    for (j, p) in enumerate(population)
        cols = ((j - 1) * nr + 1):(j * nr)
        B = zeros(layout.q, nr)
        if layout.q > 0
            b, Λ = subject_posterior(subject_rows(model, s, p, layout), p.P; subject = s.id)
            B .= b .+ (cholesky(Λ).U \ randn(rng, layout.q, nr))
        end
        for (k, d) in enumerate(s.markers)
            idx = [layout.index[(k, jj)] for jj in 1:size(d.Z, 2)]
            η = (d.X * p.β_markers[k]) .+ d.Z * B[idx, :]
            ℓ = model.parts.markers[k].likelihood
            θ = p.θ_markers[k]
            residual && add_residual!(rng, η, ℓ, θ)
            scale === :response && (η .= inverse_link.(Ref(ℓ), η, Ref(θ), Ref(aux_defaults(ℓ))))
            markers[k][:, cols] .= η
        end
        for m in 1:M
            S = model.survival[m]
            base = S.baseline in (:rw1, :rw2) ? interpolated_baseline(model.cutpoints[m], p.baselines[m], s.times) :
                parametric_log_hazard(model.family[model.parts.event_likelihood[m]], p.θ_events[m], s.times)
            λ, G = hazard_predictor(model, m, p, s.markers, s.events[m], base, layout)
            h = exp.(λ .+ G * B)
            h[before, :] .= 0.0
            hazards[m][:, cols] .= h
        end
    end
    survival = [cumulative_survival(s, H, rule) for H in hazards]
    incidence = cif ? cumulative_incidence(s, hazards, survival, rule) : nothing
    return (; markers, hazards, survival, incidence)
end

# A Gaussian or log-normal marker's measurement error, on the predictor's scale.
function add_residual!(rng, η, ℓ, θ)
    d = distribution(ℓ, 0.0, θ, aux_defaults(ℓ))
    (d isa Normal || d isa LogNormal) || return η
    η .+= d.σ .* randn(rng, size(η)...)
    return η
end

# The integral of the rows of f over the intervals (tⱼ₋₁, tⱼ] after the
# landmark: (fⱼ₋₁ + fⱼ)(tⱼ - tⱼ₋₁)/2 by the trapezoid rule, fⱼ(tⱼ - tⱼ₋₁) by
# INLAjoint's right ends. The landmark is one of the times, so an interval
# is either all before it or all after.
function cumulative_integral(s, f, rule)
    total = zeros(size(f))
    for i in 2:length(s.times)
        total[i, :] .= view(total, i - 1, :)
        s.times[i] > s.landmark || continue
        dt = s.times[i] - s.times[i - 1]
        if rule === :right
            total[i, :] .+= view(f, i, :) .* dt
        else
            total[i, :] .+= (view(f, i - 1, :) .+ view(f, i, :)) .* (dt / 2)
        end
    end
    return total
end

# exp(-∫ h) from the landmark.
cumulative_survival(s, H, rule) = exp.(.-cumulative_integral(s, H, rule))

# ∫ hₘ S̄ from the landmark, with S̄ the survival from all events.
function cumulative_incidence(s, hazards, survival, rule)
    overall = reduce((a, b) -> a .* b, survival)
    return [cumulative_integral(s, H .* overall, rule) for H in hazards]
end

# ---------------------------------------------------------------------------
# The tables.

function prediction_tables(model::JointModel, subjects, results, cif, samples, probs)
    marker_names = [String(L.formula.lhs.sym) for L in model.longitudinal]
    event_names = ["S_$m" for m in eachindex(model.survival)]
    function table(field, names)
        parts = DataFrame[]
        for (s, r) in zip(subjects, results)
            for (k, X) in enumerate(getfield(r, field))
                rows = DataFrame(id = fill(s.id, length(s.times)), time = s.times, outcome = names[k])
                push!(parts, samples ? hcat(rows, DataFrame(samples = [X[i, :] for i in axes(X, 1)])) :
                                       hcat(rows, draw_summary(X, probs)))
            end
        end
        return isempty(parts) ? DataFrame() : reduce(vcat, parts)
    end
    out = (longitudinal = table(:markers, marker_names), hazard = table(:hazards, event_names),
           survival = table(:survival, event_names))
    return cif ? merge(out, (cif = table(:incidence, event_names),)) : out
end

function draw_summary(X::AbstractMatrix, probs)
    df = DataFrame(mean = vec(mean(X; dims = 2)), sd = vec(std(X; dims = 2)))
    for q in probs
        df[!, "q$q"] = [quantile(row, q) for row in eachrow(X)]
    end
    return df
end
