# Joint models of longitudinal and time-to-event data, competing risks,
# multi-state and joint frailty models, as INLAjoint builds them
# (test/reference/R/joint_models.R). The builder's expanded model against
# INLAjoint's (joint(..., run = FALSE)): its data, responses and terms; and
# the fits against R-INLA's of INLAjoint's model, bit for bit under
# INLACompat, and ExactNumerics within JOINT_EXACT of R-INLA's posterior sds;
# their DIC and WAIC as INLAjoint reports them, or R-INLA's.
using DataFrames: DataFrame, nrow
using Random: Xoshiro
using IntegratedNestedLaplaceApproximation: compile, coxph_cutpoints, coxph_recurrent_rows, coxph_rows, r_sum,
    subject_posterior

# A golden's data frame: its numeric columns, with R's NA missing.
function joint_frame(columns)
    DataFrame([Symbol(k) => [x == "NA" ? missing : Float64(x) for x in v] for (k, v) in pairs(columns)])
end

# The column of a golden's expanded data, with R's NA missing.
joint_golden_column(v) = Union{Missing, Float64}[x == "NA" ? missing : Float64(x) for x in v]

joint_survival(t, e; truncation = nothing) =
    [SurvivalTime(ti, Int(ei); truncation = truncation === nothing ? 0.0 : truncation[i])
     for (i, (ti, ei)) in enumerate(zip(t, e))]

# The joint models of the goldens, built in Julia as R called INLAjoint.
const JOINT_CASES = (
    sre_ind = function (g)
        L, S = joint_frame(g.inputs.long), joint_frame(g.inputs.surv)
        S.event = joint_survival(S.eventTimes, S.eventIndic)
        JointModel(Longitudinal(@formula(Y ~ time * trt + (1 + time | id)), L), TimeToEvent(@formula(event ~ trt), S);
                   id = :id, time = :time, association = :SRE_ind)
    end,
    cv_cs = function (g)
        L, S = joint_frame(g.inputs.long), joint_frame(g.inputs.surv)
        S.event = joint_survival(S.eventTimes, S.eventIndic)
        JointModel(Longitudinal(@formula(Y ~ time * trt + (1 + time | id)), L),
                   TimeToEvent(@formula(event ~ trt), S; baseline = :rw2); id = :id, time = :time, association = :CV_CS,
                   intervals = 10)
    end,
    sre_weibull = function (g)
        L, S = joint_frame(g.inputs.long), joint_frame(g.inputs.surv)
        S.event = joint_survival(S.eventTimes, S.eventIndic)
        JointModel(Longitudinal(@formula(Y ~ time + trt + (1 + time | id)), L),
                   TimeToEvent(@formula(event ~ trt), S; baseline = :weibull); id = :id, time = :time,
                   association = :SRE, intervals = 8)
    end,
    multi = function (g)
        L, S = joint_frame(g.inputs.long), joint_frame(g.inputs.surv)
        S.event1 = joint_survival(S.eventTimes, S.eventIndic)
        S.event2 = joint_survival(S.eventTimes, S.eventIndic2)
        JointModel(Longitudinal(@formula(Y1 ~ time + trt + (1 | id)), L),
                   Longitudinal(@formula(Y2 ~ time + trt + (1 | id)), L; family = Poisson()),
                   TimeToEvent(@formula(event1 ~ 0), S), TimeToEvent(@formula(event2 ~ trt), S);
                   id = :id, time = :time, correlated_markers = true, association = [:CV :SRE_ind; :CV :none],
                   intervals = 8)
    end,
    competing = function (g)
        S = joint_frame(g.inputs.surv)
        S.event1 = joint_survival(S.eventTimes, S.eventIndic1)
        S.event2 = joint_survival(S.eventTimes, S.eventIndic2)
        JointModel(TimeToEvent(@formula(event1 ~ trt), S; baseline = :rw2),
                   TimeToEvent(@formula(event2 ~ trt), S; baseline = :rw2))
    end,
    illness_death = function (g)
        d1, d2, d3 = (joint_frame(d) for d in g.inputs.surv)
        d1.event = joint_survival(d1.eventTimes1, d1.eventIndic1)
        d2.event = joint_survival(d2.eventTimes2, d2.eventIndic2)
        d3.event = joint_survival(d3.eventTimes3, d3.eventIndic3; truncation = d3.eventStart3)
        # R's seq(0, 8, len = 21)
        JointModel((TimeToEvent(@formula(event ~ trt), d) for d in (d1, d2, d3))...;
                   cutpoints = coxph_cutpoints(8.0, 20))
    end,
    frailty = function (g)
        R, D = (joint_frame(d) for d in g.inputs.surv)
        R.event = joint_survival(R.eventTimes, R.eventIndic)
        D.event = joint_survival(D.eventTimes2, D.eventIndic2)
        JointModel(TimeToEvent(@formula(event ~ trt + (1 | id)), R; subject = :id), TimeToEvent(@formula(event ~ trt), D);
                   id = :id, frailty_association = true)
    end,
    two_part = function (g)
        L = joint_frame(g.inputs.long)
        JointModel(Longitudinal(@formula(B ~ time * trt + (1 | id)), L; family = Binomial()),
                   Longitudinal(@formula(Y ~ time * trt + (1 | id)), L; family = LogNormal);
                   id = :id, time = :time, correlated_markers = true)
    end)

# The f() terms of INLAjoint's formula, in order, and its fixed effects.
function golden_terms(built)
    labels = String.(built.term_labels)
    random = [match(r"^f\(([^,]+),", l).captures[1] for l in labels if startswith(l, "f(")]
    fixed = [l for l in labels if !startswith(l, "f(")]
    removed = something(get(built.control_fixed, Symbol("remove.names"), nothing), String[])
    return random, setdiff(fixed, String.(removed))
end

@testset "joint models: the Cox expansion's rows" begin
    # R-INLA's inla.get.poisson.data.1 and .2 (expand.dataframe.R), by hand.
    y = [SurvivalTime(2.5, 1), SurvivalTime(4.2, 1; truncation = 3.6), SurvivalTime(6.0, 0; truncation = 1.0),
         SurvivalTime(7.7, 1; truncation = 7.1)]
    r = coxph_rows(y, [0.0, 2, 4, 6, 8])
    @test r.subject == [1, 1, 2, 2, 3, 3, 3, 4]
    @test r.interval == [1, 2, 2, 3, 1, 2, 3, 4]
    @test r.E ≈ [2.0, 0.5, 0.4, 0.2, 1.0, 2.0, 2.0, 0.6]
    @test r.y == [0, 1, 0, 1, 0, 0, 0, 1]
    # Recurrent events: every interval of each subject, its events counted,
    # time at risk up to the subject's last time.
    visits = [SurvivalTime(1.0, 1), SurvivalTime(2.5, 0), SurvivalTime(3.0, 0), SurvivalTime(0.5, 1),
              SurvivalTime(1.5, 1), SurvivalTime(2.0, 1)]
    r = coxph_recurrent_rows(visits, [1, 1, 2, 3, 3, 3], [0.0, 1, 2, 3])
    @test r.subject == repeat(1:3; inner = 3) && r.interval == repeat(1:3, 3)
    @test r.E == [1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    @test r.y == [1, 0, 0, 0, 0, 0, 1, 2, 0]
end

@testset "joint models: the builder's checks" begin
    L = DataFrame(id = [1, 1, 2], time = [0.0, 1, 0], y = [1.0, 2, 3], x = [0.1, 0.2, 0.3])
    S = DataFrame(id = [1, 2], event = [SurvivalTime(2.0, 1), SurvivalTime(3.0, 0)])
    long = Longitudinal(@formula(y ~ time + (1 | id)), L)
    @test_throws ArgumentError TimeToEvent(@formula(event ~ 1), S; baseline = :gompertz)
    @test_throws ArgumentError JointModel(long, TimeToEvent(@formula(event ~ 1), S); id = :id, association = :CV)
    @test_throws DimensionMismatch JointModel(long, TimeToEvent(@formula(event ~ 1), S); id = :id, time = :time,
                                              association = [:CV, :CS])
    @test_throws ArgumentError JointModel(long, TimeToEvent(@formula(event ~ 1), S); id = :id, time = :time,
                                          association = :XY)
    # A covariate of the marker that varies within a subject and is not in the
    # event's data has no value at the shared times.
    @test_throws ArgumentError JointModel(Longitudinal(@formula(y ~ time + x + (1 | id)), L),
                                          TimeToEvent(@formula(event ~ 1), S); id = :id, time = :time,
                                          association = :CV, intervals = 2)
    # Nor has a covariate of the marker, constant within subjects, for a
    # subject without measurements, if the event's data lacks it.
    S3 = DataFrame(id = [1, 2, 3], event = [SurvivalTime(2.0, 1), SurvivalTime(3.0, 0), SurvivalTime(1.0, 1)])
    L3 = DataFrame(id = [1, 1, 2], time = [0.0, 1, 0], y = [1.0, 2, 3], z = [0.1, 0.1, 0.3])
    @test_throws ArgumentError JointModel(Longitudinal(@formula(y ~ time + z + (1 | id)), L3),
                                          TimeToEvent(@formula(event ~ 1), S3); id = :id, time = :time,
                                          association = :CV, intervals = 2)
    m = JointModel(long, TimeToEvent(@formula(event ~ 1), S); id = :id, time = :time, association = :CV, intervals = 2)
    @test size(m.association) == (1, 1) && m.cutpoints == [[0.0, 1.5, 3.0]]
    @test [t.name for t in m.random] == ["baseline1.hazard", "IDIntercept_L1", "uv1", "CV_L1_S1"]
    # Markers of other families: the classes of an ordinal marker come from
    # its responses, and a censored marker takes its family's survival version.
    rng = Xoshiro(20261204)
    n = 30
    O = DataFrame(id = repeat(1:n, inner = 4), time = repeat(0.0:3.0, n))
    b = randn(rng, n)
    O.grade = [clamp(round(Int, 2 + 0.3t + b[i] + 0.5randn(rng)), 1, 4) for (i, t) in zip(O.id, O.time)]
    O.level = [SurvivalTime(max(exp(1 + 0.2t + b[i]), 1.5), exp(1 + 0.2t + b[i]) > 1.5 ? 1 : 2) for (i, t) in zip(O.id, O.time)]
    ordinal = JointModel(Longitudinal(@formula(grade ~ 0 + time + (1 | id)), O; family = CumulativeOrdinal); id = :id)
    @test only(ordinal.family).family.classes == 4
    fit = inla(ordinal)
    @test nrow(fit.summary_hyperpar) == 4 && fit.summary_fixed.name == ["time_L1"]
    censored = JointModel(Longitudinal(@formula(level ~ time + (1 | id)), O; family = LogNormal); id = :id)
    @test IntegratedNestedLaplaceApproximation.family_name(only(censored.family).family) == "lognormalsurv"
end

# A subject's random effects in predictions: Newton's method converges by
# the gradient, and where the log density is not finite, the error names the
# subject (before, NaN effects came back silently).
@testset "joint models: a subject's random effects, converged or an error" begin
    INLA = IntegratedNestedLaplaceApproximation
    row(y) = (ℓ = Likelihood(Poisson), y = [y], offset = [0.0], A = ones(1, 1), θ = Float64[], aux = (E = [1.0],))
    b, Λ = INLA.subject_posterior([row(3.0)], fill(1.0, 1, 1); subject = 7)
    @test abs(3 - exp(b[1]) - b[1]) < 1e-9 && Λ[1, 1] ≈ exp(b[1]) + 1
    @test_throws r"subject 7" INLA.subject_posterior([row(NaN)], fill(1.0, 1, 1); subject = 7)
end

# ExactNumerics' Newton iterations stop at the rounding floor of the joint
# model's ill-conditioned precision (rounding_floor): along the current
# slope's scale, 1.5 from R-INLA's mode, they otherwise end in the damped
# recovery, 1942 below R-INLA's log π̃.
@testset "joint models: ExactNumerics' Newton iterations at the rounding floor" begin
    g = load_golden("joint_cv_cs")
    model = JOINT_CASES[:cv_cs](g)
    θ = gvec(g.output.mode.theta)
    θ[7] += 1.5
    options = (random = model.random, family = model.family, E = model.E, control_fixed = model.control_fixed)
    lp(numerics) = IntegratedNestedLaplaceApproximation.laplace(compile(model.formula, model.data; options...,
                                                                        numerics).model, θ; numerics, cmin = 0.0)
    exact, compat = lp(ExactNumerics()), lp(INLACompat())
    @test exact.log_posterior ≈ compat.log_posterior atol = 1e-3
end

# ExactNumerics against R-INLA, in R-INLA's posterior sds: the fixed effects,
# the hyperparameters on their internal scale, and the terms but the copies
# (whose nodes, coupled with precision 10⁸, R-INLA tabulates with sd 0 in
# places). The largest gaps measured (2026-12-04): fixed effects 0.12, θ 0.86
# and terms 0.59, all in `multi`, whose baselines' precisions are flat; 0.05,
# 0.23 and 0.12 in the others.
const JOINT_EXACT = (fixed = 0.4, theta = 0.75, terms = 0.4)
const JOINT_EXACT_FLAT = Dict(:multi => (fixed = 0.4, theta = 2.6, terms = 1.8))

# Predictions of scenarios (survival models without measurements) against
# INLAjoint's predict() (two runs with different seeds,
# test/reference/R/joint_predict.R), both from 400 draws of the population's
# parameters (and 50 of each draw's frailty): the times the same, the rows
# without spread (hazards 0 before the landmark, survival 1 up to it) equal,
# and each mean and median within JOINT_PREDICT_TOL of the runs' mean, in
# their posterior sds (the runs differ by up to about 0.2 sd). Their tails
# differ near the ends of the follow-up, where the random walks are flat:
# INLAjoint draws the baselines otherwise than R-INLA's posterior sampler.
# INLAjoint also leaves out the covariates of the second and later events
# (competing risks, illness-death) or applies the second's to the first (the
# joint frailty model), so the rows compared are the untreated scenario's
# (id 1), and the first event's hazard and survival in the others but the
# frailty model's. Both sum the survival and the cumulative incidences at
# the intervals' right ends (`rule = :right`).
const JOINT_PREDICTIONS = (:competing, :illness_death, :frailty)
const JOINT_PREDICT_TOL = 0.3

function joint_predictions_check(model, fit, name)
    g = load_golden("joint_predict_$name")
    newdata = DataFrame([Symbol(k) => gvec(v) for (k, v) in pairs(g.inputs.newdata)])
    options = g.inputs.options
    cif = haskey(options, :CIF) && only(options.CIF)
    p = predict(Xoshiro(20261204), model, fit, newdata; horizon = only(options.horizon), cif, id = :id, rule = :right)
    @test isempty(p.longitudinal)
    runs = g.output.runs
    tables = Any[(p.hazard, "Haz_"), (p.survival, "Surv_")]
    cif && push!(tables, (p.cif, "CIF_"))
    for (ours, prefix) in tables
        theirs = [r.PredS for r in runs]
        # INLAjoint names the times' column after the model's time variable.
        time = only(k for k in keys(theirs[1]) if !(String(k) in ("id", "Outcome")) &&
                                                   !occursin(r"^(Haz_|Surv_|CIF_)", String(k)))
        rows = Dict((string(Int(i)), o, round(t; digits = 9)) => r
                    for (r, (i, o, t)) in enumerate(zip(ours.id, ours.outcome, ours.time)))
        index = [rows[(string(i), String(o), round(Float64(t); digits = 9))]
                 for (i, o, t) in zip(theirs[1].id, theirs[1].Outcome, getproperty(theirs[1], time))]
        @test sort(index) == 1:nrow(ours)
        compared = [i == "1" || (o == "S_1" && prefix != "CIF_" && name != :frailty)
                    for (i, o) in zip(theirs[1].id, theirs[1].Outcome)]
        column(r, c) = gvec(getproperty(r, Symbol(prefix * c)))[compared]
        index = index[compared]
        # INLAjoint gives the survival's sd before the landmark as 1.
        exact = (column(theirs[1], "Mean") .== column(theirs[2], "Mean")) .&
                (column(theirs[1], "quant0.025") .== column(theirs[1], "quant0.975"))
        @test ours.mean[index][exact] ≈ column(theirs[1], "Mean")[exact] atol = 1e-12
        sd = ((column(theirs[1], "Sd") .+ column(theirs[2], "Sd")) ./ 2)[.!exact]
        for (c, ourc) in (("Mean", "mean"), ("quant0.5", "q0.5"))
            middle = ((column(theirs[1], c) .+ column(theirs[2], c)) ./ 2)[.!exact]
            gap = maximum(abs.(ours[index, ourc][.!exact] .- middle) ./ sd; init = 0.0)
            @test gap < JOINT_PREDICT_TOL
        end
    end
end

# A new subject's predictions against the model's own posterior for it: the
# model fitted again with the subject in its data (its measurements, its
# survival to the landmark, and missing responses at the prediction times),
# whose linear predictors at those times are the posterior of the markers
# there. They differ by the subject's weight in the population's parameters,
# by the Gaussian approximation of its random effects' posterior, and by
# Monte Carlo error: means within JOINT_AUGMENTED_TOL.mean of the sds, and
# sds within JOINT_AUGMENTED_TOL.sd relatively. The times avoid the middles
# of the expansions' intervals (the pseudo-observations' times).
const JOINT_AUGMENTED = (
    cv_cs = (horizon = 6, landmark = 4.0, survival = (eventTimes = 4.0, eventIndic = 0.0),
             new = (time = [0.0, 1, 2, 3, 4], trt = 1.0, Y = [2.2, 2.0, 1.9, 1.5, 1.6])),
    sre_weibull = (horizon = 5, landmark = 4.0, survival = (eventTimes = 4.0, eventIndic = 0.0),
                   new = (time = [0.0, 1, 2, 3, 4], trt = 1.0, Y = [2.2, 2.0, 1.9, 1.5, 1.6])),
    multi = (horizon = 5, landmark = 3.0, survival = (eventTimes = 3.0, eventIndic = 0.0, eventIndic2 = 0.0),
             new = (time = [0.0, 1, 2, 3], trt = 0.0, Y1 = [1.2, 0.8, 0.9, 0.3], Y2 = [2.0, 1, 3, 2])))
const JOINT_AUGMENTED_TIMES = [0.1, 1.3, 2.7, 4.6]
const JOINT_AUGMENTED_TOL = (mean = 0.15, sd = 0.06)

# A golden's data with rows added (missing values as R's "NA").
function joint_augmented_columns(columns, rows::DataFrame)
    frame = vcat(joint_frame(columns), rows; cols = :union)
    return Dict(String(k) => [ismissing(x) ? "NA" : x for x in frame[!, k]] for k in names(frame))
end

function joint_augmented_check(model, fit, name, g)
    case = getproperty(JOINT_AUGMENTED, name)
    id = 1000.0
    new = DataFrame(; id = fill(id, length(case.new.time)), case.new...)
    p = predict(Xoshiro(20261205), model, fit, new; horizon = case.horizon, times = JOINT_AUGMENTED_TIMES)
    # By default the landmark is the last measurement, added to the times.
    @test case.landmark in p.hazard.time && all(iszero, p.hazard.mean[p.hazard.time .< case.landmark])
    responses = [L.formula.lhs.sym for L in model.longitudinal]
    missing_rows = DataFrame(; id = id, time = JOINT_AUGMENTED_TIMES, trt = case.new.trt,
                             (r => missing for r in responses)...)
    inputs = (long = joint_augmented_columns(g.inputs.long, vcat(missing_rows, new)),
              surv = joint_augmented_columns(g.inputs.surv, DataFrame(; id, trt = case.new.trt, case.survival...)))
    augmented = JOINT_CASES[name]((; inputs))
    @test augmented.cutpoints == model.cutpoints
    r = inla(augmented)
    for (k, response) in enumerate(responses)
        rows = [findfirst(isequal(t), augmented.data[Symbol("time_L$k")]) for t in JOINT_AUGMENTED_TIMES]
        ours = p.longitudinal[p.longitudinal.outcome .== String(response), :]
        ours = ours[[findfirst(==(t), ours.time) for t in JOINT_AUGMENTED_TIMES], :]
        posterior = r.summary_linear_predictor[rows, :]
        @test maximum(abs.(ours.mean .- posterior.mean) ./ posterior.sd) < JOINT_AUGMENTED_TOL.mean
        @test maximum(abs.(ours.sd ./ posterior.sd .- 1)) < JOINT_AUGMENTED_TOL.sd
    end
end

# DIC and WAIC against R-INLA's from the golden: bit for bit with the
# companion on the reference platform, to rounding elsewhere (golden.jl), and
# within `tol` in the standalone run.
joint_criteria_agree(ours, theirs, what; tol) =
    standalone_run() ? parity_close(ours, theirs; tol, what) : platform_equal(ours, theirs; exact = isequal)

# The standalone run's tolerance for a model's criteria (absolute): three
# times the largest gaps measured on the reference platform (2026-12-05),
# 0.58 (the deviance of the mean of `cv_cs`), and 1.02 in `multi`, whose
# baselines' precisions are flat. Elsewhere the fits' last bits differ, and
# with them where BFGS stops on these flat posteriors (`cv_cs`'s θ̂ is 0.12
# internal sds from R-INLA's on two of Linux's CPUs, 0.08 elsewhere);
# R-INLA's totals over the pseudo-observations of precision e¹² (the mean
# deviance, the deviance of the mean, and their saturated forms) follow θ̂
# most. Their gaps on GitHub's runners (2026-12-07; Linux and Windows on AMD
# EPYC 7763 and 9V74, Linux on a 9V45): `cv_cs` 0.38 to 1.91 (the deviance
# of the mean, Linux on the 7763 and the 9V74), `multi` 0.96 to 1.23; three
# times the largest.
joint_criteria_tolerance(name) = name === :multi ? 3.1 + platform_tol(0.6) : 1.8 + platform_tol(4.0)

# A golden's criterion (of its `dic` or `waic`) by the package's name, and
# the package's local values with `missing` as NaN, as the goldens have R's NA.
joint_golden_criterion(part, name) = part[Symbol(replace(String(name), "_" => "."))]
joint_local_values(v) = Float64[ismissing(x) ? NaN : x for x in v]

# The models whose associations add pseudo-observations: the current value
# and slope, and the shared random effects along time (SRE).
const JOINT_PSEUDO_OBSERVATIONS = (:cv_cs, :sre_weibull, :multi)

# DIC and WAIC as INLAjoint reports them, by default (`criteria = :data`;
# INLAjoint 26.6.2's joint.run, run as a black box): where the associations
# add pseudo-observations, the totals are R's sums of R-INLA's local values
# over the markers' and the events' observations, and the
# pseudo-observations' local values are 0; the other fields, and the
# criteria of a model without pseudo-observations, are R-INLA's.
function joint_criteria_check(model, r, o; tol)
    # (R-INLA's family is NA for rows of missing responses, whose criteria are NA.)
    data = [model.parts.marker_likelihood; model.parts.event_likelihood]
    observed = [isnan(f) || Int(f) in data for f in gvec(o.dic.family)]
    pseudo = !all(observed)
    for (ours, theirs, total) in ((r.dic, o.dic, :dic), (r.waic, o.waic, :waic))
        for (t, l) in ((total, Symbol("local_$total")), (:p_eff, :local_p_eff))
            raw = gvec(joint_golden_criterion(theirs, l))
            expected = pseudo ? [keep || isnan(x) ? x : 0.0 for (x, keep) in zip(raw, observed)] : raw
            @test joint_criteria_agree(joint_local_values(getproperty(ours, l)), expected, "$total $l"; tol)
            expected = pseudo ? r_sum(x for (x, keep) in zip(raw, observed) if keep && !isnan(x)) :
                gscalar(joint_golden_criterion(theirs, t))
            @test joint_criteria_agree(getproperty(ours, t), expected, "$total $t"; tol)
        end
    end
    for k in (:mean_deviance, :deviance_mean, :dic_sat, :mean_deviance_sat, :deviance_mean_sat)
        @test joint_criteria_agree(getproperty(r.dic, k), gscalar(joint_golden_criterion(o.dic, k)), "dic $k"; tol)
    end
    return pseudo
end

@testset "joint models: $name" for name in keys(JOINT_CASES)
    g = load_golden("joint_$name")
    o, built = g.output, g.inputs.built
    model = JOINT_CASES[name](g)

    # The expanded model: INLAjoint's terms in its order, and every column
    # that the model uses, value for value (weights where their IDs are).
    random, fixed = golden_terms(built)
    @test [t.name for t in model.random] == random
    @test [string(t) for t in model.formula.rhs[2:end]] == fixed
    columns = keys(model.data)
    used = Set{Symbol}([Symbol.(fixed); [t.column for t in model.random];
                        [t.weights for t in model.random if t.weights isa Symbol]])
    for name in used
        @test name in columns
        haskey(built.columns, name) || (@test false; continue)
        ours, theirs = model.data[name], joint_golden_column(built.columns[name])
        if startswith(String(name), "W")
            id = Symbol("ID" * String(name)[2:end])
            rows = findall(!ismissing, model.data[id])
            @test isequal(ours[rows], theirs[rows])
        else
            @test isequal(ours, theirs)
        end
    end
    # The responses of each likelihood, and E where R-INLA's is given.
    Y = model.data.Yjoint
    @test size(Y, 2) == length(built.family) == length(model.family)
    for (j, y) in enumerate(built.response)
        if y isa AbstractDict
            ours = Y[:, j]
            rows = findall(v -> v isa SurvivalTime, ours)
            event = gvec(y[:event])
            @test rows == findall(!isnan, gvec(y[:time]))
            @test [v.event for v in ours[rows]] == event[rows]
            @test [v.event == 1 ? v.time : v.lower for v in ours[rows]] ==
                  [e == 1 ? t : l for (t, l, e) in zip(gvec(y[:time])[rows], gvec(y[:lower])[rows], event[rows])]
            @test [v.truncation for v in ours[rows]] == gvec(y[:truncation])[rows]
        else
            @test isequal(Union{Missing, Float64}[ismissing(v) ? missing : Float64(v) for v in Y[:, j]],
                          joint_golden_column(y))
        end
    end
    if built.E !== nothing && model.E !== nothing
        E = joint_golden_column(built.E)
        rows = findall(!ismissing, E)
        @test model.E[rows] == E[rows]
    end
    # The baselines' cut-points.
    for (m, c) in enumerate(model.cutpoints)
        key = Symbol("baseline$m.hazard.values")
        haskey(built.values, key) && @test c == gvec(built.values[key])
    end

    r = inla(model; numerics = INLACompat())
    # Without the companion, the copies' nodes are left out: coupled with
    # precision 10⁸, some of their marginals are degenerate (R-INLA tabulates
    # them with sd 0), and the MIT fallbacks' differ from them by up to 10⁸ in
    # kld.
    copies = Set(t.name for t in model.random if t.model isa Copy)
    compared = standalone_run() ?
        (; r.summary_fixed, summary_random = Dict(k => v for (k, v) in r.summary_random if !(k in copies)),
         r.summary_hyperpar, r.internal_summary_hyperpar, r.theta, r.mlik) : r
    test_bit_for_bit(compared, o; name = "joint_$name")
    @test joint_criteria_check(model, r, o; tol = joint_criteria_tolerance(name)) == (name in JOINT_PSEUDO_OBSERVATIONS)
    @test r.summary_hyperpar.name == String.(o.summary_hyperpar.rownames)
    @test parity_close(r.selection.mean, gvec(o.selection.mean);
                       tol = get(standalone_tolerances("joint_$name"), :summary, STANDALONE_FIT.summary),
                       scale = sqrt.(diag(r.selection.covariance)), what = "selection mean")
    e = inla(model)
    tol = get(JOINT_EXACT_FLAT, name, JOINT_EXACT)
    @test table_gaps(e.summary_fixed, o.summary_fixed).gap < tol.fixed
    @test table_gaps(e.internal_summary_hyperpar, o.internal_summary_hyperpar).gap < tol.theta
    for (term, df) in e.summary_random
        term in copies || @test table_gaps(df, o.summary_random[Symbol(term)]).gap < tol.terms
    end
    name in JOINT_PREDICTIONS && joint_predictions_check(model, e, name)
    haskey(JOINT_AUGMENTED, name) && joint_augmented_check(model, e, name, g)
end

# R-INLA's DIC and WAIC with `criteria = :all`: over the pseudo-observations
# too.
@testset "joint models: R-INLA's DIC and WAIC" begin
    g = load_golden("joint_cv_cs")
    o = g.output
    model = JOINT_CASES[:cv_cs](g)
    r = inla(model; numerics = INLACompat(), criteria = :all)
    tol = joint_criteria_tolerance(:cv_cs)
    for (ours, theirs, total) in ((r.dic, o.dic, :dic), (r.waic, o.waic, :waic))
        for (t, l) in ((total, Symbol("local_$total")), (:p_eff, :local_p_eff))
            @test joint_criteria_agree(getproperty(ours, t), gscalar(joint_golden_criterion(theirs, t)),
                                       "R-INLA's $total $t"; tol)
            @test joint_criteria_agree(joint_local_values(getproperty(ours, l)),
                                       gvec(joint_golden_criterion(theirs, l)), "R-INLA's $total $l"; tol)
        end
    end
    @test_throws ArgumentError inla(model; criteria = :observed)
end

# refit keeps a JointModel's criteria, or takes `criteria`: a plain refit is
# the fit again, with INLAjoint's criteria or R-INLA's, the same local values
# on the markers' and the events' observations, and INLAjoint's totals R's
# sums of them; a refit from the fit's mode keeps INLAjoint's.
@testset "joint models: refit keeps the criteria" begin
    g = load_golden("joint_sre_weibull")
    model = JOINT_CASES[:sre_weibull](g)
    r = inla(model; numerics = INLACompat())
    raw = refit(r; plain = true, criteria = :all)
    again = refit(raw; plain = true)
    tighter = refit(r)
    @test r.args.joint.model === model
    @test [f.args.joint.criteria for f in (r, raw, again, tighter)] == [:data, :all, :all, :data]
    @test isequal(again.dic, raw.dic) && isequal(again.waic, raw.waic)
    likelihoods = [model.parts.marker_likelihood; model.parts.event_likelihood]
    observed = [!ismissing(f) && f in likelihoods for f in raw.dic.family]
    @test !all(observed)
    zero_or_missing(v) = all(x -> ismissing(x) || iszero(x), v)
    for (part, l) in ((:dic, :local_dic), (:waic, :local_waic))
        data, all_rows, from_mode = (getproperty(getproperty(f, part), l) for f in (r, raw, tighter))
        @test isequal(data[observed], all_rows[observed])
        @test zero_or_missing(data[.!observed]) && !zero_or_missing(all_rows[.!observed])
        @test getproperty(getproperty(r, part), part) == r_sum(skipmissing(all_rows[observed]))
        @test zero_or_missing(from_mode[.!observed])
        @test getproperty(getproperty(tighter, part), part) == r_sum(skipmissing(from_mode[observed]))
    end
    @test_throws ArgumentError refit(r; criteria = :observed)
end

# The deterministic parts of the predictions, from the draws themselves: the
# hazards from each posterior draw's baselines (interpolated linearly in the
# log between the cut-points, constant beyond the last) and fixed effects,
# the survival and the cumulative incidences by the trapezoid rule over the
# times, or by INLAjoint's sums at the intervals' right ends (`rule =
# :right`, the default under INLACompat); and the errors.
@testset "joint models: predictions' hazards, survival and cumulative incidences" begin
    g = load_golden("joint_competing")
    model = JOINT_CASES[:competing](g)
    fit = inla(model)
    new = DataFrame(id = [1, 2], trt = [0.0, 1.0])
    n = 30
    draws = posterior_sample(Xoshiro(7), fit, n)
    t = collect(range(0, 5; length = 26))
    # The times without the horizon, or the horizon and their number.
    p = predict(Xoshiro(7), model, fit, new; times = t, n, cif = true, samples = true, id = :id)
    right = predict(Xoshiro(7), model, fit, new; horizon = 5, ntimes = 26, n, cif = true, samples = true, id = :id,
                    rule = :right)
    cuts = model.cutpoints[1]
    function log_baseline(nodes, s)
        s >= cuts[end] && return nodes[end]
        k = findlast(c -> c <= s, cuts)
        return nodes[k] + (s - cuts[k]) / (cuts[k + 1] - cuts[k]) * (nodes[k + 1] - nodes[k])
    end
    trapezoid(f) = cumsum([zeros(1, n); (f[1:(end - 1), :] .+ f[2:end, :]) ./ 2 .* diff(t)]; dims = 1)
    right_ends(f) = cumsum([zeros(1, n); f[2:end, :] .* diff(t)]; dims = 1)
    for (i, trt) in enumerate(new.trt)
        H = map(1:2) do m
            nodes = draws["baseline$m.hazard"]
            β = draws["trt_S$m"]
            [exp(log_baseline(nodes[:, j], s) + β[1, j] * trt) for s in t, j in 1:n]
        end
        rows(df, m) = findall((df.id .== i) .& (df.outcome .== "S_$m"))
        for (q, integral) in ((p, trapezoid), (right, right_ends))
            S = [exp.(-integral(H[m])) for m in 1:2]
            for m in 1:2
                @test reduce(hcat, q.hazard.samples[rows(q.hazard, m)])' ≈ H[m] rtol = 1e-12
                @test reduce(hcat, q.survival.samples[rows(q.survival, m)])' ≈ S[m] rtol = 1e-12
                @test reduce(hcat, q.cif.samples[rows(q.cif, m)])' ≈ integral(H[m] .* S[1] .* S[2]) rtol = 1e-12
            end
        end
    end
    @test isempty(p.longitudinal)
    c = inla(model; numerics = INLACompat())
    compat(; kwargs...) = predict(Xoshiro(7), model, c, new; times = t, n, cif = true, samples = true, id = :id,
                                  kwargs...).cif.samples
    @test compat() == compat(rule = :right) != compat(rule = :trapezoid)
    @test_throws ArgumentError predict(model, fit, new; horizon = 5, scale = :mean)
    @test_throws ArgumentError predict(model, fit, new; horizon = 0)
    @test_throws ArgumentError predict(model, fit, new)
    @test_throws ArgumentError predict(model, fit, new; times = Float64[])
    @test_throws ArgumentError predict(model, fit, new; horizon = 5, rule = :left)
end

# The posterior of a subject's random effects is Gaussian for a Gaussian
# marker: its mode and precision exactly.
@testset "joint models: a subject's random effects given its measurements" begin
    P = [2.0 0.5; 0.5 1.0]
    A = [1.0 0.0; 1.0 1.0; 1.0 2.0]
    y, offset, τ = [1.0, 0.2, -0.5], [0.3, 0.1, -0.1], 4.0
    ℓ = Likelihood(Normal; precision = (initial = log(τ), fixed = true))
    b, Λ = subject_posterior([(; ℓ, y, offset, A, θ = [log(τ)], aux = (scale = ones(3),))], P)
    @test Λ ≈ P + τ * A' * A rtol = 1e-12
    @test b ≈ (P + τ * A' * A) \ (τ * A' * (y - offset)) rtol = 1e-10
end
