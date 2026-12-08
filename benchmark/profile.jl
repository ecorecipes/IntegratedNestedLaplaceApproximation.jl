# Where a fit's time goes in IntegratedNestedLaplaceApproximation.jl: a
# sampling profile of one warm fit, each sample assigned to the stage of the
# fit it falls in, and the functions with the most samples of their own.
#
#   julia --project=benchmark benchmark/profile.jl <numerics> <model> [delay]
#
# numerics is default or compat (as run_julia.jl); delay the sampling
# interval in seconds (default 0.005). The stages, each sample counted in the
# first whose function is on its stack (tasks of `Threads.@threads` loops
# included, whose stacks start at the loop's body):
#
#   VB correction       the VB correction of the latent means (`vb_mean_correction`,
#                       INLACompat's `compat_vb_mean`)
#   latent marginals    the rest of the latent marginals at the integration
#                       design's points (`latent_configuration`)
#   summaries           the summary tables: the divergences of their `kld`
#                       columns (`symmetric_kld`), the modes (`maximise`), the
#                       quantiles (`solve_cdf`), and the rest (`summary_table`,
#                       `summarise`)
#   θ posterior         the hyperparameters' posterior: its mode, Hessian and
#                       design, with a Laplace approximation at each point
#                       (`theta_posterior`)
#   compile             the model from the formula and the data (`compile`)
#   other               the rest (of `inla`, or of `lgcp`)
#
# The flat profile goes to results/logs/profile_<numerics>_<model>_flat.txt.
const NUMERICS_NAME, MODEL = ARGS[1], ARGS[2]
const DELAY = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 0.005
@eval using IntegratedNestedLaplaceApproximation
NUMERICS_NAME == "compat" && @eval using INLACompatGPL
using Profile, Printf
include(joinpath(@__DIR__, "models.jl"))

numerics = NUMERICS_NAME == "compat" ? INLACompat() : ExactNumerics()
setup = MODELS[MODEL](numerics)
setup.fit()                                     # compiles
GC.gc()
stats = @timed setup.fit()
Profile.init(n = 10^8, delay = DELAY)
Profile.clear()
@profile setup.fit()

# A frame's function, also for a keyword-argument body (var"#name#12") or a
# closure (var"#name##0").
function frame_name(frame)
    s = string(frame.func)
    m = match(r"^#+([A-Za-z_][\w!]*)#", s)
    return m === nothing ? s : m[1]
end
const STAGES = ["VB correction" => ("vb_mean_correction", "compat_vb_mean"),
                "latent marginals" => ("latent_configuration",),
                "summaries: kld" => ("symmetric_kld",), "summaries: mode" => ("maximise",),
                "summaries: quantiles" => ("solve_cdf",), "summaries: other" => ("summary_table", "summarise"),
                "θ posterior" => ("theta_posterior",), "compile" => ("compile",)]

frames = Dict{UInt, Vector{Base.StackTraces.StackFrame}}()
lookup(ip) = get!(() -> Profile.lookup(ip), frames, ip)
counts = Dict{String, Int}(first(s) => 0 for s in STAGES)
counts["other"] = 0
self_counts = Dict{String, Int}()
samples = 0
sample = UInt[]
for ip in Profile.fetch(include_meta = false)
    if ip != 0
        push!(sample, ip)
        continue
    end
    isempty(sample) && continue
    global samples += 1
    names = Set(frame_name(f) for ip in sample for f in lookup(ip))
    stage = findfirst(s -> any(in(names), last(s)), STAGES)
    counts[stage === nothing ? "other" : first(STAGES[stage])] += 1
    # the innermost frame that is not C (the sample's own function)
    top = something(findfirst(f -> !f.from_c, lookup(first(sample))), 1)
    f = lookup(first(sample))[top]
    key = string(frame_name(f), "  (", basename(string(f.file)), ")")
    self_counts[key] = get(self_counts, key, 0) + 1
    empty!(sample)
end

@printf("%s, %s numerics, %d thread(s): fit %.2f s (%.0f%% in garbage collection, %.0f MiB allocated); %d samples\n",
        MODEL, NUMERICS_NAME, Threads.nthreads(), stats.time, 100 * stats.gctime / stats.time, stats.bytes / 2^20,
        samples)
println("\nThe fit's stages (share of the samples):")
for stage in [first.(STAGES); "other"]
    @printf("  %-21s %5.1f%%\n", stage, 100 * counts[stage] / samples)
end
println("\nThe functions with the most samples of their own (share of the samples):")
for (k, v) in first(sort(collect(self_counts); by = last, rev = true), 15)
    @printf("  %5.1f%%  %s\n", 100 * v / samples, k)
end

mkpath(joinpath(@__DIR__, "results", "logs"))
open(joinpath(@__DIR__, "results", "logs", "profile_$(NUMERICS_NAME)_$(MODEL)_flat.txt"), "w") do io
    Profile.print(IOContext(io, :displaysize => (100_000, 1_000)); format = :flat, sortedby = :count, C = false,
                  combine = true, mincount = 10)
end
