# Times one model with IntegratedNestedLaplaceApproximation.jl in this
# (fresh) Julia process, and appends its timings to results/timings.csv and
# its estimates to results/fits.csv.
#
#   julia --project=benchmark -t <threads> benchmark/run_julia.jl <numerics> <model> [reps]
#
# numerics default: the package's default numerics (ExactNumerics);
# numerics compat:  INLACompat(), R-INLA's algorithm and arithmetic, with the
#                   companion INLACompatGPL loaded.
# `load_s` is the time of `using` (and of the companion's), the first in
# the process; `first_s` the first fit's, which compiles what the fit needs
# that the package's precompiled code does not have (the data and the
# model's inputs are read and built untimed before). Then `reps` fits are
# timed, each after a full garbage collection.
const LOAD_BEFORE = Sys.loadavg()[1]
const NUMERICS_NAME, MODEL = ARGS[1], ARGS[2]
const REPS = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 5
NUMERICS_NAME in ("default", "compat") || error("numerics is default or compat, not $NUMERICS_NAME")

const LOAD_S = @elapsed begin
    @eval using IntegratedNestedLaplaceApproximation
    NUMERICS_NAME == "compat" && @eval using INLACompatGPL
end

using CSV, DataFrames, Dates, Printf, Statistics
include(joinpath(@__DIR__, "models.jl"))

const RESULTS = get(ENV, "BENCHMARK_RESULTS", joinpath(@__DIR__, "results"))
mkpath(RESULTS)

function append_rows(rows::DataFrame, file)
    path = joinpath(RESULTS, file)
    CSV.write(path, rows; append = isfile(path))
end

numerics = NUMERICS_NAME == "compat" ? INLACompat() : ExactNumerics()
setup = MODELS[MODEL](numerics)
first_s = @elapsed fit = setup.fit()
stats = map(1:REPS) do _
    GC.gc()
    return @timed setup.fit()
end
times = [s.time for s in stats]
load_after = Sys.loadavg()[1]
threads = string(Threads.nthreads())
date = Dates.format(now(), "yyyy-mm-ddTHH:MM:SS")

latent = sum(nrow, values(fit.summary_random); init = 0) + nrow(fit.summary_fixed)
append_rows(DataFrame(date = date, engine = "Julia", setting = NUMERICS_NAME, threads = threads, model = MODEL,
                      n = setup.n, latent = latent, nhyper = nrow(fit.summary_hyperpar), load_s = LOAD_S,
                      first_s = first_s,
                      median_s = median(times), min_s = minimum(times), max_s = maximum(times), reps = REPS,
                      times = join([@sprintf("%.4f", t) for t in times], ";"), mlik = fit.mlik.integration,
                      cpu_pre = missing, cpu_running = missing, cpu_post = missing,
                      alloc_mb = median([s.bytes for s in stats]) / 2^20,
                      gc_frac = median([s.gctime / s.time for s in stats]), load_before = LOAD_BEFORE,
                      load_after = load_after),
            "timings.csv")

part(kind, table) = DataFrame(date = date, engine = "Julia", setting = NUMERICS_NAME, threads = threads, model = MODEL,
                              kind = kind, name = table.name, mean = table.mean, sd = table.sd)
append_rows(vcat(part("fixed", fit.summary_fixed), part("hyper", fit.summary_hyperpar),
                 DataFrame(date = date, engine = "Julia", setting = NUMERICS_NAME, threads = threads, model = MODEL,
                           kind = "mlik", name = "log marginal likelihood", mean = fit.mlik.integration,
                           sd = missing)),
            "fits.csv")
@printf("Julia (%s, %s threads) %-15s median %.3f s (%s), first %.3f s, load %.3f s; load %.1f -> %.1f\n",
        NUMERICS_NAME, threads, MODEL, median(times), join([@sprintf("%.3f", t) for t in times], " "), first_s, LOAD_S,
        LOAD_BEFORE, load_after)
