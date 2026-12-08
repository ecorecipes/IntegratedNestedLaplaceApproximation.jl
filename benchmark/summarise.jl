# Summarises benchmark/results/timings.csv and fits.csv: the timings table
# with its ratios, and the engines' agreement, as Markdown in
# results/summary.md.
#
#   julia --project=benchmark benchmark/summarise.jl
#
# Where a configuration was run more than once (a model's block run again
# when the machine's load made its fits' spread large), its fastest run (the
# smallest median) counts, for every engine alike, and for the first fit in a
# fresh session its fastest first fit (load and first fit), which a pause of
# the machine's can slow in a run whose warm fits are the fastest.
using CSV, DataFrames, Printf, Statistics

const RESULTS = get(ENV, "BENCHMARK_RESULTS", joinpath(@__DIR__, "results"))
const ORDER = ["seeds", "epil", "scotland", "germany", "germany_rw2", "rw2", "ar1", "spdetoy", "parana", "spacetime",
               "kidney_weibull", "kidney_cox", "glm_1e4", "glm_1e5", "lgcp"]

timings = CSV.read(joinpath(RESULTS, "timings.csv"), DataFrame; missingstring = ["", "NA"])
fits = CSV.read(joinpath(RESULTS, "fits.csv"), DataFrame; missingstring = ["", "NA"])
timings.threads = string.(timings.threads)
fits.threads = string.(fits.threads)
# A run's key: engine, setting and (for Julia) threads.
key(engine, setting, threads) = engine == "R-INLA" ? "R $setting" : "$setting t$(threads == "1" ? "1" : "auto")"
timings.key = key.(timings.engine, timings.setting, timings.threads)
fits.key = key.(fits.engine, fits.setting, fits.threads)
chosen = combine(groupby(timings, [:model, :key]), g -> g[argmin(g.median_s), :])
chosen_first = combine(groupby(timings, [:model, :key]), g -> g[argmin(g.load_s .+ g.first_s), :])

function row(model, k; table = chosen)
    r = table[(table.model .== model) .& (table.key .== k), :]
    return nrow(r) == 0 ? nothing : r[1, :]
end
first_row(model, k) = row(model, k; table = chosen_first)
seconds(x) = x === nothing ? "–" : x < 1 ? @sprintf("%.3f", x) : x < 100 ? @sprintf("%.2f", x) : @sprintf("%.0f", x)
function ratio(a, b)
    (a === nothing || b === nothing) && return "–"
    r = a / b
    return r >= 10 ? @sprintf("%.0f", r) : r >= 1 ? @sprintf("%.1f", r) : @sprintf("%.2f", r)
end
warm(r) = r === nothing ? nothing : r.median_s
first_fit(r) = r === nothing ? nothing : r.load_s + r.first_s
spread(r) = r === nothing ? nothing : r.max_s / r.min_s

# The fits' rows of a model's run under key k that the tables show, and
# their agreement with R-INLA (a)'s: the largest gap of the fixed effects'
# means in R-INLA's posterior sds (matched by position), and the marginal
# likelihoods' difference, flagged beyond 0.05 sd or 1.
function chosen_fits(m, k)
    r = row(m, k)
    f = fits[(fits.model .== m) .& (fits.key .== k), :]
    return r === nothing ? f[1:0, :] : f[f.date .== r.date, :]
end
function agreement(m, k)
    ref, ours = chosen_fits(m, "R a"), chosen_fits(m, k)
    (nrow(ref) == 0 || nrow(ours) == 0) && return (text = "–", flags = String[])
    rf, of = ref[ref.kind .== "fixed", :], ours[ours.kind .== "fixed", :]
    gap = nrow(rf) == nrow(of) ? maximum(abs.(of.mean .- rf.mean) ./ rf.sd; init = 0.0) : NaN
    dm = only(ours[ours.kind .== "mlik", :mean]) - only(ref[ref.kind .== "mlik", :mean])
    flags = String[]
    gap <= 0.05 || push!(flags, "fixed")
    abs(dm) <= 1 || push!(flags, "mlik")
    return (text = @sprintf("%.3f sd, %+.3f", gap, dm), flags = flags)
end

models = [m for m in ORDER if m in chosen.model]
io = IOBuffer()
println(io, "Warm fits, median seconds (Julia on one thread); the ratios are R-INLA (a)'s time over Julia's:")
println(io)
println(io, "| model | n | latent | θ | R (a) | R (b) | Julia default | Julia INLACompat | Julia default, first fit |",
        " R (a) / Julia default | R (a) / Julia INLACompat |")
println(io, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for m in models
    ra, rb, jd, jc = row(m, "R a"), row(m, "R b"), row(m, "default t1"), row(m, "compat t1")
    meta = something(jd, ra)
    @printf(io, "| %s | %d | %d | %d | %s | %s | %s | %s | %s | %s | %s |\n", m, meta.n, meta.latent, meta.nhyper,
            seconds(warm(ra)), seconds(warm(rb)), seconds(warm(jd)), seconds(warm(jc)),
            seconds(first_fit(first_row(m, "default t1"))),
            ratio(warm(ra), warm(jd)), ratio(warm(ra), warm(jc)))
end

# A fresh session's time to its first result: R's library(INLA) and first
# fit, Julia's `using` and first fit (one thread).
println(io)
println(io, "First fit in a fresh session (package load + first fit), seconds:")
println(io)
println(io, "| model | R-INLA (a) | Julia default | Julia INLACompat | of which loading: R-INLA, Julia default,",
        " Julia INLACompat |")
println(io, "|---|---:|---:|---:|---|")
for m in models
    ra, jd, jc = first_row(m, "R a"), first_row(m, "default t1"), first_row(m, "compat t1")
    loads = join([r === nothing ? "–" : seconds(r.load_s) for r in (ra, jd, jc)], ", ")
    @printf(io, "| %s | %s | %s | %s | %s |\n", m, seconds(first_fit(ra)), seconds(first_fit(jd)),
            seconds(first_fit(jc)), loads)
end
println(io)
println(io, "All threads (R-INLA (b), Julia `-t auto`), warm fits, median seconds; the ratios are R-INLA (b)'s",
        " time over Julia's, and Julia's speed-up over one thread:")
println(io)
println(io, "| model | R (b) | Julia default | Julia INLACompat | R (b) / Julia default | R (b) / Julia INLACompat |",
        " Julia default, 1 thread / all | Julia INLACompat, 1 thread / all |")
println(io, "|---|---:|---:|---:|---:|---:|---:|---:|")
for m in models
    rb, jd, jc = row(m, "R b"), row(m, "default tauto"), row(m, "compat tauto")
    @printf(io, "| %s | %s | %s | %s | %s | %s | %s | %s |\n", m, seconds(warm(rb)), seconds(warm(jd)),
            seconds(warm(jc)), ratio(warm(rb), warm(jd)), ratio(warm(rb), warm(jc)),
            ratio(warm(row(m, "default t1")), warm(jd)), ratio(warm(row(m, "compat t1")), warm(jc)))
end

# The spread of each run's timed fits (largest over smallest) and the load
# averages around it.
println(io)
println(io, "Spread (slowest / fastest of the timed fits) and 1-minute load average before → after:")
println(io)
keys_shown = ["R a", "R b", "default t1", "compat t1", "default tauto", "compat tauto"]
println(io, "| model | ", join(keys_shown, " | "), " |")
println(io, "|---|", repeat("---|", length(keys_shown)))
for m in models
    cells = map(keys_shown) do k
        r = row(m, k)
        r === nothing ? "–" : @sprintf("%.2f (%.0f→%.0f)", spread(r), r.load_before, r.load_after)
    end
    println(io, "| $m | ", join(cells, " | "), " |")
end

# R-INLA's own breakdown of its warm fits (median over them): R's work
# before its program runs, the program, and R's reading of its results.
println(io)
println(io, "R-INLA's breakdown of its warm fits (`cpu.used`, median seconds), setting (a):")
println(io)
println(io, "| model | Pre (R) | Running (inla program) | Post (R) | elapsed |")
println(io, "|---|---:|---:|---:|---:|")
for m in models
    r = row(m, "R a")
    r === nothing && continue
    @printf(io, "| %s | %s | %s | %s | %s |\n", m, seconds(r.cpu_pre), seconds(r.cpu_running), seconds(r.cpu_post),
            seconds(r.median_s))
end

println(io)
println(io, "Agreement with R-INLA (a): the fixed effects' means (largest gap, in R-INLA's posterior sds) and the",
        " log marginal likelihood (difference); flagged where a gap exceeds 0.05 sd or 1:")
println(io)
println(io, "| model | R (b) | Julia default | Julia INLACompat | flag |")
println(io, "|---|---|---|---|---|")
for m in models
    cells = [agreement(m, k) for k in ("R b", "default t1", "compat t1")]
    flags = join(unique(reduce(vcat, [c.flags for c in cells])), ", ")
    println(io, "| $m | ", join([c.text for c in cells], " | "), " | ", flags, " |")
end

summary = String(take!(io))
write(joinpath(RESULTS, "summary.md"), summary)
print(summary)
