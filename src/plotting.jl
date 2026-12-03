# Plotting with Makie, from the package's extension INLAMakieExt (Makie is
# a weak dependency): Makie's plotting functions take the package's meshes,
# segments, polygons, lines and lattices; `predictionband` draws predictions
# with their intervals; and inlabru's convergence and timing plots draw a
# fit's iteration history. The plots compute nothing beyond summaries of what
# they draw.

const MAKIE_LOADED = Ref(false)

require_makie(what) = MAKIE_LOADED[] ||
    throw(ArgumentError("$what needs Makie: load it or a backend (`using CairoMakie`), which loads the " *
                        "package's extension INLAMakieExt"))

"""
    predictionband(x, prediction; center = :mean, lower = "q0.025", upper = "q0.975", kwargs...)
    predictionband!([axis,] x, prediction; ...)

A prediction along `x` with its interval, as Makie plots (with Makie
loaded): a line through the `center` column of the table `prediction` (as
[`predict`](@ref) gives it) and a band between its `lower` and `upper`
columns. Makie's attributes `color`, `bandalpha` (0.3) and `linewidth` style
them; `x` is a vector, or a column of `prediction` named by a symbol or
string.
"""
predictionband(args...; kwargs...) = (require_makie("predictionband"); throw(MethodError(predictionband, args)))
predictionband!(args...; kwargs...) = (require_makie("predictionband!"); throw(MethodError(predictionband!, args)))

"""
    convergence_plot(fit; from = 1, to = nothing)

The convergence plot of an iterated fit, inlabru's `bru_convergence_plot`,
with Makie loaded: a Makie `Figure` of the iterations `from` to `to` of each
latent component (a column each), its rows:

* *Tracks*: the largest, mean and smallest values of the INLA runs' modes
  (solid) and of the linearisation points that followed them (dashed);
* *Mode − Lin*: those of the modes less the linearisation points, within
  the posterior standard deviations (dotted, ±);
* *|Change| / sd*: the largest, mean and root mean square changes of the
  modes and of the linearisation points from the iteration before, in
  standard deviations;
* *Change & sd*: the largest, mean and smallest changes of the modes, and
  of the linearisation points, within the standard deviations.
"""
function convergence_plot(fit::INLAResult; from::Integer = 1, to::Union{Nothing, Integer} = nothing)
    require_makie("convergence_plot")
    return makie_convergence_plot(bru_history(fit), from, to)
end

"""
    timings_plot(fit; log = false)

The timings plot of an iterated fit, inlabru's `bru_timings_plot`, with
Makie loaded: a Makie `Figure` of the CPU, system and elapsed seconds of
each task of its iterations ([`iteration_timings`](@ref)), with a
logarithmic axis if `log`.
"""
function timings_plot(fit::INLAResult; log::Bool = false)
    require_makie("timings_plot")
    return makie_timings_plot(iteration_timings(fit), log)
end

function makie_convergence_plot end
function makie_timings_plot end
