# INLACompatGPL for INLACompat: the `GPLBackend` methods of the package's hooks,
# which call the GPL-licensed code of the companion package: GSL 2.8 (GSL_jll,
# with R-INLA's error handling), R-INLA's Rmath (libinlacompatgpl: R 4.5.3's
# nmath as the official binary computes it), R's nmath as an R session
# computes it (Rmath_jll), for what R-INLA's and inlabru's R code computes, and
# the companion's ports of GSL's, R's and inlabru's algorithms. This extension
# calls the companion and copies none of its code; the package defines only
# the hooks' `MITBackend` methods, this extension only their `GPLBackend` ones
# (INLACompatGPL.jl/notes/DESIGN.md).
#
# One file per area, each included below (keep the list sorted): an area's
# hooks are defined next to the code that calls them in src/, their
# `GPLBackend` methods in ext/INLAGPLExt/<area>.jl, and the GPL code they call
# in INLACompatGPL.jl/src/ports/<area>.jl.
module INLAGPLExt

using INLACompatGPL: INLACompatGPL, GSL, Rmath, RSession
using IntegratedNestedLaplaceApproximation: IntegratedNestedLaplaceApproximation as INLA, GPLBackend, MITBackend
using PrecompileTools: PrecompileTools, @setup_workload, @compile_workload

# R-INLA's Rmath from libinlacompatgpl, the official binary's bit for bit;
# where the library has no build for the platform, R's nmath (Rmath_jll),
# which differs from it in the last bits for a few percent of arguments.
rinla(f, g) = INLA.GPL_RINLA_RMATH[] ? f() : g()

include("chull.jl")                 # R's chull (fmesher's fm_delaunay_2d)
include("contour_lines.jl")         # R's contourLines (fmesher's non-convex hulls)
include("contrasts.jl")             # R's contr.poly (inla()'s contrasts)
include("dense_linear_algebra.jl")  # GSL's SVD, eigensolver, Cholesky and LU
include("designs.jl")               # GSL's heapsort index (pruning of mixture weights)
include("gklib.jl")                 # glibc's quicksort as METIS uses it
include("gsl.jl")                   # GSL 2.8
include("inla_linesearch.jl")       # GSL's robust regression (the line search's fallback)
include("inla_optimizer.jl")        # GSL's memoryless BFGS and line search (bfgs3)
include("inlabru.jl")               # inlabru's operations
include("r_numerics.jl")            # R's splines, optimize() and as.character()
include("r_session.jl")             # R's nmath as an R session computes it
include("rmath.jl")                 # R-INLA's Rmath
include("rw2d.jl")                  # rw2diid's φ prior: R's fft()
include("splines.jl")               # GSL's cubic and Steffen splines (GMRFLib's splines)
include("theta_interpolators.jl")    # R-INLA's cubature and GSL's smallest index (hyperparameter marginals)

function __init__()
    INLA.GPL_RINLA_RMATH[] = INLACompatGPL.is_available()
    INLA.GPL_LOADED[] = true
    INLACompatGPL.is_available() ||
        @info "INLACompatGPL: libinlacompatgpl, R-INLA's Rmath, has no build for this platform; INLACompat takes R's " *
              "nmath (Rmath_jll) in its place, which differs in the last bits for a few percent of arguments." maxlog = 1
    return nothing
end

# The package's precompile workload (src/precompile.jl) under INLACompat, so
# that a session's first INLACompat fit finds R-INLA's pipeline compiled, and
# under ExactNumerics again, whose code this extension's methods invalidate;
# skipped with the package's (its preference `precompile_workload = false`).
# The extension's __init__ has not run while it precompiles, so the workload
# sets the flags it sets.
if PrecompileTools.workload_enabled(INLA)
    @setup_workload begin
        data = INLA.precompile_workload_data()
        @compile_workload begin
            INLA.GPL_RINLA_RMATH[] = INLACompatGPL.is_available()
            INLA.GPL_LOADED[] = true
            INLA.precompile_workload_fits(data, INLA.INLACompat())
            INLA.precompile_workload_fits(data, INLA.ExactNumerics())
        end
    end
end

end
