"""
    Metis521

A port of METIS 5.2.1's multilevel nested dissection ordering (`METIS_NodeND`)
for the options and the C library random number generator of R-INLA's build,
so that it reproduces R-INLA's fill-reducing orderings. METIS and its GKlib
are Copyright 1995-2018, Regents of the University of Minnesota, and
licensed under the Apache License, Version 2.0; see NOTICE. The files of
this module are derived from METIS's and modified (ported to Julia, reduced to
the code paths of R-INLA's call).
"""
module Metis521

using ..IntegratedNestedLaplaceApproximation: gpl_backend, MITBackend

include("gklib.jl")
include("graph.jl")
include("coarsen.jl")
include("bisection.jl")
include("separator_refinement.jl")
include("mmd.jl")
include("nested_dissection.jl")

end
