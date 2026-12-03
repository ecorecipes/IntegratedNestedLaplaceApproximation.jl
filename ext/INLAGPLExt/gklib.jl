# METIS's sort of keys and values for INLACompat (the hook `sort_by_key!` of
# src/gmrf/metis/gklib.jl): the companion's port of glibc's quicksort as GKlib
# and METIS expand it for `ikvsorti` (INLACompatGPL.jl/src/ports/gklib.jl).

INLA.Metis521.sort_by_key!(::GPLBackend, keys::AbstractVector{Int}, vals::AbstractVector{Int}, n::Integer) =
    INLACompatGPL.GKlibSort.ikvsorti!(keys, vals, n)
